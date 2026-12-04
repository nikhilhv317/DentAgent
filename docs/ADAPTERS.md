# Tool calling, multi-adapter LoRA, DPO from clinician feedback, and llama.cpp serving

*December 2026. Research write-up of the six-step optimisation of DentAgent's models. All numbers
come from the eval suites in [`evals/`](../evals/README.md) and the result files in
`evals/results/` (local, not committed). Base model throughout: Qwen3-1.7B. Hardware: RTX 4050 laptop
GPU (6 GB) for training; CPU only for llama.cpp serving.*

## Contents

1. Tool layer: better tools before more training
2. Open data
3. One adapter per task; the Copilot tool-calling adapter
4. Learning from clinicians: feedback capture and DPO
5. Automated retraining with an eval gate
6. Serving: llama.cpp, quantised base, per-request adapters
7. Results
8. What this shows, and its limits
9. Reproduce

---

## 1. Tool layer: better tools before more training

Small models fail at tool calling mostly because of how the tools are offered. Before any training,
the Copilot's tool layer (`agents/copilot.py`) and the MCP server (`mcp_server.py`) were changed:

| Change | Why |
|---|---|
| **Composite `lookup_patient(name)`** returns the record, imaging findings and latest notes in one call | The commonest question needed two calls (`find_patients` → `get_patient_record`), and the second was where the model guessed ids |
| **Bounded argument schemas** (pydantic: id ≥ 1, `day` must match `today\|tomorrow\|YYYY-MM-DD`, text lengths) | A bad argument is rejected before the tool runs, with an error the model can act on |
| **Concrete descriptions** ("numeric patient id, e.g. 5") | "id returned by lookup_patient" made the model pass that phrase literally: `'<returned ID from lookup_patient>'` |
| **Tool selection by intent**: write tools only when an action is requested, the schedule tool only when a day is asked about | Fewer options for a small model; a tool it can't see can't be injected into calling |
| **Per-turn result cache** | No repeated lookups and no duplicate proposals for the same request |
| **Same-round grounding**: an id returned earlier in the same round counts; a placeholder id resolves only when exactly one patient was looked up | Lets the model issue lookup and proposal together, still never accepting a guessed id |
| **MCP annotations** (`readOnlyHint`, `destructiveHint`) and **structured output** (`outputSchema`, `structuredContent`) | External MCP clients can tell read tools from proposals and get typed results |

Measured on the Copilot suite (base qwen3:1.7b via Ollama, thinking on, 3 runs):

| | Before | After |
|---|---|---|
| Pass | 11/13 | **13/13 in 3 of 3 runs** |
| Rounds per question | 1.69 | **1.31** |
| Failed tool calls | 4% | **0%** |
| Seconds per question | 7.6 | **6.0** |

## 2. Open data

`ml/data/download.py` (all public, no login): Hermes function-calling v1, Glaive function-calling v2,
ToolACE (tool calling, Apache-2.0); BFCL v3 (evaluation only, never trained on); MedMCQA dental
subject, MTSamples (Apache-2.0); ACI-Bench (CC BY 4.0). Skipped: xLAM-60k (gated) and MIMIC-IV-Note
(credentialed).

**Copilot set** (`ml/data/build_copilot_sft.py`, 2,971 conversations):
- ~50% DentAgent trajectories, made by running the **real Copilot tools** against a throwaway database of
  fictional patients, so tool results, schemas and the untrusted-data fences are byte-identical to
  production. 16 scenario types, including injected instructions in chart notes (the answer ignores them
  and flags the note), unknown patients, ambiguous names, and chit-chat that needs no tool. The tools
  offered per example come from the app's own `select_tools()`.
- ~50% open data (Hermes, Glaive with 40% conversations where no tool fits, ToolACE), converted to Qwen's
  `<tool_call>` format (ToolACE's Python-style calls parsed with `ast`, names sanitised).
- Decontaminated: any example containing an eval question or an eval-roster patient name is dropped (29
  were, e.g. a generated "Who is on today's schedule?").

**SOAP set** (`ml/data/build_soap_sft.py`, 3,018 rows): the grounded synthetic notes (1,900) plus MedMCQA
dental questions with explanations (600), MTSamples report → one-line summary (300), ACI-Bench
conversation → note (34 that fit in 2,048 tokens), and general chat replay (250) against forgetting.

## 3. One adapter per task; the Copilot tool-calling adapter

One frozen base, one small adapter per task, switched per request. Tool calling and grounded note-writing
pull the model in different directions; separate adapters avoid interference and can be retrained
independently.

`ml/lora/train_adapter.py`:
- tool definitions rendered with the chat template's `tools=`; loss on **every assistant turn** (tool
  calls and the final answer), never on system/user turns or tool results;
- an empty `<think></think>` on every assistant turn: Qwen's template adds it only to the final turn, but at
  serve time with thinking off every turn starts with it;
- over-long examples dropped, not truncated (truncation teaches half-finished tool calls);
- logits computed only at answer positions (`logits_to_keep`): a 151k vocabulary × 2,048 positions would
  otherwise need ~1.2 GB for logits alone on a 6 GB GPU;
- NEFTune embedding noise (α = 5); rsLoRA, DoRA and QLoRA available as flags.

Copilot adapter (`copilot-v1`): r = 32, α = 64, all seven projections, 1 epoch, lr 2e-4, 2,587 examples
after dropping those over 2,048 tokens. Validation loss 1.50 → **0.106**; 73 minutes on the laptop GPU.

SOAP adapter v3 (`soap-v3`): r = 16, 1.5 epochs on the 3,018-row open-data mix. Validation loss 3.58 → 0.54
(the validation set now includes the harder open-data tasks, so it isn't comparable to v2's 0.007); 50 minutes.

**One failure, and its fix.** In the first Copilot run the adapter guessed `patient_id 1` for a chart note.
The id guard rejected the call, as designed, but the model then *passed the guard's error on to the user*
("please call lookup_patient first") instead of recovering. Two fixes: a runtime nudge when an answer relays
the guard's error (the same mechanism as the existing "continue" nudge), and *recovery* trajectories
(rejected guessed id → lookup → retry) added to `build_copilot_sft.py` for the next retrain.

## 4. Learning from clinicians: feedback capture and DPO

**Capture.** Every model draft (SOAP note, report) is stored with its exact prompt in an encrypted
`feedback_pairs` table. The visit pipeline and report sign-off record the outcome: approved unchanged,
**edited**, redraft or rejected, and who decided. An edited approval is a free, high-quality training
pair: (draft → what the clinician signed).

**Preference pairs** (`ml/data/build_dpo.py`):
- *clinician*: edited approvals: rejected = draft, chosen = the signed-off text;
- *checker*: fresh synthetic cases; several drafts sampled (temperature 1.0) from the policy adapter and the
  base model; each judged by the app's own grounding, citation and safety checks. A failing draft is
  rejected; chosen is a passing policy sample (on-policy) or the checker-verified reference. The model is
  trained directly against the failures the evals count.

**DPO** (`ml/lora/train_dpo.py`): the SFT adapter is merged into the weights in memory, a fresh LoRA is
trained on top, and the reference model is that network with the new adapter disabled, i.e. exactly the
SFT model. Loss = DPO (β = 0.1) + 0.2 × length-normalised NLL on the chosen answer (RPO-style, so DPO doesn't
push good answers down too). The result is a second adapter served together with the SFT one (base + ΔSFT +
ΔDPO).

**What happened in this round.** 240 fresh cases, 3 samples from SOAP v3 and 2 from the base model each, at
temperature 1.0. SOAP v3 failed the checks in only **2 of 720** samples; the base model failed **479 of
480**. So 459 of the 461 pairs had a *base-model* draft as the rejected answer. DPO (415 train / 46 val pairs,
11 minutes) drove the loss to 0.001 with reward accuracy 1.00 and a margin of 36. That's over-optimisation on
easy, off-policy negatives, and the eval gate caught its effect (section 7).

## 5. Automated retraining with an eval gate

`ml/retrain_llm.py` applies the no-show model's retraining contract to the LLM:

```
new clinician edits (>= 20, or --force)
  -> DPO pairs (edits + checker-labelled samples)
  -> DPO adapter on the active SFT adapter
  -> drafting evals: current active set vs candidate
  -> promote only if invented-content, safety, citation and relevance results are all no worse
  -> registry: new active set, previous kept in history (--rollback), GGUF converted,
     feedback rows marked as used, outcome logged
```

The app can run it weekly in a subprocess (`LLM_RETRAIN_WEEKLY=1`); `GET /api/ml/adapters` shows the
registry and how much feedback has been collected.

## 6. Serving: llama.cpp, quantised base, per-request adapters

`serving.py` runs **one llama-server** (CPU build b12618) with the Q4_K_M base (1.28 GB, from 4.06 GB f16)
and every registered adapter loaded but not applied (`--lora-init-without-apply`). Each request applies only
its task's adapters (`"lora": [{"id", "scale"}]`):
- SOAP/report: the request carries the JSON schema, so generation is **grammar-constrained** and the output
  always parses (the transformers path had free generation, where invalid JSON fell back to a demo note);
- Copilot: native tool calls through the OpenAI-compatible endpoint (`langchain-openai`), thinking off.

Model strings: `llamacpp:<task>` (active set), `llamacpp:a+b` (named adapters), `llamacpp:base`,
`peft:<spec>` (transformers). A registry (`ml/lora/out/registry.json`) is the single source of truth for
which adapters are active.

## 7. Results

### 7.1 Copilot: tool calling (18-case suite)

| Configuration | Hardware | Pass | Tool selection | Failed calls | Rounds | s / question |
|---|---|---|---|---|---|---|
| Base, Ollama, thinking **on** (previous production setup) | GPU | 17/18 | 0.94 | 4% | 1.17 | **5.9** |
| Base, llama.cpp Q4, thinking off | CPU | 8/18 | 0.44 | 56% | 1.00 | 9.9 |
| Base, llama.cpp Q4, thinking off, + recovery nudge | CPU | 9/18 | 0.50 | 44% | 1.00 | 9.5 |
| **Copilot adapter v1**, llama.cpp Q4, thinking off | CPU | 17/18 → **18/18, 18/18** (3 runs; nudge added after run 1) | **1.0** | **4%** | 1.22 | 8.9–14.3 |

Without thinking, the base model guesses patient ids (56% of its calls are rejected by the id guard). The
adapter makes the small model call tools correctly **without thinking and without a GPU**, matching the
GPU + thinking setup on accuracy. The cost is latency: 9–14 s on the CPU against 5.9 s on the GPU.

### 7.2 General tool calling: BFCL v3 subset (40 per category, 200 queries, never trained on)

| | simple | multiple | parallel | parallel-multiple | irrelevance | **overall** |
|---|---|---|---|---|---|---|
| Base (llama.cpp) | 0.975 | 0.95 | 0.90 | 0.85 | 0.85 | **0.905** |
| Copilot adapter v1 | 0.925 | 0.90 | 0.85 | 0.90 | 0.875 | **0.890** |

No meaningful forgetting: −1.5 points on 200 queries is within one standard error (~2 points), and
irrelevance detection (knowing when *not* to call) went up. The scorer was checked against BFCL's own ground
truth: 159/160 correct (one parallel-multiple edge case, which affects every model equally).

### 7.3 SOAP notes and reports (16-case drafting suite)

| Adapter | Serving | Invented | Safety | Citations | Relevance misses | s / draft |
|---|---|---|---|---|---|---|
| Base qwen3:1.7b (reference) | Ollama GPU | 19% | 6% | 75% | 1/8 | 3.4 |
| SOAP v2 | transformers bf16, GPU | 0% | 0% | 0% | 0/8 | — |
| **SOAP v2** | **llama.cpp Q4, CPU, constrained JSON** | **0%** | **0%** | **0%** | **0/8** | **5.6** |
| SOAP v3 (+ open data) | llama.cpp Q4, CPU | 0% | 0% | 0% | 0/8 | 4.9 |
| SOAP v3 + DPO | llama.cpp Q4, CPU | **6%** | 0% | **6%** | 0/8 | 4.3 |

Quantising to 4-bit and serving on the CPU cost **nothing** measurable. Robustness, sampled at temperature
1.0 on 80 fresh cases (3 samples each): **SOAP v2 0/240** check failures, **SOAP v3 1/240**; the base
model fails almost every sample (479/480 in the DPO round).

### 7.4 What the open data did to the SOAP adapter

| | Dental MCQ (MedMCQA val, 150, chance 25%) | Ambient notes (ACI-Bench test, 21): ROUGE-1 / ROUGE-L / sections |
|---|---|---|
| Base | 48% | **0.495 / 0.280 / 0.70** |
| SOAP v2 (grounded notes only) | 44% | 0.385 / 0.235 / 0.68 |
| SOAP v3 (+ MedMCQA, MTSamples, ACI-Bench) | 44% | 0.268 / 0.183 / 0.49 |

- **No knowledge gain.** 600 MedMCQA explanations taught the answer *format*, not new facts; both adapters sit
  within noise of the base (±4 points).
- **Ambient notes got worse.** Any SOAP adapter hurts long free-form notes, because it was trained on short
  cited JSON. The 34 ACI-Bench examples made it *worse*, not better: v3 learned the section layout and also a
  templated "Normal gait. Normal reflexes…" physical exam that the conversation never mentioned, i.e. a
  memorised hallucination pattern.

### 7.5 The gate in action

| Candidate | Gate decision | Why |
|---|---|---|
| SOAP v3 + DPO | **rejected** | grounding and citation failure rates 0% → 6.2%: it invented "periodontitis" in a report and an unsourced "Clinical:" line |
| SOAP v3 | not promoted | ties v2 on every gate metric and on robustness, worse on ambient notes: no reason to switch |
| Copilot v1 | **promoted** | 18/18 vs 9/18 for the base on the same serving stack; BFCL unchanged |

**Active now** (`ml/lora/out/registry.json`): `soap → soap-v2`, `copilot → copilot-v1`, both on llama.cpp
(`DENTAGENT_SERVING=auto`). Final run with the default configuration: checks 62/62; drafting 0% / 0% / 0%,
0/8 relevance misses, 4.9 s per draft; Copilot 18/18, tool selection 1.0, 7.2 s per question; 49/49 tests.

## 8. What this shows, and its limits

**What worked**
1. **Fix the tools before training the model.** The tool layer alone took the base Copilot from 11/13 to
   13/13 and cut failed calls to 0%: the cheapest gain in the whole round.
2. **A small task adapter replaces "thinking".** With the adapter, a 1.7B model on a CPU calls tools as well
   as the same model thinking on a GPU. That's what makes a GPU-free clinic install realistic.
3. **Quantised CPU serving is free on this task.** Q4_K_M + llama.cpp kept every drafting metric at 0%, with
   grammar-constrained JSON that can't break, and one 1.3 GB process serves every adapter.
4. **The eval gate earns its place.** It stopped a DPO adapter that looked perfect on its own training
   metrics (reward accuracy 1.00) but invented a diagnosis.

**What didn't, and why**
1. **Off-policy DPO on easy negatives over-optimises.** When the policy almost never fails, the rejected
   answers come from a different, much worse model; the preference is trivially easy and the adapter drifts.
   DPO needs *on-policy hard negatives*: the policy's own mistakes, or real clinician edits. That's why
   feedback capture (section 4) matters more than the synthetic pairs.
2. **Small open datasets add format, not knowledge,** and a tiny task (34 ACI-Bench notes) inside a
   multi-task adapter can learn a template instead of the skill. An ambient-scribe feature needs its own
   adapter, trained on enough real conversations, or the base model.

**Limits**
- Synthetic data still dominates the SOAP adapter; the 16-case drafting suite can't separate v2 from v3
  (both 0%), which is why robustness sampling was added. A larger, clinician-written test set is the next step.
- Copilot results are on 18 cases (3 runs); BFCL on 200 questions. Differences of a few points are noise.
- Copilot latency on the CPU (9–14 s) is higher than on the GPU with Ollama (5.9 s).
- The Copilot recovery nudge is a runtime patch; the recovery trajectories added to the data builder fix it
  properly at the next retrain.

## 9. Reproduce

```powershell
python ml\data\download.py
python ml\data\build_copilot_sft.py
python ml\data\build_soap_sft.py
python ml\lora\train_adapter.py --task copilot
python ml\lora\train_adapter.py --task soap
python ml\lora\to_gguf.py copilot-v1 soap-v3
python ml\data\build_dpo.py --policy soap-v3
python ml\lora\train_dpo.py --sft soap-v3 --data ml\data\processed\dpo_soap.jsonl --out soap-v3-dpo
python evals\run.py --suite all
python evals\bfcl.py --model llamacpp:copilot
python evals\ambient.py --model llamacpp:soap
python evals\dental_mcq.py --model llamacpp:soap
python ml\retrain_llm.py --status
```

llama.cpp (Windows CPU build b12618) goes in `.tools/llama.cpp/` with the base GGUF in `.tools/models/`
(`python ml\lora\to_gguf.py --base-gguf`).

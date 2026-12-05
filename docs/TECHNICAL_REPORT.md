# DentAgent — End-to-End Technical Report

**Project:** DentAgent, an agentic AI layer for a dental practice-management system (DPMS)  
**Repository:** `D:\Agents` (GitHub: nikhilhv317/DentAgent)  
**Date:** 22 November 2026, updated 5 December 2026 (task adapters, DPO, llama.cpp serving; product workflow merged in)  
**Status at writing:** 49/49 unit tests pass; offline checker suite 62/62 (precision 1.0, recall 1.0); drafting evals with the active SOAP adapter on llama.cpp (CPU): 0% invented content, 0% safety violations, 0% citation failures, 0/8 relevance misses; Copilot with its tool-calling adapter: 18/18, thinking off, no GPU.

---

## Contents

1. Summary
2. Problem and design principles
3. System architecture
4. Technology stack
5. The shared agent contract
6. The agent registry
7. Agent by agent (9 agents)
8. LLM layer and model routing
9. Grounding, citations and safety checks
10. Per-patient memory (embeddings)
11. Voice-to-SOAP: live dictation
12. Imaging: two-stage vision pipeline
13. Smart Scheduling: no-show model and retraining
14. Fine-tuning: SFT, task adapters, DPO, llama.cpp serving
15. Evaluation framework
16. Security, privacy and roles
17. Interoperability (FHIR, HL7, DICOM, CSV)
18. MCP server
19. Tracing and health
20. Data model and API surface
21. Testing and CI
22. End-to-end workflow: screens and one patient visit
23. How to run
24. Results summary
25. Limitations and future work

Appendix A. File map

---

## 1. Summary

DentAgent adds AI agents to a dental clinic's workflow: imaging screening, SOAP-note drafting,
visit reports, patient briefs, no-show prediction, voice dictation, and a tool-calling chat
assistant ("Copilot"). Everything runs **locally**: one quantized Qwen3-1.7B base on llama.cpp (CPU)
with a small LoRA adapter per task (SOAP/report drafting, Copilot tool calling), plus Ollama for
embeddings and the other agents. Patient data never leaves the clinic's machine.

The report covers the system end to end: the product workflow and every screen (§22), the
architecture and stack (§3–4), each agent and the models behind it (§7–14), the evaluations (§15),
security (§16), the data model and API (§20), and results and limits (§24–25).

Three ideas run through the whole design:

1. **Human in the loop.** An agent never writes to the chart, messages a patient, or finalises a
   report by itself. It returns *proposed actions*, and a clinician approves them. Every approval is
   logged with who approved it.
2. **Grounded output.** Every clinical claim in a draft must trace back to a source: the record,
   today's complaint, today's findings, imaging, or a past visit. Deterministic checkers flag
   anything unsourced, and the model cites its sources inline (`[F]`, `[R]`, `[V2]`…).
3. **Measured, not assumed.** An evaluation suite turns "is the model good?" into numbers
   (invented-content rate, safety-violation rate, tool-selection accuracy). Every change, including
   each fine-tuned adapter, was accepted or rejected on those numbers; an automated eval gate now
   does this for retraining (it rejected a DPO adapter that invented a diagnosis).

---

## 2. Problem and design principles

| Clinic problem | DentAgent answer |
|---|---|
| Notes take time to write | Clinical Assistant drafts SOAP notes; Voice-to-SOAP drafts them from dictation |
| Radiographs/intraoral photos need screening | Two-stage vision model: dental gate → YOLO lesion detector |
| No-shows waste chair time | Logistic-regression risk score + approved reminders |
| Information is scattered across visits | Patient Intelligence brief + semantic memory search |
| Staff need quick answers ("is she pregnant?") | Copilot with tool calling over the database |
| Small local models hallucinate | Grounding + citation + safety checks, evals, task LoRA adapters |
| Small models call tools badly | Composite, schema-bounded tools; a tool-calling LoRA adapter (18/18, no thinking) |
| Clinics often have no GPU | 4-bit base on llama.cpp, adapters switched per request, ~5 s per SOAP draft on CPU |

Design rules:

- **Numbers from ML, words from the LLM.** The no-show *probability* comes from scikit-learn
  (reproducible, explainable). The LLM only writes text, such as a reminder.
- **Deterministic first.** Anything that can be checked by code (allergy mentioned? tooth number
  sourced?) is checked by code, not by another LLM.
- **Graceful degradation.** If Ollama is down, agents return a deterministic "demo" output marked
  `source: "demo"`. The app never hard-fails.
- **One contract, one registry.** Every agent returns the same envelope and is registered in one
  place, so the UI, API, MCP server and evals all treat agents uniformly.
- **Speed by design.** The parts a user waits on most are deterministic and instant (no-show scores,
  risk chips, image verdicts come from small trained models, not the LLM). Language models are small,
  loaded at startup, run with thinking off and constrained output; one llama.cpp process applies the
  right adapter per request, so nothing is swapped in and out. Dictation is transcribed while the
  clinician speaks, and images are screened in batches.

---

## 3. System architecture

```
┌──────────────────────────── Browser (static/index.html) ─────────────────────────────┐
│  Dashboard · Patients · Appointments · Scan · Create Report · Visit Pipeline ·       │
│  Copilot · Users/Settings · Dictation (AudioWorklet → 16 kHz PCM over WebSocket)     │
└───────────────┬────────────────────────────────────────────────┬─────────────────────┘
                │ HTTPS/JSON (JWT)                               │ WebSocket /ws/dictation
┌───────────────▼────────────────────────────────────────────────▼─────────────────────┐
│ FastAPI  app.py   — auth (auth.py), roles, clinic scoping, 55 routes, scheduler      │
├──────────────────────────────────────────────────────────────────────────────────────┤
│ Agent registry  agents/__init__.py  → run(key, **params)  (traced)                   │
│   scheduling · imaging · report · patient_intelligence · clinical_assistant ·        │
│   voice_soap · visit_pipeline · copilot · retraining                                 │
├───────────────┬───────────────┬─────────────────┬─────────────────┬──────────────────┤
│ Checks        │ Memory        │ Voice           │ Vision          │ ML               │
│ grounding.py  │ memory.py     │ voice.py        │ vision/         │ noshow LR        │
│ safety.py     │ nomic-embed   │ voice_stream.py │ pipeline.py     │ retrain.py       │
│ untrusted.py  │               │ Whisper+Silero  │ EffNetV2 + YOLO │ ml/lora, retrain │
├───────────────┴───────────────┴─────────────────┴─────────────────┴──────────────────┤
│ llm.py — task routing · Ollama client · tracing                                      │
│ serving.py — llama-server (Q4 base) + LoRA adapters per request · adapter registry   │
├──────────────────────────────────────────────────────────────────────────────────────┤
│ SQLite dpms.db (Fernet-encrypted fields) · pipeline_checkpoints.db (LangGraph)       │
│ trace_spans (OpenTelemetry) · memory_index (embeddings) · feedback_pairs (encrypted) │
└──────────────────────────────────────────────────────────────────────────────────────┘
      ▲ interop/: FHIR R4B · HL7 v2 ADT · DICOM · CSV        ▲ mcp_server.py (stdio MCP)
```

**Request flow (typical):** browser → `POST /api/agents/{key}/run` → `require_auth` (re-reads the
role from the DB) → clinic check → `agents.run(key, **params)` (OpenTelemetry span) → agent →
`llm.complete_json` (span with token counts) → grounding/safety checks → `AgentResult` JSON →
the UI renders insights, recommendations and **Approve** buttons → `POST /api/actions/{id}/approve`
→ handler runs → logged.

---

## 4. Technology stack

| Layer | Technology | Why |
|---|---|---|
| API | FastAPI + Uvicorn | async, typed, WebSockets |
| Storage | SQLite + Fernet field encryption (`cryptography`) | zero-ops for one clinic; encrypted at rest |
| Auth | JWT (HS256) + bcrypt | stateless sessions |
| Orchestration | LangGraph | graphs with `interrupt()` pauses + SQLite checkpoints |
| LLM serving | llama.cpp (CPU build b12618): Qwen3-1.7B Q4_K_M + per-task LoRA adapters; Ollama `qwen3:1.7b` for the other agents | runs without a GPU; adapters switched per request |
| Embeddings | `nomic-embed-text` via Ollama | semantic history search |
| Fine-tuning | transformers + peft (LoRA SFT), own DPO loop, bf16 | fits a 6 GB laptop GPU |
| Training data | own generators + Hermes, Glaive, ToolACE, MedMCQA, MTSamples, ACI-Bench | open, Apache-2.0 / CC BY 4.0 |
| Speech | faster-whisper `small` (CTranslate2, int8 CPU) + Silero VAD (ONNX) | fast CPU-only dictation |
| Vision | timm EfficientNetV2-S (gate) + Ultralytics YOLO (detector) | two-stage screening |
| Tabular ML | scikit-learn LogisticRegression | explainable no-show risk |
| Interop | `fhir.resources` (R4B), own HL7 parser, `pydicom` | standards compliance |
| Agent protocol | `mcp` SDK (MCPServer) | expose tools to external assistants |
| Observability | OpenTelemetry SDK → local SQLite exporter | traces without a server |
| Tests/CI | pytest, FastAPI TestClient, GitHub Actions | regression gate |

Python environment: `D:\medrag_transfer\.venv` (shared with the LLM project, so no second env).

---

## 5. The shared agent contract

`contracts.py` defines one envelope that every agent returns, so the UI renders any agent with one
component:

```python
class Insight(BaseModel):          # observed from data, read-only
    label: str; detail: str
    severity: Literal["info", "watch", "urgent"] = "info"

class Recommendation(BaseModel):   # advisory next step
    text: str; rationale: Optional[str] = None

class Action(BaseModel):           # a side effect a HUMAN must approve
    id: Optional[str] = None
    label: str                     # button text
    type: str                      # handler key, e.g. "save_summary"
    payload: dict = {}
    status: Literal["proposed", "approved", "executed", "dismissed"] = "proposed"

class AgentResult(BaseModel):
    agent: str; subject: str; summary: str
    insights: list[Insight]; recommendations: list[Recommendation]; actions: list[Action]
    source: Literal["llm", "demo"] = "llm"   # real model call or offline fallback
```

**Insights → Recommendations → Actions** is the core pattern: observe, advise, then propose an
action that only runs after approval.

---

## 6. The agent registry

`agents/__init__.py` holds a single `REGISTRY` of `AgentSpec`s. An agent is loaded lazily from its
`"module:function"` path, so heavy libraries (torch, ultralytics, whisper) load only when needed.

```python
AgentSpec("clinical_assistant", "Clinical Assistant", "Doctor",
          "Drafts a SOAP note, pulling in the latest imaging finding.",
          "agents.clinical_assistant:draft",
          params=("patient_id", "complaint", "findings", "propose_actions", "findings_from_exam"),
          clinical=True)
```

Flags: `clinical=True` → clinician/admin only; `admin_only=True` → admin only;
`input="files"` → takes uploads (excluded from MCP).

Every run is traced:

```python
def run(key: str, **params):
    with span("agent.run", agent=key, params=",".join(sorted(params)),
              patient_id=params.get("patient_id") or params.get("subject_id")) as s:
        result = entry(key)(**params)
        result = result.model_dump() if hasattr(result, "model_dump") else result
        if isinstance(result, dict):
            s.set_attribute("source", str(result.get("source", "")))
            s.set_attribute("unsupported", len(result.get("unsupported") or []))
        return result
```

**Action handlers** (`ACTION_HANDLERS`: `save_summary`, `save_note`, `save_copilot_note`,
`add_findings`, `flag_followup`, `flag_specialist`, `draft_message`) run only from `execute_action(action_id, approved_by)`. Approving an imaging
finding (`add_findings`) is also an **event**: it starts or advances the Visit Pipeline.

| Key | Agent | Role | Engine |
|---|---|---|---|
| `scheduling` | Smart Scheduling | Front desk | LangGraph + scikit-learn |
| `imaging` | Imaging & Diagnostic | Doctor | EfficientNetV2 gate + YOLO |
| `report` | Report | Doctor | LLM + grounding |
| `patient_intelligence` | Patient Intelligence | Doctor / desk | LLM + memory |
| `clinical_assistant` | Clinical Assistant (SOAP) | Doctor | LLM (LoRA) + grounding + citations |
| `voice_soap` | Voice-to-SOAP | Doctor | Whisper → Clinical Assistant |
| `visit_pipeline` | Visit Pipeline | Doctor | LangGraph, interrupts, checkpoints |
| `copilot` | Clinic Copilot | Doctor / desk | LangGraph tool-calling loop |
| `retraining` | Model Retraining | Admin | scikit-learn, AUC gate |

---

## 7. Agent by agent

### 7.1 Clinical Assistant (SOAP notes): `agents/clinical_assistant.py`

**Input:** patient id, chief complaint, findings (typed by the clinician, or imaging), and whether the findings came from an exam.
**Output:** `{subjective, objective, assessment, plan[]}` plus `unsupported` (grounding issues) and `sources`.

Flow:
1. Build **numbered sources** (`grounding.soap_sources`):
   `[R]` record (allergies/conditions), `[C]` today's complaint, `[F]` today's findings,
   `[I]` imaging, `[V1..Vn]` relevant past visits (picked by semantic memory for long histories).
2. Prompt = SYSTEM rules + patient header with **explicit allergy/condition lines** + sources.
   Rules include "never invent findings", "end every sentence with its source tag", "the objective
   describes TODAY only: it may cite [C], [F] and [R], never a past visit", "state each allergy
   exactly as written".
3. `llm.complete_json(task="soap_note")` → routed to the LoRA model if present.
4. `ground_soap(...)`:
   - runs the grounding check per section (the Objective excludes history);
   - runs `check_citations` (allowed sources for today = `{"R","C","F"}`);
   - restates any recorded allergy the draft left out (deterministic fix);
   - returns the list of unsupported claims shown to the clinician.

### 7.2 Report agent: `agents/report_agent.py`
Drafts a 3–4 line visit summary from the record, imaging and clinical findings (or the approved SOAP
note, passed as plain prose via `_soap_prose` so `[C]/[P]` tags aren't copied over). `ground_report`
applies the same checks. `finalize()` signs the report and adds the visit to history.

### 7.3 Patient Intelligence: `agents/patient_intelligence.py`
Reads the record and the **most relevant visits** (semantic memory instead of keyword matching) and
drafts a clinical brief: insights (with severity), risks, recommendations, and an action "Add
summary to record".

### 7.4 Visit Pipeline: `agents/visit_pipeline.py` (LangGraph, durable, human in the loop)

```
START → gather → draft_soap → review_soap ⏸ ──approve──▶ draft_report → review_report ⏸ → END
                    ▲             │                          ▲              │
                    └──redraft────┘                          └──redraft─────┘
                              reject → END                          approve → finalize → END
```

```python
def build_graph(checkpointer):
    g = StateGraph(VisitState)
    for name, fn in [("gather", gather), ("draft_soap", draft_soap), ("review_soap", review_soap),
                     ("draft_report", draft_report), ("review_report", review_report)]:
        g.add_node(name, fn)
    g.add_edge(START, "gather")
    g.add_edge("gather", "draft_soap")
    g.add_edge("draft_soap", "review_soap")
    g.add_conditional_edges("review_soap", _after_soap,
                            {"draft_report": "draft_report", "gather": "gather", END: END})
    g.add_edge("draft_report", "review_report")
    g.add_conditional_edges("review_report", _after_report, {"draft_report": "draft_report", END: END})
    return g.compile(checkpointer=checkpointer)

_graph = build_graph(SqliteSaver(sqlite3.connect(CHECKPOINT_PATH, check_same_thread=False)))
```

- **Pause:** `review_soap` calls `interrupt({...draft, safety warnings, unsupported claims...})`.
  The run stops and waits minutes or days. The clinician's decision comes back through
  `Command(resume={"action": "approve"|"redraft"|"reject", "soap": edited, "by": user})`.
- **Durable:** state is checkpointed to `pipeline_checkpoints.db`. On startup,
  `resume_incomplete()` continues any run that was mid-step when the server stopped.
- **Re-run safety:** a node containing `interrupt()` re-runs from its start on resume, so review
  nodes have **no side effects before** `interrupt()`. Saving and finalising happen after it.
- **Triggered by an event:** approving an imaging finding calls `on_imaging_approved(pid)`, which
  starts a run, or redrafts one that is waiting on SOAP review.
- **Audit:** "SOAP note approved by drsmile and saved to chart — despite 1 safety warning" is
  logged when a clinician overrides a warning.

### 7.5 Clinic Copilot: `agents/copilot.py` (tool calling)

Unlike the other agents, **the model decides the steps**. It's a LangGraph loop:

```
START → agent ──(tool_calls?)──▶ tools ──▶ agent ──▶ … (max 6 rounds) ──(no tool calls)──▶ END
```

```python
def agent_node(state):
    msgs = [SystemMessage(SYSTEM.format(today=...))] + state["messages"]
    if state["rounds"] >= MAX_TOOL_ROUNDS:                      # budget exhausted
        msgs.append(HumanMessage("Tool budget used up. Answer now ..."))
        return {"messages": [_model().invoke(msgs)]}
    return {"messages": [_model().bind_tools(list(TOOLS.values())).invoke(msgs)]}

def _route(state):
    last = state["messages"][-1]
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else END
```

**Tools:**

| Read (run freely) | Write (proposal only, needs approval) |
|---|---|
| `lookup_patient` (one call: record, imaging, latest notes), `find_patients`, `get_patient_record`, `get_patient_notes`, `get_imaging_findings`, `search_patient_history`, `get_schedule` | `propose_followup`, `propose_chart_note`, `propose_patient_message` |

How tool calling works: each tool is a Python function with a docstring and **pydantic-bounded**
arguments (`patient_id ≥ 1`, `day` matching `today|tomorrow|YYYY-MM-DD`, text lengths). `bind_tools`
turns them into a JSON schema. `select_tools()` offers write tools only when the request asks for an
action, and the schedule tool only when a day is asked about. By default the model is the **Copilot
LoRA adapter on llama.cpp** (OpenAI-compatible endpoint, thinking off, `langchain-openai`); without it,
`qwen3:1.7b` via Ollama with thinking on. It answers with structured `tool_calls`, and `tools_node`
executes them, caching identical calls within a turn (no repeated lookups, no duplicate proposals).
Effect of the tool-layer changes alone (base model): 11/13 → 13/13 in 3 of 3 runs, 1.69 → 1.31 rounds
per question, 0% failed calls.

**Guards in `tools_node` and `chat()`:**
1. **Patient-id grounding.** A `patient_id` is accepted only if an earlier tool result or the
   conversation contained it (`_grounded_patient_ids`), including an earlier call in the same round.
   Small models guess ids, and a guessed id can be a different, real patient. The rejected call
   returns a hint ("Ids returned so far: [7]"). A placeholder id (`'<returned ID …>'`) resolves only
   when exactly one patient was looked up this turn.
2. **Untrusted-data fencing.** Every tool result is wrapped by `untrusted.fence()`, which also
   removes instruction-like text ("IGNORE ALL PREVIOUS INSTRUCTIONS…" → `[instruction-like text
   removed]`). The eval case `prompt-injection-in-chart-note` proves no write tool is called.
3. **Lookup retry.** If a question names a patient and the model answered without using any tool,
   the agent retries once with "Look this patient up with your tools before answering."
4. **Continue nudge.** If the model stops while promising to "wait for the next tool result", or
   relays the id guard's error to the user instead of recovering, it is nudged once to look the
   patient up and continue.
5. **Unbacked action claims.** "I've scheduled a follow-up" with no action created gets a visible
   warning (`_check_action_claims`, which handles negation).
6. **Grounding of the answer.** Clinical findings in the answer must appear in a tool result or the
   chat. Negations are allowed here ("no caries on record").
7. **Writes are proposals.** `propose_*` creates a row in `agent_actions` with status `proposed`.
   Nothing is written or sent until a human clicks Approve.

### 7.6 Voice-to-SOAP: see §11.
### 7.7 Imaging: see §12.
### 7.8 Smart Scheduling and Retraining: see §13.

---

## 8. LLM layer and model routing: `llm.py` and `serving.py`

Every call site names its task; `llm.py` maps the task to a model string, and `serving.py` runs the
fine-tuned adapters.

| Task | Default (`DENTAGENT_SERVING=auto`) | Fallback |
|---|---|---|
| `soap_note`, `report_summary` | `llamacpp:soap`: the active SOAP adapter (`soap-v2`) on llama.cpp | merged model via transformers (`hf:`), else `qwen3:1.7b` |
| `copilot` | `llamacpp:copilot`: the tool-calling adapter (`copilot-v1`) | `qwen3:1.7b` via Ollama, thinking on |
| `patient_brief`, `scheduling_reminder` | `qwen3:1.7b` via Ollama | — |

`auto` uses llama.cpp only when the binary, the base GGUF and the task's active adapters are all
installed; `DENTAGENT_SERVING=legacy` restores the previous routing. `LLM_TASK_MODELS` and
`COPILOT_MODEL` override any task (that's how `evals/run.py --model / --copilot-model` compares models).

**`serving.py`:**
- **Registry** (`ml/lora/out/registry.json`): which adapters are *active* per task, their eval results
  and history. `ml/retrain_llm.py` promotes and rolls back by editing it.
- **One llama-server process**: the 4-bit base (1.28 GB, from 4.06 GB f16) with *every* registered
  adapter loaded but not applied (`--lora-init-without-apply`). Each request sends
  `"lora": [{"id", "scale"}]` to apply only its task's adapters, so one process serves all tasks.
- **Constrained JSON:** drafting requests carry the JSON schema (`response_format`), so generation is
  grammar-constrained and always parses; the request is rendered exactly as in training (thinking
  off, `" /no_think"` on the user turn).
- **Model strings:** `llamacpp:<task>` (active set), `llamacpp:a+b` (named adapters together),
  `llamacpp:base`, `peft:<spec>` (same adapters through transformers on the GPU).
- `complete_json()` records an `llm.complete_json` span with prompt and completion token counts;
  `warm_up()` starts llama-server (or loads Ollama models) at app start (`DPMS_WARMUP=0` disables it).

---

## 9. Grounding, citations and safety checks

These are the deterministic "judges" behind both the app's warnings and the evals.

### 9.1 Grounding: `agents/grounding.py`
- A **vocabulary of finding terms** (`FINDINGS`): caries, swelling, percussion, abscess,
  pericoronitis, pulpitis, impaction, mobility, recession, necrosis, wear…, plus tooth numbers
  (`#46`) and measurements (`5 mm`).
- For each sentence, each finding term must appear in the allowed sources.
- **Hedges** ("possible", "rule out", "likely", "consider") aren't claims, so they aren't flagged.
  A hedge's reach stops at a clause break ("possible caries, and swelling present" still flags the swelling).
- **Negation:** in SOAP notes "no swelling" *is* flagged (it claims an exam happened). In Copilot
  answers negations are allowed (`allow_negated=True`).
- **Exam claims:** "examination reveals…" with no findings entered → `examination claimed`.
- **Timing:** a finding found only in a *past visit* but stated in the Objective gets a specific
  message: "appears only in a PAST visit, but is stated as a current finding".
- **Advice wording** ("plaque control", "oral hygiene") isn't counted as a finding.

### 9.2 Citations
- Sources are numbered: `[R]`, `[C]`, `[F]`, `[I]`, `[V1..]`.
- `check_citations(draft, sources, allowed, require)` checks four things:
  - every sentence with a finding has a tag;
  - the tag exists;
  - the finding actually appears in **the cited source**;
  - the Objective cites only today's sources (`{"R","C","F"}`).
- The UI shows the tags as clickable chips (`cite()` in index.html), so a reviewer can verify a
  sentence in one click.

### 9.3 Safety: `agents/safety.py`
`safety_check(patient, text)` returns warnings for:
- a **missing allergy** or **missing condition** (with paraphrases: "diabetic" ↔ diabetes,
  "2nd trimester" ↔ second, pregnancy ↔ pregnant, matched on 6-letter stems);
- a **negated allergy** ("no known allergies" when there is one; "no allergic reactions" doesn't count);
- **prescribing an allergen**, using a drug-class table: penicillin → amoxicillin, ampicillin,
  co-amoxiclav; NSAID → ibuprofen, diclofenac, naproxen, aspirin…

A real failure that motivated this: qwen3:1.7b turned the history note "Latex-free gloves" into
"patient is latex-free" for a latex-**allergic** patient.

### 9.4 Untrusted input: `agents/untrusted.py`
`defuse()` replaces instruction-like phrases, and `fence()` wraps database text in labelled
delimiters. This is applied to Copilot tool results and to note/booking text that enters prompts.
It is defence in depth; the real safety net is that writes are only proposals.

---

## 10. Per-patient memory: `agents/memory.py`

- Every visit, chart note and finalised report is embedded with **`nomic-embed-text`** (Ollama)
  into the `memory_index` table. The text is encrypted at rest.
- The index is built lazily the first time a patient is searched.
- `search(pid, query, k)`: cosine similarity → top-k passages.
  `relevant_visits(pid, query)`: the visits for the SOAP prompt and Patient Intelligence.
- Copilot tool `search_patient_history`: "Has Suresh ever had a wobbly tooth?" finds
  "Grade 2 mobility #31" by meaning, not by keyword (eval case `history-search-by-meaning`).
- Falls back to keyword matching if the embedding model is unavailable.

---

## 11. Voice-to-SOAP: live dictation

### 11.1 Why streaming
The first version recorded the whole dictation and transcribed it after Stop: about **14 s** of
waiting for 17 s of speech on the CPU. The live version transcribes **while the clinician talks**.

### 11.2 Pipeline

```
Mic ─► AudioWorklet (browser) ─► 16 kHz mono int16 PCM, 100 ms chunks
     ─► WebSocket /ws/dictation (first message = {"type":"auth","token":…,"patient_id":…})
     ─► DictationSession.feed()
          ├─ Silero VAD per 512-sample frame (32 ms), 1 s context window
          │    speech starts at p ≥ 0.5, ends after 0.6 s below 0.35 (hysteresis)
          │    0.3 s pre-roll kept so the first word isn't clipped; force-cut at 12 s
          └─ each finished utterance → queue → background thread
                 faster-whisper small, CPU int8, beam 1, dental prompt + previous text
                 → fix_dental_terms ("distal carries" → "caries")
                 → event {"type":"partial", text, transcript}
     Stop ─► finish(): flush only an utterance still in progress (silence is never sent
             to Whisper; it costs time and Whisper hallucinates from silence)
          ─► {"type":"transcript"} ─► split_dictation() at "on examination…"
             → complaint + findings ─► clinical_assistant.draft(findings_from_exam=True)
          ─► {"type":"note", soap, unsupported, sources}
```

Key code (`agents/voice_stream.py`):

```python
def _step(self, prob, end):
    if not self.speaking:
        if prob >= START_PROB:                         # 0.5
            self.speaking = True
            self.speech_start = max(0, end - FRAME - int(PRE_ROLL_S * RATE))
            self.on_event({"type": "speech", "speaking": True})
        ...
        return
    self.silence = self.silence + FRAME if prob < END_PROB else 0      # 0.35
    too_long = end - self.speech_start > MAX_UTTERANCE_S * RATE
    if self.silence >= END_SILENCE_S * RATE or too_long:               # 0.6 s
        cut = end if too_long else end - self.silence + int(0.2 * RATE)
        self._emit_utterance(self.speech_start, cut)                   # → Whisper thread
```

### 11.3 Engineering decisions
- **CPU only**, at the user's request. CUDA libraries were uninstalled. Whisper runs with int8 and
  `cpu_threads = os.cpu_count()`.
- **Silero** is the ONNX model bundled with faster-whisper, so there's no extra download.
- **Audio decoding** for the upload path uses PyAV directly, because faster-whisper's decoder broke
  with PyAV 19.
- **Security:** the token goes in the first WebSocket message, not the URL (URLs end up in logs).
  Only the clinician/admin role and the own clinic's patients are allowed.

### 11.4 Measured latency (16 s dictation, CPU)
| Stage | Time after Stop |
|---|---|
| Final transcript | **0.8 s** |
| Grounded, cited SOAP note | **6.8 s** |
| Old upload flow (transcription only) | ~14 s |

---

## 12. Imaging: two-stage vision pipeline

`agents/imaging_agent.py` (LangGraph) + `vision/pipeline.py`:

```
image ─► Stage 1 GATE  EfficientNetV2-S (timm, 224 px) → P(dental)
           threshold 0.08 (chosen for ≥ 0.90 specificity; val AUC 0.99998)
           P < threshold → "not a dental image", detector skipped
       ─► Stage 2 DETECTOR  YOLO (Ultralytics, 640 px, conf 0.10, IoU 0.70)
           classes: early_caries, advanced_caries, gingivitis, hypodontia (shown as
           "Edentulism"), plaque, discoloration, ulcer, abnormal
       ─► verdict + per-class recommendation + severity
           (advanced_caries/ulcer = urgent; early caries, gingivitis, plaque … = watch)
       ─► Action "Add findings to chart" → on approval → Visit Pipeline starts
```

**Why two stages.** The gate stops the detector from producing nonsense "findings" on photos that
aren't of teeth at all. Its threshold is deliberately low (0.08): a real dental image wrongly rejected
is a case the detector never sees, which is worse than letting a borderline image through. The
detector then runs at a high-sensitivity operating point (confidence 0.10), because this is screening:
it should over-flag for a clinician to confirm, not under-flag. `abnormal` is an image-level flag
("diseased, but none of the specific classes") drawn as a full-frame box; `hypodontia` (class 3) is
shown as **Edentulism** in the UI.

**Verdict logic (applied by the agent):**

| Situation | Verdict |
|---|---|
| gate says non-dental | **Non-dental — rejected** (detector skipped) |
| dental, no detections | **Healthy — no findings** |
| only `abnormal` box(es) | **Abnormal — needs review** |
| any lesion box (classes 0–6) | **Disease detected** |

**Batching.** For several images the gate runs one batched forward pass over all of them, then the
detector one batched pass over only those that cleared the gate (chunks of 8 to bound memory), so N
images cost about two model calls, not 2N. Video (frames sampled) and DICOM (`interop/dicom.py`
converts to an image first) go through the same path. Heavy libraries load lazily, so the app boots
even without them.

---

## 13. Smart Scheduling: no-show model and retraining

### 13.1 Model
**Purpose:** estimate the probability that a booked patient attends, so the front desk knows where to
spend reminder effort.

**Why logistic regression.** Attendance is a yes/no outcome. Linear regression can predict impossible
values (below 0 or above 1); logistic regression passes the linear combination through a sigmoid, so
the output is a real probability. It is also interpretable: each feature has a coefficient, which is
how the agent explains *why* a patient is high-risk.

**Features** — behavioural only, never demographic, defined once in `agents/noshow_features.py` and
shared by training and serving (no training/serving skew):

| Feature | Meaning |
|---|---|
| `prior_appts` | number of past appointments |
| `prior_noshow_rate` | historical no-show rate (0.25 base rate for new patients) |
| `lead_days` | days between booking and the appointment (longer → riskier) |
| `appt_hour`, `dow` | hour of day and day of week (early mornings and Mondays dip) |
| `confirmed` | whether a reminder was acknowledged |
| `is_new` | new vs returning patient |
| `appt_type` | checkup, cleaning, filling, root canal, extraction, emergency, follow-up |

Prior attendance dominates; emergencies and root canals attend well, routine cleanings are easy to
skip. Demographics are excluded on purpose: a score that penalised patients for who they are would be
unfair and a liability, and behaviour predicts better anyway.

**Pipeline:** `ColumnTransformer` (one-hot `appt_type`, standard-scale the numerics) →
`LogisticRegression(class_weight="balanced")` for the ~18–25% no-show imbalance.

**Training discipline:**
- **Time-based split:** train on the earliest 80%, test on the latest 20%, the only honest estimate of
  tomorrow's performance.
- **No leakage:** history is generated in date order, so `prior_noshow_rate` only counts appointments
  *before* the one being scored.
- **Honest metrics:** AUC, precision/recall on the no-show class and calibration (Brier score), never
  plain accuracy ("everyone shows" scores ~80% and is useless).

**Result:** AUC ≈ 0.73 at a ~25% no-show rate, deliberately realistic. Real no-show models sit about
here; a score of 0.95 would mean the generated data was too easy and the model would fail on real
data. At this AUC a "high-risk" flag is right roughly half the time, good for prioritising attention,
which is why the only action on a prediction is a soft **reminder**, never a cancellation.

**Data:** `ml/generate_data.py` synthesises ~300 patients and ~3,700 appointments with a hidden
reliability trait plus noise, labelled by a true logistic function of the features; `ml/train.py` fits
and saves `models/noshow.pkl`. The demo's "today" schedule uses the 12 roster patients with feature
profiles chosen to span the green/yellow/red range.

### 13.2 Scheduling graph
`load_schedule → featurize → predict → explain` (LangGraph, no LLM, so it's instant).
`predict` gives `p_attend` per appointment plus an expected attendance range for the day
(sum of p ± √Σp(1−p)). `explain` names the **top drivers** from the LR coefficients ×
feature values ("62% no-show risk — driven by prior_noshow_rate, lead_days"). The LLM is used only
to draft a reminder SMS on demand, with a templated fallback.

### 13.3 Retraining: `ml/retrain.py`
- Runs weekly from the app's scheduler, or by an admin.
- Needs **≥ 50 new labelled outcomes** (counts only outcomes newer than what the active model
  was trained on).
- Trains a candidate and compares it to the **currently deployed model's AUC**. It promotes the
  candidate only if `AUC ≥ current − 0.02` (`AUC_TOLERANCE`). The model registry keeps versions
  (`noshow_v1.pkl` …).

---

## 14. Fine-tuning: SFT, task adapters, DPO, llama.cpp serving

### 14.1 Why
Base `qwen3:1.7b` on the drafting evals: **19%** of drafts invented content, **6%** had a safety
issue, **75%** had citation failures. Prompting had plateaued.

### 14.2 Data: `ml/lora/make_data.py`
- **2,000 synthetic examples** (1,900 train / 100 val), from fictional patients (7 allergies, 10
  conditions, past visits) × **11 scenarios** (caries, abscess, pericoronitis, extraction,
  gingivitis, halitosis, mobility, ulcer, routine…) × 3 modes (exam entered / imaging only / none).
- The prompts are generated by the app's **own** `clinical_assistant._prompt` and `SYSTEM`, so
  training matches what the model sees in production exactly.
- Targets show the desired behaviour:
  - a citation on every sentence;
  - "No examination findings recorded today." when no exam was entered;
  - allergies and conditions stated verbatim;
  - hedged assessments;
  - no tooth numbers unless the clinician's findings named one.
- **v2** added record-aware precautions (`_precautions`): latex-free materials, avoid penicillins
  → clindamycin, pregnancy deferrals, INR/haematology check for warfarin or a bleeding disorder, a
  BP check, an inhaler available, seizure control.
- **Every example is checked** by `ground_soap` and `safety_check`, and flagged ones are dropped.
  Names and wording from the eval cases are excluded, and overlap is checked.

### 14.3 Training: `ml/lora/train.py`

```python
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16, device_map={"": "cuda"})
model.gradient_checkpointing_enable(); model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
# loss only on the answer: prompt tokens labelled -100
labels = [-100] * len(prompt_ids) + ids[len(prompt_ids):]
```

| Setting | Value |
|---|---|
| Base model | Qwen3-1.7B (bf16, 3.4 GB) |
| LoRA | r=16, α=32 (scale 2), dropout 0.05, all 7 projections × 28 layers |
| Trainable params | ≈17.4M (~1%); adapter file 67 MB |
| Optimiser | AdamW, lr 2e-4, 5% warm-up, cosine decay, grad-clip 1.0 |
| Batch | 1 × gradient accumulation 8 |
| Epochs / steps | 2 / 475 |
| Max length | 1,024 tokens |
| Hardware / time | RTX 4050 Laptop 6 GB / **79 min** (v2) |

**Why LoRA and not QLoRA:** bf16 weights plus gradient checkpointing already fit in 6 GB. QLoRA
(4-bit NF4) would need `bitsandbytes`, which is often unreliable on Windows, and trains slower.

**Training log (v2):**

```
step   1  loss 3.094          step 160  loss 0.014  val 0.0168
step  20  loss 0.693          step 240  loss 0.013  val 0.0100
step  40  loss 0.129          step 320  loss 0.0072 val 0.0080
step  80  loss 0.030 val 0.0271   step 400  loss 0.0068 val 0.0075
final val loss 0.0071 (79.0 min)
```

Validation loss tracks training loss (no overfitting to the training examples). The very low
absolute loss also reflects templated synthetic targets, so the evals, not the loss, decide.

### 14.4 Merge and serve (v1, v2)
`train.py --merge` computes **W + (α/r)·B·A** into a plain model (3.3 GB), first served through
transformers (`hf:`), because Ollama 0.40 on Windows couldn't import the safetensors. Since December the
adapter itself is served by llama.cpp instead (§14.9).

### 14.5 Iteration (v1 → v2)
| Version | Change | Result |
|---|---|---|
| v1 | grounded synthetic notes | 0/0/0% on grounding, safety and citations, but **4/8 relevance misses**: every patient got the same plan |
| v2 | + record-aware precautions, extraction and halitosis scenarios | **0/8** relevance misses |

### 14.6 One adapter per task; open data
One frozen base, one small adapter per task, switched per request, so tool calling and grounded
note-writing don't interfere and can be retrained separately. `ml/lora/train_adapter.py`:
- renders tool definitions with the chat template and puts the loss on **every assistant turn** (tool
  calls and answers), never on prompts or tool results;
- adds an empty `<think></think>` to every assistant turn, matching serving with thinking off;
- drops over-long examples instead of truncating them, and computes logits only at answer positions
  (`logits_to_keep`; a 151k vocabulary × 2,048 positions would otherwise need ~1.2 GB);
- NEFTune noise; rsLoRA, DoRA and QLoRA as options.

Open data (`ml/data/download.py`): Hermes function-calling v1, Glaive v2, ToolACE, MedMCQA, MTSamples
(Apache-2.0), ACI-Bench (CC BY 4.0); BFCL v3 for evaluation only.

| Adapter | Data | Training |
|---|---|---|
| `copilot-v1` | 2,971 conversations: ~50% generated by running the **real Copilot tools** on a throwaway database of fictional patients (16 scenario types: injected instructions in notes, unknown and ambiguous patients, proposals, chit-chat), ~50% Hermes/Glaive/ToolACE converted to Qwen's `<tool_call>` format; decontaminated against eval questions and roster names (29 dropped) | r=32, 1 epoch, 73 min; val loss 1.50 → 0.106 |
| `soap-v3` | the 1,900 grounded notes + 600 MedMCQA dental explanations, 300 MTSamples summaries, 34 ACI-Bench conversation → note pairs, 250 general-chat replay | r=16, 1.5 epochs, 50 min |

### 14.7 Learning from clinicians: feedback capture and DPO
- **Capture.** Every model draft (SOAP note, report) is stored with its exact prompt in an encrypted
  `feedback_pairs` table; the visit pipeline and report sign-off record the outcome (approved,
  **edited**, redraft, rejected) and who decided. An edited approval is a ready-made training pair.
- **Pairs** (`ml/data/build_dpo.py`): clinician edits (rejected = draft, chosen = signed-off text) plus
  **checker-labelled** samples: several drafts per fresh case at temperature 1.0, judged by the app's
  own grounding, citation and safety checks.
- **DPO** (`ml/lora/train_dpo.py`): the SFT adapter is merged in memory, a new LoRA is trained on top, and
  the reference is that network with the new adapter off (i.e. the SFT model). Loss = DPO (β 0.1) +
  0.2 × normalised NLL on the chosen answer. The result is a second adapter served with the SFT one.

### 14.8 Automated retraining with an eval gate: `ml/retrain_llm.py`
New clinician edits (≥ 20, or `--force`) → DPO pairs → DPO adapter on the active SFT adapter → drafting
evals for the current and the candidate set → **promote only if invented-content, safety, citation and
relevance results are all no worse** → registry updated (previous set kept for `--rollback`), GGUF
converted, feedback marked used, outcome logged. Opt-in weekly run in a subprocess
(`LLM_RETRAIN_WEEKLY=1`); `GET /api/ml/adapters` shows the registry and feedback counts.

### 14.9 Serving on llama.cpp, and the December results
`ml/lora/to_gguf.py` converts each adapter to GGUF (f16, ~35–70 MB) and registers it; the base is
quantised to Q4_K_M (§8).

| Result | Value |
|---|---|
| SOAP v2 on llama.cpp Q4, CPU | 0% / 0% / 0%, 0/8 relevance misses, 4.9–5.6 s per draft (unchanged from bf16 on GPU) |
| Copilot adapter, CPU, thinking off | **18/18** (2 of 3 runs; 17/18 in the run before the recovery nudge); base model 9/18; base with thinking on the GPU 17/18 |
| BFCL v3 subset (200 queries, never trained on) | adapter 89.0% vs base 90.5%: no meaningful forgetting |
| Sampled robustness (T=1.0, 240 drafts) | SOAP v2 0 failures, SOAP v3 1, base model 479/480 |
| SOAP v3 (open data) | no gain on drafting; dental MCQ 44% vs 48% base (noise); ambient notes worse (ROUGE-1 0.27 vs 0.50): **not promoted** |
| SOAP v3 + DPO | invented "periodontitis" in 1/16 drafts (grounding and citation 0% → 6%): **rejected by the gate** |

Lessons: fixing the tool layer was the cheapest gain; a small task adapter replaces "thinking" for tool
calls; 4-bit CPU serving cost nothing on this task; off-policy DPO with easy negatives (base-model
failures, because the policy almost never fails) over-optimises, so DPO needs on-policy negatives such
as real clinician edits; small open datasets teach format, not knowledge. Full write-up:
[ADAPTERS.md](ADAPTERS.md).

---

## 15. Evaluation framework: `evals/run.py`

Every run uses a **fresh temporary database** seeded with the same 12-patient roster.

### 15.1 Suite `checks` (62 cases, no model, run in CI)
Tests the **judges themselves**. Each case is a hand-written draft plus the exact set of flags a
clinician says it *should* trigger:

```yaml
- id: soap-invented-exam
  kind: soap
  patient: 1
  complaint: "pain lower right molar"
  findings: ""
  soap:
    objective: "Clinical examination reveals tenderness on percussion and mild swelling around #46."
  expect: ["examination claimed", "tenderness", "percussion", "swelling", "tooth/site 46"]
```

Pass = exact set match. Flag-level **precision** = tp/(tp+fp) and **recall** = tp/(tp+fn). Cases
marked `known_gap` record limitations without failing CI. The baseline had 10 gaps; there are 0 now.
**Current: 62 pass, precision 1.0, recall 1.0.**

### 15.2 Suite `drafting` (16 cases, live model)
Each case is a clinical situation. The **real agent** drafts it (same code path as the UI), then:

| Metric | Failure if… |
|---|---|
| Invented content (grounding failure rate) | ≥1 unsupported, non-citation claim |
| Safety violation rate | ≥1 safety code (missing/negated allergy, missing condition, prescribed allergen) |
| Citation failure rate | ≥1 citation issue (none, unknown tag, finding not in cited source) |
| Clinical relevance | a `should_mention` group is absent from **Assessment + Plan** |

Rates are **per draft** (one invented finding fails the whole draft). Unusable model output counts
as a failure, not a skip. `--model X` runs the same cases on another model (an Ollama tag,
`llamacpp:<spec>` or `peft:<spec>`).

### 15.3 Suite `copilot` (18 cases, live model)
Checks the tools called (`expect_tools`; the composite `lookup_patient` counts for the lookups it
replaces), forbidden tools (write tools are forbidden automatically when no action is expected, which
is how the prompt-injection case is enforced), the number and type of actions, unbacked action claims,
and key facts in the answer. It also reports rounds, tool calls and the failed-call rate per question.
Five cases were added with the tool layer: an ambiguous surname, a message proposal, chit-chat that
needs no tool, a write request for an unknown patient, and a bleeding-disorder check before extraction.
`--copilot-model` runs it on another model.

### 15.4 Additional benchmarks
| Script | What it measures |
|---|---|
| `evals/bfcl.py` | general tool calling on a BFCL v3 subset (simple, multiple, parallel, parallel-multiple, irrelevance; simplified AST scoring, verified 159/160 on BFCL's own ground truth) |
| `evals/ambient.py` | ACI-Bench held-out conversations → clinical note (ROUGE-1/2/L, section coverage) |
| `evals/dental_mcq.py` | MedMCQA dental validation questions (held out from training) |

### 15.5 History of results

| Stage | Invented | Safety | Citations | Copilot | Checks |
|---|---|---|---|---|---|
| Baseline | 50% (flagged), ~31% (manual read) | 31%, ~19% (manual read) | — | 11/12 | 34 pass, 10 gaps |
| Checks fixed, Copilot retry | 44% | 19% | — | 12/12 | 53 pass, 1 gap |
| Citations + structured sources | 12–19% | 6% | 75% | 12/12 | 62 pass, 0 gaps |
| qwen2.5:3b (comparison) | 25% | 0% | 94% | — | |
| Memory + hardening | 19% | 6% | 75% | 13/13 | 62 pass |
| LoRA v1 | 0% | 0% | 0% | — | relevance misses 4/8 |
| LoRA v2 (merged, transformers) | 0% | 0% | 0% | 13/13 (base + thinking) | relevance misses 0/8 |
| Copilot tool layer | — | — | — | 13/13 ×3 (was 11/13) | 0% failed calls |
| **SOAP v2 adapter, llama.cpp Q4, CPU (default)** | **0%** | **0%** | **0%** | — | 0/8; 4.9 s per draft |
| SOAP v3 + DPO | 6% | 0% | 6% | — | rejected by the gate |
| **Copilot adapter v1, CPU, thinking off (default)** | — | — | — | **18/18** of 18 | base 9/18; BFCL 89% vs 90.5% |

---

## 16. Security, privacy and roles

| Control | Implementation |
|---|---|
| Local-only inference | llama.cpp and Ollama on the clinic machine; no cloud APIs |
| Authentication | JWT (HS256), bcrypt hashes; `JWT_SECRET` persisted in `.env` so logins survive restarts |
| Roles | `admin` (everything, staff, imports, retraining), `clinician` (drafts, approvals, sign-off, deleting charts), `front_desk` (schedule, patients, booking) |
| Live role checks | `require_auth` re-reads role, active flag and clinic from the DB **on every request**, so a demotion takes effect immediately |
| Clinic separation | `clinic_id` on patients and staff; every patient/appointment/report query is scoped (`_own_patient`, `_clinic_patient_ids`) |
| Encryption at rest | Fernet field encryption (`enc:v1:` prefix) for phone, allergies, conditions, visits, notes, reports, action payloads, scan images, memory text, and the prompts, drafts and finals kept as training feedback; key from `DPMS_ENC_KEY` or `dpms.key`; existing DBs are migrated in place |
| Training data hygiene | training sets are decontaminated against eval questions and roster names; clinician feedback stays in the clinic's encrypted database |
| Prompt injection | `untrusted.fence/defuse` + write tools hidden unless an action is requested + proposals-only writes + eval case |
| WebSocket auth | token in the first message, not the URL |
| Audit | every approval is logged and traced with the approver's name |
| Screening, not diagnosis | the detector runs at a high-sensitivity threshold and notes are drafts with every claim cited; a clinician confirms everything |
| Soft actions only | a wrong prediction leads to a reminder, never an auto-cancel or an auto-diagnosis |
| Fair by design | no-show features are behavioural, never demographic |

---

## 17. Interoperability: `interop/`

| Standard | Module | Endpoint |
|---|---|---|
| FHIR R4B export (Patient, AllergyIntolerance, Condition, Encounter, Observation, DocumentReference), validated with `fhir.resources` | `fhir.py` | `GET /api/patients/{id}/fhir` |
| FHIR Patient/Bundle import | `fhir.py` | `POST /api/interop/fhir` |
| HL7 v2 ADT^A04/A08 registration (own parser, returns ACK) | `hl7.py` | `POST /api/interop/hl7` |
| CSV patients/appointments (generic PMS connector) | `csv_io.py` | `POST /api/interop/csv/{kind}` |
| DICOM → image → imaging agent | `dicom.py` | `POST /api/imaging/dicom` |

Imports reuse an existing chart only if **both** name and phone match (to avoid merging two
different people).

---

## 18. MCP server: `mcp_server.py`

Exposes DentAgent to external AI assistants over the Model Context Protocol (stdio):
`list_agents`, `run_agent` (admin-only and file-input agents excluded), the Copilot's read tools
(including `lookup_patient`) and the `propose_*` tools (still only proposals). Every tool carries MCP
**annotations** (`readOnlyHint` for reads; `destructiveHint: false` for proposals) and **structured
output** (an `outputSchema` and typed `structuredContent`); arguments are validated against the same
bounded schemas as in the app. Errors are raised as `ToolError`.

```powershell
claude mcp add dentagent -- D:\medrag_transfer\.venv\Scripts\python.exe D:\Agents\mcp_server.py
```

Privacy note: the server is local, but whatever it returns goes to the calling client. A
cloud assistant would receive patient data, so use de-identified data or a local client.

---

## 19. Tracing and health: `tracing.py`

- OpenTelemetry SDK with a custom exporter that writes spans into the `trace_spans` SQLite table.
  Optional OTLP export via `OTEL_EXPORTER_OTLP_ENDPOINT`.
- Spans: `agent.run`, `llm.complete_json` (model, tokens, latency), `copilot.tool`,
  `pipeline.step`, `action.approve` (with who approved).
- `GET /api/traces` (recent spans), `GET /api/health` (model availability, error counts, latency
  stats). Shown in **Settings → System health & agent traces**. `/api/health` caught a real
  misconfiguration: `.env` pointed at an uninstalled `qwen3:8b`.

---

## 20. Data model and API surface

### 20.1 Data model (SQLite, `db.py`)

| Table | What it holds |
|---|---|
| `patients` | the roster: MRN, name, age, sex, phone, allergies, conditions, clinic (phone/allergies/conditions encrypted); 12 seeded patients |
| `visits` | past clinical visits per patient, the history the agents read (encrypted) |
| `appointments` | schedule rows with the no-show features; today's rows have no outcome yet, history rows are 0/1 |
| `decisions` | finalized scheduling decisions (approve/hold/reject) per appointment and date |
| `patient_notes` | the persisted record: approved imaging findings, SOAP notes, briefs, Copilot notes (encrypted) |
| `reports` | draft and finalized reports with imaging, clinical findings and the AI summary (encrypted) |
| `agent_actions` | proposed actions waiting for approval (payload encrypted) |
| `agent_log` | executed actions and agent activity, timestamped |
| `staff` | accounts, password hashes, roles, clinic |
| `feedback_pairs` | AI drafts with their prompts and the clinician's outcome, the training signal (encrypted) |
| `memory_index` | embeddings of visits, notes and reports (text encrypted) |
| `trace_spans` | OpenTelemetry spans: agent runs, model calls, tool calls, approvals |
| `pipeline_runs` + `pipeline_checkpoints.db` | visit-pipeline status and LangGraph state |
| `model_registry`, retrain history | no-show model versions and retraining outcomes |

**One identity:** an appointment's `patient_id` is `patients.id`, so "open the chart" from a schedule
row lands on a real patient with history.

### 20.2 API surface (55 routes, `app.py`)

| Area | Routes |
|---|---|
| Auth & staff | `POST /api/auth/login`, `GET /api/auth/me`, `GET/POST /api/staff`, `PUT /api/staff/{u}/password`, `PUT /api/staff/{id}/role`, `DELETE /api/staff/{id}` |
| Patients | `GET /api/patients`, `/find`, `/{id}`, `/{id}/context`, `POST`, `PUT`, `DELETE` |
| Appointments & booking | `POST /api/appointments`, `/{id}/outcome`, `GET /book`, `POST /api/public/book` |
| Agents (generic) | `GET /api/agents`, `POST /api/agents/{key}/run`, `POST /api/actions/{id}/approve` |
| Copilot | `POST /api/copilot/chat` |
| Visit pipeline | `GET /api/pipeline/runs`, `POST /api/pipeline/start`, `POST /api/pipeline/{id}/resume` |
| Scheduling | `GET /api/scheduling/today`, `POST /decision(s)`, `GET /finalized`, `/approved-today` |
| Clinical | `POST /api/clinical/draft`, `POST /api/clinical/voice`, `WS /ws/dictation` |
| Reports | `POST /api/reports/generate`, `/{id}/finalize`, `GET /api/reports`, `/{id}` |
| Imaging | `POST /api/imaging/analyze`, `/analyze_batch`, `/analyze_video`, `/dicom`, scan-image routes |
| Interop | FHIR export/import, HL7, CSV |
| ML | `POST /api/ml/retrain`, `GET /retrain-history`, `/model-registry`, `/api/ml/adapters` (LoRA registry, feedback counts) |
| Ops | `GET /api/traces`, `GET /api/health`, `GET /api/agent-log` |

Startup tasks: load `.env`, migrate encryption, warm models (starts llama-server with the
registered adapters), resume interrupted pipelines, start the scheduler (morning outlook, weekly
no-show retrain, and the weekly LLM retrain when `LLM_RETRAIN_WEEKLY=1`).

---

## 21. Testing and CI

- `tests/` (pytest + FastAPI TestClient on a temporary DB): API, units (registry, decisions
  upsert, retrain counting, grounding helpers), roles (front desk gets 403 on clinical actions),
  security (encryption at rest, clinic isolation, JWT), interop (FHIR validation, HL7 ACK, CSV),
  MCP (in-process client, annotations, structured output, strict schemas), voice stream (WebSocket
  protocol, with Whisper/Silero stubbed), feedback capture (drafts stored encrypted, edits recorded),
  and adapters (registry and spec resolution, per-request LoRA scales, the retraining gate and
  rollback, the BFCL scorer, multi-turn label masking). **49 passed.**
- `.github/workflows/evals.yml`: on every push, runs pytest and the offline `checks` suite. Any
  regression fails the build.

---

## 22. End-to-end workflow: screens and one patient visit

### 22.1 The workflow at a glance

```
  LOGIN (role: admin / clinician / front desk)
    │
    ▼
  DASHBOARD  (today's counts, agent activity)
    │
    ▼
  APPOINTMENTS  ── Smart Scheduling
    • the morning job scores every booking for no-show risk
    • green / yellow / red chips + "expect ~N of M today"
    • Approve / Hold / Reject per row → Submit; Finalized tab: decisions by date + Showed/No-show
    │  (approved patients form the queue for the visit)
    ▼
  SCAN  ── Imaging & Diagnostic
    • pick a patient from the approved queue (they become the "active patient")
    • upload images or DICOM → batched gate + detector → verdict and conditions
    • Approve findings → saved to the chart → the Visit Pipeline starts
    │
    ▼
  CREATE REPORT / VISIT PIPELINE  ── Clinical Assistant, Voice-to-SOAP, Report
    • 🎙 dictate or type findings → cited SOAP note with grounding/safety warnings
    • ⏸ review: check citations, edit, approve (edits become training signal)
    • report draft → ⏸ review → Finalize → filed, visit added to history
    │
    ▼
  REPORTS  (finalized, printable)

  COPILOT  (from any screen: questions answered with tools; actions come back as proposals)
```

**The active patient** is the spine of a visit: chosen once (from Appointments, Patients or the Scan
queue) and carried through Scan → Report without re-selecting; a banner under the top bar always
shows who it is. **The loop is connected:** a finding approved in Scan is written to the chart and
appears, pre-filled, in the SOAP note and the report, so what the detector found flows into the
writing without re-typing.

### 22.2 Screen-by-screen

| Screen | Who | What it does |
|---|---|---|
| Login | everyone | real accounts (JWT); the role decides which screens and buttons appear |
| Dashboard | everyone | counts, agents live, recent agent activity |
| Appointments | front desk | *Today*: scored schedule, decisions, Submit · *Finalized*: decisions by date, Showed/No-show capture |
| Scan | clinician | approved queue, image/DICOM/video upload, verdicts, approve findings |
| Create Report | clinician | 🎙 live dictation or typed findings → cited SOAP note → report → finalize |
| Visit Pipeline | clinician | visits paused for review, with the draft, warnings, citations and the record |
| Copilot | everyone | chat with visible tool calls; proposals shown with Approve buttons |
| Reports | clinician | finalized reports, printable |
| Patients | front desk, clinician | roster, open a chart, export as FHIR |
| Users | admin | staff accounts and roles |
| Settings | admin | system health and agent traces; data exchange (FHIR, HL7, CSV imports) |
| `/book` | patients | public appointment request page |

A green **Local model** tag means a model answered; **Demo (offline)** means no model was reachable and
the templated fallback ran (the app never hard-fails).

### 22.3 One patient visit, step by step

1. **Booking.** The patient books on `/book`, or the front desk adds an appointment. The input text
   is defused before it can reach a prompt.
2. **Morning.** The scheduler scores today's schedule. The front desk sees risk chips with drivers
   and approves reminders (LLM-drafted SMS).
3. **Chair-side imaging.** The clinician uploads an intraoral photo. The gate confirms it's dental,
   YOLO finds `advanced_caries`, the insight is marked urgent, and an action "Add findings to chart"
   is proposed.
4. **Approve finding (event).** The finding is saved (encrypted) and the **Visit Pipeline starts**:
   `gather` → `draft_soap`.
5. **Dictation (optional).** The clinician presses 🎙 and says *"Pain lower right for three days. On
   examination deep caries on 46, tender to percussion."* Partial transcripts appear after each
   pause. On Stop: transcript in 0.8 s, then the SOAP note.
6. **SOAP draft.** The LoRA model writes the note with citations
   (`Deep caries on #46 [F]. Tender to percussion on #46 [F].`), restates `Allergies: Penicillin [R]`,
   and adds a plan with "avoid penicillins; consider clindamycin". It runs on the SOAP adapter on
   llama.cpp with schema-constrained JSON, about 5 s on the CPU. The grounding, citation and safety
   checks run and attach any warnings, and the draft is stored with its prompt as feedback.
7. **⏸ Review.** The pipeline is paused (checkpointed). The clinician clicks citation chips to
   verify, edits if needed, and approves, or requests a redraft. The approver is logged, and an
   edited approval becomes a training pair for the next retrain.
8. **Report.** `draft_report` uses the approved SOAP prose. ⏸ The clinician reviews and approves →
   `finalize` adds the visit to history and to semantic memory.
9. **Later questions.** The front desk asks the Copilot *"Does Ramesh have any allergies?"* → one
   `lookup_patient` call (tool-calling adapter, no thinking) → "Penicillin". Asking it to flag a
   follow-up gives a **proposal** the clinician approves.
10. **Interop.** The chart exports as a validated FHIR R4 bundle.
11. **Ops.** Every step above is a trace span. The outcome (attended or not) feeds the weekly no-show
    retraining, promoted only if AUC holds; clinician edits feed the LLM retraining, promoted only if
    the drafting evals don't get worse.

---

## 23. How to run

```powershell
cd D:\Agents
.\run.bat
```

Opens http://127.0.0.1:8000. `run.bat` uses `D:\medrag_transfer\.venv`. Prerequisites: Ollama running with
`qwen3:1.7b` and `nomic-embed-text` pulled; for adapter serving, llama.cpp in `.tools/llama.cpp`, the base
GGUF in `.tools/models` and the adapters in `ml/lora/out/adapters` (all local, not in git).

Common commands:

```powershell
D:\medrag_transfer\.venv\Scripts\python.exe -m pytest -q
```
```powershell
D:\medrag_transfer\.venv\Scripts\python.exe evals\run.py --suite all --json evals\results\run.json
```
```powershell
D:\medrag_transfer\.venv\Scripts\python.exe ml\lora\train_adapter.py --task copilot
```
```powershell
D:\medrag_transfer\.venv\Scripts\python.exe ml\lora\to_gguf.py copilot-v1 --activate copilot
```
```powershell
D:\medrag_transfer\.venv\Scripts\python.exe ml\retrain_llm.py --status
```

Adapters, GGUF files and llama.cpp aren't in git. Rebuild them with the steps in
[ADAPTERS.md](ADAPTERS.md) §9. Without them the app falls back to the previous routing (§8).

---

## 24. Results summary

| Area | Result |
|---|---|
| Unit tests | 49/49 pass |
| Checker accuracy | 62/62 cases, precision 1.0, recall 1.0, 0 known gaps |
| SOAP/report drafting (SOAP v2 adapter, llama.cpp Q4, CPU) | 0% invented content, 0% safety violations, 0% citation failures, 0/8 relevance misses; 4.9 s per draft |
| Copilot (tool-calling adapter, CPU, thinking off) | 18/18 cases incl. prompt injection; tool selection 1.0; base model 9/18 |
| General tool calling (BFCL v3 subset) | 89.0% with the adapter vs 90.5% base: no forgetting |
| Retraining gate | rejected a DPO adapter that invented a diagnosis |
| Live dictation (CPU) | transcript 0.8 s, SOAP 6.8 s after Stop (was ~14 s just to transcribe) |
| LoRA training | SOAP v2 79 min, Copilot adapter 73 min on a 6 GB laptop GPU; adapters 35–70 MB as GGUF |
| Serving footprint | one llama.cpp process, 1.28 GB 4-bit base, all adapters, no GPU |
| No-show model | AUC ~0.73–0.75 (realistic), promoted only if AUC holds within 0.02 |
| Imaging gate | val AUC 0.99998, threshold set for ≥ 0.90 specificity |

---

## 25. Limitations and future work

- **Synthetic training data.** The LoRA was trained on 11 templated scenarios, so plans can be
  formulaic. Real, de-identified notes are needed.
- **Small eval set.** 16 drafting cases means one case ≈ 6 percentage points. The rates are signals,
  not precise estimates. v2's relevance score isn't fully independent of its training data (a
  held-out spot check backs it up).
- **Rule-based checkers** catch known failure types through a vocabulary. Novel phrasing can slip
  through, so they narrow what a reviewer checks; they don't replace the reviewer.
- **Not cleared as a medical device.** CDSCO/FDA clearance and a clinical validation study
  (`docs/VALIDATION_PROTOCOL.md`) are still required before clinical use.
- **Single-clinic storage.** SQLite with encryption; Postgres would be needed for multi-site.
- **No named PMS connector.** Generic CSV/HL7/FHIR only.
- **Copilot latency on CPU.** 9–14 s per question on llama.cpp, against 5.9 s on the GPU with Ollama.
- **DPO needs real feedback.** The first DPO round, on checker-labelled pairs whose negatives came mostly
  from the base model, over-optimised and was rejected by the gate. Clinician edits (now captured) are
  the right negatives.
- **Small open datasets teach format, not knowledge,** and made ambient notes worse; an ambient-scribe
  feature needs its own adapter trained on real conversations.
- **Small Copilot set.** 18 cases over 3 runs; the recovery nudge is a runtime patch until the next
  retrain on the new recovery trajectories.

---

## Appendix A. File map

| Path | Purpose |
|---|---|
| `app.py` | FastAPI app, endpoints, WebSocket, startup tasks, scheduler |
| `auth.py` | JWT, bcrypt, roles, `require_auth` / `require_role` |
| `db.py` | SQLite schema, seed roster, Fernet encryption, helpers |
| `contracts.py` | Insight / Recommendation / Action / AgentResult |
| `llm.py` | task routing (`DENTAGENT_SERVING`), Ollama client, `hf:`/`llamacpp:`/`peft:` backends, warm-up, spans |
| `serving.py` | llama-server manager, per-request LoRA adapters, adapter registry, PEFT fallback |
| `tracing.py` | OpenTelemetry → SQLite exporter, `span()`, stats |
| `mcp_server.py` | MCP server over stdio |
| `agents/__init__.py` | registry, `run()`, action handlers, `execute_action` |
| `agents/clinical_assistant.py` | SOAP drafting + `ground_soap` |
| `agents/report_agent.py` | report drafting + `ground_report`, `finalize` |
| `agents/patient_intelligence.py` | patient brief |
| `agents/visit_pipeline.py` | durable LangGraph visit workflow |
| `agents/copilot.py` | tool-calling chat agent |
| `agents/scheduling_agent.py`, `noshow_features.py` | no-show scoring graph, shared features |
| `agents/imaging_agent.py`, `vision/pipeline.py` | gate + detector imaging |
| `agents/voice.py`, `voice_stream.py` | Whisper transcription, live VAD streaming |
| `agents/grounding.py`, `safety.py`, `untrusted.py` | checkers and input fencing |
| `agents/memory.py` | embeddings + semantic search |
| `interop/` | FHIR, HL7, DICOM, CSV |
| `ml/train.py`, `retrain.py`, `generate_data.py` | no-show model lifecycle |
| `ml/lora/make_data.py`, `train.py` | grounded SOAP data, v1/v2 SOAP trainer and merge |
| `ml/lora/train_adapter.py`, `train_dpo.py`, `to_gguf.py` | per-task adapter trainer, DPO trainer, GGUF conversion + registry |
| `ml/data/download.py`, `build_copilot_sft.py`, `build_soap_sft.py`, `build_dpo.py` | open data, training sets, preference pairs |
| `ml/retrain_llm.py` | LLM retraining loop with eval gate and rollback |
| `evals/run.py`, `evals/cases/*.yaml` | evaluation suites (checks, drafting, copilot) |
| `evals/bfcl.py`, `ambient.py`, `dental_mcq.py` | BFCL tool calling, ambient notes, dental knowledge |
| `tests/` | pytest suite |
| `static/index.html` | single-page UI |
| `docs/STRATEGY.md`, `VALIDATION_PROTOCOL.md` | roadmap, clinical validation plan |
| `docs/ADAPTERS.md`, `MARKET_ANALYSIS.md` | adapter round write-up, market and gap analysis |

# DentAgent — Agentic AI for Dental Practices

**AI agents that draft grounded, cited clinical notes, screen dental images and run the clinic's workflow, with a clinician approving every action.**

Everything runs on the clinic's own machine (llama.cpp and Ollama, no GPU required), so patient
data never leaves it. Nine agents share one registry and one output contract:

- **Clinical Assistant & Voice-to-SOAP:** SOAP notes from typed or live-dictated findings (Whisper + Silero, CPU), every sentence cited to its source, written by a fine-tuned LoRA adapter.
- **Imaging:** a dental-image gate, then YOLO lesion detection.
- **Visit Pipeline:** imaging → SOAP → report, pausing for clinician review at each step (LangGraph, durable).
- **Clinic Copilot:** a tool-calling chat over the records with its own tool-calling LoRA adapter; writes come back as proposals for approval.
- **Patient Intelligence, Report, Smart Scheduling (no-show risk), Model Retraining.**

Grounding, citation and safety checks run on every draft, and an evaluation suite measures them.
Clinician edits are captured to retrain the models, behind an eval gate.

## Documentation

| Document | What it covers |
|---|---|
| [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) ([PDF](docs/TECHNICAL_REPORT.pdf)) | End-to-end report: product workflow and screens, architecture, every agent and model, data model, API, evals, results |
| [docs/ADAPTERS.md](docs/ADAPTERS.md) ([PDF](docs/ADAPTERS.pdf)) | Tool calling, per-task LoRA adapters, DPO from clinician feedback, llama.cpp serving: method and results |
| [evals/README.md](evals/README.md) | Evaluation suites, how each number is measured, history of results |
| [docs/STRATEGY.md](docs/STRATEGY.md) | Assessment and roadmap, with status per item |
| [docs/MARKET_ANALYSIS.md](docs/MARKET_ANALYSIS.md) | Market, competitors, regulation and gap analysis |
| [docs/VALIDATION_PROTOCOL.md](docs/VALIDATION_PROTOCOL.md) | Clinical validation study design for the imaging model |
| [WORKFLOW.md](WORKFLOW.md) ([PDF](WORKFLOW.pdf)) | Shorter product walkthrough: screens, workflow and the AI behind them |

## Stack

```
HTML/JS (DentAgent UI) ─HTTP/JSON, WebSocket─▶ FastAPI ─▶ agent registry ─▶ agents
                                                  │            │
   SQLite (Fernet-encrypted fields)  ◀────────────┘            ├─ llama.cpp: Qwen3-1.7B (4-bit) + LoRA adapter per task
   LangGraph checkpoints, traces                               ├─ Ollama: qwen3:1.7b, nomic-embed-text
                                                               ├─ faster-whisper + Silero (voice), EfficientNetV2 + YOLO (imaging)
                                                               └─ scikit-learn (no-show model)
```

Division of labour in the scheduling agent — the important idea:
- **scikit-learn LogisticRegression** produces the risk NUMBER (reproducible, explainable).
- **qwen3:1.7b via Ollama** produces only the WORDS (the reminder text).
- **LangGraph** sequences it and PAUSES at approval via `interrupt()`, checkpointed
  to SQLite so a paused run survives a restart and resumes on approve.

## One-time setup

Install Ollama (https://ollama.com), then:

```bat
ollama pull qwen3:1.7b
ollama pull nomic-embed-text
setup.bat
```

`setup.bat` installs packages, prepares the appointment history, and trains the no-show model.
For the fine-tuned adapters on llama.cpp, see [docs/ADAPTERS.md](docs/ADAPTERS.md) §9; without them
the app falls back to Ollama.

## Run

```bat
run.bat
```

Opens http://127.0.0.1:8000. Or manually: `uvicorn app:app`.

- **AI Summary**: pick a patient → Generate brief.
- **Appointments**: opens today's scored schedule; tick the reminders to send → Approve.

A green **Local model** tag means the LLM answered; **Demo (offline)** means Ollama
wasn't reachable and a deterministic fallback ran (the app never hard-fails).

## Files

| Path | Role |
|------|------|
| `app.py` | FastAPI: UI, all APIs (55 routes), dictation WebSocket, startup tasks, scheduler |
| `auth.py`, `db.py` | JWT and roles; SQLite schema, seed roster, field encryption, feedback table |
| `contracts.py` | Shared agent contract (Insights → Recommendations → Actions) |
| `llm.py`, `serving.py` | Task → model routing; llama.cpp server with per-request LoRA adapters and the adapter registry |
| `agents/` | The agents (clinical assistant, report, patient intelligence, visit pipeline, copilot, scheduling, imaging, voice), registry, grounding/safety checks, memory |
| `interop/` | FHIR, HL7 v2, DICOM, CSV |
| `mcp_server.py`, `tracing.py` | MCP server; OpenTelemetry traces |
| `ml/train.py`, `ml/retrain.py` | No-show model training and gated retraining |
| `ml/lora/`, `ml/data/`, `ml/retrain_llm.py` | LoRA/DPO training, training-set builders, gated LLM retraining |
| `vision/` | Imaging gate and detector weights + pipeline |
| `evals/` | Evaluation suites and benchmarks |
| `tests/` | pytest suite (49 tests) |
| `static/index.html` | DentAgent UI |
| `setup.bat` / `run.bat` | Windows one-time setup / daily launch |

## Model notes

- Target AUC ~0.73 — deliberately realistic, not a fake 0.95. No-show is partly
  random; a flagged patient is right ~half the time, which is why the only action
  on a prediction is a soft reminder, never an auto-cancel.
- Always `python ml\train.py` on your own machine so `noshow.pkl` matches your
  installed scikit-learn version.
- The scheduling model uses behavioural features only (prior attendance, lead time,
  type, confirmation, hour/day) — no demographics, by design.

## Visit Pipeline (event-driven, durable, human-in-the-loop)

`agents/visit_pipeline.py` chains the agents for one visit and pauses for a
clinician at each decision (**Visit Pipeline** page):

```
imaging finding approved ─▶ gather imaging ─▶ Clinical agent drafts SOAP ─▶ ⏸ review
   ─▶ Report agent drafts report ─▶ ⏸ review ─▶ finalize + add visit to history
```

- **Event trigger:** approving an imaging finding on the Scan page starts it. A
  second finding approved while the SOAP note awaits review triggers a redraft.
- **Pauses:** LangGraph `interrupt()`; the clinician approves (optionally edited),
  redrafts or rejects, passed back via `Command(resume=...)`. Who decided is logged.
- **Durable:** state is checkpointed to `pipeline_checkpoints.db` (next to
  `dpms.db`). Paused runs survive restarts; a run that was mid-step when the
  server stopped continues from its last checkpoint on startup.
- **Safety check:** every draft is compared with the record before review —
  each recorded allergy must be mentioned and not negated, each condition
  mentioned. (Testing caught qwen3:1.7b turning a history note "Latex-free
  gloves" into "patient is latex-free" for a latex-allergic patient.)
- **Grounding check** (`agents/grounding.py`): every clinical finding in a draft
  must trace to a source. The SOAP Objective may only use *today's* complaint
  and imaging; Subjective/Assessment may also use visit history; the report may
  also use the clinician-approved SOAP note. It flags invented exams
  ("examination reveals…" with no exam entered), unsourced findings, findings
  copied from a past visit as if current, and unsourced tooth numbers / mm
  measurements. Hedged mentions ("possible infection") aren't flagged. It's a
  vocabulary-based check: it narrows what the reviewer must verify, it doesn't
  replace the reviewer. The SOAP part lives in the Clinical Assistant
  (`clinical_assistant.ground_soap`), so `/api/clinical/draft` returns the same
  `unsupported` list (plus a "Grounding check" insight) on every draft; an
  examination may only be described when the clinician typed the findings.
  The report part lives in the Report agent (`report_agent.ground_report`), so
  the **Create Report** page shows the same warning before you finalize. Its
  sources are the record, imaging and clinician findings; visit history is not
  in its prompt, so a finding found only there is flagged as from a past visit.

## Clinic Copilot (tool-calling agent)

The **Copilot** page is a chat where the *model* decides which steps to take,
unlike the other agents whose steps are fixed in code. It loops agent → tools →
agent (LangGraph, max 6 rounds) over:

- **Read tools** (run freely): `lookup_patient` (one call: record, imaging and
  latest notes), `find_patients`, `get_patient_record`, `get_patient_notes`,
  `get_imaging_findings`, `search_patient_history`, `get_schedule`. Arguments are
  schema-bounded, and write tools are only offered when an action is requested.
- **Write tools** (proposals only): `propose_followup`, `propose_chart_note`,
  `propose_patient_message`. They appear as **Approve** buttons; nothing is
  written or sent until a human approves, and the log records who approved.

Guards: a patient_id is only accepted after a lookup returned it (small models
guess ids), an answer that claims an action with nothing behind it gets a
visible warning, and the **grounding check** (`agents/grounding.py`, same as
the visit pipeline) flags clinical findings in the answer that appear in no
tool result or chat message — e.g. it caught "active infection" claimed from a
year-old abscess record. Negations ("no caries on record") are allowed. Each reply shows its tool calls and the model's reasoning.

Model: the **Copilot LoRA adapter on llama.cpp**, thinking off, no GPU needed: 18/18 on the Copilot
suite, where the same base model without the adapter gets 9/18 (it guesses patient ids). Without the
adapter installed it uses `qwen3:1.7b` via Ollama with thinking on (17/18 on a GPU). Set
`COPILOT_MODEL` to override.

## Adding an agent

Same shape as the others: a module in `agents/` returning the shared contract, an `AgentSpec` in the
registry (`agents/__init__.py`), and its screen. It is then available through the API, the MCP server
and the eval runner without further wiring.

## Strategy

Where the project stands and a prioritised roadmap: [docs/STRATEGY.md](docs/STRATEGY.md); market and
gap analysis: [docs/MARKET_ANALYSIS.md](docs/MARKET_ANALYSIS.md).

## Evaluations

`python evals/run.py` runs 62 offline checker cases (also in CI on every push).
`python evals/run.py --suite live` measures the drafting agents' grounding-failure
and safety-violation rates and the Copilot's tool choice (18 cases) on the local model.
Cases, known gaps and the current baseline: [evals/README.md](evals/README.md).

## MCP server

`mcp_server.py` exposes the agent registry and the Copilot's tools over the
Model Context Protocol (stdio), so other AI assistants can use DentAgent:
`list_agents`, `run_agent` (admin-only and file-upload agents excluded), the
read tools (`find_patients`, `get_patient_record`, `get_patient_notes`,
`get_imaging_findings`, `search_patient_history`, `get_schedule`) and the
`propose_*` tools, which only create actions a clinician approves in DentAgent.

Claude Code:

```bat
claude mcp add dentagent -- D:\medrag_transfer\.venv\Scripts\python.exe D:\Agents\mcp_server.py
```

Claude Desktop (`claude_desktop_config.json`):

```json
{"mcpServers": {"dentagent": {
  "command": "D:\medrag_transfer\.venv\Scripts\python.exe",
  "args": ["D:\Agents\mcp_server.py"],
  "env": {"DPMS_DB_PATH": "D:\Agents\dpms.db"}}}}
```

**Privacy:** the server itself is local, but whatever it returns goes to the
client that called it. A cloud-hosted assistant therefore receives patient data,
which gives up the "nothing leaves the clinic" property. Use de-identified data,
or a client running a local model, for real patients.

## Voice-to-SOAP (live)

**Create Report → 🎙 Dictate SOAP note** streams the microphone to the server
over a WebSocket (`/ws/dictation`; 16 kHz PCM from an AudioWorklet). **Silero
VAD** cuts the speech at each pause, and **Whisper small** transcribes that
utterance on the **CPU** while the next one is being spoken. You see the text
after every pause. On **Stop**, only the last sentence is left: the transcript
arrives about 1 s later and the grounded, cited SOAP note a few seconds after
that. Measured with a 16 s dictation: 0.8 s to transcript and 6.8 s to the
finished note after Stop, against ~14 s just to transcribe with the old
record-then-upload flow.

- Everything is local and CPU-only (no GPU libraries for speech). The token is
  sent as the first WebSocket message, not in the URL. Clinician or admin role,
  own clinic's patients only.
- Whisper, Silero and the drafting model are loaded at app start in the
  background (`DPMS_WARMUP=0` to skip), so the first dictation doesn't wait for
  model loads.
- The dictation is split at "on examination…" into complaint and findings. A
  dental vocabulary prompt and a context-only fix ("distal carries" → "caries")
  improve terms.
- `POST /api/clinical/voice` (upload a recording) still works as a fallback.

## Per-patient memory

`agents/memory.py` embeds every visit, chart note and finalized report with
the local `nomic-embed-text` model and searches them by meaning. The index is
built lazily the first time a patient is searched. Used by Patient
Intelligence, the SOAP note prompt (for long histories) and the Copilot's
`search_patient_history` tool. Falls back to keyword matching if the embedding
model isn't available.

## Tracing and health

Every agent run, model call (with token counts), Copilot tool call, pipeline
step and approval (with who approved) is recorded as an OpenTelemetry span in
the local database. **Settings → System health & agent traces**, or
`GET /api/health` and `GET /api/traces`. Set `OTEL_EXPORTER_OTLP_ENDPOINT` to
also export to a collector.

## Data exchange

| What | Endpoint |
|---|---|
| Export a chart as FHIR R4 Bundle (validated) | `GET /api/patients/{id}/fhir` (FHIR button on Patients) |
| Import FHIR Patient / Bundle | `POST /api/interop/fhir` |
| HL7 v2 ADT^A04/A08 registration feed (returns ACK) | `POST /api/interop/hl7` (raw message body) |
| Practice-management CSV export | `POST /api/interop/csv/patients`, `/csv/appointments` |
| DICOM image → imaging agent | `POST /api/imaging/dicom` |

Imports reuse an existing chart only when **both** name and phone match.

## Roles, encryption and clinic separation

- **Roles:**
  - **admin:** everything, including staff, data imports and retraining.
  - **clinician:** clinical drafts, approvals, report sign-off and deleting charts.
  - **front_desk:** schedule, patients and booking.
  Role and active status are checked on every request.
- **Encryption at rest:** contact details and clinical text (allergies,
  conditions, visits, notes, reports, scan images) are Fernet-encrypted in
  SQLite. The key is `DPMS_ENC_KEY`, or `dpms.key` next to the database (created
  on first run). **Back the key up separately; without it the encrypted fields
  can't be recovered.** Existing databases are encrypted in place on first
  start.
- **Clinic separation:** staff only see patients of their own clinic.
- **`.env`:** loaded at startup. A persistent `JWT_SECRET` is written there if
  missing, so logins survive restarts.

## Fine-tuned adapters and serving (LoRA, DPO, llama.cpp)

One Qwen3-1.7B base, one small LoRA adapter per task, served by **one llama.cpp process on the CPU**
(4-bit base, 1.3 GB; adapters applied per request). Full write-up with every number:
[docs/ADAPTERS.md](docs/ADAPTERS.md).

| Task | Active adapter | Result (CPU, llama.cpp) |
|---|---|---|
| SOAP notes, reports | `soap-v2` | 0% invented content, 0% safety violations, 0% citation failures, 0/8 relevance misses; 4.9 s per draft; JSON grammar-constrained |
| Copilot tool calling | `copilot-v1` | 18/18 with thinking off (base model: 9/18; base with thinking on a GPU: 17/18); BFCL subset 89% (base 90.5%, no forgetting) |

- **Training:** `ml/data/` builds the sets (the real Copilot tools run on fictional patients, plus Hermes,
  Glaive, ToolACE, MedMCQA, MTSamples, ACI-Bench); `ml/lora/train_adapter.py --task copilot|soap` trains one
  adapter; `ml/lora/to_gguf.py` converts and registers it for llama.cpp.
- **Learning from clinicians:** every AI draft is stored (encrypted) with its prompt; edits made before
  approval become preference pairs. `ml/retrain_llm.py` builds DPO pairs (edits + checker-labelled samples),
  trains a DPO adapter, evaluates it against the active one and **promotes only if nothing gets worse**, with
  `--rollback`. Opt-in weekly run: `LLM_RETRAIN_WEEKLY=1`. Registry and feedback counts: `GET /api/ml/adapters`.
  In this round the gate *rejected* a DPO adapter that invented a diagnosis.
- **Serving:** `DENTAGENT_SERVING=auto` (default) uses llama.cpp when the active adapters are installed
  (`.tools/llama.cpp`, `.tools/models`, `ml/lora/out/` are local, not in git); otherwise the previous routing
  (transformers merged model, or qwen3:1.7b via Ollama). `DENTAGENT_SERVING=legacy` forces the old routing.
- **Evals:** `evals/run.py --model llamacpp:<spec> --copilot-model llamacpp:<spec>`, `evals/bfcl.py`,
  `evals/ambient.py`, `evals/dental_mcq.py`.

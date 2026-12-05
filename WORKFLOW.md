# DentAgent — Agentic Dental Practice System
### Full workflow & AI documentation

An agentic dental practice management system. One web app, one Python backend, one database,
nine AI agents — every model runs on the clinic's own machine (no GPU required), so patient data
never leaves it. This document walks through the product: what each screen does, the AI behind it,
and how the pieces connect. The same workflow, screens and data model are also part of the
end-to-end [technical report](docs/TECHNICAL_REPORT.md) (§12–13, §20, §22), together with the
engineering detail and every measured number; the fine-tuned models are in
[docs/ADAPTERS.md](docs/ADAPTERS.md).

---

## Table of contents

1. What the product is
2. The stack (one whole product)
3. Core design principles
4. The AI/ML components (all of them)
5. The agents in detail
6. The end-to-end clinical workflow
7. Screen-by-screen reference
8. The data model
9. The API reference
10. Project file structure
11. How to run it
12. Speed / latency design
13. Safety & clinical framing
14. Honest limitations & next steps

---

## 1. What the product is

**DentAgent** puts nine AI agents behind an ordinary clinic UI. The front desk triages the day's
appointments for no-show risk; the clinician screens dental images, dictates or types findings, and
gets a cited SOAP note and a visit report; anyone can ask the Copilot about a patient or the schedule.
The distinguishing idea is that every AI step **proposes**, and a human **approves** before anything is
written to the record or sent — the agents remove the drudgery (scoring, drafting, detecting, looking
things up), not the clinical judgement.

Everything runs locally:

- **No-show prediction** → a scikit-learn logistic-regression model.
- **Dental image screening** → a two-stage PyTorch vision pipeline (a "gate" classifier + a YOLO
  lesion detector).
- **Clinical writing** (SOAP notes, reports) → Qwen3-1.7B with a fine-tuned LoRA adapter, on llama.cpp.
- **Tool calling** (the Copilot) → the same base model with a tool-calling LoRA adapter.
- **Speech** → faster-whisper + Silero voice detection, live, on the CPU.
- **Semantic history search** → `nomic-embed-text` via Ollama.

No cloud API, no API key, no patient data leaving the machine.

---

## 2. The stack (one whole product)

```
 HTML/JS (DentAgent single-page UI)  ── 🎙 microphone → 16 kHz PCM over a WebSocket
        │  HTTP / JSON (JWT)
        ▼
 FastAPI  (app.py)  ── serves the UI, every agent API, the dictation WebSocket, the scheduler
        │
        ├── Agent registry (agents/__init__.py) — nine agents, one contract
        │     • Smart Scheduling       → scikit-learn + LangGraph
        │     • Imaging & Diagnostic   → PyTorch (EfficientNetV2 + YOLO) + LangGraph
        │     • Clinical Assistant     → SOAP adapter (llama.cpp) + grounding/citation/safety checks
        │     • Voice-to-SOAP          → Whisper + Silero → Clinical Assistant
        │     • Report                 → SOAP adapter + checks
        │     • Visit Pipeline         → LangGraph, durable, pauses for review
        │     • Clinic Copilot         → tool-calling adapter (llama.cpp), proposals only
        │     • Patient Intelligence   → qwen3:1.7b + semantic memory
        │     • Model Retraining       → no-show model, AUC-gated
        │
        ├── Local models
        │     • llama-server: Qwen3-1.7B Q4 (1.3 GB) + LoRA adapters per task
        │     • Ollama: qwen3:1.7b, nomic-embed-text
        │     • faster-whisper small (int8) + Silero VAD
        │     • gate_best.pt (EfficientNetV2-S), detector_best.pt (YOLO, 8 classes)
        │     • models/noshow.pkl (LogisticRegression)
        │
        └── SQLite (dpms.db, sensitive fields encrypted) + LangGraph checkpoints + traces
```

- **Frontend:** a single self-contained `static/index.html` (login, sidebar, all screens). No build step.
- **Backend:** FastAPI + Uvicorn. One process serves the page, all APIs and the dictation WebSocket.
- **Orchestration:** LangGraph for the scheduling, imaging, visit-pipeline and Copilot graphs.
- **Scheduling:** APScheduler runs the morning job (score the day) and the weekly retraining jobs.
- **Database:** SQLite with field-level encryption; fine for one clinic.

---

## 3. Core design principles

**a. One shared agent contract.** Every agent returns the same envelope —
**Insights → Recommendations → Actions**. Insights are read-only observations, Recommendations are
advisory next steps, and Actions are side effects that only run after a human clicks **Approve**. The
frontend renders any agent with one component, and new agents drop in through the registry.

**b. Human-in-the-loop by construction.** Agents only ever *propose*. A proposed action is persisted with
status `proposed`; nothing happens until `POST /api/actions/{id}/approve` fires the matching handler. The
visit pipeline pauses its graph for review. The Copilot's write tools only create proposals.

**c. Grounded, cited writing.** Every sentence of a note carries a source tag (`[R]` record, `[C]`
complaint, `[F]` findings, `[I]` imaging, `[V2]` a past visit), and deterministic checks flag anything
unsourced, a missing or negated allergy, or a prescription against an allergy.

**d. Local, private inference.** llama.cpp and Ollama on `localhost`; the clinic's own vision weights; a
local pickle for no-show risk. Nothing is sent to a third party.

**e. The right tool for each job.** Risk comes from logistic regression, image findings from trained
CNNs, notes and tool calls from small fine-tuned language models — each measured on its own eval set.

**f. Measured, and learning from use.** Every model change is accepted or rejected on eval numbers.
Clinician edits to AI drafts are captured as training data, and retraining is promoted only if the evals
don't get worse; appointment outcomes retrain the no-show model the same way.

---

## 4. The AI/ML components (all of them)

The system contains six AI/ML technologies. This section documents each.

### 4.1 No-show prediction — scikit-learn Logistic Regression

**Purpose:** estimate the probability a booked patient will attend, so the front
desk knows where to spend reminder effort.

**Why logistic regression (not linear):** attendance is a yes/no outcome. Linear
regression can predict impossible values (<0 or >1); logistic regression squashes
the linear combination through a sigmoid so the output is a genuine probability
in 0–1. It is also interpretable — each feature has a coefficient — so the agent
can explain *why* a patient is high-risk.

**Features (behavioural only — never demographic, by design):**

| Feature | Meaning |
|---|---|
| `prior_appts` | how many past appointments the patient has |
| `prior_noshow_rate` | their historical no-show rate (base rate 0.25 for new patients) |
| `lead_days` | days between booking and the appointment (longer → riskier) |
| `appt_hour` | hour of day (early morning dips) |
| `dow` | day of week (Monday dips) |
| `confirmed` | whether a reminder was acknowledged |
| `is_new` | new vs returning patient |
| `appt_type` | checkup, cleaning, filling, root_canal, extraction, emergency, followup |

Prior attendance dominates; emergencies/root canals attend well, routine
cleanings are easy to skip. Demographics are deliberately excluded — a risk score
that penalised patients by age/sex/etc. would be both unfair and a liability, and
behaviour predicts better anyway.

**Pipeline:** `ColumnTransformer` (one-hot the categorical `appt_type`, standard-
scale the numerics) → `LogisticRegression(class_weight="balanced")` to handle the
~18–25% no-show imbalance.

**Training discipline:**
- **Time-based split** (train on the past 80%, test on the future 20%) — the only
  honest estimate of tomorrow's performance.
- **Leak-free features:** synthetic history is generated in chronological order so
  `prior_noshow_rate` only ever counts appointments *before* the current one.
- **Honest metrics:** judged on **AUC**, precision/recall on the no-show class,
  and calibration (**Brier score**) — never plain accuracy, because "predict
  everyone shows" scores ~80% and is useless.

**Measured result:** **AUC ≈ 0.73**, no-show rate ≈ 25% — deliberately realistic.
Real no-show models sit around here; a model that scored 0.95 would be a sign the
synthetic data was made unrealistically easy and would collapse on real data. At
this AUC, a "high-risk" flag is right roughly half the time — good for
*prioritising attention*, which is why the only action on a prediction is a soft
reminder, never an auto-cancel.

**Training data:** `ml/generate_data.py` synthesises ~300 patients and ~3,700
appointments with a hidden "reliability" trait plus noise, labelled from a true
logistic function of the features. `ml/train.py` fits and pickles the pipeline to
`models/noshow.pkl`. **Today's schedule** is 12 real roster patients (ids 1–12)
with hand-set feature profiles chosen to span the green/yellow/red risk range.

### 4.2 Dental image screening — two-stage PyTorch vision pipeline

Two trained models run in sequence. (These are the clinic's own models, supplied
as `.pt` files; the app wraps them.)

**Stage 1 — Gate (EfficientNetV2-S, via `timm`):** answers "is this a dental /
oral image?" It's a 224×224 classifier with classes `dental` (index 0) and
`non_dental` (index 1). If P(dental) is below the tuned threshold **0.080** the
image is **rejected** and the detector never runs — this prevents nonsense
"findings" on non-dental photos. The low threshold favours letting real dental
images through (a wrongly rejected image is a case the detector never sees).

**Stage 2 — Detector (YOLO, end-to-end / NMS-free):** on dental images, detects
disease at deploy confidence **0.10** (a high-sensitivity screening operating
point). Eight classes:

`0 early_caries · 1 advanced_caries · 2 gingivitis · 3 hypodontia · 4 plaque ·
5 discoloration · 6 ulcer · 7 abnormal`

`abnormal` is an image-level "diseased but not one of the specific classes" flag
(a full-frame box). Healthy images have no boxes. `hypodontia` is displayed as
**"Edentulism"** in the UI while the model still outputs index 3.

**Verdict logic (applied by the agent):**

| Situation | Verdict |
|---|---|
| gate says non-dental | **Non-dental — rejected** (detector skipped) |
| dental, 0 detections | **Healthy — no findings** |
| only `abnormal` box(es) | **Abnormal — needs review** |
| any lesion box (0–6) | **Disease Detected** |

**Batched, full-speed inference:** for multiple images, the gate runs one batched
forward pass over all of them, then the detector runs one batched pass over only
the images that clear the gate (chunked, default 8 per call, to bound memory).
So N images cost ~2 batched calls, not 2N.

### 4.3 Language models — Qwen3-1.7B with task adapters (llama.cpp)

**Model:** one **Qwen3-1.7B** base, quantised to 4 bits (1.3 GB), served by **one llama.cpp process on the
CPU**. Each task has a small **LoRA adapter** (35–70 MB) that is applied per request:

| Adapter | Used by | Measured |
|---|---|---|
| SOAP adapter (`soap-v2`) | Clinical Assistant, Voice-to-SOAP, Report | 0% invented findings, 0% safety errors, 0% citation errors on the drafting evals; ~5 s per draft on CPU |
| Copilot adapter (`copilot-v1`) | Clinic Copilot | 18/18 on the Copilot evals with thinking off (the base model: 9/18) |

**How it's used well:**
- **Schema-constrained JSON** — the expected JSON shape is sent with each drafting request, so the model is
  forced to emit valid, correctly-shaped JSON at the token level.
- **Thinking off** — the adapters were trained to answer and call tools directly, so the slow hidden
  reasoning pass isn't needed.
- **Graceful fallback** — without the adapters installed the app uses `qwen3:1.7b` via Ollama, and if no
  model is reachable an agent returns a templated result tagged **"Demo (offline)"**. A real model response
  is tagged **"Local model"**.

### 4.4 Speech — faster-whisper + Silero (CPU)

The browser streams the microphone to the server. Silero voice detection cuts the speech at each pause,
and Whisper small (int8) transcribes that utterance while the next one is spoken. On Stop only the last
sentence is left: the transcript arrives ~0.8 s later and the grounded SOAP note ~6.8 s later.

### 4.5 Semantic memory — embeddings

Every visit, note and finalised report is embedded with `nomic-embed-text`, so the agents (and the
Copilot's `search_patient_history` tool) find history by meaning ("wobbly tooth" finds "grade 2 mobility
#31").

### 4.6 Agent orchestration — LangGraph

The Scheduling, Imaging, Visit Pipeline and Copilot agents are LangGraph graphs: a typed state flows
through nodes connected by edges, with conditional branching (the imaging gate skips the detector for
non-dental images; the Copilot loops agent → tools until it can answer). The visit pipeline uses
`interrupt()` to pause for review and SQLite checkpoints so a paused visit survives a restart.

---

## 5. The agents in detail

### 5.1 Smart Scheduling agent  (`agents/scheduling_agent.py`)

- **Job:** score today's schedule for no-show risk and prepare reminder decisions.
- **Trigger:** the morning job, and on demand whenever the Appointments screen opens.
- **Graph:** `load_schedule → featurize → predict → explain` — features from one shared definition
  (`agents/noshow_features.py`), `P(attend)` per appointment banded Low/Med/High, "expect ~N of M today",
  and a one-line reason from the model's own coefficients (no LLM, so the table is instant).
- **UI:** risk chips (green ≥70% · yellow 30–70% · red <30%); Approve / Hold / Reject per row, then Submit.
- **Outcome capture:** Showed / No-show per decision — the labels the weekly retraining uses.

### 5.2 Imaging & Diagnostic agent  (`agents/imaging_agent.py`, `vision/pipeline.py`)

- **Job:** screen a patient's dental images and flag lesions for review.
- **Graph:** `gate → (dental?) → detect → verdict → explain`; non-dental images go straight to the verdict.
- **Output:** detected conditions with confidence, per-condition next steps, and actions ("Add findings to
  record"). Approving the findings writes them to the chart and **starts the Visit Pipeline**.

### 5.3 Clinical Assistant — SOAP notes  (`agents/clinical_assistant.py`)

- **Job:** draft a SOAP note from today's complaint and findings (typed, dictated, or pulled from imaging),
  the record and the most relevant past visits.
- **Model:** the SOAP adapter; every sentence cited; allergies and conditions restated from the record if
  the draft left them out.
- **Checks:** grounding (no invented exam or finding), citations (each claim in the source it cites; the
  Objective may only cite today), safety (allergies/conditions present and not negated; no prescribing an
  allergen). Problems are shown before saving.
- **Feedback:** the draft and its prompt are stored; the clinician's approval or edits are recorded.

### 5.4 Voice-to-SOAP  (`agents/voice.py`, `agents/voice_stream.py`)

Live dictation (see §4.4); "on examination…" splits the complaint from the findings, and the result goes
through the Clinical Assistant with all its checks.

### 5.5 Report agent  (`agents/report_agent.py`)

A 3–4 line visit summary from the record, imaging and the clinician's (or approved SOAP) findings, with
the same checks. *Finalize* files it and adds the visit to history; the signed-off text is recorded
against the AI draft.

### 5.6 Visit Pipeline  (`agents/visit_pipeline.py`)

Chains the visit: imaging finding approved → SOAP draft → ⏸ clinician review (approve, edit, redraft or
reject) → report draft → ⏸ review → finalize. Durable: paused runs survive restarts. Who decided each step
is logged.

### 5.7 Clinic Copilot  (`agents/copilot.py`)

A chat where the model chooses tools: `lookup_patient` (record, imaging and notes in one call), patient
search, notes, imaging, semantic history search, the schedule, and three **proposal** tools (follow-up,
chart note, patient message) that only create actions a human approves. Patient ids are accepted only
after a lookup returned them; database text is fenced so instructions inside it are ignored; write tools
are offered only when an action is requested.

### 5.8 Patient Intelligence  (`agents/patient_intelligence.py`)

Drafts a clinical brief (insights, risks, recommendations) from the record and the most relevant visits.

### 5.9 Model Retraining  (`ml/retrain.py`, `ml/retrain_llm.py`)

The no-show model retrains weekly on new outcomes and is promoted only if its AUC holds. The language
models can retrain on clinician edits the same way (opt-in): a candidate adapter is promoted only if the
drafting evals don't get worse, with one-command rollback.

---

## 6. The end-to-end clinical workflow

```
  LOGIN (role: admin / clinician / front desk)
    │
    ▼
  DASHBOARD  (today's counts, agent activity)
    │
    ▼
  APPOINTMENTS  ── Smart Scheduling
    • morning job scores every booking for no-show risk → Approve / Hold / Reject → Submit
    • Finalized tab: decisions by date + Showed/No-show outcome
    │
    ▼
  SCAN  ── Imaging & Diagnostic
    • pick a patient from the approved queue → upload images (or DICOM) → batched gate + detector
    • Approve findings → saved to the chart → Visit Pipeline starts
    │
    ▼
  CREATE REPORT / VISIT PIPELINE  ── Clinical Assistant, Voice-to-SOAP, Report
    • 🎙 dictate or type findings → cited SOAP note with grounding/safety warnings
    • ⏸ review: click citations, edit, approve (edits become training signal)
    • report draft → ⏸ review → Finalize → filed, visit added to history
    │
    ▼
  REPORTS  (finalized list, printable)        COPILOT  (ask anything; actions come back as proposals)
```

The **active patient** is chosen once and carried through Scan → Report. An imaging finding approved in
Scan appears, pre-filled, in the note and the report, so what the detector found flows into the writing
without re-typing.

---

## 7. Screen-by-screen reference

- **Login** — real accounts (JWT); the role decides which screens and buttons appear.
- **Dashboard** — counts, agents live, recent agent activity.
- **Appointments** (front desk) — *Today* (scored schedule, decisions, Submit) and *Finalized* (decisions
  by date, Showed/No-show capture).
- **Scan** (clinician) — approved queue, image/DICOM upload, verdicts, approve findings.
- **Create Report** (clinician) — 🎙 live dictation or typed findings → cited SOAP note → report → finalize.
- **Visit Pipeline** (clinician) — paused visits waiting for review, with drafts, warnings and the record.
- **Copilot** — chat with tool calls and proposals shown inline.
- **Reports** — finalized reports, printable.
- **Patients** — the roster; open a chart; export as FHIR.
- **Users** (admin) — staff accounts and roles.
- **Settings** (admin) — system health and agent traces; data exchange (FHIR, HL7, CSV imports).
- **Public booking page** (`/book`) — patients request an appointment.

---

## 8. The data model (SQLite, `db.py`)

| Table | What it holds |
|---|---|
| `patients` | roster (mrn, name, age, sex, phone, allergies, conditions, clinic) — phone/allergies/conditions encrypted |
| `visits` | past clinical visits (encrypted) |
| `appointments` | schedule rows with the no-show features and outcome |
| `decisions` | finalized scheduling decisions per appointment |
| `patient_notes` | the persisted record: imaging findings, SOAP notes, briefs, Copilot notes (encrypted) |
| `reports` | draft/finalized reports (encrypted) |
| `agent_actions` | proposed actions awaiting approval (payload encrypted) |
| `agent_log` | executed actions and agent activity, timestamped |
| `staff` | accounts, roles, clinic |
| `feedback_pairs` | AI drafts with their prompts and the clinician's outcome — training signal (encrypted) |
| `memory_index` | embeddings of visits, notes and reports (text encrypted) |
| `trace_spans` | OpenTelemetry spans for every agent run, model call and approval |
| `pipeline_runs` (+ checkpoint DB) | visit-pipeline state |

---

## 9. The API reference (`app.py`)

55 routes; the full list is in [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) §20. The main ones:

- **Auth & staff:** `POST /api/auth/login`, `GET /api/auth/me`, `/api/staff…`
- **Patients:** `GET /api/patients`, `/{id}`, `/{id}/context`, `/{id}/fhir`
- **Agents:** `GET /api/agents`, `POST /api/agents/{key}/run`, `POST /api/actions/{id}/approve`
- **Scheduling:** `GET /api/scheduling/today`, `POST /api/scheduling/decisions`, `/finalized`, `/approved-today`
- **Imaging:** `POST /api/imaging/analyze_batch`, `/analyze`, `/analyze_video`, `/dicom`
- **Clinical / reports:** `POST /api/clinical/draft`, `POST /api/clinical/voice`, `WS /ws/dictation`,
  `POST /api/reports/generate`, `/{id}/finalize`
- **Visit pipeline:** `GET /api/pipeline/runs`, `POST /api/pipeline/start`, `/{id}/resume`
- **Copilot:** `POST /api/copilot/chat`
- **ML & ops:** `POST /api/ml/retrain`, `GET /api/ml/adapters`, `GET /api/health`, `GET /api/traces`

---

## 10. Project file structure

```
D:\Agents\
├── app.py, auth.py, db.py, contracts.py     API, auth/roles, database, shared contract
├── llm.py, serving.py                       model routing; llama.cpp + LoRA adapters
├── mcp_server.py, tracing.py                MCP server; OpenTelemetry
├── agents\                                  nine agents + registry, checks, memory, voice
├── interop\                                 FHIR, HL7 v2, DICOM, CSV
├── vision\                                  gate + detector weights and pipeline
├── ml\                                      no-show model; lora\ (SFT, DPO, GGUF); data\ (training sets);
│                                            retrain.py, retrain_llm.py
├── evals\                                   eval suites, BFCL / ambient / dental benchmarks
├── tests\                                   pytest suite
├── docs\                                    technical report, adapters, strategy, market, validation
└── static\index.html                        the whole DentAgent UI
```

---

## 11. How to run it (Windows)

```bat
cd /d D:\Agents
ollama pull qwen3:1.7b
ollama pull nomic-embed-text
setup.bat
run.bat
```

Open **http://127.0.0.1:8000**. `setup.bat` and `run.bat` use the shared Python environment
`D:\medrag_transfer\.venv`. The fine-tuned adapters and llama.cpp are local files (not in git); see
[docs/ADAPTERS.md](docs/ADAPTERS.md) §9 to rebuild them. Without them the app uses Ollama.

**Tags to know:** a green **"Local model"** tag means a model answered; **"Demo (offline)"** means no model
was reachable and the templated fallback ran. The imaging agent returns a clear message if the `.pt`
models or vision libraries are missing.

---

## 12. Speed / latency design

- **Deterministic parts are instant:** no-show scoring and the risk chips have no model latency.
- **Small, warm, constrained models:** the 4-bit base and adapters load at startup; SOAP drafts take ~5 s on
  the CPU with schema-constrained output; thinking is off.
- **One process for all adapters:** llama.cpp applies the right adapter per request, no model swapping.
- **Dictation transcribes while you speak:** only the last sentence is left at Stop.
- **Vision is batched:** one gate pass + one detector pass over a chunk of images.

---

## 13. Safety & clinical framing

- **Screening and drafting, not diagnosis.** The detector runs at a high-sensitivity threshold; notes are
  drafts with every claim cited; a clinician confirms everything.
- **Human approval on every write.** Agents propose; a person approves; only then is anything saved or
  sent. The approver is logged.
- **Checks you can point to.** Grounding, citation and safety checks run on every draft; a retrained model
  is promoted only if the evals don't get worse (one was rejected for inventing a diagnosis).
- **Fair by design.** No-show features are behavioural, never demographic.
- **Privacy.** All inference is local; sensitive fields are encrypted at rest; roles and clinic separation
  apply on every request.

---

## 14. Honest limitations & next steps

- **Not a cleared medical device.** The imaging model needs a clinical validation study and CDSCO/FDA
  clearance before diagnostic claims ([docs/VALIDATION_PROTOCOL.md](docs/VALIDATION_PROTOCOL.md)).
- **Reminders don't actually send.** Approving a reminder logs it; WhatsApp/SMS sending is the next step.
- **No practice-management connector.** Generic FHIR/HL7/CSV only; a connector to a named PMS is needed.
- **Training data.** The adapters learned mostly from generated cases; clinician edits, now captured, are
  the path to training on real notes.
- **Small eval sets** (16 drafting, 18 Copilot cases): good for regressions, not precise rates.
- **Single-clinic scale.** SQLite suits one clinic; multi-site needs Postgres.

See [docs/MARKET_ANALYSIS.md](docs/MARKET_ANALYSIS.md) for the full gap analysis.

---

*Agentic · human-in-the-loop. Six AI technologies — logistic regression, a two-stage CNN vision pipeline,
fine-tuned language-model adapters, live speech recognition, semantic memory and LangGraph orchestration —
behind one clinic UI, each one proposing while a clinician decides.*

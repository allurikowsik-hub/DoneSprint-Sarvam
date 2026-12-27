# DoneSprint 2.0

**Stop planning. Start finishing.**

DoneSprint is a multimodal AI execution agent built for the **Sarvam AI Hackathon** (*Stop Procrastinating — Resolution 05: Build an agent that gets everyday tasks done for you*).

> **Core Principle:** *Don't just tell users what to do. Do the work you safely can, guide them through work that requires them, and verify the outcome.*

Built with **Python 3.12, Streamlit, Sarvam AI (`sarvamai 0.1.52`), Pydantic, Plotly, and SQLite**.

---

## The problem

People often know what they should do and still do not start: the task is vague, too big, or due too soon. DoneSprint is for students and early-career professionals in India who work in English and Indian languages.

Other productivity apps tell you what to do. DoneSprint helps you do it, handles the parts it safely can, and checks whether the result exists.

**Live app:** https://donesprint-sarvam.streamlit.app/ · **Demo video:** not recorded yet ([demo script](docs/DEMO_SCRIPT.md))

```mermaid
flowchart LR
  I[Text / voice / document] --> A[Analysis] --> P[Plan] --> H{Approval} --> T[Tools] --> V[Checks] --> R[Files] --> F[Focus sprint]
```

| Task analysis | Results |
| --- | --- |
| ![Analysis](docs/screenshots/analysis.png) | ![Results](docs/screenshots/results.png) |

*Screenshots show the real interface with scripted AI replies.*

## Known limitations

- File checks confirm structure and keywords, not the quality of the advice.
- Calendar files are downloads. Nothing is added to your calendar, and no email is sent.
- Voice clips are limited to 30 seconds.
- Supabase row-level security migrations are not in this repository ([details](docs/MILESTONE_25_IMPLEMENTATION_REPORT.md)).
- Set `APP_TIMEZONE` if you are not in `Asia/Kolkata`.

---

## Sarvam AI Multimodal Stack

| Capability | Model ID | API | Module |
| --- | --- | --- | --- |
| Reasoning, Analysis & Coaching | `sarvam-105b-conversations` | Chat Completions | `services/sarvam_client.py` |
| Speech-to-Text (Voice Input) | `saaras:v4` | Speech to Text REST (≤ 30s) | `services/speech_service.py` |
| Text-to-Speech (Voice Assistant) | `bulbul:v4-flash` | Text to Speech REST (≤ 2,500 chars) | `services/voice_service.py` |
| Conversational & Code-Mixed Translation | `mayura:v1` | Translate REST (11 langs, ≤ 1,000 chars) | `services/translation_service.py` |
| Formal All-India Translation | `sarvam-translate:v1` | Translate REST (23 langs, ≤ 2,000 chars) | `services/translation_service.py` |
| Document AI (Parse & Extract) | `sarvam-vision-v1` | Document AI Async Jobs | `services/document_service.py` |
| Semantic Long-Term Memory | `embeddinggemma-2` | Token Factory `/v2/embeddings` (768-dim) | `services/embedding_service.py` |
| Typed Routing & Quality Decisions | `sarvam-prism` | Decisions API `/v2/systemone` | `services/decision_service.py` |

---

## Key Capabilities

1. **5-Question Execution Workspace (`Overview`)**
   - Unified landing workspace answering: **What am I trying to finish? Why am I stuck? What is DoneSprint doing? What needs my approval? What has actually been completed?**
   - Inline text, example chips, **Saaras v4 Voice** and **Sarvam Vision Document** toggles, persistent **Task Outcome Contracts** (`task_contracts` + `task_checklist_items`), staged **content-level preview approval**, inline artifact preview & downloads (`.md` + `.ics`), and an interactive **User Checklist Executor** with evidence notes.
2. **Multimodal Task Intake (Voice, Document & Text)**
   - **Saaras v4 Voice Input:** Record or upload short clips (≤ 30s) in Telugu, English, Hindi, and code-mixed speech with 5 output modes (`codemix`, `transcribe`, `translate`, `translit`, `verbatim`), auto language detection, and editable transcript review before submission.
   - **Sarvam Vision Document Intelligence:** Upload PDF, PNG, or JPEG documents (validated by MIME type + magic bytes), submit async Parse or Extract jobs, fetch ZIP/JSON results (`pages[].blocks[]` fallback), turn parsed content into an actionable brief + recommended tools, and require explicit confirmation before executing plans.
   - **Mayura & Sarvam Translate:** Translate task drafts, analyses, agent plan display prose, coach replies, and productivity insights across 22 Indian languages + English while preserving original text, numerals, dates, tool names, and execution JSON untouched.
3. **Controlled Multi-Step Execution Agent & Expanded Tool Registry**
   - **7 registered deliverable tools** in [`ToolRegistry`](services/tool_registry.py) (all Pydantic-validated, approval-gated, with real structural verifiers):
     1. `build_interview_package` (flagship tech + HR Q&A, answer guidance, time-boxed prep schedule, 15-min drill)
     2. `create_schedule_plan` (time-blocked Markdown schedule **+ downloadable RFC-5545 `.ics` calendar file**)
     3. `create_document` (structured notes, project plan, meeting summary, checklist, action plan)
     4. `create_action_guide` (resume refinement, career narratives, assignment outlines, reports, essays)
     5. `generate_interview_questions`
     6. `create_project_readme`
     7. `create_study_plan`
   - **3 bounded local execution tools** in [`services/workspace_tools.py`](services/workspace_tools.py): `ChecklistExecutorService` (dependency-enforced progress + evidence), `ProjectCompletionAssistant` (read-only authorized workspace scan + approval-gated write without silent overwrites), and `FileOrganizerService` (preview-first, zero delete, no overwrite, verified moves).
   - Hard honesty invariants: unverified outputs never become `verified_completed`; completed agent steps with open user steps report `requires_user_action`; upstream rejections propagate to dependent steps honestly.
4. **15-Minute Focus Sprint, Bulbul Voice Coach & Accountability**
   - Deterministic local wall-clock timer (`Start / Pause / Resume / End Early / Auto-complete`, **0 AI calls** on ticks), interactive checklist, required completion reflection, live context-aware accountability coach, and **Manual Sprints (0 AI credits)**.
   - **Bulbul v4 Flash Voice Assistant:** On-demand `🔊 Listen` playback and download with SHA-256 disk caching (`data/tts_cache/`) across 11 languages.
5. **Persistent SQLite Memory & EmbeddingGemma 2 Semantic Search**
   - Normalized SQLite schema (**19 tables**, WAL mode) tracking outcome contracts, checklist items, analyses, sprints, coach messages, multi-step agent plans, approvals, execution logs, voice interactions, translation logs, document uploads/extractions, semantic memories, AI decision logs, settings, and API usage telemetry.
   - **EmbeddingGemma 2 (768-dim):** Incremental indexing with mandatory prefixes (`"title: none | text: "` and `"task: search result | query: "`), SHA-256 dedup, cosine similarity search, and graceful deterministic fallback.
6. **Productivity Intelligence & Usage Telemetry**
   - Real Python/SQLite analytics (completed vs. abandoned, planned vs. actual duration chart, blocker & source success rates, agent verification rates) and grounded AI summaries, plus API call counts, token usage, latency, and estimated INR cost (**scoped strictly to `sarvam-105b` chat tokens**).

---

## Project Structure

```text
DoneSprint/
├── app.py                              # Streamlit entrypoint
├── app/
│   ├── __init__.py
│   ├── auth_ui.py                      # Supabase Auth gate & automatic token refresh
│   ├── workspace_ui.py                 # 5-Question Execution Workspace & artifact downloads
│   ├── ui.py                           # Task Analysis, Action Center, Sprint, History, Insights, Settings
│   ├── navigation.py                   # Dark SaaS sidebar, active sprint badge, Sign Out
│   └── state.py                        # User-scoped session state & account-switch cleanup
├── services/
│   ├── __init__.py
│   ├── auth_service.py                 # Supabase GoTrue REST auth & ContextVar identity
│   ├── models.py                       # Shared Pydantic schemas & TaskOutcomeContract
│   ├── sarvam_client.py                # Single reusable Sarvam SDK & Token Factory gateway
│   ├── speech_service.py               # Saaras v4 STT (<= 30s REST, 5 modes)
│   ├── voice_service.py                # Bulbul v4 Flash TTS (11 langs, per-user cached)
│   ├── translation_service.py          # Mayura & Sarvam Translate (23 langs, chunked)
│   ├── document_service.py             # Sarvam Vision Doc AI (async Parse/Extract + brief)
│   ├── embedding_service.py            # EmbeddingGemma 2 semantic memory (768-dim)
│   ├── decision_service.py             # Sarvam Prism typed Decisions API (advisory only)
│   ├── task_analyzer.py                # Memory-aware task understanding & analysis
│   ├── procrastination_detector.py     # 8-category blocker engine & playbook
│   ├── action_engine.py                # 7 safe deliverable tools, ICS export & per-user storage
│   ├── tool_registry.py                # Central allowlist registry & hardened verifiers
│   ├── workspace_tools.py              # Checklist Executor, Project Assistant & Safe File Organizer
│   ├── agent_orchestrator.py           # Multi-step DAG planner, staged previews, contracts, audit
│   ├── focus_sprint.py                 # Sprint planner + deterministic local timer
│   ├── accountability_coach.py         # Live-context sprint coach with pacing alerts
│   ├── history_service.py              # Scoped CRUD, contracts, logs & hybrid retrieval
│   └── insights_service.py             # Real analytics + grounded AI synthesis
├── database/
│   ├── __init__.py
│   ├── db.py                           # User-scoped DB router (Supabase PostgREST or SQLite fallback)
│   ├── supabase_backend.py             # JWT-authenticated Supabase PostgREST + private Storage client
│   └── schema.sql                      # 19 user-owned tables & indexes (SQLite + Supabase RLS parity)
├── prompts/                            # Externalized prompt templates (.txt)
├── assets/styles/theme.css             # Dark SaaS stylesheet
├── generated/                          # User-scoped approved Markdown & .ics outputs (gitignored)
├── tests/                              # Automated pytest suite (0 API credits)
├── docs/
│   ├── architecture.md
│   └── development_progress.md
├── .streamlit/config.toml              # Dark theme config (XSRF enabled)
├── .devcontainer/devcontainer.json     # Python 3.12 devcontainer
├── .env.example                        # Safe model & credential template
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quick Start (Local Setup)

```bash
cd DoneSprint
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # Add SARVAM_API_KEY + SUPABASE_URL + SUPABASE_PUBLISHABLE_KEY (or set DONESPRINT_ALLOW_LOCAL_DEV=true)
pytest -v                   # Mocked suite + isolation tests, 0 API credits
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Deployment (Streamlit Community Cloud)

1. Push `main` to GitHub (`allurikowsik-hub/DoneSprint-Sarvam`). Ensure `.env`, `data/`, and `generated/*` remain ignored.
2. On [share.streamlit.io](https://share.streamlit.io), select:
   - **Repository:** `allurikowsik-hub/DoneSprint-Sarvam`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Python version:** `3.12`
3. Under **Advanced settings → Secrets**, add your single `SARVAM_API_KEY` plus public Supabase client configuration (`SUPABASE_URL` and `SUPABASE_PUBLISHABLE_KEY` — **never** add `service_role` keys):
   ```toml
   SARVAM_API_KEY = "your_actual_sarvam_api_key"
   SUPABASE_URL = "https://your-project-ref.supabase.co"
   SUPABASE_PUBLISHABLE_KEY = "your_supabase_publishable_key"
   SARVAM_MODEL = "sarvam-105b-conversations"
   SARVAM_SPEECH_MODEL = "saaras:v4"
   SARVAM_TTS_MODEL = "bulbul:v4-flash"
   SARVAM_TRANSLATION_MODEL = "mayura:v1"
   SARVAM_FORMAL_TRANSLATION_MODEL = "sarvam-translate:v1"
   SARVAM_VISION_MODEL = "sarvam-vision-v1"
   SARVAM_EMBEDDING_MODEL = "embeddinggemma-2"
   SARVAM_DECISION_MODEL = "sarvam-prism"
   ```
4. Click **Deploy**. User accounts, execution history, task contracts, semantic memories, and generated artifacts persist per authenticated user via Supabase Postgres (enforced with Row-Level Security) and private Supabase Storage (`donesprint-artifacts`).

---

## Verification Snapshot

- **Automated tests:** `159 passed` (`pytest -v`, mocked, 0 API credits, `39.01s`) — covers Milestone 24 performance, init-once DB, HTTP pooling, request-scoped cache isolation & N+1 elimination (`tests/test_performance.py`), Milestone 23 modern inline composer, auth-gate cleanup & UI technical abstraction (`tests/test_ui_polish.py`), Milestone 22 strict 7-stage sequential workflow enforcement & invalidation rules (`tests/test_workflow_enforcement.py`), contracts, content-level approvals, all 10 central `ToolRegistry` tools (`7` deliverable + `3` workspace tools: Project Audit, Safe File Organizer, Checklist Executor) and their verifiers, 3-category `TaskRouter` routing & refusal boundaries, `.ics` export, flagship E2E interview demo, multi-user DB/RLS/file/session isolation & Cloud workspace sandboxing, Token Factory HTTP error body diagnostics, and all multimodal service validations.
- **Milestone 22 (Sequential Workflow Enforcement):** Complete — enforces `1. Task Intake` → `2. Task Analysis` (explicit `"Confirm Task Analysis"` gate) → `3. AI Action Center` → `4. Approval` → `5. Execution & Verification` → `6. Focus Sprint` → `7. History` across sidebar, direct renderers, voice/document intake, and input-edit invalidation ([docs/MILESTONE_22_WORKFLOW_ENFORCEMENT.md](docs/MILESTONE_22_WORKFLOW_ENFORCEMENT.md)).
- **Milestone 23 (User-Friendly UI & Inline Composer):** Complete — replaces toggle/dropdown voice and document drawers with a unified rounded inline composer, hides internal IDs/filenames/model names/raw exceptions behind friendly labels and deliverable cards, and moves diagnostics under opt-in Settings ([docs/MILESTONE_23_UI_POLISH.md](docs/MILESTONE_23_UI_POLISH.md)).
- **Milestone 24 (Performance Optimization):** Complete locally (pending push/deploy) — init-once SQLite + thread-local connection reuse, zero SQLite init in Supabase mode, pooled keep-alive `httpx.Client` (no default auth headers), per-rerun user-scoped workflow cache, batched settings/history/plan queries (eliminating N+1), and lazy chart/page imports; warm local `AppTest` navigation sped up **1.6×–5.7×** with `init_schema` reduced from 13–40 → **0** per warm render ([docs/MILESTONE_24_PERFORMANCE_BASELINE.md](docs/MILESTONE_24_PERFORMANCE_BASELINE.md), [docs/MILESTONE_24_PERFORMANCE_REPORT.md](docs/MILESTONE_24_PERFORMANCE_REPORT.md)).
- **Multi-user privacy & RLS (Supabase Cloud):** 19 tables in Postgres with `ENABLE + FORCE ROW LEVEL SECURITY` scoped to `(SELECT auth.uid()) = user_id`, private bucket `donesprint-artifacts` scoped by `(storage.foldername(name))[1] = (SELECT auth.uid()::text)`, and `anon` REST queries confirmed blocked with HTTP `401` (`0` Supabase security advisor lints).
- **Verified locally with live API calls:** `sarvam-105b-conversations` (`task_analysis`, `sprint_plan`, `accountability_coach`, `action_generate_interview_questions`) and `saaras:v4` (`speech_to_text`, 5/5 ok in local DB).
- **Verified on mocked tests (live Cloud re-verification recommended):** `bulbul:v4-flash`, `mayura:v1`, `sarvam-translate:v1` (not yet end-to-end verified across all 23 languages), `embeddinggemma-2`, `sarvam-prism`, and `sarvam-vision-v1` (Parse job confirmed completed on Cloud prior to `df98b82` ZIP/blocks fix; re-test full Parse → Understand → Plan flow on Cloud after deploy).
- **Not implemented / excluded:** Sarvam Dictate, Voice Agents, Content Studio, and Cowork (no verified public SDK workflow in `sarvamai 0.1.52`).

---

## 3-Minute Hackathon Demo Workflow

1. **Stage 1 → Stage 2 (0:00–0:40):** On `1. Task Intake`, click *"I have an interview tomorrow, but I haven't started preparing."* (or dictate via **Saaras v4**) and hit **`Submit Task & Continue to Analysis →`**. Review the blocker diagnosis on `2. Task Analysis` and click **`Confirm Task Analysis`** to unlock the Action Center.
2. **Stage 3 → Stage 5 Plan, Approval & Execution (0:40–1:40):** In `3. AI Action Center`, generate the plan, review **`4. Approval`** step inputs, approve the actions, and run **`▶ Execute & Verify`** to generate **both `.md` and downloadable `.ics`** with verified checks.
3. **Honest Accountability & Checklist (1:40–2:15):** Point out status is honestly **`REQUIRES YOUR ACTION`** until user practice steps finish; mark each step done with evidence notes → status flips to **`VERIFIED COMPLETED`**, then run **`⚡ Advisory Outcome Check (Prism)`**.
4. **Stage 6–7 Focus Sprint, History & Insights (2:15–3:00):** Launch the unlocked 15-minute **Focus Sprint** local timer + live coach, review/resume tasks in **History**, search semantic memory (**EmbeddingGemma 2**), and inspect **Settings** scoped telemetry.

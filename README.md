# DoneSprint 2.0

**Stop planning. Start finishing.**

DoneSprint is a multimodal AI execution agent built for the **Sarvam AI Hackathon** (*Stop Procrastinating — Resolution 05: Build an agent that gets everyday tasks done for you*).

> **Core Principle:** *Don't just tell users what to do. Do the work you safely can, guide them through work that requires them, and verify the outcome.*

Built with **Python 3.12, Streamlit, Sarvam AI (`sarvamai 0.1.52`), Pydantic, Plotly, and SQLite**.

---

## Sarvam AI Multimodal Stack

| Capability | Model ID | API | Module |
| --- | --- | --- | --- |
| Reasoning, Analysis & Coaching | `sarvam-105b-conversations` | Chat Completions | `services/sarvam_client.py` |
| Speech-to-Text (Voice Input) | `saaras:v4` | Speech to Text REST (≤ 30s) | `services/speech_service.py` |
| Text-to-Speech (Voice Assistant) | `bulbul:v4-flash` | Text to Speech REST (≤ 2,500 chars) | `services/voice_service.py` |
| Conversational & Code-Mixed Translation | `mayura:v1` | Translate REST (11 langs, ≤ 1,000 chars) | `services/translation_service.py` |
| Formal All-India Translation | `sarvam-translate:v1` | Translate REST (23 langs, ≤ 2,000 chars) | `services/translation_service.py` |
| Document AI (Parse & Extract) | `sarvam-vision` | Document AI Async Jobs | `services/document_service.py` |
| Semantic Long-Term Memory | `embeddinggemma-2` | Token Factory `/v2/embeddings` (768-dim) | `services/embedding_service.py` |
| Typed Routing & Quality Decisions | `sarvam-prism` | Decisions API `/v2/systemone` | `services/decision_service.py` |

---

## Key Capabilities

1. **Multimodal Task Intake (Voice, Document & Text)**
   - **Saaras v4 Voice Input (Milestone 10):** Record or upload short clips (≤ 30s) in Telugu, English, Hindi, and code-mixed speech with 5 output modes (`codemix`, `transcribe`, `translate`, `translit`, `verbatim`), auto language detection, and editable transcript review before submission.
   - **Sarvam Vision Document Intelligence (Milestone 13):** Upload PDF, PNG, or JPEG documents (validated by MIME type + magic bytes), submit async Parse or Extract jobs, poll with bounded timeouts, inspect extracted text/JSON, and explicitly confirm derived task prompts before acting.
   - **Mayura & Sarvam Translate (Milestone 12):** Translate task drafts, analyses, agent plan display prose, coach replies, and productivity insights across 22 Indian languages + English while preserving original text, numerals, dates, tool names, and execution JSON untouched.
2. **AI Task Understanding, Procrastination Engine & Prism Triage**
   - Diagnoses friction across 8 canonical blocker categories (*Lack of clarity, Overwhelming task, Distraction, Fear of failure, Low motivation, Poor time management, Resource gap, Unknown or other*) with a `< 3 min` first action and measurable success criteria.
   - **Sarvam Prism Triage (Milestone 15):** Calibrated typed decisions (`noul`, `choice`, `score`) for task category, tool routing, modality, ambiguity, risk, and clarification need — strictly advisory, never bypassing explicit user approvals.
3. **Controlled Multi-Step Execution Agent (Milestones 5 & 8)**
   - Central allowlist [`ToolRegistry`](services/tool_registry.py) (`generate_interview_questions`, `create_project_readme`, `create_study_plan`) with Kahn's DAG topological sort, explicit approval gates, SHA-256 duplicate-execution protection, bounded transient retries, hardened structural verification, and Prism plan quality/risk scoring.
4. **15-Minute Focus Sprint, Bulbul Voice Coach & Accountability**
   - Deterministic local wall-clock timer (`Start / Pause / Resume / End Early / Auto-complete`, **0 AI calls** on ticks), interactive checklist, required completion reflection, live context-aware accountability coach, and **Manual Sprints (0 AI credits)**.
   - **Bulbul v4 Flash Voice Assistant (Milestone 11):** On-demand `🔊 Listen` playback and download with SHA-256 disk caching (`data/tts_cache/`) for Task Analysis summaries, Agent Plans, Sprint Progress Reminders, Coach Replies, Completion Summaries, and Settings Voice Previews across 11 languages.
5. **Persistent SQLite Memory & EmbeddingGemma 2 Semantic Search (Milestones 6 & 14)**
   - Normalized SQLite schema (**17 tables**, WAL mode) tracking analyses, sprints, coach messages, multi-step agent plans, approvals, execution logs, voice interactions, translation logs, document uploads/extractions, semantic memories, AI decision logs, settings, and API usage telemetry.
   - **EmbeddingGemma 2 (768-dim):** Batch incremental indexing with mandatory prefixes (`"title: none | text: "` and `"task: search result | query: "`), dedup via SHA-256 `content_hash`, cosine similarity search inside Sprint History, and hybrid memory injection with graceful deterministic fallback.
6. **Productivity Intelligence & Usage Telemetry (Milestone 7)**
   - Real Python/SQLite analytics (completed vs. abandoned, planned vs. actual duration chart, blocker & source success rates, agent verification rates) and grounded AI summaries, plus API call counts, token usage, latency, and estimated INR cost.

---

## Project Structure

```text
DoneSprint/
├── app.py                              # Streamlit entrypoint
├── app/
│   ├── __init__.py
│   ├── ui.py                           # 7 workspace views & multimodal UI controls
│   ├── navigation.py                   # Dark SaaS sidebar, active sprint badge, API status
│   └── state.py                        # Centralized session state & safe routing
├── services/
│   ├── __init__.py
│   ├── models.py                       # Shared Pydantic schemas & blocker normalization
│   ├── sarvam_client.py                # Single reusable Sarvam SDK & Token Factory gateway
│   ├── speech_service.py               # M10: Saaras v4 STT (<= 30s REST, 5 modes)
│   ├── voice_service.py                # M11: Bulbul v4 Flash TTS (11 langs, cached)
│   ├── translation_service.py          # M12: Mayura & Sarvam Translate (23 langs, chunked)
│   ├── document_service.py             # M13: Sarvam Vision Doc AI (async Parse/Extract)
│   ├── embedding_service.py            # M14: EmbeddingGemma 2 semantic memory (768-dim)
│   ├── decision_service.py             # M15: Sarvam Prism typed Decisions API
│   ├── task_analyzer.py                # Memory-aware task understanding & analysis
│   ├── procrastination_detector.py     # 8-category blocker engine & playbook
│   ├── action_engine.py                # Safe deliverable generation & approval-gated save
│   ├── tool_registry.py                # Central allowlist registry & hardened verifiers
│   ├── agent_orchestrator.py           # Multi-step planner, DAG sort, retry, dedup, audit
│   ├── focus_sprint.py                 # Sprint planner + deterministic local timer
│   ├── accountability_coach.py         # Live-context sprint coach with pacing alerts
│   ├── history_service.py              # Persistent SQLite CRUD, logs & hybrid retrieval
│   └── insights_service.py             # Real analytics + grounded AI synthesis
├── database/
│   ├── __init__.py
│   ├── db.py                           # SQLite WAL abstraction + estimated cost summary
│   └── schema.sql                      # 17 normalized tables & indexes
├── prompts/                            # Externalized prompt templates (.txt)
├── assets/styles/theme.css             # Dark SaaS stylesheet
├── generated/                          # Approved local Markdown outputs (gitignored)
├── tests/                              # 82 automated pytest tests (0 API credits)
├── docs/
│   ├── architecture.md
│   └── development_progress.md
├── .streamlit/config.toml              # Dark theme config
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
cp .env.example .env        # Add your SARVAM_API_KEY inside .env
pytest -v                   # 82 tests, 0 API credits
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
3. Under **Advanced settings → Secrets**, add your key and optional model overrides:
   ```toml
   SARVAM_API_KEY = "your_actual_sarvam_api_key"
   SARVAM_MODEL = "sarvam-105b-conversations"
   SARVAM_SPEECH_MODEL = "saaras:v4"
   SARVAM_TTS_MODEL = "bulbul:v4-flash"
   SARVAM_TRANSLATION_MODEL = "mayura:v1"
   SARVAM_FORMAL_TRANSLATION_MODEL = "sarvam-translate:v1"
   SARVAM_VISION_MODEL = "sarvam-vision-v1"
   SARVAM_EMBEDDING_MODEL = "embeddinggemma-2"
   SARVAM_DECISION_MODEL = "sarvam-prism"
   ```
4. Click **Deploy**. *(Note: SQLite and `data/` caches on Streamlit Community Cloud are ephemeral across container sleeps/redeploys; swap `database/db.py` to Postgres/Supabase for permanent multi-device persistence.)*

---

## DoneSprint 2.0 Verification Snapshot

- **Automated tests:** `82 passed` (`pytest -v`, 0 API credits).
- **Live Sarvam API checks:** Verified `sarvam-105b-conversations`, `saaras:v4`, `bulbul:v4-flash`, `mayura:v1`, `sarvam-translate:v1`, `embeddinggemma-2`, and `sarvam-prism` end-to-end.
- **Note on `sarvam-vision` Doc AI:** Validated via mocked tests; `/doc-ai/v1/*` requires `api-subscription-key`, so run live PDF/PNG/JPEG tests locally or on Streamlit Community Cloud with your real `SARVAM_API_KEY`.

---

## 3-Minute Hackathon Demo Workflow

1. **Overview (0:00–0:20):** Highlight *"Stop planning. Start finishing."*, honest real KPIs, and **`Sarvam AI Ready`** status.
2. **Voice + Prism Triage + Task Analysis (0:20–1:00):** Speak a Telugu-English code-mixed task via **Saaras v4**, edit/confirm the transcript, click **`⚡ Triage (Prism)`** to show calibrated category/tool/clarification probabilities, then run **Analyze Task** and click **`🔊 Listen to Summary`** (**Bulbul v4 Flash**).
3. **Multilingual Agent Plan (1:00–1:45):** In **AI Action Center → Multi-Step Agent Plan**, create a plan, score it with **`⚡ Score Plan Quality & Risk (Prism)`**, optionally translate display prose (showing tool names & JSON args stay untouched), explicitly approve steps, click **`▶ Execute & Verify`**, and inspect verification checks.
4. **15-Minute Focus Sprint + Live Coach (1:45–2:25):** Start the local timer, check off a step (0 AI calls), message the **Accountability Coach**, play back **`🔊 Hear Coach Reply`**, and finish with **Reflect & Save**.
5. **Semantic Memory & Insights (2:25–3:00):** Open **Sprint History → Semantic Long-Term Memory**, click **Index / Sync Memory**, search past tasks by meaning (**EmbeddingGemma 2**), then show **Productivity Insights** and **Settings** audit logs + usage telemetry.

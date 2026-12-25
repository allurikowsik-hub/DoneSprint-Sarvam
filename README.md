# DoneSprint

**Stop planning. Start finishing.**

DoneSprint is an AI-powered execution agent built for the **Sarvam AI Hackathon** (*Stop Procrastinating — Resolution 05: Build an agent that gets everyday tasks done for you*).

> **Core Principle:** *Don't just tell users what to do. Do the work you safely can, guide them through work that requires them, and verify the outcome.*

Built with **Python 3.12, Streamlit, Sarvam AI (`sarvam-105b-conversations`), Pydantic, Plotly, and SQLite**.

---

## Key Capabilities

1. **AI Task Understanding & Procrastination Engine** — Analyzes unfinished tasks in natural language, identifies the likely friction across 8 canonical blocker categories (*Lack of clarity, Overwhelming task, Distraction, Fear of failure, Low motivation, Poor time management, Resource gap, Unknown or other*), incorporates relevant past execution memory, and returns a `< 3 min` first action + measurable success criteria in a single credit-efficient Sarvam call.
2. **Controlled Multi-Step Execution Agent (Milestones 5 & 8)** — Decomposes goals into validated 1–3 step execution plans using the central [`ToolRegistry`](services/tool_registry.py) (`generate_interview_questions`, `create_project_readme`, `create_study_plan`):
   - **Dependency DAG validation:** Topological ordering via Kahn's algorithm rejects duplicates, unknown dependencies, self-references, and cycles.
   - **Strict approval gate:** Side-effect steps never execute until explicitly approved; individual approve/reject, approve-all, retry, and cancel controls are built in.
   - **Reliability guards:** SHA-256 duplicate-execution prevention, bounded single retry on transient errors only (never retrying auth/config/schema errors), and honest incomplete-step reporting.
   - **Hardened output verification:** Checks file presence, length, Markdown headings, balanced code fences, absence of placeholder stubs (`TODO`/`TBD`), no secret leaks, topic/project/subject alignment, and no unsafe shell snippets.
3. **15-Minute Focus Sprint & Live Accountability Coach** — Pure-local, wall-clock countdown timer (`Start / Pause / Resume / End Early / Auto-complete at 00:00`, **0 AI calls** on ticks), interactive checklist, distraction-control rule, required completion reflection, and a live context-aware coach aware of checked/remaining steps, elapsed vs. planned time, `<= 5 min` pacing alerts, and relevant past sprint memory. Supports **Manual Sprints (0 AI credits)**.
4. **Persistent Memory & Execution Audit Logs (Milestone 6)** — Normalized SQLite storage (11 tables, WAL mode) persisting task analyses, sprints, coach transcripts, approved deliverables, multi-step `agent_plans`, `agent_plan_steps`, explicit `agent_approvals`, and structured `agent_execution_logs`. Relevant past outcomes are retrieved deterministically (0 AI credits) to guide new tasks and plans.
5. **Productivity Intelligence (Milestone 7)** — Real Python/SQLite analytics tracking completed vs. partial vs. interrupted vs. stale abandoned tasks, planned vs. actual focus duration (grouped Plotly bar chart), success rates by blocker and source (`AI` vs. `MANUAL`), multi-step agent verification rates, and optional on-click AI summaries strictly grounded in computed metrics.
6. **Settings & Credit Telemetry** — Tracks Sarvam AI call counts, tokens, failures, average latency, and estimated INR cost (`est.`) based on published Sarvam-105B rates.

---

## Project Structure

```text
DoneSprint/
├── app.py                              # Streamlit entrypoint
├── app/
│   ├── __init__.py
│   ├── ui.py                           # 7 workspace views & reusable components
│   ├── navigation.py                   # Dark SaaS sidebar, active sprint badge, API status
│   └── state.py                        # Centralized session state & safe routing
├── services/
│   ├── __init__.py
│   ├── models.py                       # Shared Pydantic schemas & blocker normalization
│   ├── sarvam_client.py                # Single reusable Sarvam AI client (env + st.secrets)
│   ├── task_analyzer.py                # Memory-aware task understanding & analysis
│   ├── procrastination_detector.py     # 8-category blocker engine & playbook
│   ├── action_engine.py                # Safe deliverable generation & approval-gated save
│   ├── tool_registry.py                # Central allowlist registry & hardened verifiers
│   ├── agent_orchestrator.py           # Multi-step planner, DAG sort, retry, dedup, audit
│   ├── focus_sprint.py                 # Sprint planner + deterministic local timer
│   ├── accountability_coach.py         # Live-context sprint coach with pacing alerts
│   ├── history_service.py              # Persistent SQLite CRUD, logs & context retrieval
│   └── insights_service.py             # Real analytics + grounded AI synthesis
├── database/
│   ├── __init__.py
│   ├── db.py                           # SQLite WAL abstraction + estimated cost summary
│   └── schema.sql                      # 11 normalized tables & indexes
├── prompts/                            # External prompt templates (.txt)
│   ├── system_prompt.txt
│   ├── task_analysis.txt
│   ├── procrastination_detection.txt
│   ├── action_engine.txt
│   ├── agent_planner.txt
│   ├── sprint_coach.txt
│   ├── accountability_coach.txt
│   └── productivity_insights.txt
├── assets/
│   ├── images/
│   ├── icons/
│   └── styles/theme.css                # Dark SaaS stylesheet
├── generated/                          # Approved local Markdown outputs
├── tests/                              # 44 automated pytest tests (0 API credits)
│   ├── __init__.py
│   ├── test_task_analyzer.py
│   ├── test_procrastination_detector.py
│   ├── test_action_engine.py
│   ├── test_tool_registry.py
│   ├── test_agent_orchestrator.py
│   ├── test_memory_and_agent_persistence.py
│   ├── test_focus_sprint.py
│   ├── test_history_service.py
│   ├── test_insights_service.py
│   ├── test_reliability_and_accountability.py
│   ├── test_database.py
│   └── test_sarvam_client.py
├── docs/
│   ├── architecture.md
│   └── development_progress.md
├── .streamlit/config.toml              # Dark theme config
├── .env.example                        # Safe credential template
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
pytest -v                   # 44 tests, 0 API credits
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
3. Under **Advanced settings → Secrets**, paste:
   ```toml
   SARVAM_API_KEY = "your_actual_sarvam_api_key"
   SARVAM_MODEL = "sarvam-105b-conversations"
   ```
4. Click **Deploy**. *(Note: SQLite storage on Streamlit Community Cloud resets when the container sleeps/redeploys; swap `database/db.py` to Postgres/Supabase for permanent multi-device cloud persistence.)*

---

## 3-Minute Hackathon Demo Workflow

1. **Overview (0:00–0:25):** Highlight the tagline (*"Stop planning. Start finishing."*), honest real KPIs, and green **`Sarvam AI Ready`** status badge.
2. **Task Analysis (0:25–0:55):** Enter *"I need to prepare for a Python interview tomorrow and keep putting it off."* Run **Analyze Task with Sarvam AI**. Show the blocker badge (`Overwhelming task`), matched intervention, and `< 3 min` first action.
3. **Multi-Step Agent Plan (0:55–1:40):** Open **AI Action Center → Multi-Step Agent Plan**. Enter *"Prepare me for a Python backend interview with a 3-day study plan"*. Generate the plan, show topological dependency ordering (`step_1 → step_2`), approve steps explicitly, click **`▶ Execute & Verify`**, and expand the **Verification** checks + **Approval Audit Log** + **Structured Execution Log**.
4. **15-Minute Focus Sprint + Live Coach (1:40–2:30):** Launch a Focus Sprint, start the local countdown timer, check off step 1 (progress updates locally with 0 AI calls), click **`I'm stuck`** in the live **Accountability Coach**, and show the context-aware response referencing completed/remaining steps and pacing time. Finish with **Reflect & Save**.
5. **Insights & Settings (2:30–3:00):** Open **Sprint History** and **Productivity Insights** (planned vs. actual time chart, completed vs. abandoned, blocker success rates), then show **Settings** with real API token totals and estimated INR cost.

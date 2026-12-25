# DoneSprint

**Stop planning. Start finishing.**

DoneSprint is an AI-powered productivity and accountability platform built with **Python 3.12, Streamlit, Sarvam AI (`sarvam-105b-conversations`), Pydantic, Plotly, and SQLite**. Instead of being another to-do list or generic chatbot, DoneSprint diagnoses *why* a user is procrastinating, drafts actionable starter deliverables (with explicit approval before saving), runs a deterministic 15-minute Focus Sprint with a live context-aware accountability coach, and tracks real execution history.

---

## Key Features

1. **AI Task Understanding & Analysis** — Enter any task in natural language to get a structured summary, complexity rating, missing details, ordered action steps, a `< 3 min` first micro-action, realistic time estimate, and measurable success criteria.
2. **Procrastination Detection Engine** — Classifies likely friction across 8 canonical categories (*Lack of clarity, Overwhelming task, Distraction, Fear of failure, Low motivation, Poor time management, Resource gap, Unknown or other*) with confidence scores and practical interventions.
3. **AI Action Execution Center** — Controlled, extensible tool registry using Pydantic-validated schemas supporting:
   - `generate_interview_questions` — Role-specific mock interview sheet with strong-answer hints.
   - `create_project_readme` — Clean, honest project `README.md` generator.
   - `create_study_plan` — Personalized day-by-day study schedule with active-recall checkpoints.
   - **Human-in-the-loop approval gate:** Nothing is written to disk until the user reviews, optionally edits, confirms approval, and saves. Unknown/unsafe tool names are rejected; filenames are sanitized to prevent path traversal outside `generated/`.
4. **15-Minute Focus Sprint** — Realistic execution slices with a pure-local, wall-clock countdown timer (`Start / Pause / Resume / End Early / Auto-complete at 00:00`), interactive checklist, dynamic progress bar, distraction-control rule, and required completion reflection (never auto-marks a task complete). Supports both **AI Sprint Plans** and **Manual Sprints (0 AI credits)**.
5. **Interactive AI Accountability Coach** — Dedicated live chat inside the active sprint that automatically receives the original task, objective, completed steps, remaining steps, exact time remaining, and windowed recent chat history.
6. **Sprint History & Progress Tracking** — Persistent SQLite storage with honest KPI totals, daily focus chart, outcome breakdown, filterable expandable records (including checklist steps & coach transcript), and CSV export.
7. **Personalized Productivity Insights** — Real metrics computed from SQLite (common blockers, interruption reasons, consistency trend, best UTC time window when 4+ sprints exist). Explicitly reports insufficient history when fewer than 3 sprints are saved. Includes optional on-click AI insights grounded strictly in aggregated metrics.
8. **API Usage & Settings** — Track local Sarvam AI calls, token usage, failures, and latency to protect your hackathon credit budget (~1,000 credits).

---

## Architecture

```text
DoneSprint/
├── app.py                          # Main Streamlit entrypoint
├── app/
│   ├── __init__.py
│   ├── ui.py                       # 7 workspace views & reusable components
│   ├── navigation.py               # Dark SaaS sidebar, active sprint badge, API status
│   └── state.py                    # Centralized session state & safe routing
├── services/
│   ├── __init__.py
│   ├── models.py                   # Shared Pydantic schemas & canonical blocker mapping
│   ├── sarvam_client.py            # Single reusable Sarvam AI SDK client wrapper
│   ├── task_analyzer.py            # Feature 1: Task understanding + combined analysis
│   ├── procrastination_detector.py # Feature 2: 8-category blocker detection & playbook
│   ├── action_engine.py            # Feature 3: Safe extensible action registry
│   ├── focus_sprint.py             # Feature 4: Sprint planner + pure-local timer engine
│   ├── accountability_coach.py     # Feature 5: Live-context sprint coach
│   ├── history_service.py          # Feature 6: Persistent SQLite CRUD & real stats
│   └── insights_service.py         # Feature 7: Data-grounded analytics + AI synthesis
├── database/
│   ├── __init__.py
│   ├── db.py                       # Connection/WAL wrapper, settings, usage telemetry
│   └── schema.sql                  # Normalized SQLite schema
├── prompts/
│   ├── system_prompt.txt
│   ├── task_analysis.txt
│   ├── procrastination_detection.txt
│   ├── action_engine.txt
│   ├── sprint_coach.txt
│   ├── accountability_coach.txt
│   └── productivity_insights.txt
├── assets/
│   ├── images/
│   ├── icons/
│   └── styles/theme.css            # Extracted dark SaaS stylesheet
├── generated/                      # Approved local action outputs (.md)
├── tests/                          # Automated pytest suite (0 API credits)
│   ├── __init__.py
│   ├── test_task_analyzer.py
│   ├── test_procrastination_detector.py
│   ├── test_action_engine.py
│   ├── test_focus_sprint.py
│   ├── test_history_service.py
│   ├── test_database.py
│   └── test_sarvam_client.py
├── docs/
│   ├── architecture.md
│   └── development_progress.md
├── .streamlit/config.toml          # Dark theme config
├── .env.example                    # Safe environment variable template
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quick Start (Local Setup)

### 1. Create virtual environment & install dependencies

```bash
cd DoneSprint
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Sarvam AI credentials

Copy `.env.example` to `.env` and add your Sarvam AI API key:

```bash
cp .env.example .env
```

Edit `.env`:

```env
SARVAM_API_KEY=your_actual_sarvam_api_key
SARVAM_MODEL=sarvam-105b-conversations
```

> **Security note:** `.env`, `data/`, and `generated/*` are excluded in `.gitignore`. API keys are never exposed in the frontend, SQLite, or logs.

### 3. Run the automated test suite (uses 0 AI credits)

```bash
pytest -v
```

### 4. Launch DoneSprint

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## API Credit Efficiency Strategy

- **0 AI calls** for timer ticks, start/pause/resume, checklist toggles, progress percentages, navigation, history filtering, and local insight charts.
- **Combined 1-call Task Analysis** merges task breakdown and procrastination blocker classification into a single structured JSON call.
- **Windowed Accountability Coach history** caps prompt context to the last 10 messages plus the compact live sprint snapshot.
- **Explicit `max_tokens` limits** on every V2 Chat Completions request prevent runaway generation.
- **Local telemetry** in *Settings → API Credit Usage Log* shows exact call and token totals.

---

## Deployment (Streamlit Community Cloud)

1. Push this repository to GitHub (confirm `.env` is **not** committed).
2. Go to [share.streamlit.io](https://share.streamlit.io) and deploy `app.py`.
3. In **App Settings → Secrets**, add:
   ```toml
   SARVAM_API_KEY = "your_actual_sarvam_api_key"
   SARVAM_MODEL = "sarvam-105b-conversations"
   ```
4. Note: Streamlit Cloud's local filesystem is ephemeral on sleep/redeploy. For permanent multi-device storage, swap `database/db.py` to Postgres/Supabase (the database abstraction layer isolates all SQL queries).

---

## 3-Minute Hackathon Demo Script

1. **Overview** — Highlight the tagline (*"Stop planning. Start finishing."*), honest KPI row, and live API status badge.
2. **Task Analysis** — Paste: *"I need to prepare for a Python interview tomorrow and keep procrastinating."* Run **Analyze Task with Sarvam AI**. Show the detected blocker (`Overwhelming task` / `Lack of clarity`), matched intervention, and `< 3 min` first action.
3. **AI Action Center** — Click **Draft Deliverable: Generate Interview Questions**. Review the proposed Markdown, check the explicit approval box, save to `generated/`, and show the download button.
4. **Focus Sprint + Coach** — Convert the task into a 15-minute Focus Sprint. Start the live countdown timer, check off step 1, click **"I'm stuck"** in the Accountability Coach chat, and show how the coach references the exact completed step, remaining step, and remaining clock time.
5. **Finish & History** — Click **Finish & Reflect**, choose an honest outcome, save to SQLite, and open **Sprint History** and **Productivity Insights** to show real persisted charts.

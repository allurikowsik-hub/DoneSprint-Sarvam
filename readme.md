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

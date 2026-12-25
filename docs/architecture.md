# DoneSprint Architecture

DoneSprint separates presentation, business logic, AI orchestration, prompt engineering, static styling, persistence, and verification into strictly scoped layers.

## Layered Overview

```text
User Browser
    │
    ▼
app.py                      # Entrypoint, page config, route dispatch
    │
    ├── app/navigation.py   # Sidebar branding, live active-sprint badge, API status pill
    ├── app/state.py        # Centralized st.session_state lifecycle & safe routing
    └── app/ui.py           # 7 workspace views & reusable components (reads assets/styles/theme.css)
            │
            ▼
services/                   # Zero UI rendering code; one responsibility per module
    ├── models.py           # Shared Pydantic validation schemas & canonical blocker mapping
    ├── sarvam_client.py    # Single reusable Sarvam AI SDK client, JSON parser, usage logger
    ├── task_analyzer.py    # Feature 1: Task understanding + combined blocker diagnosis
    ├── procrastination_detector.py # Feature 2: 8-category blocker taxonomy & playbook
    ├── action_engine.py    # Feature 3: Safe extensible tool registry + approval gate
    ├── focus_sprint.py     # Feature 4: Sprint plan generator + deterministic local timer
    ├── accountability_coach.py # Feature 5: Live-context-aware sprint coaching
    ├── history_service.py  # Feature 6: Persistent sprint CRUD & real stats aggregation
    └── insights_service.py # Feature 7: Data-grounded analytics + optional AI synthesis
            │
            ├── prompts/    # Externalized system & feature prompt templates (.txt)
            ├── generated/  # Approved Markdown deliverables only (path-sanitized)
            └── database/   # SQLite persistence layer (swappable to Postgres/Supabase)
                    ├── db.py
                    └── schema.sql
```

## Key Design Decisions

1. **Single AI Gateway (`services/sarvam_client.py`)**  
   Every AI call flows through one reusable wrapper around `sarvamai.SarvamAI`. It enforces explicit `max_tokens`, strips markdown code fences before JSON decoding, validates responses against Pydantic models, logs token/latency telemetry locally, and converts SDK errors into safe messages without ever exposing `SARVAM_API_KEY`.

2. **Credit-Efficient Execution**  
   Timer ticks, pause/resume, checklist updates, progress calculations, navigation, history queries, and local analytics charts use **0 AI API calls**. Combined task analysis merges understanding and blocker detection into a single call, and the accountability coach caps conversation history to the latest 10 turns.

3. **Human-in-the-Loop Safety (`services/action_engine.py`)**  
   Only three explicitly registered Pydantic-validated actions are allowed. Unknown tool names are rejected, filenames are stripped of directory segments and restricted strictly inside `generated/`, and explicit user confirmation is required before persisting any output.

4. **Database Abstraction (`database/db.py`)**  
   All SQLite operations use WAL mode, foreign keys, and parameterized queries inside `database/db.py`. UI code never issues raw SQL directly, making migration to Postgres or Supabase straightforward later.

5. **Externalized Styling & Prompts**  
   Dark SaaS CSS resides in `assets/styles/theme.css`, and every LLM prompt resides in `prompts/*.txt`. Both can be refined without touching business logic.

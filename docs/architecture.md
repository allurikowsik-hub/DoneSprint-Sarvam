# DoneSprint Architecture

**Hackathon Track:** Stop Procrastinating — Resolution 05: *Build an agent that gets everyday tasks done for you.*

DoneSprint separates presentation, business logic, multi-step AI orchestration, prompt engineering, static styling, persistent memory, and verification into strictly scoped layers.

## Layered Overview

```text
User Browser
    │
    ▼
app.py                              # Entrypoint, page config, route dispatch
    │
    ├── app/navigation.py           # Sidebar branding, live active-sprint badge, API status pill
    ├── app/state.py                # Centralized st.session_state lifecycle & safe routing
    └── app/ui.py                   # 7 workspace views & reusable components (reads assets/styles/theme.css)
            │
            ▼
services/                           # Zero UI rendering code; one responsibility per module
    ├── models.py                   # Shared Pydantic validation schemas & canonical blocker mapping
    ├── sarvam_client.py            # Single reusable Sarvam AI SDK client (Bearer + sub-key, st.secrets, telemetry)
    ├── task_analyzer.py            # Task understanding + combined blocker diagnosis (memory-aware)
    ├── procrastination_detector.py # 8-category blocker taxonomy & practical playbook
    ├── action_engine.py            # Safe deliverable drafting, approval gate, path-sanitized persistence
    ├── tool_registry.py            # M5/M8: Central allowlist registry, Pydantic args, hardened output verifiers
    ├── agent_orchestrator.py       # M5/M6/M8: Multi-step planner, DAG sort, approval, dedup, retries, audit logs
    ├── focus_sprint.py             # Sprint plan generator + deterministic wall-clock local timer
    ├── accountability_coach.py     # M8: Live-context sprint coach (pacing alerts + history memory)
    ├── history_service.py          # M6/M8: Persistent sprints, agent plans, approvals, execution logs, retrieval
    └── insights_service.py         # M7: Completed vs abandoned, time accuracy, success patterns, AI synthesis
            │
            ├── prompts/            # Externalized system & feature prompt templates (.txt)
            ├── generated/          # Approved Markdown deliverables only (strictly path-sanitized)
            └── database/           # SQLite persistence layer (11 normalized tables, WAL mode)
                    ├── db.py
                    └── schema.sql
```

## SQLite Tables (`database/schema.sql`)

| Table | Purpose |
| --- | --- |
| `task_analyses` | Natural-language tasks, blocker diagnosis, steps, and success criteria |
| `sprints` | Focus Sprint records, planned vs. actual duration, outcomes, reflections |
| `sprint_steps` | Individual checkable sprint steps and completion timestamps |
| `coach_messages` | Live Accountability Coach chat transcript per sprint |
| `generated_actions` | Approved Markdown deliverables saved inside `generated/` |
| `agent_plans` | Multi-step agent plan headers, execution order, and overall status |
| `agent_plan_steps` | Per-step tool arguments, dependencies, status, and verification JSON |
| `agent_approvals` | Explicit user approval/rejection/cancellation audit trail |
| `agent_execution_logs` | Structured event log (starts, retries, skips, dedup hits, failures) |
| `api_usage_logs` | Sarvam AI call count, token counts, latency, and estimated INR cost |
| `user_settings` | Persisted model selection and default sprint duration |

## Key Design Decisions

1. **Single AI Gateway (`services/sarvam_client.py`)**  
   All AI calls route through one reusable `sarvamai.SarvamAI` wrapper supporting `.env`, OS env vars, and Streamlit Cloud `st.secrets`, with both `api_subscription_key` and `Authorization: Bearer` headers, explicit `max_tokens`, fence-tolerant JSON parsing, Pydantic validation, and zero import-time crashes when keys are absent.

2. **Controlled Multi-Step Orchestration (`services/tool_registry.py` + `services/agent_orchestrator.py`)**  
   Plans validate every tool name, Pydantic argument schema, and `depends_on` graph via Kahn's topological sort (rejecting duplicates, unknown deps, self-refs, and cycles). Side-effect steps strictly require explicit approval before executing sequentially.

3. **Reliability & Honesty Guarantees**  
   - **Hardened verifiers:** Every tool output is verified for file presence, minimum content, Markdown headings, balanced code fences, no `TODO`/`TBD` placeholder stubs, no secret leaks, topic/project/subject alignment, and (for READMEs) no unsafe shell patterns.
   - **Bounded retry & dedup guard:** SHA-256 `execution_fingerprint()` prevents duplicate execution inside a plan; transient failures retry at most once (`max_retries=1`), while auth/config/schema/verification failures never auto-retry.
   - **Transparent incomplete reporting:** Failed, rejected, skipped, and unverified steps are always surfaced explicitly via `summarize_incomplete_steps()` and persisted in `agent_execution_logs`.

4. **Credit-Efficient Execution**  
   Timer ticks, pause/resume, checklist updates, progress math, navigation, memory retrieval, analytics charts, and the entire 44-test `pytest` suite consume **0 Sarvam AI credits**.

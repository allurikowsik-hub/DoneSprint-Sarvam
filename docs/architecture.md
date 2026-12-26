# DoneSprint 2.0 Architecture

**Hackathon Track:** Stop Procrastinating — Resolution 05: *Build an agent that gets everyday tasks done for you.*

DoneSprint separates presentation, multimodal AI services, multi-step orchestration, prompt engineering, static styling, persistent storage, and verification into strictly scoped layers.

## Layered Multimodal Overview

```text
User Input (Text · Voice Audio · PDF/PNG/JPEG Document)
    │
    ▼
app.py                              # Entrypoint, page config, route dispatch
    ├── app/navigation.py           # Sidebar branding, live active-sprint badge, API status pill
    ├── app/state.py                # Centralized st.session_state lifecycle & safe routing
    └── app/ui.py                   # 7 workspace views & reusable controls (assets/styles/theme.css)
            │
            ▼
services/                           # Zero UI rendering code; one responsibility per module
    ├── sarvam_client.py            # Shared Sarvam SDK + Token Factory /v2/* gateway & telemetry
    ├── speech_service.py           # M10: Saaras v4 STT (5 modes, auto-detect, <= 30s REST guard)
    ├── voice_service.py            # M11: Bulbul v4 Flash TTS (11 langs, <= 2,500 chars, disk cache)
    ├── translation_service.py      # M12: Mayura (11 langs) & Sarvam Translate (23 langs, chunked)
    ├── document_service.py         # M13: Sarvam Vision Doc AI (async Parse/Extract, confirm gate)
    ├── embedding_service.py        # M14: EmbeddingGemma 2 (768-dim, mandatory prefixes, cosine)
    ├── decision_service.py         # M15: Sarvam Prism Decisions API (noul/choice/score, audit)
    ├── models.py                   # Shared Pydantic validation schemas & canonical blockers
    ├── task_analyzer.py            # Task understanding + blocker diagnosis (hybrid memory)
    ├── procrastination_detector.py # 8-category blocker taxonomy & practical playbook
    ├── action_engine.py            # Safe deliverable drafting, approval gate, path sanitization
    ├── tool_registry.py            # M5/M8: Central allowlist registry, Pydantic args, verifiers
    ├── agent_orchestrator.py       # M5/M6/M8: Multi-step planner, DAG sort, retry, dedup, logs
    ├── focus_sprint.py             # Sprint plan generator + deterministic wall-clock local timer
    ├── accountability_coach.py     # M8: Live-context sprint coach (pacing alerts + memory)
    ├── history_service.py          # M6/M8/M14: SQLite CRUD, audit logs & hybrid retrieval
    └── insights_service.py         # M7: Completed vs abandoned, time accuracy, AI synthesis
            │
            ├── prompts/            # Externalized system & feature prompt templates (.txt)
            ├── generated/          # Approved Markdown deliverables only (path-sanitized)
            ├── data/uploads/       # Controlled document references (gitignored, no DB blobs)
            ├── data/tts_cache/     # SHA-256 cached TTS audio clips (gitignored)
            └── database/           # SQLite persistence layer (17 normalized tables, WAL mode)
                    ├── db.py
                    └── schema.sql
```

## SQLite Tables (`database/schema.sql` — 17 Tables)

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
| `api_usage_logs` | Call counts, token counts, latency, and estimated INR cost across all models |
| `user_settings` | Persisted LLM, TTS voice/format/pace, translation language/model/mode, sprint defaults |
| `voice_interactions` | M10/M11 STT & TTS metadata log (no raw audio blobs stored in SQLite) |
| `translation_logs` | M12 Mayura / Sarvam Translate audit log preserving original & translated text |
| `document_uploads` | M13 Sarvam Vision upload metadata, controlled path references, async job states |
| `document_extractions` | M13 Parse/Extract results, source references, and explicit confirmation flag |
| `semantic_memories` | M14 EmbeddingGemma 2 768-dim vectors, SHA-256 `content_hash`, metadata links |
| `ai_decision_logs` | M15 Sarvam Prism typed decisions, top probabilities, review flags, and token counts |

## Key Design Decisions

1. **Centralized Auth & Telemetry (`services/sarvam_client.py`)**  
   Holds credential resolution (`.env`, OS env vars, Streamlit Cloud `st.secrets`), shared `sarvamai.SarvamAI` client initialization (passing both `api_subscription_key` and `Authorization: Bearer`), and `post_token_factory_json()` for `/v2/*` Token Factory APIs. Non-chat models are never forced through chat completions.

2. **Human-in-the-Loop Safety Invariants**  
   - Multi-step agent steps with side effects strictly require explicit approval (`ToolRegistry` + `AgentOrchestratorService`).
   - Document AI extractions remain unconfirmed (`confirmed_by_user = 0`) until reviewed and confirmed by the user.
   - Sarvam Prism confidence scores are strictly advisory (`requires_user_approval = True`, `can_auto_execute = False`).
   - Display translations never modify internal tool names, step IDs, dependencies, or execution JSON arguments.

3. **Reliability & Honesty Guarantees**  
   - Hardened structural verifiers check file presence, length, headings, balanced code fences, no `TODO`/`TBD` placeholders, no secret leaks, topic alignment, and no unsafe shell snippets.
   - SHA-256 `execution_fingerprint()` prevents duplicate step execution; bounded transient retry (`max_retries=1`) never retries auth/config/schema failures.
   - Translation failures preserve original text; embedding failures fall back transparently to deterministic history retrieval.

4. **Efficiency & Zero-Credit Local Operations**  
   Timer ticks, pause/resume, checklist updates, progress math, navigation, analytics charts, TTS disk cache hits, semantic dedup skips, and the entire **82-test `pytest` suite** consume **0 Sarvam AI credits**.

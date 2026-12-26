-- DoneSprint SQLite Schema
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS task_analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    raw_task TEXT NOT NULL,
    extra_context TEXT DEFAULT '',
    task_summary TEXT NOT NULL,
    complexity TEXT NOT NULL,
    detected_blocker TEXT NOT NULL,
    blocker_explanation TEXT NOT NULL,
    confidence_level REAL NOT NULL,
    confidence_label TEXT NOT NULL,
    recommended_intervention TEXT NOT NULL,
    missing_information_json TEXT NOT NULL DEFAULT '[]',
    action_steps_json TEXT NOT NULL DEFAULT '[]',
    first_action TEXT NOT NULL,
    estimated_time TEXT NOT NULL,
    success_criteria TEXT NOT NULL,
    suggested_action_tool TEXT NOT NULL DEFAULT 'none',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sprints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id INTEGER NULL,
    task_name TEXT NOT NULL,
    sprint_objective TEXT NOT NULL,
    distraction_rule TEXT NOT NULL DEFAULT '',
    success_criteria TEXT NOT NULL DEFAULT '',
    detected_blocker TEXT NOT NULL DEFAULT 'Unknown or other',
    planned_duration_sec INTEGER NOT NULL DEFAULT 900,
    actual_duration_sec INTEGER NOT NULL DEFAULT 0,
    start_time TEXT NOT NULL,
    end_time TEXT NULL,
    completed_steps INTEGER NOT NULL DEFAULT 0,
    total_steps INTEGER NOT NULL DEFAULT 0,
    outcome TEXT NULL,
    reflection TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'in_progress',
    -- status values: in_progress, paused, completed, partial, interrupted
    source TEXT NOT NULL DEFAULT 'ai',
    -- source values: ai, manual
    FOREIGN KEY (analysis_id) REFERENCES task_analyses(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS sprint_steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sprint_id INTEGER NOT NULL,
    step_order INTEGER NOT NULL,
    step_text TEXT NOT NULL,
    is_completed INTEGER NOT NULL DEFAULT 0,
    completed_at TEXT NULL,
    FOREIGN KEY (sprint_id) REFERENCES sprints(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS coach_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sprint_id INTEGER NOT NULL,
    role TEXT NOT NULL,
    -- role values: user, assistant
    content TEXT NOT NULL,
    time_remaining_sec INTEGER NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (sprint_id) REFERENCES sprints(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS generated_actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    action_type TEXT NOT NULL,
    title TEXT NOT NULL,
    explanation TEXT NOT NULL,
    filename TEXT NOT NULL,
    file_path TEXT NOT NULL,
    input_payload_json TEXT NOT NULL,
    content_markdown TEXT NOT NULL,
    approved_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS api_usage_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    feature TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    success INTEGER NOT NULL DEFAULT 1,
    error_message TEXT NULL,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- Milestone 6: Persistent multi-step agent execution memory & approval audit log
CREATE TABLE IF NOT EXISTS agent_plans (
    plan_id TEXT PRIMARY KEY,
    goal TEXT NOT NULL,
    summary TEXT NOT NULL,
    execution_order_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'awaiting_approval',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_plan_steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    step_order INTEGER NOT NULL,
    title TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    rationale TEXT NOT NULL,
    arguments_json TEXT NOT NULL DEFAULT '{}',
    depends_on_json TEXT NOT NULL DEFAULT '[]',
    requires_approval INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'proposed',
    filename TEXT NULL,
    saved_path TEXT NULL,
    output_title TEXT NULL,
    output_summary TEXT NULL,
    record_id INTEGER NULL,
    verification_json TEXT NULL,
    error TEXT NULL,
    started_at TEXT NULL,
    finished_at TEXT NULL,
    UNIQUE(plan_id, step_id),
    FOREIGN KEY (plan_id) REFERENCES agent_plans(plan_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS agent_approvals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    decision TEXT NOT NULL,
    -- decision values: approved, rejected, approved_all, cancelled
    reason TEXT NOT NULL DEFAULT '',
    decided_at TEXT NOT NULL,
    FOREIGN KEY (plan_id) REFERENCES agent_plans(plan_id) ON DELETE CASCADE
);

-- Milestone 8: Structured execution logs, retries, failures, and duplicate guards
CREATE TABLE IF NOT EXISTS agent_execution_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id TEXT NOT NULL,
    step_id TEXT NULL,
    event_type TEXT NOT NULL,
    status TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 1,
    message TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (plan_id) REFERENCES agent_plans(plan_id) ON DELETE CASCADE
);

-- Milestone 10: Voice interaction metadata log (no raw binary audio stored in SQLite)
CREATE TABLE IF NOT EXISTS voice_interactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    direction TEXT NOT NULL,
    -- direction values: stt, tts
    model TEXT NOT NULL,
    mode TEXT NULL,
    language_code TEXT NULL,
    language_probability REAL NULL,
    transcript TEXT NOT NULL DEFAULT '',
    audio_filename TEXT NULL,
    audio_duration_sec REAL NULL,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    request_id TEXT NULL,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'success',
    error_message TEXT NULL,
    created_at TEXT NOT NULL
);

-- Milestone 12: Multilingual translation audit log (Mayura & Sarvam Translate)
CREATE TABLE IF NOT EXISTS translation_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'formal',
    source_language TEXT NOT NULL,
    detected_language TEXT NULL,
    target_language TEXT NOT NULL,
    feature_context TEXT NOT NULL DEFAULT 'general',
    original_text TEXT NOT NULL,
    translated_text TEXT NOT NULL DEFAULT '',
    numerals_format TEXT NOT NULL DEFAULT 'international',
    chunk_count INTEGER NOT NULL DEFAULT 1,
    request_id TEXT NULL,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'success',
    error_message TEXT NULL,
    created_at TEXT NOT NULL
);

-- Milestone 13: Sarvam Vision Document AI uploads & extractions (references only, no blobs)
CREATE TABLE IF NOT EXISTS document_uploads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    safe_stored_path TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    sha256_hash TEXT NOT NULL,
    operation TEXT NOT NULL,
    -- operation values: parse, extract
    language_code TEXT NOT NULL DEFAULT 'en-IN',
    content_type TEXT NOT NULL DEFAULT 'printed',
    model TEXT NOT NULL DEFAULT 'sarvam-vision-v1',
    job_id TEXT NULL,
    status TEXT NOT NULL DEFAULT 'uploaded',
    -- status values: uploaded, pending, processing, completed, partially_completed, failed, rejected, timed_out
    progress REAL NULL,
    error_message TEXT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS document_extractions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    upload_id INTEGER NOT NULL,
    job_id TEXT NOT NULL,
    extraction_type TEXT NOT NULL,
    -- extraction_type values: parse, extract
    output_format TEXT NOT NULL,
    extracted_text TEXT NOT NULL DEFAULT '',
    structured_json TEXT NOT NULL DEFAULT '{}',
    page_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'completed',
    latency_ms INTEGER NOT NULL DEFAULT 0,
    source_reference TEXT NOT NULL,
    confirmed_by_user INTEGER NOT NULL DEFAULT 0,
    linked_analysis_id INTEGER NULL,
    linked_plan_id TEXT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (upload_id) REFERENCES document_uploads(id) ON DELETE CASCADE
);

-- Milestone 14: Semantic long-term memory vectors (EmbeddingGemma 2, 768-dim)
CREATE TABLE IF NOT EXISTS semantic_memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_type TEXT NOT NULL,
    -- source_type values: task_analysis, sprint, agent_plan
    source_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    content_text TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT 'embeddinggemma-2',
    dimensions INTEGER NOT NULL DEFAULT 768,
    embedding_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(source_type, source_id)
);

-- Milestone 15: Sarvam Prism typed Decisions API audit log
CREATE TABLE IF NOT EXISTS ai_decision_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model TEXT NOT NULL DEFAULT 'sarvam-prism',
    decision_type TEXT NOT NULL,
    -- decision_type values: task_routing, plan_quality, outcome_classification
    input_summary TEXT NOT NULL,
    answers_json TEXT NOT NULL DEFAULT '{}',
    top_probability REAL NULL,
    needs_human_review INTEGER NOT NULL DEFAULT 1,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'success',
    error_message TEXT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sprints_start_time ON sprints(start_time DESC);
CREATE INDEX IF NOT EXISTS idx_sprints_status ON sprints(status);
CREATE INDEX IF NOT EXISTS idx_sprints_blocker ON sprints(detected_blocker);
CREATE INDEX IF NOT EXISTS idx_sprint_steps_sprint ON sprint_steps(sprint_id);
CREATE INDEX IF NOT EXISTS idx_coach_messages_sprint ON coach_messages(sprint_id);
CREATE INDEX IF NOT EXISTS idx_api_usage_created ON api_usage_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_agent_plans_created ON agent_plans(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_agent_plan_steps_plan ON agent_plan_steps(plan_id, step_order);
CREATE INDEX IF NOT EXISTS idx_agent_approvals_plan ON agent_approvals(plan_id, decided_at DESC);
CREATE INDEX IF NOT EXISTS idx_agent_exec_logs_plan ON agent_execution_logs(plan_id, id ASC);
CREATE INDEX IF NOT EXISTS idx_voice_interactions_created ON voice_interactions(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_translation_logs_created ON translation_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_doc_uploads_created ON document_uploads(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_doc_uploads_job ON document_uploads(job_id);
CREATE INDEX IF NOT EXISTS idx_doc_extractions_upload ON document_extractions(upload_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_semantic_memories_type ON semantic_memories(source_type, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_ai_decision_logs_created ON ai_decision_logs(created_at DESC);

-- Milestone B: Unified Task Outcome Contracts & Actionable Checklist Items
CREATE TABLE IF NOT EXISTS task_contracts (
    contract_id TEXT PRIMARY KEY,
    task_title TEXT NOT NULL,
    original_instruction TEXT NOT NULL,
    desired_outcome TEXT NOT NULL,
    blocker_category TEXT NOT NULL DEFAULT 'Unknown or other',
    definition_of_done TEXT NOT NULL,
    missing_information_json TEXT NOT NULL DEFAULT '[]',
    first_action TEXT NOT NULL DEFAULT '',
    required_actions_json TEXT NOT NULL DEFAULT '[]',
    dependencies_json TEXT NOT NULL DEFAULT '{}',
    selected_tools_json TEXT NOT NULL DEFAULT '[]',
    approval_requirements_json TEXT NOT NULL DEFAULT '[]',
    execution_status TEXT NOT NULL DEFAULT 'planned',
    generated_artifacts_json TEXT NOT NULL DEFAULT '[]',
    verification_checks_json TEXT NOT NULL DEFAULT '[]',
    execution_records_json TEXT NOT NULL DEFAULT '[]',
    final_outcome TEXT NOT NULL DEFAULT '',
    advisory_classification_json TEXT NULL,
    linked_analysis_id INTEGER NULL,
    linked_plan_id TEXT NULL,
    linked_sprint_id INTEGER NULL,
    source_reference TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (linked_analysis_id) REFERENCES task_analyses(id) ON DELETE SET NULL,
    FOREIGN KEY (linked_plan_id) REFERENCES agent_plans(plan_id) ON DELETE SET NULL,
    FOREIGN KEY (linked_sprint_id) REFERENCES sprints(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS task_checklist_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    contract_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    item_order INTEGER NOT NULL DEFAULT 0,
    title TEXT NOT NULL,
    actor_type TEXT NOT NULL DEFAULT 'user',
    depends_on_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'pending',
    evidence TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    UNIQUE(contract_id, item_id),
    FOREIGN KEY (contract_id) REFERENCES task_contracts(contract_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_task_contracts_updated ON task_contracts(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_task_contracts_status ON task_contracts(execution_status);
CREATE INDEX IF NOT EXISTS idx_task_checklist_contract ON task_checklist_items(contract_id, item_order);


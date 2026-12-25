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

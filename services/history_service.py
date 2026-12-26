"""Feature 6: Persistent Sprint History & Accurate Statistics Service."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any, Optional

from database.db import Database, get_db, utc_now_iso


def outcome_to_status(outcome: str) -> str:
    """Map exact user-reported reflection outcomes to persisted progress status."""
    low = (outcome or "").strip().lower()
    if "completed" in low:
        return "completed"
    if "partial" in low:
        return "partial"
    if "stuck" in low or "more time" in low:
        return "interrupted"
    return "interrupted"


class HistoryService:
    """SQLite-backed CRUD and real statistics calculation for Focus Sprints."""

    def __init__(self, db: Optional[Database] = None) -> None:
        self._db = db

    @property
    def db(self) -> Database:
        return self._db if self._db is not None else get_db()

    def create_sprint(
        self,
        *,
        task_name: str,
        sprint_objective: str,
        steps: list[str],
        distraction_rule: str = "",
        success_criteria: str = "",
        detected_blocker: str = "Unknown or other",
        planned_duration_sec: int = 900,
        analysis_id: Optional[int] = None,
        source: str = "ai",
    ) -> int:
        now = utc_now_iso()
        sprint_id = self.db.execute(
            """
            INSERT INTO sprints (
                analysis_id, task_name, sprint_objective, distraction_rule,
                success_criteria, detected_blocker, planned_duration_sec,
                actual_duration_sec, start_time, completed_steps, total_steps,
                status, source
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, 0, ?, 'in_progress', ?)
            """,
            (
                analysis_id,
                task_name.strip(),
                sprint_objective.strip(),
                distraction_rule.strip(),
                success_criteria.strip(),
                detected_blocker.strip() or "Unknown or other",
                int(planned_duration_sec),
                now,
                len(steps),
                source,
            ),
        )
        if steps:
            self.db.executemany(
                """
                INSERT INTO sprint_steps (sprint_id, step_order, step_text, is_completed)
                VALUES (?, ?, ?, 0)
                """,
                [(sprint_id, idx + 1, s.strip()) for idx, s in enumerate(steps)],
            )
        return sprint_id

    def update_step_status(self, sprint_id: int, step_order: int, is_completed: bool) -> None:
        now = utc_now_iso() if is_completed else None
        self.db.execute(
            """
            UPDATE sprint_steps
            SET is_completed = ?, completed_at = ?
            WHERE sprint_id = ? AND step_order = ?
            """,
            (1 if is_completed else 0, now, int(sprint_id), int(step_order)),
        )
        counts = self.db.fetch_one(
            """
            SELECT
                COUNT(*) AS total_steps,
                COALESCE(SUM(CASE WHEN is_completed = 1 THEN 1 ELSE 0 END), 0) AS completed_steps
            FROM sprint_steps
            WHERE sprint_id = ?
            """,
            (int(sprint_id),),
        ) or {"total_steps": 0, "completed_steps": 0}
        self.db.execute(
            "UPDATE sprints SET completed_steps = ?, total_steps = ? WHERE id = ?",
            (int(counts["completed_steps"]), int(counts["total_steps"]), int(sprint_id)),
        )

    def add_coach_message(
        self,
        sprint_id: int,
        role: str,
        content: str,
        time_remaining_sec: Optional[int] = None,
    ) -> int:
        return self.db.execute(
            """
            INSERT INTO coach_messages (sprint_id, role, content, time_remaining_sec, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (int(sprint_id), role, content, time_remaining_sec, utc_now_iso()),
        )

    def finalize_sprint(
        self,
        *,
        sprint_id: int,
        actual_duration_sec: int,
        outcome: str,
        reflection: str = "",
        completed_steps: Optional[int] = None,
        total_steps: Optional[int] = None,
    ) -> None:
        status = outcome_to_status(outcome)
        end_time = utc_now_iso()
        if completed_steps is not None and total_steps is not None:
            self.db.execute(
                """
                UPDATE sprints
                SET end_time = ?, actual_duration_sec = ?, outcome = ?,
                    reflection = ?, status = ?, completed_steps = ?, total_steps = ?
                WHERE id = ?
                """,
                (
                    end_time,
                    max(0, int(actual_duration_sec)),
                    outcome.strip(),
                    reflection.strip(),
                    status,
                    int(completed_steps),
                    int(total_steps),
                    int(sprint_id),
                ),
            )
        else:
            self.db.execute(
                """
                UPDATE sprints
                SET end_time = ?, actual_duration_sec = ?, outcome = ?,
                    reflection = ?, status = ?
                WHERE id = ?
                """,
                (
                    end_time,
                    max(0, int(actual_duration_sec)),
                    outcome.strip(),
                    reflection.strip(),
                    status,
                    int(sprint_id),
                ),
            )

    def get_sprint_detail(self, sprint_id: int) -> Optional[dict[str, Any]]:
        sprint = self.db.fetch_one("SELECT * FROM sprints WHERE id = ?", (int(sprint_id),))
        if not sprint:
            return None
        sprint["steps"] = self.db.fetch_all(
            "SELECT * FROM sprint_steps WHERE sprint_id = ? ORDER BY step_order ASC",
            (int(sprint_id),),
        )
        sprint["messages"] = self.db.fetch_all(
            "SELECT * FROM coach_messages WHERE sprint_id = ? ORDER BY id ASC",
            (int(sprint_id),),
        )
        return sprint

    def list_sprints(
        self,
        *,
        status_filter: Optional[str] = None,
        blocker_filter: Optional[str] = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses = ["1=1"]
        params: list[Any] = []
        if status_filter and status_filter != "All":
            clauses.append("status = ?")
            params.append(status_filter.lower())
        if blocker_filter and blocker_filter != "All":
            clauses.append("detected_blocker = ?")
            params.append(blocker_filter)
        params.append(int(limit))
        query = (
            f"SELECT * FROM sprints WHERE {' AND '.join(clauses)} "
            "ORDER BY start_time DESC LIMIT ?"
        )
        return self.db.fetch_all(query, params)

    def delete_sprint(self, sprint_id: int) -> bool:
        existing = self.db.fetch_one("SELECT id FROM sprints WHERE id = ?", (int(sprint_id),))
        if not existing:
            return False
        self.db.execute("DELETE FROM sprints WHERE id = ?", (int(sprint_id),))
        return True

    def get_statistics(self) -> dict[str, Any]:
        """Compute accurate, non-fabricated statistics strictly from finalized/saved sprints."""
        rows = self.db.fetch_all("SELECT * FROM sprints ORDER BY start_time ASC")
        # Include finalized sprints for completion rate; count all saved records carefully
        finalized = [r for r in rows if r["status"] in ("completed", "partial", "interrupted")]
        total_sprints = len(finalized)
        completed_sprints = sum(1 for r in finalized if r["status"] == "completed")
        partial_sprints = sum(1 for r in finalized if r["status"] == "partial")
        interrupted_sprints = sum(1 for r in finalized if r["status"] == "interrupted")
        total_focus_sec = sum(int(r.get("actual_duration_sec") or 0) for r in finalized)
        total_focus_min = round(total_focus_sec / 60.0, 1)
        avg_focus_min = round(total_focus_min / total_sprints, 1) if total_sprints > 0 else 0.0
        completion_rate = round((completed_sprints / total_sprints) * 100.0, 1) if total_sprints > 0 else 0.0

        total_steps = sum(int(r.get("total_steps") or 0) for r in finalized)
        completed_steps = sum(int(r.get("completed_steps") or 0) for r in finalized)
        step_completion_rate = round((completed_steps / total_steps) * 100.0, 1) if total_steps > 0 else 0.0

        # Daily progress series
        daily_map: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"date": "", "sprints": 0, "completed": 0, "focus_minutes": 0.0}
        )
        for r in finalized:
            try:
                dt = datetime.fromisoformat(r["start_time"].replace("Z", "+00:00"))
                day_key = dt.strftime("%Y-%m-%d")
            except Exception:
                day_key = str(r.get("start_time", ""))[:10]
            bucket = daily_map[day_key]
            bucket["date"] = day_key
            bucket["sprints"] += 1
            if r["status"] == "completed":
                bucket["completed"] += 1
            bucket["focus_minutes"] = round(
                bucket["focus_minutes"] + (int(r.get("actual_duration_sec") or 0) / 60.0), 1
            )

        daily_series = sorted(daily_map.values(), key=lambda x: x["date"])

        # Recent activity (newest first)
        recent = list(reversed(rows))[:8]

        return {
            "total_sprints": total_sprints,
            "completed_sprints": completed_sprints,
            "partial_sprints": partial_sprints,
            "interrupted_sprints": interrupted_sprints,
            "in_progress_sprints": len(rows) - total_sprints,
            "total_focus_sec": total_focus_sec,
            "total_focus_min": total_focus_min,
            "avg_focus_min": avg_focus_min,
            "completion_rate": completion_rate,
            "total_steps": total_steps,
            "completed_steps": completed_steps,
            "step_completion_rate": step_completion_rate,
            "daily_series": daily_series,
            "recent_activity": recent,
        }

    # ─────────────────────────────────────────────────────────────────────
    # Milestone 6: Persistent Multi-Step Agent Plans & Approval Audit Log
    # ─────────────────────────────────────────────────────────────────────

    def save_agent_plan(self, plan: Any) -> str:
        """Upsert an AgentPlan header and all of its step records in SQLite."""
        import json

        now = utc_now_iso()
        self.db.execute(
            """
            INSERT INTO agent_plans (
                plan_id, goal, summary, execution_order_json, status, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(plan_id) DO UPDATE SET
                goal = excluded.goal,
                summary = excluded.summary,
                execution_order_json = excluded.execution_order_json,
                status = excluded.status,
                updated_at = excluded.updated_at
            """,
            (
                plan.plan_id,
                plan.goal,
                plan.summary,
                json.dumps(list(plan.execution_order)),
                plan.status,
                plan.created_at,
                now,
            ),
        )

        for idx, step in enumerate(plan.steps):
            verification_json = (
                json.dumps(step.verification.model_dump())
                if step.verification is not None
                else None
            )
            self.db.execute(
                """
                INSERT INTO agent_plan_steps (
                    plan_id, step_id, step_order, title, tool_name, rationale,
                    arguments_json, depends_on_json, requires_approval, status,
                    filename, saved_path, output_title, output_summary, record_id,
                    verification_json, error, started_at, finished_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(plan_id, step_id) DO UPDATE SET
                    step_order = excluded.step_order,
                    title = excluded.title,
                    tool_name = excluded.tool_name,
                    rationale = excluded.rationale,
                    arguments_json = excluded.arguments_json,
                    depends_on_json = excluded.depends_on_json,
                    requires_approval = excluded.requires_approval,
                    status = excluded.status,
                    filename = excluded.filename,
                    saved_path = excluded.saved_path,
                    output_title = excluded.output_title,
                    output_summary = excluded.output_summary,
                    record_id = excluded.record_id,
                    verification_json = excluded.verification_json,
                    error = excluded.error,
                    started_at = excluded.started_at,
                    finished_at = excluded.finished_at
                """,
                (
                    plan.plan_id,
                    step.step_id,
                    idx + 1,
                    step.title,
                    step.tool_name,
                    step.rationale,
                    json.dumps(step.arguments),
                    json.dumps(list(step.depends_on)),
                    1 if step.requires_approval else 0,
                    step.status,
                    step.filename,
                    step.saved_path,
                    step.output_title,
                    step.output_summary,
                    step.record_id,
                    verification_json,
                    step.error,
                    step.started_at,
                    step.finished_at,
                ),
            )
        return str(plan.plan_id)

    def record_approval(
        self,
        plan_id: str,
        step_id: str,
        decision: str,
        reason: str = "",
    ) -> int:
        """Persist an explicit user approval or rejection decision."""
        return self.db.execute(
            """
            INSERT INTO agent_approvals (plan_id, step_id, decision, reason, decided_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (plan_id, step_id, decision, reason.strip()[:400], utc_now_iso()),
        )

    def list_agent_plans(self, limit: int = 25) -> list[dict[str, Any]]:
        import json

        rows = self.db.fetch_all(
            "SELECT * FROM agent_plans ORDER BY created_at DESC LIMIT ?",
            (int(limit),),
        )
        for row in rows:
            row["execution_order"] = json.loads(row.get("execution_order_json") or "[]")
            counts = self.db.fetch_one(
                """
                SELECT
                    COUNT(*) AS total_steps,
                    COALESCE(SUM(CASE WHEN status = 'verified' THEN 1 ELSE 0 END), 0) AS verified_steps,
                    COALESCE(SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), 0) AS failed_steps
                FROM agent_plan_steps
                WHERE plan_id = ?
                """,
                (row["plan_id"],),
            ) or {"total_steps": 0, "verified_steps": 0, "failed_steps": 0}
            row.update(counts)
        return rows

    def get_agent_plan_detail(self, plan_id: str) -> Optional[dict[str, Any]]:
        import json

        plan = self.db.fetch_one("SELECT * FROM agent_plans WHERE plan_id = ?", (plan_id,))
        if not plan:
            return None
        plan["execution_order"] = json.loads(plan.get("execution_order_json") or "[]")
        steps = self.db.fetch_all(
            "SELECT * FROM agent_plan_steps WHERE plan_id = ? ORDER BY step_order ASC",
            (plan_id,),
        )
        for s in steps:
            s["arguments"] = json.loads(s.get("arguments_json") or "{}")
            s["depends_on"] = json.loads(s.get("depends_on_json") or "[]")
            s["requires_approval"] = bool(s.get("requires_approval"))
            s["verification"] = json.loads(s["verification_json"]) if s.get("verification_json") else None
        plan["steps"] = steps
        plan["approvals"] = self.db.fetch_all(
            "SELECT * FROM agent_approvals WHERE plan_id = ? ORDER BY id ASC",
            (plan_id,),
        )
        exec_logs = self.list_execution_logs(plan_id, limit=100)
        plan["execution_logs"] = exec_logs
        return plan

    def log_execution_event(
        self,
        plan_id: str,
        event_type: str,
        status: str,
        message: str,
        *,
        step_id: Optional[str] = None,
        attempt: int = 1,
        metadata: Optional[dict[str, Any]] = None,
    ) -> int:
        """Persist a structured execution event for transparency, debugging, and retries."""
        import json

        return self.db.execute(
            """
            INSERT INTO agent_execution_logs (
                plan_id, step_id, event_type, status, attempt, message, metadata_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                plan_id,
                step_id,
                event_type.strip(),
                status.strip(),
                max(1, int(attempt)),
                message.strip()[:800],
                json.dumps(metadata or {}),
                utc_now_iso(),
            ),
        )

    def list_execution_logs(self, plan_id: str, limit: int = 60) -> list[dict[str, Any]]:
        import json

        rows = self.db.fetch_all(
            "SELECT * FROM agent_execution_logs WHERE plan_id = ? ORDER BY id ASC LIMIT ?",
            (plan_id, int(limit)),
        )
        for row in rows:
            row["metadata"] = json.loads(row.get("metadata_json") or "{}")
        return rows

    def delete_agent_plan(self, plan_id: str) -> bool:
        existing = self.db.fetch_one("SELECT plan_id FROM agent_plans WHERE plan_id = ?", (plan_id,))
        if not existing:
            return False
        self.db.execute("DELETE FROM agent_plans WHERE plan_id = ?", (plan_id,))
        return True

    # ─────────────────────────────────────────────────────────────────────
    # Milestone 6: Relevant Historical Context Retrieval (0 AI Credits)
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        import re

        stop = {
            "the", "and", "for", "with", "that", "this", "from", "have", "need",
            "want", "will", "into", "about", "your", "today", "tomorrow", "make",
            "create", "build", "prepare", "start", "finish", "task", "plan", "help",
        }
        words = re.findall(r"[a-zA-Z0-9]{3,}", (text or "").lower())
        return {w for w in words if w not in stop}

    def retrieve_relevant_context(self, query: str, limit: int = 3) -> dict[str, list[dict[str, Any]]]:
        """Return past analyses, finalized sprints, and agent plans related to `query`."""
        q_tokens = self._tokenize(query)
        if not q_tokens:
            return {"sprints": [], "analyses": [], "agent_plans": []}

        def _score(text: str) -> int:
            return len(q_tokens & self._tokenize(text))

        # Sprints
        sprint_rows = self.db.fetch_all(
            """
            SELECT id, task_name, detected_blocker, status, outcome, reflection,
                   completed_steps, total_steps, actual_duration_sec, start_time
            FROM sprints
            WHERE status IN ('completed', 'partial', 'interrupted')
            ORDER BY start_time DESC
            LIMIT 40
            """
        )
        matched_sprints = sorted(
            [(sc, r) for r in sprint_rows if (sc := _score(f"{r['task_name']} {r.get('reflection', '')}")) > 0],
            key=lambda x: (-x[0], x[1]["start_time"]),
        )[:limit]

        # Task analyses
        analysis_rows = self.db.fetch_all(
            """
            SELECT id, raw_task, task_summary, detected_blocker, first_action,
                   recommended_intervention, created_at
            FROM task_analyses
            ORDER BY created_at DESC
            LIMIT 40
            """
        )
        matched_analyses = sorted(
            [(sc, r) for r in analysis_rows if (sc := _score(f"{r['raw_task']} {r['task_summary']}")) > 0],
            key=lambda x: (-x[0], x[1]["created_at"]),
        )[:limit]

        # Agent plans
        plan_rows = self.list_agent_plans(limit=30)
        matched_plans = sorted(
            [(sc, r) for r in plan_rows if (sc := _score(f"{r['goal']} {r['summary']}")) > 0],
            key=lambda x: (-x[0], x[1]["created_at"]),
        )[:limit]

        return {
            "sprints": [r for _, r in matched_sprints],
            "analyses": [r for _, r in matched_analyses],
            "agent_plans": [r for _, r in matched_plans],
        }

    def format_context_for_prompt(
        self,
        query: str,
        limit: int = 3,
        *,
        use_semantic: bool = False,
    ) -> str:
        """Format concise, strictly factual past execution memory for AI prompt injection."""
        ctx = self.retrieve_relevant_context(query, limit=limit)
        lines: list[str] = []
        seen_keys: set[str] = set()

        for sp in ctx["sprints"]:
            dur_min = round(int(sp.get("actual_duration_sec") or 0) / 60.0, 1)
            ref = f" | Note: {sp['reflection'][:120]}" if sp.get("reflection") else ""
            lines.append(
                f"- Past sprint '{sp['task_name']}' -> {sp['status']} "
                f"({sp['completed_steps']}/{sp['total_steps']} steps, {dur_min}m, blocker: {sp['detected_blocker']}){ref}"
            )
            seen_keys.add(f"sprint:{sp.get('id')}")
        for an in ctx["analyses"]:
            lines.append(
                f"- Past analysis '{an['raw_task'][:90]}' -> blocker: {an['detected_blocker']} "
                f"(first action tried: {an['first_action'][:90]})"
            )
            seen_keys.add(f"task_analysis:{an.get('id')}")
        for pl in ctx["agent_plans"]:
            lines.append(
                f"- Past agent plan '{pl['goal'][:90]}' -> {pl['status']} "
                f"({pl.get('verified_steps', 0)}/{pl.get('total_steps', 0)} steps verified)"
            )
            seen_keys.add(f"agent_plan:{pl.get('plan_id')}")

        if use_semantic:
            try:
                from services.embedding_service import EmbeddingService

                emb_svc = EmbeddingService(db=self.db)
                sem_lines = emb_svc.format_semantic_context_for_prompt(query, top_k=limit, min_score=0.42)
                for sline in sem_lines:
                    if sline not in lines:
                        lines.append(sline)
            except Exception:
                # Never break task analysis or planning if embeddings are unavailable
                pass

        if not lines:
            return ""
        return "RELEVANT PAST EXECUTION HISTORY (use to avoid repeating blockers, do not fabricate extra facts):\n" + "\n".join(lines[:7])

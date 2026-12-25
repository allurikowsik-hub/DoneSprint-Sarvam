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

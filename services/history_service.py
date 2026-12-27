"""Feature 6: Persistent Sprint History & Accurate Statistics Service."""

from __future__ import annotations

import json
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
        sprint_id = self.db.insert_row(
            "sprints",
            {
                "analysis_id": analysis_id,
                "task_name": task_name.strip(),
                "sprint_objective": sprint_objective.strip(),
                "distraction_rule": distraction_rule.strip(),
                "success_criteria": success_criteria.strip(),
                "detected_blocker": detected_blocker.strip() or "Unknown or other",
                "planned_duration_sec": int(planned_duration_sec),
                "actual_duration_sec": 0,
                "start_time": now,
                "completed_steps": 0,
                "total_steps": len(steps),
                "status": "in_progress",
                "source": source,
            },
        )
        if steps:
            self.db.insert_rows(
                "sprint_steps",
                [
                    {
                        "sprint_id": sprint_id,
                        "step_order": idx + 1,
                        "step_text": s.strip(),
                        "is_completed": 0,
                    }
                    for idx, s in enumerate(steps)
                ],
            )
        return sprint_id

    def update_step_status(self, sprint_id: int, step_order: int, is_completed: bool) -> None:
        now = utc_now_iso() if is_completed else None
        self.db.update_rows(
            "sprint_steps",
            {
                "is_completed": 1 if is_completed else 0,
                "completed_at": now,
            },
            filters={"sprint_id": int(sprint_id), "step_order": int(step_order)},
        )
        step_rows = self.db.select_rows(
            "sprint_steps",
            filters={"sprint_id": int(sprint_id)},
            columns="is_completed",
        )
        total_steps = len(step_rows)
        completed_steps = sum(1 for s in step_rows if int(s.get("is_completed") or 0) == 1)
        self.db.update_rows(
            "sprints",
            {
                "completed_steps": completed_steps,
                "total_steps": total_steps,
            },
            filters={"id": int(sprint_id)},
        )

    def add_coach_message(
        self,
        sprint_id: int,
        role: str,
        content: str,
        time_remaining_sec: Optional[int] = None,
    ) -> int:
        return self.db.insert_row(
            "coach_messages",
            {
                "sprint_id": int(sprint_id),
                "role": role,
                "content": content,
                "time_remaining_sec": time_remaining_sec,
                "created_at": utc_now_iso(),
            },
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
        patch: dict[str, Any] = {
            "end_time": end_time,
            "actual_duration_sec": max(0, int(actual_duration_sec)),
            "outcome": outcome.strip(),
            "reflection": reflection.strip(),
            "status": status,
        }
        if completed_steps is not None and total_steps is not None:
            patch["completed_steps"] = int(completed_steps)
            patch["total_steps"] = int(total_steps)
        self.db.update_rows("sprints", patch, filters={"id": int(sprint_id)})

    def get_sprint_detail(self, sprint_id: int) -> Optional[dict[str, Any]]:
        sprint = self.db.select_one("sprints", filters={"id": int(sprint_id)})
        if not sprint:
            return None
        sprint["steps"] = self.db.select_rows(
            "sprint_steps",
            filters={"sprint_id": int(sprint_id)},
            order_by="step_order",
        )
        sprint["messages"] = self.db.select_rows(
            "coach_messages",
            filters={"sprint_id": int(sprint_id)},
            order_by="id",
        )
        return sprint

    def list_sprints(
        self,
        *,
        status_filter: Optional[str] = None,
        blocker_filter: Optional[str] = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        filters: dict[str, Any] = {}
        if status_filter and status_filter != "All":
            filters["status"] = status_filter.lower()
        if blocker_filter and blocker_filter != "All":
            filters["detected_blocker"] = blocker_filter
        return self.db.select_rows(
            "sprints",
            filters=filters or None,
            order_by="start_time",
            desc=True,
            limit=int(limit),
        )

    def list_sprints_with_details(
        self,
        *,
        status_filter: Optional[str] = None,
        blocker_filter: Optional[str] = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Fetch sprints plus all steps & coach messages in 3 total queries (no N+1)."""
        sprints = self.list_sprints(
            status_filter=status_filter,
            blocker_filter=blocker_filter,
            limit=limit,
        )
        if not sprints:
            return []
        sprint_ids = [int(s["id"]) for s in sprints if s.get("id") is not None]
        steps_by_sprint: dict[int, list[dict[str, Any]]] = defaultdict(list)
        msgs_by_sprint: dict[int, list[dict[str, Any]]] = defaultdict(list)
        if sprint_ids:
            for st_row in self.db.select_rows(
                "sprint_steps",
                in_filters={"sprint_id": sprint_ids},
                order_by="step_order",
            ):
                steps_by_sprint[int(st_row["sprint_id"])].append(st_row)
            for msg_row in self.db.select_rows(
                "coach_messages",
                in_filters={"sprint_id": sprint_ids},
                order_by="id",
            ):
                msgs_by_sprint[int(msg_row["sprint_id"])].append(msg_row)

        enriched: list[dict[str, Any]] = []
        for s in sprints:
            sid = int(s["id"])
            item = dict(s)
            item["steps"] = steps_by_sprint.get(sid, [])
            item["messages"] = msgs_by_sprint.get(sid, [])
            enriched.append(item)
        return enriched

    def delete_sprint(self, sprint_id: int) -> bool:
        existing = self.db.select_one("sprints", filters={"id": int(sprint_id)}, columns="id")
        if not existing:
            return False
        self.db.delete_rows("sprints", filters={"id": int(sprint_id)})
        return True

    def get_statistics(self, *, rows: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
        """Compute accurate, non-fabricated statistics strictly from finalized/saved sprints."""
        if rows is None:
            rows = self.db.select_rows("sprints", order_by="start_time")
        else:
            rows = sorted(rows, key=lambda r: str(r.get("start_time") or ""))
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

    def _invalidate_wf_plans(self) -> None:
        try:
            from services.workflow_manager import invalidate_workflow_request_cache

            invalidate_workflow_request_cache(plans_only=True)
        except Exception:
            pass

    def save_agent_plan(self, plan: Any) -> str:
        """Upsert an AgentPlan header and all of its step records."""
        now = utc_now_iso()
        self.db.upsert_row(
            "agent_plans",
            {
                "plan_id": plan.plan_id,
                "goal": plan.goal,
                "summary": plan.summary,
                "execution_order_json": json.dumps(list(plan.execution_order)),
                "status": plan.status,
                "created_at": plan.created_at,
                "updated_at": now,
            },
            conflict_cols=["plan_id"],
            pk_col="plan_id",
        )

        for idx, step in enumerate(plan.steps):
            verification_json = (
                json.dumps(step.verification.model_dump())
                if step.verification is not None
                else None
            )
            self.db.upsert_row(
                "agent_plan_steps",
                {
                    "plan_id": plan.plan_id,
                    "step_id": step.step_id,
                    "step_order": idx + 1,
                    "title": step.title,
                    "tool_name": step.tool_name,
                    "rationale": step.rationale,
                    "arguments_json": json.dumps(step.arguments),
                    "depends_on_json": json.dumps(list(step.depends_on)),
                    "requires_approval": 1 if step.requires_approval else 0,
                    "status": step.status,
                    "filename": step.filename,
                    "saved_path": step.saved_path,
                    "output_title": step.output_title,
                    "output_summary": step.output_summary,
                    "record_id": step.record_id,
                    "verification_json": verification_json,
                    "error": step.error,
                    "started_at": step.started_at,
                    "finished_at": step.finished_at,
                },
                conflict_cols=["plan_id", "step_id"],
            )
        self._invalidate_wf_plans()
        return str(plan.plan_id)

    def record_approval(
        self,
        plan_id: str,
        step_id: str,
        decision: str,
        reason: str = "",
    ) -> int:
        """Persist an explicit user approval or rejection decision."""
        row_id = self.db.insert_row(
            "agent_approvals",
            {
                "plan_id": plan_id,
                "step_id": step_id,
                "decision": decision,
                "reason": reason.strip()[:400],
                "decided_at": utc_now_iso(),
            },
        )
        self._invalidate_wf_plans()
        return row_id

    def list_agent_plans(self, limit: int = 25) -> list[dict[str, Any]]:
        rows = self.db.select_rows(
            "agent_plans",
            order_by="created_at",
            desc=True,
            limit=int(limit),
        )
        if not rows:
            return rows
        plan_ids = [r["plan_id"] for r in rows]
        step_rows = self.db.select_rows(
            "agent_plan_steps",
            in_filters={"plan_id": plan_ids},
            columns="plan_id,status",
        )
        counts_by_plan: dict[str, dict[str, int]] = defaultdict(
            lambda: {"total_steps": 0, "verified_steps": 0, "failed_steps": 0}
        )
        for s in step_rows:
            c = counts_by_plan[s["plan_id"]]
            c["total_steps"] += 1
            if s.get("status") == "verified":
                c["verified_steps"] += 1
            elif s.get("status") == "failed":
                c["failed_steps"] += 1

        for row in rows:
            row["execution_order"] = json.loads(row.get("execution_order_json") or "[]")
            row.update(counts_by_plan.get(row["plan_id"], {"total_steps": 0, "verified_steps": 0, "failed_steps": 0}))
        return rows

    def list_agent_plans_with_details(self, limit: int = 15) -> list[dict[str, Any]]:
        """Fetch recent agent plans with steps, approvals, and logs in 4 queries (no N+1)."""
        plans = self.list_agent_plans(limit=limit)
        if not plans:
            return []
        plan_ids = [str(p["plan_id"]) for p in plans]
        steps_by_plan: dict[str, list[dict[str, Any]]] = defaultdict(list)
        approvals_by_plan: dict[str, list[dict[str, Any]]] = defaultdict(list)
        logs_by_plan: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for s in self.db.select_rows(
            "agent_plan_steps",
            in_filters={"plan_id": plan_ids},
            order_by="step_order",
        ):
            s["arguments"] = json.loads(s.get("arguments_json") or "{}")
            s["depends_on"] = json.loads(s.get("depends_on_json") or "[]")
            s["requires_approval"] = bool(s.get("requires_approval"))
            s["verification"] = json.loads(s["verification_json"]) if s.get("verification_json") else None
            steps_by_plan[str(s["plan_id"])].append(s)

        for ap in self.db.select_rows(
            "agent_approvals",
            in_filters={"plan_id": plan_ids},
            order_by="id",
        ):
            approvals_by_plan[str(ap["plan_id"])].append(ap)

        for lg in self.db.select_rows(
            "agent_execution_logs",
            in_filters={"plan_id": plan_ids},
            order_by="id",
        ):
            lg["metadata"] = json.loads(lg.get("metadata_json") or "{}")
            logs_by_plan[str(lg["plan_id"])].append(lg)

        enriched: list[dict[str, Any]] = []
        for p in plans:
            pid = str(p["plan_id"])
            item = dict(p)
            item["steps"] = steps_by_plan.get(pid, [])
            item["approvals"] = approvals_by_plan.get(pid, [])
            item["execution_logs"] = logs_by_plan.get(pid, [])[-100:]
            enriched.append(item)
        return enriched

    def get_agent_plan_detail(self, plan_id: str) -> Optional[dict[str, Any]]:
        plan = self.db.select_one("agent_plans", filters={"plan_id": plan_id})
        if not plan:
            return None
        plan["execution_order"] = json.loads(plan.get("execution_order_json") or "[]")
        steps = self.db.select_rows(
            "agent_plan_steps",
            filters={"plan_id": plan_id},
            order_by="step_order",
        )
        for s in steps:
            s["arguments"] = json.loads(s.get("arguments_json") or "{}")
            s["depends_on"] = json.loads(s.get("depends_on_json") or "[]")
            s["requires_approval"] = bool(s.get("requires_approval"))
            s["verification"] = json.loads(s["verification_json"]) if s.get("verification_json") else None
        plan["steps"] = steps
        plan["approvals"] = self.db.select_rows(
            "agent_approvals",
            filters={"plan_id": plan_id},
            order_by="id",
        )
        plan["execution_logs"] = self.list_execution_logs(plan_id, limit=100)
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
        row_id = self.db.insert_row(
            "agent_execution_logs",
            {
                "plan_id": plan_id,
                "step_id": step_id,
                "event_type": event_type.strip(),
                "status": status.strip(),
                "attempt": max(1, int(attempt)),
                "message": message.strip()[:800],
                "metadata_json": json.dumps(metadata or {}),
                "created_at": utc_now_iso(),
            },
        )
        self._invalidate_wf_plans()
        return row_id

    def list_execution_logs(self, plan_id: str, limit: int = 60) -> list[dict[str, Any]]:
        rows = self.db.select_rows(
            "agent_execution_logs",
            filters={"plan_id": plan_id},
            order_by="id",
            limit=int(limit),
        )
        for row in rows:
            row["metadata"] = json.loads(row.get("metadata_json") or "{}")
        return rows

    def delete_agent_plan(self, plan_id: str) -> bool:
        existing = self.db.select_one("agent_plans", filters={"plan_id": plan_id}, columns="plan_id")
        if not existing:
            return False
        self.db.delete_rows("agent_plans", filters={"plan_id": plan_id})
        self._invalidate_wf_plans()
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
        sprint_rows = self.db.select_rows(
            "sprints",
            in_filters={"status": ["completed", "partial", "interrupted"]},
            order_by="start_time",
            desc=True,
            limit=40,
            columns="id,task_name,detected_blocker,status,outcome,reflection,completed_steps,total_steps,actual_duration_sec,start_time",
        )
        matched_sprints = sorted(
            [(sc, r) for r in sprint_rows if (sc := _score(f"{r['task_name']} {r.get('reflection', '')}")) > 0],
            key=lambda x: (-x[0], x[1]["start_time"]),
        )[:limit]

        # Task analyses
        analysis_rows = self.db.select_rows(
            "task_analyses",
            order_by="created_at",
            desc=True,
            limit=40,
            columns="id,raw_task,task_summary,detected_blocker,first_action,recommended_intervention,created_at",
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

    # ─────────────────────────────────────────────────────────────────────
    # Milestone B: Persistent Task Outcome Contracts & Checklist Items
    # ─────────────────────────────────────────────────────────────────────

    def save_task_contract(self, contract: Any) -> str:
        """Upsert a TaskOutcomeContract and its checklist items."""
        from services.models import TaskOutcomeContract

        c: TaskOutcomeContract = (
            contract
            if isinstance(contract, TaskOutcomeContract)
            else TaskOutcomeContract.model_validate(contract)
        )
        now = utc_now_iso()
        self.db.upsert_row(
            "task_contracts",
            {
                "contract_id": c.contract_id,
                "task_title": c.task_title,
                "original_instruction": c.original_instruction,
                "desired_outcome": c.desired_outcome,
                "blocker_category": c.blocker_category,
                "definition_of_done": c.definition_of_done,
                "missing_information_json": json.dumps(c.missing_information),
                "first_action": c.first_action,
                "required_actions_json": json.dumps(c.required_actions),
                "dependencies_json": json.dumps(c.dependencies),
                "selected_tools_json": json.dumps(c.selected_tools),
                "approval_requirements_json": json.dumps(c.approval_requirements),
                "execution_status": c.execution_status,
                "generated_artifacts_json": json.dumps(c.generated_artifacts),
                "verification_checks_json": json.dumps(c.verification_checks),
                "execution_records_json": json.dumps([r.model_dump() for r in c.execution_records]),
                "final_outcome": c.final_outcome,
                "advisory_classification_json": (
                    json.dumps(c.advisory_outcome_classification)
                    if c.advisory_outcome_classification is not None
                    else None
                ),
                "linked_analysis_id": c.linked_analysis_id,
                "linked_plan_id": c.linked_plan_id,
                "linked_sprint_id": c.linked_sprint_id,
                "source_reference": c.source_reference,
                "created_at": c.created_at or now,
                "updated_at": now,
            },
            conflict_cols=["contract_id"],
            pk_col="contract_id",
        )
        if c.checklist_items:
            self.upsert_checklist_items(c.contract_id, c.checklist_items)
        return c.contract_id

    def upsert_checklist_items(self, contract_id: str, items: list[Any]) -> None:
        """Persist ordered checklist items for a contract without dropping existing history."""
        from services.models import ChecklistItem

        now = utc_now_iso()
        for idx, raw in enumerate(items):
            item = raw if isinstance(raw, ChecklistItem) else ChecklistItem.model_validate(raw)
            self.db.upsert_row(
                "task_checklist_items",
                {
                    "contract_id": contract_id,
                    "item_id": item.item_id,
                    "item_order": idx,
                    "title": item.title,
                    "actor_type": item.actor_type,
                    "depends_on_json": json.dumps(item.depends_on),
                    "status": item.status,
                    "evidence": item.evidence,
                    "updated_at": item.updated_at or now,
                },
                conflict_cols=["contract_id", "item_id"],
            )

    def get_checklist_items(self, contract_id: str) -> list[dict[str, Any]]:
        rows = self.db.select_rows(
            "task_checklist_items",
            filters={"contract_id": contract_id},
            order_by="item_order",
            columns="id,item_order,item_id,title,actor_type,depends_on_json,status,evidence,updated_at",
        )
        rows.sort(key=lambda r: (int(r.get("item_order") or 0), int(r.get("id") or 0)))
        return [
            {
                "item_id": r["item_id"],
                "title": r["title"],
                "actor_type": r["actor_type"],
                "depends_on": json.loads(r.get("depends_on_json") or "[]"),
                "status": r["status"],
                "evidence": r.get("evidence") or "",
                "updated_at": r.get("updated_at"),
            }
            for r in rows
        ]

    def update_checklist_item_status(
        self,
        contract_id: str,
        item_id: str,
        status: str,
        evidence: str = "",
    ) -> bool:
        """Update a single checklist item's completion status and optional evidence note."""
        allowed = {"pending", "in_progress", "completed", "blocked"}
        if status not in allowed:
            raise ValueError(f"Invalid checklist status '{status}'. Allowed: {sorted(allowed)}.")
        existing = self.db.select_one(
            "task_checklist_items",
            filters={"contract_id": contract_id, "item_id": item_id},
            columns="id",
        )
        if not existing:
            return False
        self.db.update_rows(
            "task_checklist_items",
            {
                "status": status,
                "evidence": (evidence or "").strip()[:600],
                "updated_at": utc_now_iso(),
            },
            filters={"contract_id": contract_id, "item_id": item_id},
        )
        return True

    def get_task_contract(self, contract_id: str) -> Optional[dict[str, Any]]:
        """Load a complete TaskOutcomeContract dict with checklist items."""
        row = self.db.select_one("task_contracts", filters={"contract_id": contract_id})
        if not row:
            return None
        adv_raw = row.get("advisory_classification_json")
        return {
            "contract_id": row["contract_id"],
            "task_title": row["task_title"],
            "original_instruction": row["original_instruction"],
            "desired_outcome": row["desired_outcome"],
            "blocker_category": row["blocker_category"],
            "definition_of_done": row["definition_of_done"],
            "missing_information": json.loads(row.get("missing_information_json") or "[]"),
            "first_action": row.get("first_action") or "",
            "required_actions": json.loads(row.get("required_actions_json") or "[]"),
            "dependencies": json.loads(row.get("dependencies_json") or "{}"),
            "selected_tools": json.loads(row.get("selected_tools_json") or "[]"),
            "approval_requirements": json.loads(row.get("approval_requirements_json") or "[]"),
            "execution_status": row["execution_status"],
            "generated_artifacts": json.loads(row.get("generated_artifacts_json") or "[]"),
            "verification_checks": json.loads(row.get("verification_checks_json") or "[]"),
            "execution_records": json.loads(row.get("execution_records_json") or "[]"),
            "checklist_items": self.get_checklist_items(contract_id),
            "final_outcome": row.get("final_outcome") or "",
            "advisory_outcome_classification": json.loads(adv_raw) if adv_raw else None,
            "linked_analysis_id": row.get("linked_analysis_id"),
            "linked_plan_id": row.get("linked_plan_id"),
            "linked_sprint_id": row.get("linked_sprint_id"),
            "source_reference": row.get("source_reference") or "",
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_task_contracts(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.db.select_rows(
            "task_contracts",
            order_by="updated_at",
            desc=True,
            limit=int(limit),
            columns="contract_id,task_title,blocker_category,execution_status,linked_analysis_id,linked_plan_id,linked_sprint_id,source_reference,created_at,updated_at",
        )
        if not rows:
            return rows
        cids = [r["contract_id"] for r in rows]
        items = self.db.select_rows(
            "task_checklist_items",
            in_filters={"contract_id": cids},
            columns="contract_id,status",
        )
        counts: dict[str, dict[str, int]] = defaultdict(lambda: {"total_items": 0, "completed_items": 0})
        for it in items:
            c = counts[it["contract_id"]]
            c["total_items"] += 1
            if it.get("status") == "completed":
                c["completed_items"] += 1
        for r in rows:
            r.update(counts.get(r["contract_id"], {"total_items": 0, "completed_items": 0}))
        return rows

    def delete_task_contract(self, contract_id: str) -> bool:
        existing = self.db.select_one(
            "task_contracts",
            filters={"contract_id": contract_id},
            columns="contract_id",
        )
        if not existing:
            return False
        self.db.delete_rows("task_contracts", filters={"contract_id": contract_id})
        return True


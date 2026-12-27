"""Milestone 22: Centralized Sequential Workflow State Manager.

Enforces strict stage progression across DoneSprint:
  1. task_intake      -> Overview (submit valid text, voice, or confirmed doc)
  2. task_analysis    -> Task Analysis (review & explicitly confirm analysis)
  3. action_center    -> AI Action Center · Plan (generate/validate plan)
  4. approval         -> AI Action Center · Approval (explicit approve/reject)
  5. execution        -> AI Action Center · Execution & Verification (execute & verify)
  6. focus_sprint     -> Focus Sprint (15-min manual sprint for remaining work)
  7. history          -> Sprint History (review & resume saved tasks)

Every page renderer, sidebar control, and shortcut button checks this manager
before allowing navigation or stage actions.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import uuid
from typing import Any, Iterator, Literal, Optional

from pydantic import BaseModel, Field

from database.db import Database, get_db, utc_now_iso
from services.agent_orchestrator import AgentOrchestratorService, AgentPlan, execution_fingerprint

WORKFLOW_SETTING_KEY = "workflow_store_v1"

_UNSET: Any = object()


class _WorkflowRequestCache:
    """Ephemeral per-request cache keyed strictly by (user_id, resolved_db_path)."""

    def __init__(self) -> None:
        self.stores: dict[tuple[str, str], WorkflowStore] = {}
        self.reconciled_tasks: dict[tuple[str, str], Optional[WorkflowTaskState]] = {}
        self.plan_details: dict[tuple[str, str, str], Optional[dict[str, Any]]] = {}

    def clear(self) -> None:
        self.stores.clear()
        self.reconciled_tasks.clear()
        self.plan_details.clear()

    def clear_plans(self) -> None:
        self.plan_details.clear()
        self.reconciled_tasks.clear()


_REQUEST_CACHE_VAR: contextvars.ContextVar[Optional[_WorkflowRequestCache]] = contextvars.ContextVar(
    "donesprint_wf_request_cache",
    default=None,
)


def invalidate_workflow_request_cache(*, plans_only: bool = False) -> None:
    """Invalidate the current rerun's workflow cache immediately after any DB write."""
    cache = _REQUEST_CACHE_VAR.get()
    if cache is None:
        return
    if plans_only:
        cache.clear_plans()
    else:
        cache.clear()


def get_cached_plan_detail(db: Database, plan_id: str) -> Optional[dict[str, Any]]:
    """Return cached plan detail for current user+request when inside workflow_request_scope."""
    cache = _REQUEST_CACHE_VAR.get()
    uid = db.user_id or ""
    if cache is not None and uid:
        key = (uid, str(db._resolved_db_path), str(plan_id))
        if key in cache.plan_details:
            val = cache.plan_details[key]
            return dict(val) if val is not None else None
    from services.history_service import HistoryService

    detail = HistoryService(db=db).get_agent_plan_detail(plan_id)
    if cache is not None and uid:
        key = (uid, str(db._resolved_db_path), str(plan_id))
        cache.plan_details[key] = dict(detail) if detail is not None else None
    return detail


@contextlib.contextmanager
def workflow_request_scope() -> Iterator[_WorkflowRequestCache]:
    """Activate a fresh, isolated per-rerun workflow cache and always clean it up."""
    cache = _WorkflowRequestCache()
    token = _REQUEST_CACHE_VAR.set(cache)
    try:
        yield cache
    finally:
        cache.clear()
        _REQUEST_CACHE_VAR.reset(token)

WorkflowStageKey = Literal[
    "task_intake",
    "task_analysis",
    "action_center",
    "approval",
    "execution",
    "focus_sprint",
    "history",
]

StageVisualStatus = Literal["completed", "current", "locked", "available"]

STAGE_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "stage": "task_intake",
        "step_num": 1,
        "label": "1. Task Intake",
        "page": "Overview",
        "subtab": None,
    },
    {
        "stage": "task_analysis",
        "step_num": 2,
        "label": "2. Task Analysis",
        "page": "Task Analysis",
        "subtab": None,
    },
    {
        "stage": "action_center",
        "step_num": 3,
        "label": "3. AI Action Center",
        "page": "AI Action Center",
        "subtab": "plan",
    },
    {
        "stage": "approval",
        "step_num": 4,
        "label": "4. Approval",
        "page": "AI Action Center",
        "subtab": "approval",
    },
    {
        "stage": "execution",
        "step_num": 5,
        "label": "5. Execution & Verification",
        "page": "AI Action Center",
        "subtab": "execution",
    },
    {
        "stage": "focus_sprint",
        "step_num": 6,
        "label": "6. Focus Sprint",
        "page": "Focus Sprint",
        "subtab": None,
    },
    {
        "stage": "history",
        "step_num": 7,
        "label": "7. History",
        "page": "Sprint History",
        "subtab": None,
    },
)

STAGE_BY_KEY: dict[str, dict[str, Any]] = {d["stage"]: d for d in STAGE_DEFINITIONS}
PAGE_TO_DEFAULT_STAGE: dict[str, str] = {
    "Overview": "task_intake",
    "Task Analysis": "task_analysis",
    "AI Action Center": "action_center",
    "Focus Sprint": "focus_sprint",
    "Sprint History": "history",
}
UTILITY_PAGES: frozenset[str] = frozenset({"Productivity Insights", "Settings"})


class WorkflowGateError(Exception):
    """Raised when a workflow action violates stage prerequisites or requires approval."""


class WorkflowValidationError(ValueError):
    """Raised when stage inputs fail validation."""


def compute_task_hash(task_text: str, extra_context: str = "", source_reference: str = "") -> str:
    canonical = json.dumps(
        {
            "task_text": " ".join((task_text or "").strip().split()),
            "extra_context": " ".join((extra_context or "").strip().split()),
            "source_reference": (source_reference or "").strip(),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:20]


def compute_analysis_hash(summary: dict[str, Any]) -> str:
    relevant = {
        "task_summary": str(summary.get("task_summary") or "").strip(),
        "detected_blocker": str(summary.get("detected_blocker") or "").strip(),
        "recommended_intervention": str(summary.get("recommended_intervention") or "").strip(),
        "first_action": str(summary.get("first_action") or "").strip(),
        "success_criteria": str(summary.get("success_criteria") or "").strip(),
        "action_steps": [str(x).strip() for x in (summary.get("action_steps") or []) if str(x).strip()],
    }
    canonical = json.dumps(relevant, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:20]


def _step_input_hash(tool_name: str, arguments: dict[str, Any]) -> str:
    return execution_fingerprint(tool_name, arguments or {})


class WorkflowTaskState(BaseModel):
    """Persisted sequential workflow state for a single user-owned task."""

    task_id: str
    user_id: str
    task_text: str = ""
    task_context: str = ""
    task_hash: str = ""
    intake_source: Literal["text", "voice", "document", "example"] = "text"
    source_reference: str = ""
    task_submitted: bool = False

    analysis_id: Optional[int] = None
    analysis_summary: Optional[dict[str, Any]] = None
    analysis_hash: str = ""
    analysis_version: int = 0
    analysis_confirmed: bool = False
    analysis_confirmed_at: Optional[str] = None

    plan_id: Optional[str] = None
    plan_version: int = 0
    plan_analysis_version: int = 0
    plan_exists: bool = False

    step_approval_hashes: dict[str, str] = Field(default_factory=dict)
    approvals_complete: bool = False

    execution_status: str = "not_started"
    execution_completed: bool = False
    verification_evidence: list[dict[str, Any]] = Field(default_factory=list)

    linked_contract_id: Optional[str] = None
    linked_sprint_id: Optional[int] = None
    workflow_completed: bool = False
    current_stage: WorkflowStageKey = "task_intake"
    stale_notice: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class WorkflowStore(BaseModel):
    """Per-user persisted collection of workflow tasks."""

    active_task_id: Optional[str] = None
    tasks: dict[str, WorkflowTaskState] = Field(default_factory=dict)


class WorkflowStageInfo(BaseModel):
    stage: WorkflowStageKey
    step_num: int
    label: str
    page: str
    subtab: Optional[str] = None
    status: StageVisualStatus
    unlocked: bool
    lock_reason: str = ""


class NavigationDecision(BaseModel):
    allowed: bool
    reason: str = ""
    target: str
    redirect_stage: WorkflowStageKey = "task_intake"
    redirect_page: str = "Overview"
    redirect_subtab: Optional[str] = None


class WorkflowManager:
    """Centralized prerequisite checker, invalidation engine, and DB-backed workflow store."""

    def __init__(self, db: Optional[Database] = None) -> None:
        self._db = db

    @property
    def db(self) -> Database:
        return self._db if self._db is not None else get_db()

    def _require_user(self) -> str:
        uid = self.db.user_id
        if not uid:
            raise PermissionError("Authentication is required before accessing workflow state.")
        return uid

    def _cache_key(self) -> Optional[tuple[str, str]]:
        uid = self.db.user_id
        if not uid:
            return None
        return (uid, str(self.db._resolved_db_path))

    def load_store(self) -> WorkflowStore:
        uid = self.db.user_id
        if not uid:
            return WorkflowStore()
        cache = _REQUEST_CACHE_VAR.get()
        ckey = self._cache_key()
        if cache is not None and ckey is not None and ckey in cache.stores:
            return cache.stores[ckey].model_copy(deep=True)

        raw = self.db.get_setting(WORKFLOW_SETTING_KEY)
        if not raw:
            empty = WorkflowStore()
            if cache is not None and ckey is not None:
                cache.stores[ckey] = empty.model_copy(deep=True)
            return empty
        try:
            payload = json.loads(raw)
            store = WorkflowStore.model_validate(payload)
            # Enforce strict tenant consistency even against tampered local JSON
            scoped_tasks = {
                tid: t for tid, t in store.tasks.items() if t.user_id == uid
            }
            active_id = store.active_task_id if store.active_task_id in scoped_tasks else None
            result = WorkflowStore(active_task_id=active_id, tasks=scoped_tasks)
        except Exception:
            result = WorkflowStore()
        if cache is not None and ckey is not None:
            cache.stores[ckey] = result.model_copy(deep=True)
        return result

    def save_store(self, store: WorkflowStore) -> None:
        uid = self._require_user()
        # Keep only the 25 most recently updated tasks for this user
        items = sorted(
            ((tid, t) for tid, t in store.tasks.items() if t.user_id == uid),
            key=lambda kv: kv[1].updated_at,
            reverse=True,
        )[:25]
        trimmed_tasks = dict(items)
        active_id = store.active_task_id if store.active_task_id in trimmed_tasks else None
        clean_store = WorkflowStore(active_task_id=active_id, tasks=trimmed_tasks)
        self.db.set_setting(WORKFLOW_SETTING_KEY, json.dumps(clean_store.model_dump()))
        cache = _REQUEST_CACHE_VAR.get()
        ckey = self._cache_key()
        if cache is not None and ckey is not None:
            cache.stores[ckey] = clean_store.model_copy(deep=True)
            cache.reconciled_tasks.pop(ckey, None)

    def _save_task(self, store: WorkflowStore, task: WorkflowTaskState, *, make_active: bool = True) -> WorkflowTaskState:
        task.updated_at = utc_now_iso()
        store.tasks[task.task_id] = task
        if make_active:
            store.active_task_id = task.task_id
        self.save_store(store)
        return task

    def _reconcile_task(self, task: WorkflowTaskState) -> WorkflowTaskState:
        """Re-verify persisted workflow milestones against real DB plan/verification records."""
        if not task.task_submitted or len((task.task_text or "").strip()) < 5:
            task.task_submitted = False
            task.analysis_confirmed = False
            task.plan_exists = False
            task.approvals_complete = False
            task.execution_completed = False
            task.workflow_completed = False
            task.current_stage = "task_intake"
            return task

        if not task.analysis_summary or not task.analysis_confirmed:
            task.analysis_confirmed = False
            task.plan_exists = False
            task.approvals_complete = False
            task.execution_completed = False
            task.workflow_completed = False
            task.current_stage = "task_analysis"
            return task

        if task.plan_analysis_version != task.analysis_version:
            task.plan_exists = False
            task.plan_id = None
            task.approvals_complete = False
            task.step_approval_hashes = {}
            task.execution_completed = False
            task.execution_status = "not_started"
            task.verification_evidence = []
            task.workflow_completed = False
            task.current_stage = "action_center"
            return task

        if task.plan_id:
            plan_dict = get_cached_plan_detail(self.db, task.plan_id)
            if plan_dict is None:
                # Persisted plan was deleted or missing -> do not trust stale completion flags
                task.plan_exists = False
                task.plan_id = None
                task.approvals_complete = False
                task.step_approval_hashes = {}
                task.execution_completed = False
                task.execution_status = "not_started"
                task.verification_evidence = []
                task.workflow_completed = False
                task.current_stage = "action_center"
                return task

            plan = AgentPlan.model_validate(plan_dict)
            return self._apply_plan_checks(task, plan, save=False)

        if not task.plan_exists:
            task.approvals_complete = False
            task.execution_completed = False
            task.workflow_completed = False
            task.current_stage = "action_center"
        return task

    def get_active_task(self, *, reconcile: bool = True) -> Optional[WorkflowTaskState]:
        cache = _REQUEST_CACHE_VAR.get()
        ckey = self._cache_key()
        if reconcile and cache is not None and ckey is not None and ckey in cache.reconciled_tasks:
            cached = cache.reconciled_tasks[ckey]
            return cached.model_copy(deep=True) if cached is not None else None

        store = self.load_store()
        if not store.active_task_id:
            if reconcile and cache is not None and ckey is not None:
                cache.reconciled_tasks[ckey] = None
            return None
        task = store.tasks.get(store.active_task_id)
        if task is None:
            if reconcile and cache is not None and ckey is not None:
                cache.reconciled_tasks[ckey] = None
            return None
        if reconcile:
            before = task.model_dump()
            reconciled = self._reconcile_task(task.model_copy(deep=True))
            if reconciled.model_dump() != before:
                self._save_task(store, reconciled, make_active=True)
            if cache is not None and ckey is not None:
                cache.reconciled_tasks[ckey] = reconciled.model_copy(deep=True)
            return reconciled
        return task

    def start_new_task(self) -> None:
        """Clear the active pointer cleanly without modifying or reopening past tasks."""
        store = self.load_store()
        if self.db.user_id and store.active_task_id is not None:
            store.active_task_id = None
            self.save_store(store)

    def list_tasks(self, *, include_completed: bool = True) -> list[WorkflowTaskState]:
        store = self.load_store()
        tasks = list(store.tasks.values())
        if not include_completed:
            tasks = [t for t in tasks if not t.workflow_completed]
        return sorted(tasks, key=lambda t: t.updated_at, reverse=True)

    def list_incomplete_tasks(self) -> list[WorkflowTaskState]:
        return self.list_tasks(include_completed=False)

    def list_completed_tasks(self) -> list[WorkflowTaskState]:
        return [t for t in self.list_tasks(include_completed=True) if t.workflow_completed]

    def resume_task(self, task_id: str) -> WorkflowTaskState:
        """Restore an incomplete or completed user task at its exact reconciled workflow stage."""
        uid = self._require_user()
        store = self.load_store()
        task = store.tasks.get(task_id)
        if task is None or task.user_id != uid:
            raise WorkflowValidationError("Requested task was not found for your account.")
        reconciled = self._reconcile_task(task.model_copy(deep=True))
        return self._save_task(store, reconciled, make_active=True)

    def submit_task(
        self,
        task_text: str,
        *,
        extra_context: str = "",
        intake_source: Literal["text", "voice", "document", "example"] = "text",
        source_reference: str = "",
        force_new: bool = False,
    ) -> WorkflowTaskState:
        """Complete Stage 1 (Task Intake). Editing an existing task invalidates Stage 2+."""
        uid = self._require_user()
        cleaned = (task_text or "").strip()
        if len(cleaned) < 5:
            raise WorkflowValidationError("Please submit a clearer task description (at least 5 characters).")

        clean_ctx = (extra_context or "").strip()
        clean_src = (source_reference or "").strip()
        new_hash = compute_task_hash(cleaned, clean_ctx, clean_src)
        store = self.load_store()
        active = store.tasks.get(store.active_task_id) if store.active_task_id else None

        # Never silently reopen or reuse a completed task for a new intake submission
        if active is None or active.workflow_completed or force_new:
            task = WorkflowTaskState(
                task_id=f"wf_{uuid.uuid4().hex[:10]}",
                user_id=uid,
                task_text=cleaned,
                task_context=clean_ctx,
                task_hash=new_hash,
                intake_source=intake_source,
                source_reference=clean_src,
                task_submitted=True,
                current_stage="task_analysis",
            )
            return self._save_task(store, task, make_active=True)

        if active.task_submitted and active.task_hash == new_hash:
            # Same task re-submitted idempotently: preserve valid progress
            return active

        # Task text or source changed -> invalidate analysis, plans, approvals, and execution
        had_downstream = bool(active.analysis_summary or active.plan_exists or active.analysis_confirmed)
        updated = active.model_copy(
            update={
                "task_text": cleaned,
                "task_context": clean_ctx,
                "task_hash": new_hash,
                "intake_source": intake_source,
                "source_reference": clean_src,
                "task_submitted": True,
                "analysis_id": None,
                "analysis_summary": None,
                "analysis_hash": "",
                "analysis_confirmed": False,
                "analysis_confirmed_at": None,
                "plan_id": None,
                "plan_exists": False,
                "plan_analysis_version": 0,
                "step_approval_hashes": {},
                "approvals_complete": False,
                "execution_status": "not_started",
                "execution_completed": False,
                "verification_evidence": [],
                "linked_contract_id": None,
                "workflow_completed": False,
                "current_stage": "task_analysis",
                "stale_notice": (
                    "Your task was updated, so the previous analysis and execution plan were cleared. "
                    "Please analyze and confirm the updated task to continue."
                    if had_downstream
                    else ""
                ),
            }
        )
        return self._save_task(store, updated, make_active=True)

    def record_analysis(
        self,
        analysis: Any,
        *,
        analysis_id: Optional[int] = None,
        raw_task: str = "",
        extra_context: str = "",
    ) -> WorkflowTaskState:
        """Record newly generated Task Analysis (always unconfirmed until user clicks Confirm)."""
        self._require_user()
        an_dict = analysis.model_dump() if hasattr(analysis, "model_dump") else dict(analysis)
        store = self.load_store()
        active = store.tasks.get(store.active_task_id) if store.active_task_id else None

        if active is None or active.workflow_completed:
            text_seed = (raw_task or an_dict.get("task_summary") or "").strip()
            active = self.submit_task(text_seed, extra_context=extra_context, force_new=True)
            store = self.load_store()
        elif not active.task_submitted:
            raise WorkflowGateError("Please submit your task first.")

        new_a_hash = compute_analysis_hash(an_dict)
        next_ver = active.analysis_version + 1
        updated = active.model_copy(
            update={
                "analysis_id": analysis_id if analysis_id is not None else active.analysis_id,
                "analysis_summary": an_dict,
                "analysis_hash": new_a_hash,
                "analysis_version": next_ver,
                "analysis_confirmed": False,
                "analysis_confirmed_at": None,
                "plan_id": None,
                "plan_exists": False,
                "plan_analysis_version": 0,
                "step_approval_hashes": {},
                "approvals_complete": False,
                "execution_status": "not_started",
                "execution_completed": False,
                "verification_evidence": [],
                "workflow_completed": False,
                "current_stage": "task_analysis",
                "stale_notice": (
                    "Task Analysis was refreshed. Review and confirm it to generate a matching plan."
                    if active.plan_exists
                    else ""
                ),
            }
        )
        return self._save_task(store, updated, make_active=True)

    def edit_analysis(self, updates: dict[str, Any]) -> WorkflowTaskState:
        """Edit Task Analysis fields; invalidates any dependent plan & requires re-confirmation."""
        self._require_user()
        store = self.load_store()
        active = store.tasks.get(store.active_task_id) if store.active_task_id else None
        if active is None or not active.task_submitted or not active.analysis_summary:
            raise WorkflowGateError("Analyze your task first before editing the analysis.")
        if active.workflow_completed:
            raise WorkflowGateError("Completed tasks are archived. Start a new task to make changes.")

        merged = dict(active.analysis_summary)
        for key in (
            "task_summary",
            "detected_blocker",
            "recommended_intervention",
            "first_action",
            "success_criteria",
            "action_steps",
        ):
            if key in updates and updates[key] is not None:
                merged[key] = updates[key]

        new_hash = compute_analysis_hash(merged)
        if new_hash == active.analysis_hash:
            return active

        had_plan = bool(active.plan_exists)
        updated = active.model_copy(
            update={
                "analysis_summary": merged,
                "analysis_hash": new_hash,
                "analysis_version": active.analysis_version + 1,
                "analysis_confirmed": False,
                "analysis_confirmed_at": None,
                "plan_id": None,
                "plan_exists": False,
                "plan_analysis_version": 0,
                "step_approval_hashes": {},
                "approvals_complete": False,
                "execution_status": "not_started",
                "execution_completed": False,
                "verification_evidence": [],
                "workflow_completed": False,
                "current_stage": "task_analysis",
                "stale_notice": (
                    "Task Analysis changed, so the previous execution plan was invalidated. "
                    "Confirm your updated analysis and regenerate the plan."
                    if had_plan
                    else "Task Analysis updated. Confirm Task Analysis to continue."
                ),
            }
        )
        return self._save_task(store, updated, make_active=True)

    def confirm_analysis(self) -> WorkflowTaskState:
        """Explicit user confirmation completing Stage 2 and unlocking AI Action Center."""
        self._require_user()
        store = self.load_store()
        active = store.tasks.get(store.active_task_id) if store.active_task_id else None
        if active is None or not active.task_submitted:
            raise WorkflowGateError("Please submit your task first.")
        if not active.analysis_summary:
            raise WorkflowGateError("Run Task Analysis before confirming.")
        if active.workflow_completed:
            return active

        updated = active.model_copy(
            update={
                "analysis_confirmed": True,
                "analysis_confirmed_at": utc_now_iso(),
                "stale_notice": "",
                "current_stage": "action_center" if not active.plan_exists else active.current_stage,
            }
        )
        return self._save_task(store, updated, make_active=True)

    def attach_plan(self, plan: AgentPlan, *, contract_id: Optional[str] = None) -> WorkflowTaskState:
        """Attach a validated AgentPlan to the active confirmed Task Analysis."""
        self._require_user()
        store = self.load_store()
        active = store.tasks.get(store.active_task_id) if store.active_task_id else None
        if active is None or not active.task_submitted:
            raise WorkflowGateError("Please submit your task first.")
        if not active.analysis_confirmed:
            raise WorkflowGateError("Complete and confirm Task Analysis to continue.")
        if active.workflow_completed:
            raise WorkflowGateError("This task is already completed. Start a new task first.")

        updated = active.model_copy(
            update={
                "plan_id": plan.plan_id,
                "plan_version": active.plan_version + 1,
                "plan_analysis_version": active.analysis_version,
                "plan_exists": True,
                "step_approval_hashes": {},
                "approvals_complete": False,
                "execution_status": "not_started",
                "execution_completed": False,
                "verification_evidence": [],
                "linked_contract_id": contract_id or active.linked_contract_id,
                "stale_notice": "",
            }
        )
        checked = self._apply_plan_checks(updated, plan, save=False)
        return self._save_task(store, checked, make_active=True)

    def _apply_plan_checks(
        self,
        task: WorkflowTaskState,
        plan: AgentPlan,
        *,
        save: bool = True,
    ) -> WorkflowTaskState:
        """Compute honest approval, input-hash, execution, and verification flags from real steps."""
        hashes = dict(task.step_approval_hashes)
        invalidated_any = False

        for step in plan.steps:
            cur_hash = _step_input_hash(step.tool_name, step.arguments)
            if step.status == "approved":
                prev_hash = hashes.get(step.step_id)
                if prev_hash is None:
                    hashes[step.step_id] = cur_hash
                elif prev_hash != cur_hash:
                    # Input was mutated outside workflow helper -> revoke approval cleanly!
                    step.status = "proposed"
                    hashes.pop(step.step_id, None)
                    invalidated_any = True
            elif step.status in ("proposed", "rejected"):
                hashes.pop(step.step_id, None)
            elif step.status == "verified":
                # Never trust verified without real verification object + verified=True
                if not (step.verification and step.verification.verified):
                    step.status = "failed"
                    step.error = "Verification evidence was missing or incomplete."
                    invalidated_any = True

        all_decided = bool(plan.steps) and all(
            (not s.requires_approval) or (s.status != "proposed") for s in plan.steps
        )
        any_approved_waiting = any(s.status == "approved" for s in plan.steps)
        any_running = any(s.status == "running" for s in plan.steps)
        all_rejected = bool(plan.steps) and all(s.status == "rejected" for s in plan.steps)
        any_terminal_outcome = any(
            s.status in ("verified", "failed", "skipped") for s in plan.steps
        )

        # Execution completed ONLY when:
        #   - all approvals decided, AND no approved/running steps remain, AND
        #   - either execution ran (verified/failed/skipped) OR user explicitly rejected all steps
        exec_done = bool(
            all_decided
            and not any_approved_waiting
            and not any_running
            and (any_terminal_outcome or all_rejected)
        )

        evidence: list[dict[str, Any]] = []
        for s in plan.steps:
            if s.verification is not None:
                evidence.append(
                    {
                        "step_id": s.step_id,
                        "tool_name": s.tool_name,
                        "verified": bool(s.verification.verified),
                        "summary": s.verification.summary,
                        "filename": s.filename,
                    }
                )

        if all_rejected:
            exec_status = "rejected_all"
        elif any_running:
            exec_status = "running"
        elif exec_done:
            exec_status = plan.status
        elif any_approved_waiting:
            exec_status = "awaiting_execution"
        else:
            exec_status = "not_started"

        if not all_decided:
            stage: WorkflowStageKey = "approval"
        elif any_approved_waiting or any_running or not exec_done:
            stage = "execution"
        elif task.workflow_completed:
            stage = "history"
        else:
            stage = "focus_sprint"

        notice = task.stale_notice
        if invalidated_any:
            notice = "Action inputs or verification state changed. Please review and re-approve affected steps."

        updated = task.model_copy(
            update={
                "plan_exists": True,
                "step_approval_hashes": hashes,
                "approvals_complete": all_decided and not invalidated_any,
                "execution_status": exec_status,
                "execution_completed": exec_done,
                "verification_evidence": evidence,
                "current_stage": stage,
                "stale_notice": notice,
            }
        )
        if save:
            store = self.load_store()
            return self._save_task(store, updated, make_active=True)
        return updated

    def sync_plan_state(self, plan: AgentPlan, *, contract_id: Optional[str] = None) -> WorkflowTaskState:
        """Synchronize Stage 3/4/5 status after approvals, edits, retries, cancellations, or execution."""
        self._require_user()
        store = self.load_store()
        active = store.tasks.get(store.active_task_id) if store.active_task_id else None
        if active is None or not active.task_submitted:
            raise WorkflowGateError("Please submit your task first.")
        if not active.analysis_confirmed:
            raise WorkflowGateError("Complete and confirm Task Analysis to continue.")
        if active.plan_id != plan.plan_id:
            return self.attach_plan(plan, contract_id=contract_id)
        if contract_id:
            active = active.model_copy(update={"linked_contract_id": contract_id})
        checked = self._apply_plan_checks(active, plan, save=False)
        return self._save_task(store, checked, make_active=True)

    def invalidate_step_approval_on_edit(
        self,
        orchestrator: AgentOrchestratorService,
        plan: AgentPlan,
        step_id: str,
        new_arguments: dict[str, Any],
    ) -> tuple[AgentPlan, WorkflowTaskState]:
        """Edit a step's arguments, revoke prior approval/outputs, and require fresh approval."""
        updated_plan = orchestrator.update_step_arguments(plan, step_id, new_arguments, persist=True)
        store = self.load_store()
        active = store.tasks.get(store.active_task_id) if store.active_task_id else None
        if active is not None and active.plan_id == updated_plan.plan_id:
            active.step_approval_hashes.pop(step_id, None)
            active.stale_notice = (
                f"Inputs changed for step '{step_id}'. Fresh approval is required before execution."
            )
            checked = self._apply_plan_checks(active, updated_plan, save=False)
            checked = self._save_task(store, checked, make_active=True)
            return updated_plan, checked
        return updated_plan, self.sync_plan_state(updated_plan)

    def record_single_tool_execution(
        self,
        *,
        tool_name: str,
        title: str,
        filename: str,
        verified: bool,
        verification_summary: str,
    ) -> WorkflowTaskState:
        """Record an explicitly approved & executed single-tool deliverable under Stages 3-5."""
        self._require_user()
        store = self.load_store()
        active = store.tasks.get(store.active_task_id) if store.active_task_id else None
        if active is None or not active.task_submitted:
            raise WorkflowGateError("Please submit your task first.")
        if not active.analysis_confirmed:
            raise WorkflowGateError("Complete and confirm Task Analysis to continue.")
        if not verified:
            raise WorkflowGateError("Execution could not be verified completed.")

        updated = active.model_copy(
            update={
                "plan_exists": True,
                "plan_version": active.plan_version + 1,
                "plan_analysis_version": active.analysis_version,
                "approvals_complete": True,
                "execution_status": "completed",
                "execution_completed": True,
                "verification_evidence": active.verification_evidence
                + [
                    {
                        "step_id": "single_action",
                        "tool_name": tool_name,
                        "verified": True,
                        "summary": verification_summary,
                        "filename": filename,
                        "title": title,
                    }
                ],
                "current_stage": "focus_sprint",
                "stale_notice": "",
            }
        )
        return self._save_task(store, updated, make_active=True)

    def record_sprint_started(self, sprint_id: int) -> WorkflowTaskState:
        self._require_user()
        store = self.load_store()
        active = store.tasks.get(store.active_task_id) if store.active_task_id else None
        if active is None:
            raise WorkflowGateError("Complete task setup and execution first.")
        nav = self.validate_navigation("focus_sprint")
        if not nav.allowed:
            raise WorkflowGateError(nav.reason)
        updated = active.model_copy(update={"linked_sprint_id": int(sprint_id), "current_stage": "focus_sprint"})
        return self._save_task(store, updated, make_active=True)

    def mark_task_completed(self) -> WorkflowTaskState:
        """Archive the active verified task as completed so future tasks start cleanly."""
        self._require_user()
        store = self.load_store()
        active = store.tasks.get(store.active_task_id) if store.active_task_id else None
        if active is None:
            raise WorkflowGateError("No active task to finalize.")
        if not active.execution_completed:
            raise WorkflowGateError("Complete and verify execution steps before marking this task completed.")
        updated = active.model_copy(update={"workflow_completed": True, "current_stage": "history"})
        return self._save_task(store, updated, make_active=True)

    def _evaluate_stage_lock(self, stage: WorkflowStageKey, task: Optional[WorkflowTaskState]) -> tuple[bool, str, WorkflowStageKey]:
        """Return `(unlocked, plain_english_reason, next_required_stage)` for a stage."""
        if stage == "task_intake":
            return True, "", "task_intake"

        if task is None or not task.task_submitted or len((task.task_text or "").strip()) < 5:
            return False, "Please submit your task first.", "task_intake"

        if stage == "task_analysis":
            return True, "", "task_analysis"

        if not task.analysis_summary or not task.analysis_confirmed:
            return False, "Complete and confirm Task Analysis to continue.", "task_analysis"

        if stage == "action_center":
            return True, "", "action_center"

        if not task.plan_exists or task.plan_analysis_version != task.analysis_version:
            return False, "Create a valid execution plan in AI Action Center to continue.", "action_center"

        if stage == "approval":
            return True, "", "approval"

        if not task.approvals_complete:
            return False, "This action needs your approval. Complete all pending approval decisions first.", "approval"

        if stage == "execution":
            return True, "", "execution"

        if not task.execution_completed:
            return (
                False,
                "Execute and verify your approved actions before moving to Focus Sprint or History.",
                "execution",
            )

        return True, "", stage

    def _is_stage_completed(self, stage: WorkflowStageKey, task: Optional[WorkflowTaskState]) -> bool:
        if task is None:
            return False
        if stage == "task_intake":
            return bool(task.task_submitted and len((task.task_text or "").strip()) >= 5)
        if stage == "task_analysis":
            return bool(task.task_submitted and task.analysis_summary and task.analysis_confirmed)
        if stage == "action_center":
            return bool(
                task.task_submitted
                and task.analysis_confirmed
                and task.plan_exists
                and task.plan_analysis_version == task.analysis_version
            )
        if stage == "approval":
            return bool(self._is_stage_completed("action_center", task) and task.approvals_complete)
        if stage == "execution":
            return bool(self._is_stage_completed("approval", task) and task.execution_completed)
        if stage == "focus_sprint":
            return bool(self._is_stage_completed("execution", task) and task.workflow_completed)
        if stage == "history":
            return bool(task.workflow_completed)
        return False

    def get_snapshot(self, *, reconcile: bool = True) -> tuple[Optional[WorkflowTaskState], list[WorkflowStageInfo]]:
        """Load & reconcile active task once and derive all stage statuses without extra queries."""
        task = self.get_active_task(reconcile=reconcile)
        return task, self.get_stage_statuses(task=task)

    def get_stage_statuses(self, *, task: Any = _UNSET) -> list[WorkflowStageInfo]:
        resolved_task: Optional[WorkflowTaskState] = (
            self.get_active_task(reconcile=True) if task is _UNSET else task
        )
        current_stage: WorkflowStageKey = resolved_task.current_stage if resolved_task else "task_intake"
        infos: list[WorkflowStageInfo] = []
        for meta in STAGE_DEFINITIONS:
            key: WorkflowStageKey = meta["stage"]
            unlocked, reason, _ = self._evaluate_stage_lock(key, resolved_task)
            done = self._is_stage_completed(key, resolved_task)
            if not unlocked:
                vstatus: StageVisualStatus = "locked"
            elif key == current_stage:
                vstatus = "current"
            elif done:
                vstatus = "completed"
            else:
                vstatus = "available"
            infos.append(
                WorkflowStageInfo(
                    stage=key,
                    step_num=meta["step_num"],
                    label=meta["label"],
                    page=meta["page"],
                    subtab=meta["subtab"],
                    status=vstatus,
                    unlocked=unlocked,
                    lock_reason=reason,
                )
            )
        return infos

    def validate_navigation(self, target: str, *, task: Any = _UNSET) -> NavigationDecision:
        """Validate navigation to a stage key or page name against active workflow prerequisites."""
        if target in UTILITY_PAGES:
            return NavigationDecision(
                allowed=True,
                target=target,
                redirect_stage="task_intake",
                redirect_page=target,
                redirect_subtab=None,
            )

        stage_key: Optional[WorkflowStageKey] = None
        if target in STAGE_BY_KEY:
            stage_key = target  # type: ignore[assignment]
        elif target in PAGE_TO_DEFAULT_STAGE:
            stage_key = PAGE_TO_DEFAULT_STAGE[target]  # type: ignore[assignment]

        if stage_key is None:
            return NavigationDecision(
                allowed=False,
                reason="Unknown workspace section. Returning to Task Intake.",
                target=target,
                redirect_stage="task_intake",
                redirect_page="Overview",
            )

        resolved_task: Optional[WorkflowTaskState] = (
            self.get_active_task(reconcile=True) if task is _UNSET else task
        )
        unlocked, reason, req_stage = self._evaluate_stage_lock(stage_key, resolved_task)
        if unlocked:
            meta = STAGE_BY_KEY[stage_key]
            return NavigationDecision(
                allowed=True,
                target=target,
                redirect_stage=stage_key,
                redirect_page=meta["page"],
                redirect_subtab=meta["subtab"],
            )

        req_meta = STAGE_BY_KEY[req_stage]
        return NavigationDecision(
            allowed=False,
            reason=reason,
            target=target,
            redirect_stage=req_stage,
            redirect_page=req_meta["page"],
            redirect_subtab=req_meta["subtab"],
        )


__all__ = [
    "NavigationDecision",
    "PAGE_TO_DEFAULT_STAGE",
    "STAGE_BY_KEY",
    "STAGE_DEFINITIONS",
    "UTILITY_PAGES",
    "WORKFLOW_STAGE_ORDER",
    "WorkflowGateError",
    "WorkflowManager",
    "WorkflowStageInfo",
    "WorkflowStageKey",
    "WorkflowStore",
    "WorkflowTaskState",
    "WorkflowValidationError",
    "compute_analysis_hash",
    "compute_task_hash",
    "get_cached_plan_detail",
    "invalidate_workflow_request_cache",
    "workflow_request_scope",
]

WORKFLOW_STAGE_ORDER: tuple[str, ...] = tuple(d["stage"] for d in STAGE_DEFINITIONS)

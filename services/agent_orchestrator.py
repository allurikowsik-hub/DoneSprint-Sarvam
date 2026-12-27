"""Multi-Step Agent Orchestration Service for DoneSprint (Milestone 5).

Evolves the single-action Action Center into a controlled multi-step agent:
  1. Accepts a natural-language goal.
  2. Uses Sarvam AI (via SarvamClientService) to propose a minimal 1-3 step plan
     using ONLY tools in `ToolRegistry`.
  3. Validates every tool name, Pydantic argument schema, and `depends_on` graph
     (rejects unknown deps, self-refs, duplicate IDs, and cycles).
  4. Tracks explicit step lifecycle states:
       proposed -> approved -> running -> completed -> verified
       (plus rejected, failed, skipped)
  5. Enforces explicit user approval before any step with side effects executes.
  6. Executes approved steps sequentially in topological order, passing concise
     verified upstream output context to downstream steps.
  7. Runs each tool's real structural verifier — NEVER marks a step `verified`
     unless verification passes.
  8. Propagates failures honestly (`failed` -> downstream `skipped`).
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from database.db import utc_now_iso
from services.clock import current_time_line
from services.action_engine import ActionEngineError, ActionEngineService
from services.history_service import HistoryService
from services.models import (
    ActionProposal,
    ChecklistItem,
    ContractStatus,
    ExecutionActionRecord,
    TaskAnalysisResult,
    TaskOutcomeContract,
)
from services.sarvam_client import SarvamClientService, SarvamConfigError, get_sarvam_client, load_prompt
from services.tool_registry import (
    ToolRegistry,
    ToolRegistryError,
    VerificationResult,
    get_tool_registry,
)

StepStatus = Literal[
    "proposed",
    "approved",
    "running",
    "completed",
    "verified",
    "failed",
    "rejected",
    "skipped",
]

PlanStatus = Literal[
    "awaiting_approval",
    "running",
    "completed",
    "partial",
    "failed",
]


def execution_fingerprint(tool_name: str, args: dict[str, Any]) -> str:
    """Deterministic SHA-256 prefix identifying identical tool + argument executions."""
    canonical = json.dumps({"tool": tool_name, "args": args}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _is_retryable_error(exc: Exception) -> bool:
    """Only retry genuinely transient failures — never retry auth, config, or schema rejections."""
    if isinstance(exc, (SarvamConfigError, ToolRegistryError, ActionEngineError)):
        return False
    msg = str(exc).lower()
    non_retryable = ("401", "403", "authentication", "invalid api key", "missing", "rejected", "unsafe")
    if any(tok in msg for tok in non_retryable):
        return False
    transient = ("timeout", "timed out", "429", "502", "503", "504", "temporarily", "connection", "busy", "network")
    return any(tok in msg for tok in transient)


class OrchestrationError(Exception):
    """Raised when a plan is invalid, cyclic, unapproved, or structurally unsafe."""


class AgentPlanStepLLM(BaseModel):
    step_id: str = Field(..., min_length=1, max_length=40)
    title: str = Field(..., min_length=3, max_length=160)
    tool_name: str = Field(..., min_length=2, max_length=80)
    rationale: str = Field(..., min_length=3, max_length=350)
    arguments: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)


class AgentPlanLLMOutput(BaseModel):
    summary: str = Field(..., min_length=5, max_length=500)
    steps: list[AgentPlanStepLLM] = Field(..., min_length=1, max_length=4)


class AgentStep(BaseModel):
    """Tracked execution step inside a multi-step agent plan."""

    step_id: str
    title: str
    tool_name: str
    rationale: str
    arguments: dict[str, Any]
    depends_on: list[str] = Field(default_factory=list)
    requires_approval: bool = True
    status: StepStatus = "proposed"
    filename: Optional[str] = None
    saved_path: Optional[str] = None
    output_title: Optional[str] = None
    output_summary: Optional[str] = None
    record_id: Optional[int] = None
    verification: Optional[VerificationResult] = None
    error: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None


class AgentPlan(BaseModel):
    """Validated multi-step plan managed across approval, execution, and verification."""

    plan_id: str
    goal: str
    summary: str
    steps: list[AgentStep]
    execution_order: list[str]
    status: PlanStatus = "awaiting_approval"
    created_at: str


def resolve_execution_order(steps: list[AgentStep]) -> list[str]:
    """Validate step IDs/dependencies and return a deterministic topological order.

    Rejects duplicate step IDs, unknown dependencies, self-dependencies, and cycles.
    """
    step_ids = [s.step_id for s in steps]
    if len(set(step_ids)) != len(step_ids):
        raise OrchestrationError("Plan contains duplicate step_id values.")

    id_set = set(step_ids)
    in_degree: dict[str, int] = {sid: 0 for sid in step_ids}
    dependents: dict[str, list[str]] = {sid: [] for sid in step_ids}

    for step in steps:
        seen_deps: set[str] = set()
        for dep in step.depends_on:
            if dep == step.step_id:
                raise OrchestrationError(f"Step '{step.step_id}' cannot depend on itself.")
            if dep not in id_set:
                raise OrchestrationError(
                    f"Step '{step.step_id}' depends on unknown step '{dep}'."
                )
            if dep in seen_deps:
                continue
            seen_deps.add(dep)
            dependents[dep].append(step.step_id)
            in_degree[step.step_id] += 1

    # Kahn's algorithm with stable declaration-order tie-breaking
    queue = deque([sid for sid in step_ids if in_degree[sid] == 0])
    order: list[str] = []
    while queue:
        current = queue.popleft()
        order.append(current)
        for nxt in dependents[current]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(order) != len(step_ids):
        raise OrchestrationError("Plan contains a circular dependency between steps.")

    return order


def compute_plan_status(steps: list[AgentStep]) -> PlanStatus:
    """Derive honest overall plan status from individual step statuses."""
    statuses = [s.status for s in steps]
    if not statuses:
        return "failed"
    if any(st == "running" for st in statuses):
        return "running"
    if all(st == "verified" for st in statuses):
        return "completed"
    if any(st in ("proposed", "approved") for st in statuses):
        if any(st in ("verified", "completed", "failed", "rejected", "skipped") for st in statuses):
            return "partial"
        return "awaiting_approval"
    if any(st == "verified" for st in statuses):
        return "partial"
    return "failed"


class AgentOrchestratorService:
    """Plans, validates, gates approval, executes, and verifies multi-step agent plans."""

    def __init__(
        self,
        registry: Optional[ToolRegistry] = None,
        action_engine: Optional[ActionEngineService] = None,
        ai_client: Optional[SarvamClientService] = None,
        history_service: Optional[HistoryService] = None,
    ) -> None:
        self._registry = registry
        self._action_engine = action_engine
        self._ai = ai_client
        self._history = history_service

    @property
    def registry(self) -> ToolRegistry:
        return self._registry if self._registry is not None else get_tool_registry()

    @property
    def action_engine(self) -> ActionEngineService:
        return self._action_engine if self._action_engine is not None else ActionEngineService(ai_client=self._ai)

    @property
    def ai(self) -> SarvamClientService:
        return self._ai if self._ai is not None else get_sarvam_client()

    @property
    def history(self) -> HistoryService:
        if self._history is not None:
            return self._history
        if self._action_engine is not None:
            return HistoryService(db=self._action_engine.db)
        return HistoryService()

    def build_validated_plan(
        self,
        goal: str,
        summary: str,
        raw_steps: list[dict[str, Any] | AgentPlanStepLLM],
    ) -> AgentPlan:
        """Deterministically validate tool names, Pydantic args, and dependency graph."""
        if not raw_steps:
            raise OrchestrationError("Agent plan must contain at least one step.")

        validated_steps: list[AgentStep] = []
        for idx, raw in enumerate(raw_steps):
            parsed = raw if isinstance(raw, AgentPlanStepLLM) else AgentPlanStepLLM.model_validate(raw)
            try:
                tool = self.registry.get(parsed.tool_name)
                clean_args = self.registry.validate_args(parsed.tool_name, parsed.arguments)
            except ToolRegistryError as exc:
                raise OrchestrationError(f"Step '{parsed.step_id}' invalid: {exc}") from exc

            validated_steps.append(
                AgentStep(
                    step_id=parsed.step_id.strip() or f"step_{idx + 1}",
                    title=parsed.title.strip(),
                    tool_name=tool.name,
                    rationale=parsed.rationale.strip(),
                    arguments=clean_args,
                    depends_on=list(parsed.depends_on),
                    requires_approval=tool.requires_approval,
                    status="proposed",
                )
            )

        order = resolve_execution_order(validated_steps)
        return AgentPlan(
            plan_id=str(uuid.uuid4())[:8],
            goal=goal.strip(),
            summary=summary.strip(),
            steps=validated_steps,
            execution_order=order,
            status="awaiting_approval",
            created_at=utc_now_iso(),
        )

    def evaluate_task_route(
        self,
        goal: str,
        *,
        suggested_tool: Optional[str] = None,
        extra_context: str = "",
        workspace_path: Optional[str] = None,
    ):
        """Classify a task into FULLY_EXECUTABLE, PARTIALLY_EXECUTABLE, or UNAVAILABLE_CAPABILITY."""
        from services.task_router import TaskRouter

        is_cloud = bool(getattr(self.history.db, "is_supabase_mode", False))
        return TaskRouter().route(
            goal,
            suggested_tool=suggested_tool,
            extra_context=extra_context,
            workspace_path=workspace_path,
            is_cloud_mode=is_cloud,
        )

    def create_plan(self, goal: str, extra_context: str = "", persist: bool = True) -> AgentPlan:
        """Call Sarvam AI once to propose a validated multi-step execution plan."""
        cleaned_goal = (goal or "").strip()
        if len(cleaned_goal) < 5:
            raise OrchestrationError("Describe your goal in a few words so the agent can build a plan.")

        route = self.evaluate_task_route(cleaned_goal, extra_context=extra_context)
        if not route.can_generate_plan:
            raise OrchestrationError(f"{route.reason} {route.concrete_next_step}".strip())

        system_prompt = load_prompt("system_prompt.txt")
        planner_prompt = load_prompt("agent_planner.txt")
        catalog = self.registry.describe_for_llm()
        memory_block = self.history.format_context_for_prompt(cleaned_goal, limit=3, use_semantic=True)

        user_msg = (
            f"{current_time_line()}\n"
            f"USER GOAL: {cleaned_goal}\n"
            + (f"ADDITIONAL CONTEXT: {extra_context.strip()}\n" if extra_context and extra_context.strip() else "")
            + (f"\n{memory_block}\n" if memory_block else "")
            + f"\nREGISTERED TOOLS CATALOG:\n{catalog}"
        )

        llm_out = self.ai.chat_json(
            messages=[
                {"role": "system", "content": f"{system_prompt}\n\n{planner_prompt}"},
                {"role": "user", "content": user_msg},
            ],
            schema=AgentPlanLLMOutput,
            feature="agent_plan",
            temperature=0.25,
            max_tokens=1100,
        )

        plan = self.build_validated_plan(
            goal=cleaned_goal,
            summary=llm_out.summary,
            raw_steps=llm_out.steps,
        )
        if persist:
            self.history.save_agent_plan(plan)
            self._safe_log(
                plan.plan_id,
                "plan_created",
                "awaiting_approval",
                f"Created validated {len(plan.steps)}-step plan.",
                metadata={"order": plan.execution_order},
            )
        return plan

    def _safe_log(
        self,
        plan_id: str,
        event_type: str,
        status: str,
        message: str,
        *,
        step_id: Optional[str] = None,
        attempt: int = 1,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        try:
            self.history.log_execution_event(
                plan_id,
                event_type,
                status,
                message,
                step_id=step_id,
                attempt=attempt,
                metadata=metadata,
            )
        except Exception:
            pass

    @staticmethod
    def summarize_incomplete_steps(plan: AgentPlan) -> list[dict[str, str]]:
        """Return every step that is NOT verified so incomplete work is always reported honestly."""
        incomplete: list[dict[str, str]] = []
        for s in plan.steps:
            if s.status != "verified":
                incomplete.append(
                    {
                        "step_id": s.step_id,
                        "title": s.title,
                        "status": s.status,
                        "reason": s.error or (
                            "Awaiting explicit user approval." if s.status == "proposed"
                            else "Approved but not executed yet." if s.status == "approved"
                            else "Not yet verified."
                        ),
                    }
                )
        return incomplete

    def approve_step(self, plan: AgentPlan, step_id: str, persist: bool = True) -> AgentPlan:
        updated_steps = []
        found = False
        changed = False
        for s in plan.steps:
            if s.step_id == step_id:
                found = True
                if s.status in ("proposed", "rejected"):
                    updated_steps.append(s.model_copy(update={"status": "approved", "error": None}))
                    changed = True
                else:
                    updated_steps.append(s)
            else:
                updated_steps.append(s)
        if not found:
            raise OrchestrationError(f"Unknown step '{step_id}'.")
        updated = plan.model_copy(update={"steps": updated_steps, "status": compute_plan_status(updated_steps)})
        if persist and changed:
            self.history.save_agent_plan(updated)
            self.history.record_approval(updated.plan_id, step_id, "approved")
            self._safe_log(updated.plan_id, "step_approved", "approved", f"User approved {step_id}.", step_id=step_id)
        return updated

    def reject_step(
        self,
        plan: AgentPlan,
        step_id: str,
        reason: str = "Rejected by user.",
        persist: bool = True,
    ) -> AgentPlan:
        updated_steps = []
        found = False
        changed = False
        for s in plan.steps:
            if s.step_id == step_id:
                found = True
                if s.status in ("proposed", "approved"):
                    updated_steps.append(s.model_copy(update={"status": "rejected", "error": reason}))
                    changed = True
                else:
                    updated_steps.append(s)
            else:
                updated_steps.append(s)
        if not found:
            raise OrchestrationError(f"Unknown step '{step_id}'.")
        updated = plan.model_copy(update={"steps": updated_steps, "status": compute_plan_status(updated_steps)})
        if persist and changed:
            self.history.save_agent_plan(updated)
            self.history.record_approval(updated.plan_id, step_id, "rejected", reason=reason)
            self._safe_log(updated.plan_id, "step_rejected", "rejected", reason, step_id=step_id)
        return updated

    def retry_step(self, plan: AgentPlan, step_id: str, persist: bool = True) -> AgentPlan:
        """Safely reset a failed or skipped step back to approved for user-initiated recovery."""
        updated_steps = []
        found = False
        changed = False
        for s in plan.steps:
            if s.step_id == step_id:
                found = True
                if s.status in ("failed", "skipped"):
                    updated_steps.append(
                        s.model_copy(update={"status": "approved", "error": None, "finished_at": None})
                    )
                    changed = True
                else:
                    updated_steps.append(s)
            else:
                updated_steps.append(s)
        if not found:
            raise OrchestrationError(f"Unknown step '{step_id}'.")
        updated = plan.model_copy(update={"steps": updated_steps, "status": compute_plan_status(updated_steps)})
        if persist and changed:
            self.history.save_agent_plan(updated)
            self._safe_log(
                updated.plan_id,
                "retry_requested",
                "approved",
                f"User requested safe retry for {step_id}.",
                step_id=step_id,
            )
        return updated

    def cancel_plan(
        self,
        plan: AgentPlan,
        reason: str = "Cancelled by user before execution.",
        persist: bool = True,
    ) -> AgentPlan:
        """Safely cancel all pending (proposed/approved) steps without affecting already verified outputs."""
        cancelled_ids: list[str] = []
        updated_steps = []
        for s in plan.steps:
            if s.status in ("proposed", "approved"):
                updated_steps.append(
                    s.model_copy(update={"status": "rejected", "error": reason, "finished_at": utc_now_iso()})
                )
                cancelled_ids.append(s.step_id)
            else:
                updated_steps.append(s)
        updated = plan.model_copy(update={"steps": updated_steps, "status": compute_plan_status(updated_steps)})
        if persist and cancelled_ids:
            self.history.save_agent_plan(updated)
            for sid in cancelled_ids:
                self.history.record_approval(updated.plan_id, sid, "cancelled", reason=reason)
            self._safe_log(
                updated.plan_id,
                "plan_cancelled",
                updated.status,
                f"Cancelled {len(cancelled_ids)} pending step(s): {', '.join(cancelled_ids)}.",
                metadata={"cancelled_steps": cancelled_ids},
            )
        return updated

    def update_step_arguments(
        self,
        plan: AgentPlan,
        step_id: str,
        new_arguments: dict[str, Any],
        *,
        persist: bool = True,
    ) -> AgentPlan:
        """Update a step's arguments cleanly; editing an approved/executed step revokes its approval."""
        step = next((s for s in plan.steps if s.step_id == step_id), None)
        if step is None:
            raise OrchestrationError(f"Step '{step_id}' not found in plan '{plan.plan_id}'.")

        clean_args = self.registry.validate_args(step.tool_name, new_arguments)
        if execution_fingerprint(step.tool_name, clean_args) == execution_fingerprint(step.tool_name, step.arguments):
            return plan

        was_approved_or_ran = step.status in ("approved", "completed", "verified", "failed", "skipped")
        updated_steps = []
        for s in plan.steps:
            if s.step_id == step_id:
                updated_steps.append(
                    s.model_copy(
                        update={
                            "arguments": clean_args,
                            "status": "proposed",
                            "filename": None,
                            "saved_path": None,
                            "output_title": None,
                            "output_summary": None,
                            "record_id": None,
                            "verification": None,
                            "error": None,
                            "started_at": None,
                            "finished_at": None,
                        }
                    )
                )
            else:
                updated_steps.append(s)

        updated = plan.model_copy(
            update={"steps": updated_steps, "status": compute_plan_status(updated_steps)}
        )
        if persist:
            self.history.save_agent_plan(updated)
            if was_approved_or_ran:
                self.history.record_approval(
                    updated.plan_id,
                    step_id,
                    "invalidated_input_change",
                    reason="Step arguments were modified after prior approval/execution.",
                )
                self._safe_log(
                    updated.plan_id,
                    "approval_invalidated",
                    "proposed",
                    f"Approval for {step_id} revoked because action inputs were modified.",
                    step_id=step_id,
                )
        return updated

    def approve_all_proposed(self, plan: AgentPlan, persist: bool = True) -> AgentPlan:
        approved_ids: list[str] = []
        updated_steps = []
        for s in plan.steps:
            if s.status == "proposed":
                updated_steps.append(s.model_copy(update={"status": "approved", "error": None}))
                approved_ids.append(s.step_id)
            else:
                updated_steps.append(s)
        updated = plan.model_copy(update={"steps": updated_steps, "status": compute_plan_status(updated_steps)})
        if persist and approved_ids:
            self.history.save_agent_plan(updated)
            for sid in approved_ids:
                self.history.record_approval(updated.plan_id, sid, "approved_all")
                self._safe_log(updated.plan_id, "step_approved", "approved", f"Bulk approved {sid}.", step_id=sid)
        return updated

    def _enrich_args_with_upstream_context(
        self,
        step: AgentStep,
        upstream_steps: dict[str, AgentStep],
    ) -> dict[str, Any]:
        """Inject concise summaries of verified upstream outputs into compatible text fields."""
        if not step.depends_on:
            return dict(step.arguments)

        notes: list[str] = []
        for dep_id in step.depends_on:
            up = upstream_steps.get(dep_id)
            if up and up.status == "verified":
                notes.append(f"Builds on {up.step_id} ({up.filename or up.title}): {up.output_summary or up.output_title or ''}")

        if not notes:
            return dict(step.arguments)

        context_suffix = " | ".join(notes)[:300]
        enriched = dict(step.arguments)
        for field in ("focus_areas", "setup_notes", "key_features", "topics", "project_goal", "objective", "evidence"):
            if field in enriched and isinstance(enriched[field], str):
                combined = f"{enriched[field].strip()} ({context_suffix})".strip()
                enriched[field] = combined[:395]
                break
        return enriched

    def execute_approved_steps(
        self,
        plan: AgentPlan,
        persist: bool = True,
        max_retries: int = 1,
    ) -> AgentPlan:
        """Execute approved steps sequentially in topological order with dedup guard, bounded retries, and verification."""
        step_map: dict[str, AgentStep] = {s.step_id: s.model_copy() for s in plan.steps}
        order = resolve_execution_order(list(step_map.values()))
        max_attempts = max(1, 1 + int(max_retries))

        # Track verified tool+argument fingerprints in this plan to avoid duplicate execution
        verified_fingerprints: dict[str, str] = {
            execution_fingerprint(s.tool_name, s.arguments): s.step_id
            for s in step_map.values()
            if s.status == "verified"
        }

        for sid in order:
            step = step_map[sid]

            if step.status in ("verified", "completed", "failed", "rejected", "skipped"):
                continue

            # Upstream failure / rejection propagation
            blocked_deps = [
                dep for dep in step.depends_on
                if step_map[dep].status in ("failed", "rejected", "skipped")
            ]
            if blocked_deps:
                msg = f"Skipped because upstream step(s) did not succeed: {', '.join(blocked_deps)}."
                step_map[sid] = step.model_copy(
                    update={"status": "skipped", "error": msg, "finished_at": utc_now_iso()}
                )
                if persist:
                    self._safe_log(plan.plan_id, "step_skipped", "skipped", msg, step_id=sid)
                continue

            waiting_deps = [
                dep for dep in step.depends_on
                if step_map[dep].status not in ("verified", "completed")
            ]
            if waiting_deps:
                continue

            # Strict approval boundary
            if step.requires_approval and step.status != "approved":
                continue

            # Duplicate-execution guard (same tool + exact arguments already verified in this plan)
            fp = execution_fingerprint(step.tool_name, step.arguments)
            if fp in verified_fingerprints and verified_fingerprints[fp] != sid:
                dup_of = verified_fingerprints[fp]
                msg = f"Skipped duplicate execution — identical tool and arguments already verified in '{dup_of}'."
                step_map[sid] = step.model_copy(
                    update={"status": "skipped", "error": msg, "finished_at": utc_now_iso()}
                )
                if persist:
                    self._safe_log(
                        plan.plan_id,
                        "duplicate_skipped",
                        "skipped",
                        msg,
                        step_id=sid,
                        metadata={"duplicate_of": dup_of, "fingerprint": fp},
                    )
                continue

            step.status = "running"
            step.started_at = utc_now_iso()
            step.error = None

            for attempt in range(1, max_attempts + 1):
                if persist:
                    evt = "step_started" if attempt == 1 else "step_retry"
                    self._safe_log(
                        plan.plan_id,
                        evt,
                        "running",
                        f"Executing {step.tool_name} (attempt {attempt}/{max_attempts}).",
                        step_id=sid,
                        attempt=attempt,
                    )
                try:
                    enriched_args = self._enrich_args_with_upstream_context(step, step_map)
                    out = self.registry.execute_tool(
                        step.tool_name,
                        enriched_args,
                        user_approved=True,
                        action_engine=self.action_engine,
                        history_service=self.history,
                    )

                    step.status = "completed"
                    step.filename = out.filename
                    step.saved_path = out.saved_path
                    step.output_title = out.title
                    step.output_summary = out.summary
                    step.record_id = out.record_id

                    verification = out.verification
                    if verification is None:
                        file_path = Path(out.saved_path) if out.saved_path else Path("")
                        verification = self.registry.verify_output(
                            step.tool_name,
                            file_path,
                            out.content_markdown,
                            out.input_payload,
                        )
                    step.verification = verification
                    step.finished_at = utc_now_iso()

                    if verification.verified:
                        step.status = "verified"
                        verified_fingerprints[fp] = sid
                        if persist:
                            self._safe_log(
                                plan.plan_id,
                                "step_verified",
                                "verified",
                                verification.summary,
                                step_id=sid,
                                attempt=attempt,
                                metadata={"filename": out.filename},
                            )
                        break

                    failed_checks = [c.name for c in verification.checks if not c.passed]
                    step.status = "failed"
                    step.error = f"Output verification failed: {', '.join(failed_checks)}."
                    if persist:
                        self._safe_log(
                            plan.plan_id,
                            "step_failed",
                            "failed",
                            step.error,
                            step_id=sid,
                            attempt=attempt,
                            metadata={"failed_checks": failed_checks},
                        )
                    # Do NOT auto-retry deterministic verification failures to protect credits
                    break
                except (ToolRegistryError, ActionEngineError, Exception) as exc:
                    step.status = "failed"
                    step.error = str(exc)
                    step.finished_at = utc_now_iso()
                    can_retry = attempt < max_attempts and _is_retryable_error(exc)
                    if persist:
                        self._safe_log(
                            plan.plan_id,
                            "step_failed",
                            "failed",
                            f"{exc}" + (" (will retry once)" if can_retry else ""),
                            step_id=sid,
                            attempt=attempt,
                            metadata={"retryable": can_retry},
                        )
                    if not can_retry:
                        break

            step_map[sid] = step

        ordered_final = [step_map[s.step_id] for s in plan.steps]
        updated = plan.model_copy(
            update={
                "steps": ordered_final,
                "status": compute_plan_status(ordered_final),
            }
        )
        if persist:
            self.history.save_agent_plan(updated)
        return updated

    # ─────────────────────────────────────────────────────────────────────
    # Milestone B: Unified Task Outcome Contract & Content-Level Approval
    # ─────────────────────────────────────────────────────────────────────

    def stage_step_preview(
        self,
        plan: AgentPlan,
        step_id: str,
    ) -> ActionProposal:
        """Draft a step's exact deliverable WITHOUT saving to disk so the user can review content first."""
        step = next((s for s in plan.steps if s.step_id == step_id), None)
        if step is None:
            raise OrchestrationError(f"Unknown step '{step_id}'.")
        if step.status not in ("proposed", "approved"):
            raise OrchestrationError(f"Step '{step_id}' is in status '{step.status}' and cannot be staged for preview.")

        step_map = {s.step_id: s for s in plan.steps}
        blocked = [dep for dep in step.depends_on if step_map[dep].status in ("failed", "rejected", "skipped")]
        if blocked:
            raise OrchestrationError(f"Cannot stage '{step_id}': upstream step(s) failed/skipped: {', '.join(blocked)}.")

        enriched_args = self._enrich_args_with_upstream_context(step, step_map)
        out = self.registry.preview_tool(
            step.tool_name,
            enriched_args,
            action_engine=self.action_engine,
            history_service=self.history,
        )
        raw_prop = (out.structured_data or {}).get("proposal")
        if raw_prop:
            proposal = ActionProposal.model_validate(raw_prop)
        else:
            proposal = ActionProposal(
                proposal_id=str(uuid.uuid4())[:8],
                action_type=step.tool_name,  # type: ignore[arg-type]
                title=out.title,
                explanation=out.summary,
                filename=out.filename,
                content_markdown=out.content_markdown,
                input_payload=dict(out.input_payload),
                approved=False,
            )
        self._safe_log(
            plan.plan_id,
            "step_preview_staged",
            "ready_for_approval",
            f"Staged draft preview '{proposal.filename}' for user review (not written to disk yet).",
            step_id=step_id,
            metadata={"filename": proposal.filename},
        )
        return proposal

    def approve_staged_output(
        self,
        plan: AgentPlan,
        step_id: str,
        proposal: ActionProposal,
        *,
        user_approved: bool,
        edited_markdown: Optional[str] = None,
        persist: bool = True,
    ) -> AgentPlan:
        """Persist and verify a staged step deliverable ONLY after explicit content-level user approval."""
        if not user_approved:
            raise OrchestrationError("Explicit user approval is required before saving the staged output.")

        step_map = {s.step_id: s.model_copy() for s in plan.steps}
        step = step_map.get(step_id)
        if step is None:
            raise OrchestrationError(f"Unknown step '{step_id}'.")
        if proposal.action_type != step.tool_name:
            raise OrchestrationError(
                f"Staged proposal tool '{proposal.action_type}' does not match step '{step_id}' tool '{step.tool_name}'."
            )

        now = utc_now_iso()
        tool_def = self.registry.get(step.tool_name)
        staged_arg = proposal if tool_def.tool_kind == "deliverable" else None
        out = self.registry.execute_tool(
            step.tool_name,
            proposal.input_payload,
            user_approved=True,
            staged_proposal=staged_arg,
            edited_markdown=edited_markdown,
            action_engine=self.action_engine,
            history_service=self.history,
        )
        verification = out.verification
        if verification is None:
            file_path = Path(out.saved_path) if out.saved_path else Path("")
            verification = self.registry.verify_output(
                step.tool_name,
                file_path,
                out.content_markdown,
                out.input_payload,
            )

        if verification.verified:
            new_status: StepStatus = "verified"
            err_msg: Optional[str] = None
        else:
            failed_checks = [c.name for c in verification.checks if not c.passed]
            new_status = "failed"
            err_msg = f"Output verification failed: {', '.join(failed_checks)}."

        step_map[step_id] = step.model_copy(
            update={
                "status": new_status,
                "filename": out.filename,
                "saved_path": out.saved_path,
                "output_title": out.title,
                "output_summary": out.summary,
                "record_id": out.record_id,
                "verification": verification,
                "error": err_msg,
                "started_at": step.started_at or now,
                "finished_at": utc_now_iso(),
            }
        )
        ordered = [step_map[s.step_id] for s in plan.steps]
        updated = plan.model_copy(update={"steps": ordered, "status": compute_plan_status(ordered)})
        if persist:
            self.history.save_agent_plan(updated)
            self.history.record_approval(updated.plan_id, step_id, "approved", reason="Content-level output approval")
            self._safe_log(
                updated.plan_id,
                "step_verified" if new_status == "verified" else "step_failed",
                new_status,
                verification.summary if new_status == "verified" else (err_msg or "Verification failed"),
                step_id=step_id,
                metadata={"filename": out.filename, "content_approved": True},
            )
        return updated

    def build_outcome_contract(
        self,
        *,
        task_title: str,
        original_instruction: str,
        desired_outcome: Optional[str] = None,
        definition_of_done: Optional[str] = None,
        analysis: Optional[TaskAnalysisResult | dict[str, Any]] = None,
        plan: Optional[AgentPlan] = None,
        user_checklist_steps: Optional[list[str]] = None,
        linked_analysis_id: Optional[int] = None,
        linked_sprint_id: Optional[int] = None,
        source_reference: str = "",
        persist: bool = True,
    ) -> TaskOutcomeContract:
        """Build a unified TaskOutcomeContract without extra AI credits."""
        an_dict = analysis.model_dump() if hasattr(analysis, "model_dump") else (dict(analysis) if analysis else {})
        title = (task_title or "").strip()[:190] or str(an_dict.get("task_summary") or original_instruction)[:120]
        instruction = (original_instruction or "").strip()
        if len(instruction) < 3:
            raise OrchestrationError("Cannot create an outcome contract without a task instruction.")

        outcome = (
            (desired_outcome or "").strip()
            or str(an_dict.get("task_summary") or "").strip()
            or (plan.summary if plan else "")
            or f"Complete: {title}"
        )
        dod = (
            (definition_of_done or "").strip()
            or str(an_dict.get("success_criteria") or "").strip()
            or (
                f"All {len(plan.steps)} agent deliverable(s) pass structural verification and user action items are confirmed."
                if plan
                else "All planned steps executed and verified with concrete evidence."
            )
        )
        blocker = str(an_dict.get("detected_blocker") or "Unknown or other")
        missing_info = list(an_dict.get("missing_information") or [])
        first_action = str(an_dict.get("first_action") or "").strip()

        required_actions: list[str] = []
        dependencies: dict[str, list[str]] = {}
        selected_tools: list[str] = []
        approval_reqs: list[str] = []
        checklist: list[ChecklistItem] = []
        now = utc_now_iso()

        if plan is not None:
            for s in plan.steps:
                required_actions.append(f"[agent] {s.title} ({s.tool_name})")
                dependencies[s.step_id] = list(s.depends_on)
                if s.tool_name not in selected_tools:
                    selected_tools.append(s.tool_name)
                if s.requires_approval:
                    approval_reqs.append(f"{s.step_id}: Explicit user approval before saving {s.tool_name} output")
                checklist.append(
                    ChecklistItem(
                        item_id=s.step_id,
                        title=s.title,
                        actor_type="agent",
                        depends_on=list(s.depends_on),
                        status=_step_status_to_checklist_status(s.status),
                        evidence=s.verification.summary if (s.verification and s.verification.verified) else "",
                        updated_at=now,
                    )
                )

        user_items = list(user_checklist_steps or [])
        if not user_items and an_dict.get("action_steps"):
            user_items = [str(x).strip() for x in an_dict["action_steps"] if str(x).strip()]

        for idx, txt in enumerate(user_items, start=1):
            uid = f"user_{idx}"
            required_actions.append(f"[user] {txt}")
            checklist.append(
                ChecklistItem(
                    item_id=uid,
                    title=txt[:235],
                    actor_type="user",
                    depends_on=[],
                    status="pending",
                    evidence="",
                    updated_at=now,
                )
            )

        records = [step_to_execution_record(s) for s in (plan.steps if plan else [])]
        artifacts = _extract_artifacts_from_plan(plan) if plan else []
        checks = _extract_verification_checks_from_plan(plan) if plan else []
        status = compute_contract_status(records, checklist, has_plan=(plan is not None))

        contract = TaskOutcomeContract(
            contract_id=f"ctr_{uuid.uuid4().hex[:8]}",
            task_title=title,
            original_instruction=instruction,
            desired_outcome=outcome[:600],
            blocker_category=blocker,
            definition_of_done=dod[:600],
            missing_information=[str(x) for x in missing_info[:5]],
            first_action=first_action[:400],
            required_actions=required_actions,
            dependencies=dependencies,
            selected_tools=selected_tools,
            approval_requirements=approval_reqs,
            execution_status=status,
            generated_artifacts=artifacts,
            verification_checks=checks,
            execution_records=records,
            checklist_items=checklist,
            final_outcome=_summarize_contract_outcome(status, records, checklist),
            linked_analysis_id=linked_analysis_id,
            linked_plan_id=plan.plan_id if plan else None,
            linked_sprint_id=linked_sprint_id,
            source_reference=(source_reference or "")[:240],
            created_at=now,
            updated_at=now,
        )
        if persist:
            self.history.save_task_contract(contract)
        return contract

    def sync_contract_with_plan(
        self,
        contract: TaskOutcomeContract,
        plan: AgentPlan,
        *,
        persist: bool = True,
    ) -> TaskOutcomeContract:
        """Refresh a contract's execution records, artifacts, checks, and honest status from an AgentPlan."""
        records = [step_to_execution_record(s) for s in plan.steps]
        artifacts = _extract_artifacts_from_plan(plan)
        checks = _extract_verification_checks_from_plan(plan)

        # Keep user checklist items untouched; sync agent-owned checklist rows from plan steps
        user_items = [i for i in contract.checklist_items if i.actor_type == "user"]
        now = utc_now_iso()
        agent_items = [
            ChecklistItem(
                item_id=s.step_id,
                title=s.title,
                actor_type="agent",
                depends_on=list(s.depends_on),
                status=_step_status_to_checklist_status(s.status),
                evidence=s.verification.summary if (s.verification and s.verification.verified) else (s.error or ""),
                updated_at=now,
            )
            for s in plan.steps
        ]
        merged_checklist = agent_items + user_items
        new_status = compute_contract_status(records, merged_checklist, has_plan=True)

        updated = contract.model_copy(
            update={
                "linked_plan_id": plan.plan_id,
                "execution_records": records,
                "generated_artifacts": artifacts,
                "verification_checks": checks,
                "checklist_items": merged_checklist,
                "execution_status": new_status,
                "final_outcome": _summarize_contract_outcome(new_status, records, merged_checklist),
                "updated_at": now,
            }
        )
        if persist:
            self.history.save_task_contract(updated)
        return updated

    def record_user_checklist_update(
        self,
        contract: TaskOutcomeContract,
        item_id: str,
        status: Literal["pending", "in_progress", "completed", "blocked"],
        *,
        evidence: str = "",
        persist: bool = True,
    ) -> TaskOutcomeContract:
        """Update a user-owned checklist item with optional evidence and recompute honest contract status."""
        found = False
        now = utc_now_iso()
        updated_items: list[ChecklistItem] = []
        for item in contract.checklist_items:
            if item.item_id == item_id:
                found = True
                if item.actor_type == "agent":
                    raise OrchestrationError(
                        f"Agent item '{item_id}' cannot be manually marked complete without tool verification."
                    )
                updated_items.append(
                    item.model_copy(update={"status": status, "evidence": (evidence or "").strip()[:600], "updated_at": now})
                )
            else:
                updated_items.append(item)
        if not found:
            raise OrchestrationError(f"Unknown checklist item '{item_id}'.")

        new_status = compute_contract_status(
            contract.execution_records,
            updated_items,
            has_plan=(contract.linked_plan_id is not None),
        )
        updated = contract.model_copy(
            update={
                "checklist_items": updated_items,
                "execution_status": new_status,
                "final_outcome": _summarize_contract_outcome(new_status, contract.execution_records, updated_items),
                "updated_at": now,
            }
        )
        if persist:
            self.history.save_task_contract(updated)
        return updated

    def classify_contract_outcome(
        self,
        contract: TaskOutcomeContract,
        *,
        decision_service: Optional[Any] = None,
        persist: bool = True,
    ) -> TaskOutcomeContract:
        """Advisory-only Sarvam Prism outcome classification. Never alters execution_status or approvals."""
        from services.decision_service import DecisionService

        svc = decision_service if decision_service is not None else DecisionService(db=self.history.db)
        verified_agent = sum(
            1 for r in contract.execution_records if r.status == "verified_completed" and r.verification_status == "passed"
        )
        done_user = sum(1 for i in contract.checklist_items if i.actor_type == "user" and i.status == "completed")
        total_items = len(contract.execution_records) + sum(1 for i in contract.checklist_items if i.actor_type == "user")
        note = contract.final_outcome or f"Contract status: {contract.execution_status}"

        decision = svc.classify_execution_outcome(
            task_summary=contract.task_title,
            outcome_note=note,
            completed_steps=verified_agent + done_user,
            total_steps=max(1, total_items),
            save_log=persist,
        )
        advisory = {
            "advisory_only": True,
            "model": decision.model,
            "outcome_class": decision.outcome_class,
            "outcome_prob": decision.outcome_prob,
            "follow_up_needed": decision.follow_up_needed,
            "follow_up_needed_prob": decision.follow_up_needed_prob,
            "latency_ms": decision.latency_ms,
        }
        # Deliberately leaves execution_status unchanged so advisory AI scores never fabricate completion
        updated = contract.model_copy(
            update={"advisory_outcome_classification": advisory, "updated_at": utc_now_iso()}
        )
        if persist:
            self.history.save_task_contract(updated)
        return updated


def _step_status_to_checklist_status(step_status: StepStatus) -> Literal["pending", "in_progress", "completed", "blocked"]:
    if step_status == "verified":
        return "completed"
    if step_status == "running":
        return "in_progress"
    if step_status in ("failed", "rejected", "skipped"):
        return "blocked"
    return "pending"


def step_to_execution_record(step: AgentStep) -> ExecutionActionRecord:
    """Map an AgentStep into the standardized auditable ExecutionActionRecord schema."""
    status_map = {
        "proposed": "ready_for_approval",
        "approved": "approved",
        "running": "executing",
        "completed": "partially_completed",  # Executed without verified pass yet — never claims verified_completed!
        "verified": "verified_completed",
        "failed": "failed",
        "rejected": "rejected",
        "skipped": "skipped",
    }
    mapped_status = status_map.get(step.status, "planned")
    if step.verification is not None:
        v_status = "passed" if step.verification.verified else "failed"
        v_evidence = [f"{'PASS' if c.passed else 'FAIL'} {c.name}: {c.detail}" for c in step.verification.checks]
    elif step.status == "verified":
        # Safeguard: never mark passed without verification checks
        v_status = "unverifiable"
        v_evidence = []
        mapped_status = "partially_completed"
    else:
        v_status = "not_checked"
        v_evidence = []

    out_ref = f"generated/{step.filename}" if step.filename else step.saved_path
    return ExecutionActionRecord(
        action_id=step.step_id,
        tool_name=step.tool_name,
        actor_type="agent",
        status=mapped_status,  # type: ignore[arg-type]
        started_at=step.started_at,
        completed_at=step.finished_at,
        output_reference=out_ref,
        verification_status=v_status,  # type: ignore[arg-type]
        verification_evidence=v_evidence,
        error_message=step.error,
    )


def _extract_artifacts_from_plan(plan: AgentPlan) -> list[dict[str, str]]:
    artifacts: list[dict[str, str]] = []
    for s in plan.steps:
        if s.filename and s.status == "verified":
            artifacts.append(
                {
                    "action_id": s.step_id,
                    "tool_name": s.tool_name,
                    "title": s.output_title or s.title,
                    "filename": s.filename,
                    "path": s.saved_path or f"generated/{s.filename}",
                }
            )
    return artifacts


def _extract_verification_checks_from_plan(plan: AgentPlan) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for s in plan.steps:
        if s.verification is not None:
            for c in s.verification.checks:
                rows.append(
                    {
                        "action_id": s.step_id,
                        "name": c.name,
                        "passed": bool(c.passed),
                        "detail": c.detail,
                    }
                )
    return rows


def compute_contract_status(
    execution_records: list[ExecutionActionRecord],
    checklist_items: list[ChecklistItem],
    *,
    has_plan: bool = False,
) -> ContractStatus:
    """Derive an honest ContractStatus across both agent actions and user-owned checklist items.

    Strict invariant: NEVER returns 'verified_completed' unless every agent action is
    verified_completed with verification_status == 'passed' AND every user checklist item is completed.
    """
    user_items = [i for i in checklist_items if i.actor_type == "user"]
    total_actions = len(execution_records) + len(user_items)
    if total_actions == 0:
        return "planned"

    agent_statuses = [r.status for r in execution_records]
    if any(st == "executing" for st in agent_statuses):
        return "executing"

    agent_verified = [
        r for r in execution_records if r.status == "verified_completed" and r.verification_status == "passed"
    ]
    agent_failed_or_blocked = [r for r in execution_records if r.status in ("failed", "rejected", "skipped")]
    agent_awaiting_approval = [r for r in execution_records if r.status == "ready_for_approval"]
    agent_approved_pending = [r for r in execution_records if r.status == "approved"]
    agent_partial = [r for r in execution_records if r.status == "partially_completed"]

    user_done = [i for i in user_items if i.status == "completed"]
    user_remaining = [i for i in user_items if i.status != "completed"]

    all_agent_verified = len(agent_verified) == len(execution_records)
    all_user_done = len(user_done) == len(user_items)

    if all_agent_verified and all_user_done and (execution_records or user_items):
        return "verified_completed"

    if agent_awaiting_approval and not agent_verified and not agent_failed_or_blocked and not user_done:
        return "ready_for_approval"

    if agent_approved_pending and not agent_verified and not agent_failed_or_blocked and not user_done:
        return "approved"

    if agent_failed_or_blocked and not agent_verified and not user_done:
        if any(r.status == "failed" for r in agent_failed_or_blocked):
            return "failed"
        return "partially_completed"

    if agent_failed_or_blocked or agent_partial:
        return "partially_completed"

    if agent_verified and (agent_awaiting_approval or agent_approved_pending):
        return "partially_completed"

    if user_done and user_remaining:
        return "partially_completed"

    # All agent work is verified (or no agent work existed), yet user items remain open
    if all_agent_verified and user_remaining:
        return "requires_user_action"

    if has_plan and agent_awaiting_approval:
        return "ready_for_approval"

    return "planned"


def _summarize_contract_outcome(
    status: ContractStatus,
    execution_records: list[ExecutionActionRecord],
    checklist_items: list[ChecklistItem],
) -> str:
    agent_ok = sum(
        1 for r in execution_records if r.status == "verified_completed" and r.verification_status == "passed"
    )
    agent_total = len(execution_records)
    user_items = [i for i in checklist_items if i.actor_type == "user"]
    user_ok = sum(1 for i in user_items if i.status == "completed")
    user_total = len(user_items)
    parts = []
    if agent_total:
        parts.append(f"{agent_ok}/{agent_total} agent action(s) verified")
    if user_total:
        parts.append(f"{user_ok}/{user_total} user step(s) completed")
    detail = " · ".join(parts) if parts else "No actions defined yet"
    return f"Status: {status.replace('_', ' ')} ({detail})."


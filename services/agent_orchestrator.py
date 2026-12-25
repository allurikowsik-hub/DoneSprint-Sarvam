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

import uuid
from collections import deque
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from database.db import utc_now_iso
from services.action_engine import ActionEngineError, ActionEngineService
from services.history_service import HistoryService
from services.sarvam_client import SarvamClientService, get_sarvam_client, load_prompt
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

    def create_plan(self, goal: str, extra_context: str = "", persist: bool = True) -> AgentPlan:
        """Call Sarvam AI once to propose a validated multi-step execution plan."""
        cleaned_goal = (goal or "").strip()
        if len(cleaned_goal) < 5:
            raise OrchestrationError("Describe your goal in a few words so the agent can build a plan.")

        system_prompt = load_prompt("system_prompt.txt")
        planner_prompt = load_prompt("agent_planner.txt")
        catalog = self.registry.describe_for_llm()
        memory_block = self.history.format_context_for_prompt(cleaned_goal, limit=3)

        user_msg = (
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
        return plan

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
        for field in ("focus_areas", "setup_notes", "key_features", "topics"):
            if field in enriched and isinstance(enriched[field], str):
                combined = f"{enriched[field].strip()} ({context_suffix})".strip()
                # Respect schema max length safely
                enriched[field] = combined[:395]
                break
        return enriched

    def execute_approved_steps(self, plan: AgentPlan, persist: bool = True) -> AgentPlan:
        """Execute approved steps sequentially in topological order and verify each output.

        Safety rules:
          - Never executes a step requiring approval unless its status is `approved`.
          - Never executes a step whose upstream dependency failed, was rejected, or skipped.
          - Marks a step `verified` ONLY if the registered tool's structural verifier passes.
        """
        step_map: dict[str, AgentStep] = {s.step_id: s.model_copy() for s in plan.steps}
        order = resolve_execution_order(list(step_map.values()))

        for sid in order:
            step = step_map[sid]

            # Already terminal? Leave untouched (prevents duplicate execution)
            if step.status in ("verified", "completed", "failed", "rejected", "skipped"):
                continue

            # Check upstream dependencies first
            blocked_deps = [
                dep for dep in step.depends_on
                if step_map[dep].status in ("failed", "rejected", "skipped")
            ]
            if blocked_deps:
                step_map[sid] = step.model_copy(
                    update={
                        "status": "skipped",
                        "error": f"Skipped because upstream step(s) did not succeed: {', '.join(blocked_deps)}.",
                        "finished_at": utc_now_iso(),
                    }
                )
                continue

            waiting_deps = [
                dep for dep in step.depends_on
                if step_map[dep].status not in ("verified", "completed")
            ]
            if waiting_deps:
                # Leave awaiting approval / waiting on upstream
                continue

            # Enforce explicit approval boundary
            if step.requires_approval and step.status != "approved":
                continue

            # Transition: approved -> running
            step.status = "running"
            step.started_at = utc_now_iso()
            step.error = None

            try:
                enriched_args = self._enrich_args_with_upstream_context(step, step_map)
                validated_args = self.registry.validate_args(step.tool_name, enriched_args)

                proposal = self.action_engine.propose_action(step.tool_name, validated_args)
                saved = self.action_engine.approve_and_save(
                    proposal,
                    user_approved=True,
                )

                # Transition: running -> completed (written to disk, NOT yet verified!)
                step.status = "completed"
                step.filename = saved.filename
                step.saved_path = saved.saved_path
                step.output_title = saved.title
                step.output_summary = saved.explanation
                step.record_id = saved.record_id

                # Run real structural verification
                file_path = Path(saved.saved_path) if saved.saved_path else Path("")
                verification = self.registry.verify_output(
                    step.tool_name,
                    file_path,
                    saved.content_markdown,
                    validated_args,
                )
                step.verification = verification
                step.finished_at = utc_now_iso()

                if verification.verified:
                    step.status = "verified"
                else:
                    step.status = "failed"
                    failed_checks = [c.name for c in verification.checks if not c.passed]
                    step.error = f"Output verification failed: {', '.join(failed_checks)}."
            except (ToolRegistryError, ActionEngineError, Exception) as exc:
                step.status = "failed"
                step.error = str(exc)
                step.finished_at = utc_now_iso()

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

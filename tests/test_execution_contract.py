"""Unit tests for Milestone B: Task Outcome Contract, ExecutionActionRecord & content-level approval."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from database.db import Database
from services.action_engine import ActionEngineService
from services.agent_orchestrator import (
    AgentOrchestratorService,
    AgentStep,
    OrchestrationError,
    compute_contract_status,
    step_to_execution_record,
)
from services.history_service import HistoryService
from services.models import ChecklistItem, ExecutionActionRecord, TaskAnalysisResult


class _StubActionAI:
    def __init__(self, markdown: str, title: str = "Python Interview Prep Sheet", filename: str = "py_interview.md"):
        self.markdown = markdown
        self.title = title
        self.filename = filename
        self.calls = 0

    def chat_json(self, messages, schema, **kwargs):
        self.calls += 1
        return schema.model_validate(
            {
                "title": self.title,
                "explanation": "Structured Python interview questions with answer hints and a 15-minute drill.",
                "suggested_filename": self.filename,
                "content_markdown": self.markdown,
            }
        )


def _good_interview_md() -> str:
    return (
        "# Python Interview Prep Sheet\n\n"
        "## 1. What is a Python generator?\n"
        "**Strong answer covers:** Lazy evaluation using `yield` and constant memory.\n\n"
        "## 2. How do decorators work in Python?\n"
        "**Strong answer covers:** Higher-order callables wrapping functions cleanly.\n\n"
        "## 3. What are list vs tuple trade-offs?\n"
        "**Strong answer covers:** Mutability, hashability, and practice drill ideas.\n"
    )


def _sample_analysis() -> TaskAnalysisResult:
    return TaskAnalysisResult(
        task_summary="Prepare for tomorrow's Python interview",
        complexity="medium",
        detected_blocker="Overwhelming task",
        blocker_explanation="Interview scope feels too big without slicing.",
        confidence_level=0.82,
        confidence_label="high",
        recommended_intervention="Start with 3 core topics and one mock drill.",
        missing_information=["Company seniority bar"],
        action_steps=["Review generated Q&A aloud", "Practice 1 coding problem"],
        first_action="Read question 1 and answer aloud for 60 seconds.",
        estimated_time="90 minutes",
        success_criteria="Prep file verified and 2 user practice steps finished.",
        suggested_action_tool="generate_interview_questions",
    )


def test_step_to_execution_record_never_claims_verified_without_checks():
    step = AgentStep(
        step_id="step_1",
        title="Draft prep",
        tool_name="generate_interview_questions",
        rationale="Help prepare",
        arguments={"role_or_topic": "Python"},
        status="verified",
        verification=None,  # Missing checks!
    )
    rec = step_to_execution_record(step)
    assert rec.verification_status == "unverifiable"
    assert rec.status == "partially_completed"


def test_contract_lifecycle_requires_user_action_before_verified_completed(tmp_path):
    db = Database(db_path=tmp_path / "b.db")
    gen_dir = tmp_path / "gen"
    ai = _StubActionAI(_good_interview_md())
    engine = ActionEngineService(ai_client=ai, db=db, output_dir=gen_dir)
    history = HistoryService(db=db)
    orch = AgentOrchestratorService(action_engine=engine, ai_client=ai, history_service=history)

    plan = orch.build_validated_plan(
        goal="Prepare for Python interview tomorrow",
        summary="Generate prep sheet first.",
        raw_steps=[
            {
                "step_id": "step_1",
                "title": "Generate Python interview questions",
                "tool_name": "generate_interview_questions",
                "rationale": "Creates concrete practice material.",
                "arguments": {"role_or_topic": "Python Developer", "question_count": 5},
                "depends_on": [],
            }
        ],
    )
    history.save_agent_plan(plan)

    contract = orch.build_outcome_contract(
        task_title="Python interview prep",
        original_instruction="I have an interview tomorrow and haven't started preparing.",
        analysis=_sample_analysis(),
        plan=plan,
        source_reference="doc:resume.pdf#job1",
    )
    assert contract.execution_status == "ready_for_approval"
    assert contract.blocker_category == "Overwhelming task"
    assert len(contract.checklist_items) == 3  # 1 agent + 2 user items

    # Stage content-level preview WITHOUT saving to disk yet
    proposal = orch.stage_step_preview(plan, "step_1")
    assert not (gen_dir / proposal.filename).exists()

    # Rejecting explicit content approval must fail safely
    with pytest.raises(OrchestrationError):
        orch.approve_staged_output(plan, "step_1", proposal, user_approved=False)

    # Approve exact staged content -> saved + verified
    plan = orch.approve_staged_output(plan, "step_1", proposal, user_approved=True)
    assert plan.status == "completed"
    step1_done = next(s for s in plan.steps if s.step_id == "step_1")
    assert step1_done.saved_path is not None and Path(step1_done.saved_path).is_file()

    # Sync contract: agent work is verified, but 2 user steps remain -> MUST be requires_user_action!
    contract = orch.sync_contract_with_plan(contract, plan)
    assert contract.execution_status == "requires_user_action"
    assert len(contract.generated_artifacts) == 1
    assert all(r.verification_status == "passed" for r in contract.execution_records)

    # Manual override of agent-owned item must be rejected
    with pytest.raises(OrchestrationError):
        orch.record_user_checklist_update(contract, "step_1", "completed", evidence="trust me")

    # Complete 1st user item -> partially_completed
    contract = orch.record_user_checklist_update(contract, "user_1", "completed", evidence="Spoke through 5 answers")
    assert contract.execution_status == "partially_completed"

    # Complete 2nd user item -> verified_completed!
    contract = orch.record_user_checklist_update(contract, "user_2", "completed", evidence="Solved Two Sum in 12m")
    assert contract.execution_status == "verified_completed"

    # Verify persistence across fresh DB reopen
    reopened_db = Database(db_path=tmp_path / "b.db")
    reopened_history = HistoryService(db=reopened_db)
    loaded = reopened_history.get_task_contract(contract.contract_id)
    assert loaded is not None
    assert loaded["execution_status"] == "verified_completed"
    assert loaded["linked_plan_id"] == plan.plan_id
    assert loaded["source_reference"] == "doc:resume.pdf#job1"
    assert len(loaded["generated_artifacts"]) == 1
    assert sum(1 for i in loaded["checklist_items"] if i["status"] == "completed") == 3

    listed = reopened_history.list_task_contracts()
    assert len(listed) == 1
    assert listed[0]["completed_items"] == 3
    assert listed[0]["total_items"] == 3


def test_compute_contract_status_handles_failed_partial_and_user_only():
    failed_rec = ExecutionActionRecord(
        action_id="step_1",
        tool_name="create_action_guide",
        status="failed",
        verification_status="failed",
        error_message="Bad JSON",
    )
    assert compute_contract_status([failed_rec], []) == "failed"

    user_only = [
        ChecklistItem(item_id="u1", title="Read notes", actor_type="user", status="completed"),
        ChecklistItem(item_id="u2", title="Write outline", actor_type="user", status="pending"),
    ]
    assert compute_contract_status([], user_only) == "partially_completed"

    user_open = [
        ChecklistItem(item_id="u1", title="Read notes", actor_type="user", status="pending"),
    ]
    assert compute_contract_status([], user_open) == "requires_user_action"


def test_advisory_prism_classification_never_overrides_contract_status(tmp_path):
    class _FakeDecisionSvc:
        def classify_execution_outcome(self, **kwargs):
            return SimpleNamespace(
                model="sarvam-prism",
                outcome_class="completed",  # Pretend AI says "completed" even though contract is failed!
                outcome_prob=0.95,
                follow_up_needed=False,
                follow_up_needed_prob=0.12,
                latency_ms=145,
            )

    db = Database(db_path=tmp_path / "c.db")
    history = HistoryService(db=db)
    orch = AgentOrchestratorService(history_service=history)

    contract = orch.build_outcome_contract(
        task_title="Resume refinement",
        original_instruction="Refine my resume before applying.",
        user_checklist_steps=["Confirm target role"],
    )
    assert contract.execution_status == "requires_user_action"

    updated = orch.classify_contract_outcome(contract, decision_service=_FakeDecisionSvc())
    assert updated.execution_status == "requires_user_action"  # MUST NOT be overridden!
    assert updated.advisory_outcome_classification is not None
    assert updated.advisory_outcome_classification["advisory_only"] is True
    assert updated.advisory_outcome_classification["outcome_class"] == "completed"

"""Unit tests for multi-step AgentOrchestratorService (Milestone 5)."""

from __future__ import annotations

import pytest

from database.db import Database
from services.action_engine import ActionEngineService
from services.agent_orchestrator import (
    AgentOrchestratorService,
    AgentStep,
    OrchestrationError,
    resolve_execution_order,
)


class _FakeMultiAI:
    """Deterministic stub returning tailored valid or intentionally incomplete outputs."""

    def __init__(self, *, fail_tool: str | None = None, bad_verify_tool: str | None = None):
        self.fail_tool = fail_tool
        self.bad_verify_tool = bad_verify_tool
        self.calls: list[tuple[str, str]] = []

    def chat_json(self, messages, schema, feature="", **kwargs):
        user_msg = messages[-1]["content"]
        self.calls.append((feature, user_msg))

        if feature == "agent_plan":
            return schema.model_validate(
                {
                    "summary": "Create interview questions first, then build a study plan referencing them.",
                    "steps": [
                        {
                            "step_id": "step_2",
                            "title": "Build 3-day study plan",
                            "tool_name": "create_study_plan",
                            "rationale": "Turn interview topics into a day-by-day schedule.",
                            "arguments": {
                                "subject_or_goal": "Python Interview",
                                "topics": "Decorators, generators, async",
                                "timeframe_days": 3,
                                "daily_minutes": 45,
                            },
                            "depends_on": ["step_1"],
                        },
                        {
                            "step_id": "step_1",
                            "title": "Generate Python interview questions",
                            "tool_name": "generate_interview_questions",
                            "rationale": "Identify core questions to practice.",
                            "arguments": {
                                "role_or_topic": "Python Backend",
                                "experience_level": "Intermediate",
                                "question_count": 5,
                                "focus_areas": "OOP and async",
                            },
                            "depends_on": [],
                        },
                    ],
                }
            )

        if self.fail_tool and self.fail_tool in feature:
            raise RuntimeError("Simulated Sarvam timeout")

        if "generate_interview_questions" in feature:
            md = (
                "This is just a short placeholder note without headings or real questions."
                if self.bad_verify_tool == "generate_interview_questions"
                else (
                    "# Python Backend Interview Prep\n\n"
                    "## 1. What is the GIL?\n**Strong answer covers:** Threading vs multiprocessing.\n\n"
                    "## 2. How do generators save memory?\n**Strong answer covers:** Lazy yield iteration.\n\n"
                    "## 3. How do context managers work?\n**Strong answer covers:** `__enter__`/`__exit__` resource cleanup.\n"
                )
            )
            return schema.model_validate(
                {
                    "title": "Python Backend Interview Questions",
                    "explanation": "Covers GIL and generators with strong answer cues.",
                    "suggested_filename": "python_questions.md",
                    "content_markdown": md,
                }
            )

        md = (
            "# 3-Day Python Study Plan\n\n"
            "| Day | Focus | Task | Checkpoint |\n"
            "| --- | --- | --- | --- |\n"
            "| Day 1 | OOP & GIL | Review Q&A | 15-min sprint |\n"
            "| Day 2 | Generators | Code 2 examples | Active recall quiz |\n"
        )
        return schema.model_validate(
            {
                "title": "3-Day Python Interview Study Plan",
                "explanation": "Daily plan aligned to generated interview questions.",
                "suggested_filename": "python_study_plan.md",
                "content_markdown": md,
            }
        )


def test_dependency_validation_rejects_cycles_self_and_unknown():
    with pytest.raises(OrchestrationError, match="itself"):
        resolve_execution_order(
            [
                AgentStep(step_id="s1", title="A", tool_name="create_study_plan", rationale="r", arguments={}, depends_on=["s1"])
            ]
        )
    with pytest.raises(OrchestrationError, match="unknown"):
        resolve_execution_order(
            [
                AgentStep(step_id="s1", title="A", tool_name="create_study_plan", rationale="r", arguments={}, depends_on=["s99"])
            ]
        )
    with pytest.raises(OrchestrationError, match="circular"):
        resolve_execution_order(
            [
                AgentStep(step_id="s1", title="A", tool_name="create_study_plan", rationale="r", arguments={}, depends_on=["s2"]),
                AgentStep(step_id="s2", title="B", tool_name="create_project_readme", rationale="r", arguments={}, depends_on=["s1"]),
            ]
        )


def test_create_plan_rejects_unregistered_tool(tmp_path):
    db = Database(db_path=tmp_path / "m5.db")
    engine = ActionEngineService(db=db, output_dir=tmp_path / "gen")
    orch = AgentOrchestratorService(action_engine=engine)
    with pytest.raises(OrchestrationError, match="unregistered"):
        orch.build_validated_plan(
            goal="Hack system",
            summary="Bad step",
            raw_steps=[
                {
                    "step_id": "s1",
                    "title": "Run shell",
                    "tool_name": "execute_shell",
                    "rationale": "Unsafe",
                    "arguments": {},
                    "depends_on": [],
                }
            ],
        )


def test_full_multi_step_plan_approval_dependency_order_and_verification(tmp_path):
    db = Database(db_path=tmp_path / "m5.db")
    ai = _FakeMultiAI()
    engine = ActionEngineService(ai_client=ai, db=db, output_dir=tmp_path / "gen")
    orch = AgentOrchestratorService(action_engine=engine, ai_client=ai)

    plan = orch.create_plan("Prepare for Python backend interview with a 3-day study plan")
    # Planner returned step_2 before step_1 -> topological sort MUST put step_1 first!
    assert plan.execution_order == ["step_1", "step_2"]
    assert plan.status == "awaiting_approval"

    # Approval boundary: executing before approving MUST run zero steps!
    unapproved = orch.execute_approved_steps(plan)
    assert all(s.status == "proposed" for s in unapproved.steps)
    assert len(ai.calls) == 1  # only the plan call

    # Approve step_1 only -> executes step_1, keeps step_2 waiting
    p_one = orch.approve_step(plan, "step_1")
    after_one = orch.execute_approved_steps(p_one)
    s_map = {s.step_id: s for s in after_one.steps}
    assert s_map["step_1"].status == "verified"
    assert s_map["step_1"].verification is not None and s_map["step_1"].verification.verified is True
    assert s_map["step_2"].status == "proposed"
    assert after_one.status == "partial"

    # Now approve step_2 -> executes step_2 WITH upstream context from step_1!
    p_two = orch.approve_step(after_one, "step_2")
    final_plan = orch.execute_approved_steps(p_two)
    s_map2 = {s.step_id: s for s in final_plan.steps}
    assert s_map2["step_2"].status == "verified"
    assert final_plan.status == "completed"

    # Verify upstream summary actually flowed into downstream prompt
    study_call_prompt = next(msg for feat, msg in ai.calls if "create_study_plan" in feat)
    assert "python_questions.md" in study_call_prompt


def test_upstream_failure_skips_dependent_step(tmp_path):
    db = Database(db_path=tmp_path / "m5f.db")
    ai = _FakeMultiAI(fail_tool="generate_interview_questions")
    engine = ActionEngineService(ai_client=ai, db=db, output_dir=tmp_path / "gen")
    orch = AgentOrchestratorService(action_engine=engine, ai_client=ai)

    plan = orch.create_plan("Prepare for Python backend interview with a 3-day study plan")
    plan = orch.approve_all_proposed(plan)
    result = orch.execute_approved_steps(plan)
    s_map = {s.step_id: s for s in result.steps}

    assert s_map["step_1"].status == "failed"
    assert "Simulated Sarvam timeout" in (s_map["step_1"].error or "")
    assert s_map["step_2"].status == "skipped"
    assert "step_1" in (s_map["step_2"].error or "")
    assert result.status == "failed"


def test_verification_failure_never_claims_verified(tmp_path):
    db = Database(db_path=tmp_path / "m5v.db")
    ai = _FakeMultiAI(bad_verify_tool="generate_interview_questions")
    engine = ActionEngineService(ai_client=ai, db=db, output_dir=tmp_path / "gen")
    orch = AgentOrchestratorService(action_engine=engine, ai_client=ai)

    plan = orch.create_plan("Prepare for Python backend interview with a 3-day study plan")
    plan = orch.approve_all_proposed(plan)
    result = orch.execute_approved_steps(plan)
    s_map = {s.step_id: s for s in result.steps}

    assert s_map["step_1"].status == "failed"
    assert s_map["step_1"].verification is not None and s_map["step_1"].verification.verified is False
    assert "verification failed" in (s_map["step_1"].error or "").lower()
    assert s_map["step_2"].status == "skipped"
    assert result.status == "failed"

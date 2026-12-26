"""Milestone F & G: Flagship End-to-End Interview Demo & Reliability Regression Suite.

Tests the exact headline workflow:
  "I have an interview tomorrow, but I haven't started preparing."
from intake -> analysis -> Outcome Contract -> staged content preview -> explicit approval ->
real saved .md + .ics files -> structural verification -> user checklist with evidence ->
honest status progression -> advisory Prism check -> SQLite persistence across reopen,
plus failure, missing-artifact, rejection, and rerun-idempotency edge cases.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from database.db import Database
from services.action_engine import ActionEngineService
from services.agent_orchestrator import AgentOrchestratorService, OrchestrationError
from services.history_service import HistoryService
from services.models import TaskAnalysisResult
from services.task_analyzer import TaskAnalyzerService
from services.workspace_tools import ChecklistExecutorService, WorkspaceToolError


class _FlagshipDemoAI:
    """Deterministic stub simulating Sarvam-105B across analysis, planning, and both flagship tools."""

    def chat_json(self, messages, schema, **kwargs):
        feature = kwargs.get("feature", "")
        if feature == "task_analysis":
            return schema.model_validate(
                {
                    "task_summary": "Prepare for tomorrow's Python backend developer interview",
                    "complexity": "high",
                    "detected_blocker": "Overwhelming task",
                    "blocker_explanation": "Tight deadline makes the whole interview scope feel unmanageable.",
                    "confidence_level": 0.88,
                    "confidence_label": "high",
                    "recommended_intervention": "Lock a focused prep package and time-blocked schedule, then start with 15 minutes.",
                    "missing_information": ["Target seniority level"],
                    "action_steps": [
                        "Practice the top 3 technical questions aloud",
                        "Rehearse 2 HR STAR stories with real project metrics",
                    ],
                    "first_action": "Read Question 1 aloud and answer it in 60 seconds.",
                    "estimated_time": "3 hours across focused blocks",
                    "success_criteria": "Verified prep package + .ics schedule saved and 2 practice steps confirmed.",
                    "suggested_action_tool": "build_interview_package",
                }
            )
        if feature == "agent_plan":
            return schema.model_validate(
                {
                    "summary": "Generate a complete interview package and export a time-blocked schedule with .ics calendar.",
                    "steps": [
                        {
                            "step_id": "step_1",
                            "title": "Build Python Backend interview prep package",
                            "tool_name": "build_interview_package",
                            "rationale": "Creates technical + HR questions, answer guidance, and a prep schedule.",
                            "arguments": {
                                "target_role": "Python Backend Developer",
                                "experience_level": "Intermediate",
                                "hours_until_interview": 16,
                                "tech_focus": "Python, FastAPI, SQL",
                                "question_count": 6,
                            },
                            "depends_on": [],
                        },
                        {
                            "step_id": "step_2",
                            "title": "Create time-blocked interview prep schedule",
                            "tool_name": "create_schedule_plan",
                            "rationale": "Turns the prep package into realistic calendar blocks exported as .ics.",
                            "arguments": {
                                "goal_title": "Python Backend Interview Prep",
                                "tasks_to_schedule": "Review Python generators and decorators\nPractice SQL indexing queries\nRehearse 2 HR STAR stories\nRun 15-minute mock drill",
                                "start_date": "2026-12-27",
                                "daily_start_time": "09:00",
                                "block_minutes": 45,
                                "days": 1,
                                "export_ics": True,
                            },
                            "depends_on": ["step_1"],
                        },
                    ],
                }
            )
        if feature == "action_build_interview_package":
            return schema.model_validate(
                {
                    "title": "Python Backend Developer Interview Prep Package",
                    "explanation": "Includes role brief, 16-hour schedule, technical & HR questions, answer guidance, and 15-minute drill.",
                    "suggested_filename": "python_backend_interview_package.md",
                    "content_markdown": (
                        "# Python Backend Developer Interview Preparation Package\n\n"
                        "## Target Role Brief\nFocus on Python internals, FastAPI REST APIs, and SQL performance.\n\n"
                        "## Time-Boxed Preparation Schedule\n"
                        "| Time Block | Focus | Done Criteria |\n"
                        "| --- | --- | --- |\n"
                        "| Hour 1 | Python core concepts | Answer 3 questions aloud |\n"
                        "| Hour 2 | SQL & indexing | Explain 2 query plans |\n\n"
                        "## Technical Questions\n"
                        "1. What is a Python generator and when do you use it?\n"
                        "**Strong Answer Guidance:** Explain `yield`, lazy evaluation, and memory savings.\n"
                        "2. How do composite indexes speed up SQL queries?\n"
                        "**Strong Answer Guidance:** Cover leftmost prefix rule and write-overhead trade-offs.\n\n"
                        "## HR & Behavioral Questions\n"
                        "3. Tell me about a production bug you resolved?\n"
                        "**Strong Answer Guidance:** Use STAR — Situation, Task, Action, measurable Result.\n"
                        "4. How do you handle conflicting priorities under a tight deadline?\n"
                        "**Strong Answer Guidance:** Describe clear triage and communication.\n\n"
                        "## First 15-Minute Practice Drill\nAnswer questions 1 and 3 aloud right now without notes.\n"
                    ),
                }
            )
        if feature == "action_create_schedule_plan":
            return schema.model_validate(
                {
                    "title": "Python Backend Interview Prep Schedule",
                    "explanation": "Realistic 45-minute time blocks plus a downloadable RFC-5545 .ics calendar.",
                    "suggested_filename": "python_interview_schedule.md",
                    "content_markdown": (
                        "# Python Backend Interview Prep Schedule\n\n"
                        "| Day | Time Slot | Focus Block | Done Criteria |\n"
                        "| --- | --- | --- | --- |\n"
                        "| Day 1 | 09:00–09:45 | Python generators & decorators | Explain aloud |\n"
                        "| Day 1 | 09:55–10:40 | SQL indexing queries | Write 2 queries |\n"
                        "| Day 1 | 10:50–11:35 | HR STAR stories | Record 2 bullets |\n"
                        "| Day 1 | 11:45–12:30 | 15-minute mock drill | Finish timed run |\n"
                    ),
                }
            )
        raise AssertionError(f"Unexpected feature: {feature}")


def test_flagship_interview_demo_end_to_end(tmp_path):
    db_path = tmp_path / "demo.db"
    gen_dir = tmp_path / "generated"
    db = Database(db_path=db_path)
    ai = _FlagshipDemoAI()
    history = HistoryService(db=db)
    engine = ActionEngineService(ai_client=ai, db=db, output_dir=gen_dir)
    analyzer = TaskAnalyzerService(ai_client=ai, db=db)
    orch = AgentOrchestratorService(action_engine=engine, ai_client=ai, history_service=history)
    checklist_exec = ChecklistExecutorService(history_service=history)

    user_goal = "I have an interview tomorrow, but I haven't started preparing."

    # 1. Analysis & blocker detection
    analysis, analysis_id = analyzer.analyze_task(user_goal, save_to_db=True)
    assert isinstance(analysis, TaskAnalysisResult)
    assert analysis.detected_blocker == "Overwhelming task"
    assert analysis.suggested_action_tool == "build_interview_package"

    # 2. Multi-step Agent Plan (build_interview_package -> create_schedule_plan)
    plan = orch.create_plan(goal=user_goal)
    assert plan.execution_order == ["step_1", "step_2"]
    assert plan.status == "awaiting_approval"

    # 3. Unified TaskOutcomeContract
    contract = orch.build_outcome_contract(
        task_title=analysis.task_summary,
        original_instruction=user_goal,
        analysis=analysis,
        plan=plan,
        linked_analysis_id=analysis_id,
    )
    assert contract.execution_status == "ready_for_approval"
    assert len(contract.checklist_items) == 4  # 2 agent + 2 user items

    # 4. Content-level staged preview for step_1 (zero disk write yet!)
    prop1 = orch.stage_step_preview(plan, "step_1")
    assert not (gen_dir / prop1.filename).exists()
    with pytest.raises(OrchestrationError):
        orch.approve_staged_output(plan, "step_1", prop1, user_approved=False)

    # 5. Approve & verify step_1
    plan = orch.approve_staged_output(plan, "step_1", prop1, user_approved=True)
    contract = orch.sync_contract_with_plan(contract, plan)
    s1 = next(s for s in plan.steps if s.step_id == "step_1")
    assert s1.saved_path is not None and Path(s1.saved_path).is_file()
    assert contract.execution_status == "partially_completed"

    # 6. Approve & execute step_2 (exports BOTH .md AND .ics!)
    plan = orch.approve_step(plan, "step_2")
    plan = orch.execute_approved_steps(plan)
    contract = orch.sync_contract_with_plan(contract, plan)
    assert plan.status == "completed"
    s2 = next(s for s in plan.steps if s.step_id == "step_2")
    assert s2.saved_path is not None and Path(s2.saved_path).is_file()
    assert Path(s2.saved_path).with_suffix(".ics").is_file()

    # Re-running execute_approved_steps (e.g. Streamlit rerun) is a safe idempotent no-op
    plan_rerun = orch.execute_approved_steps(plan)
    assert plan_rerun.status == "completed"

    # HONESTY CHECK: Agent work is 100% verified, BUT 2 user practice steps remain!
    assert contract.execution_status == "requires_user_action"
    assert len(contract.generated_artifacts) == 2

    # 7. User completes practice steps with real evidence notes
    with pytest.raises(WorkspaceToolError):
        checklist_exec.mark_complete(contract, "step_1", evidence="fake override")

    contract = checklist_exec.mark_complete(contract, "user_1", evidence="Practiced Q1-Q3 aloud for 15 mins")
    assert contract.execution_status == "partially_completed"

    contract = checklist_exec.mark_complete(contract, "user_2", evidence="Wrote 2 STAR stories with real metrics")
    assert contract.execution_status == "verified_completed"

    # 8. Advisory Prism check cannot override or tamper with status
    class _FakePrism:
        def classify_execution_outcome(self, **kwargs):
            return SimpleNamespace(
                model="sarvam-prism",
                outcome_class="partial_progress",
                outcome_prob=0.81,
                follow_up_needed=True,
                follow_up_needed_prob=0.62,
                latency_ms=190,
            )

    contract = orch.classify_contract_outcome(contract, decision_service=_FakePrism())
    assert contract.execution_status == "verified_completed"
    assert contract.advisory_outcome_classification["advisory_only"] is True

    # 9. Reopen fresh SQLite DB and verify everything persisted honestly
    reopened = HistoryService(db=Database(db_path=db_path)).get_task_contract(contract.contract_id)
    assert reopened is not None
    assert reopened["execution_status"] == "verified_completed"
    assert reopened["linked_analysis_id"] == analysis_id
    assert reopened["linked_plan_id"] == plan.plan_id
    assert len(reopened["generated_artifacts"]) == 2
    assert all(c["passed"] for c in reopened["verification_checks"])
    assert sum(1 for i in reopened["checklist_items"] if i["status"] == "completed") == 4


def test_reliability_rejection_propagates_and_empty_input_fails(tmp_path):
    db = Database(db_path=tmp_path / "rel.db")
    ai = _FlagshipDemoAI()
    history = HistoryService(db=db)
    engine = ActionEngineService(ai_client=ai, db=db, output_dir=tmp_path / "gen")
    orch = AgentOrchestratorService(action_engine=engine, ai_client=ai, history_service=history)

    with pytest.raises(OrchestrationError):
        orch.create_plan(goal="hi")

    plan = orch.create_plan(goal="I have an interview tomorrow, but I haven't started preparing.")
    plan = orch.reject_step(plan, "step_1", reason="User wants to customize target role first")
    plan = orch.approve_step(plan, "step_2")
    plan = orch.execute_approved_steps(plan)

    s1 = next(s for s in plan.steps if s.step_id == "step_1")
    s2 = next(s for s in plan.steps if s.step_id == "step_2")
    assert s1.status == "rejected"
    assert s2.status == "skipped"  # Upstream rejection propagated honestly!
    assert plan.status == "failed"

"""Unit tests for Milestone 6: Persistent Agent Plans, Approval Audit Logs, and Memory Retrieval."""

from __future__ import annotations

from database.db import Database
from services.action_engine import ActionEngineService
from services.agent_orchestrator import AgentOrchestratorService
from services.history_service import HistoryService
from services.task_analyzer import TaskAnalyzerService


class _MemoryAwareStubAI:
    def __init__(self):
        self.seen_prompts: list[tuple[str, str]] = []

    def chat_json(self, messages, schema, feature="", **kwargs):
        self.seen_prompts.append((feature, messages[-1]["content"]))
        if feature == "agent_plan":
            return schema.model_validate(
                {
                    "summary": "Generate Python interview questions.",
                    "steps": [
                        {
                            "step_id": "step_1",
                            "title": "Generate Python interview questions",
                            "tool_name": "generate_interview_questions",
                            "rationale": "Practice core Python concepts first.",
                            "arguments": {
                                "role_or_topic": "Python Backend",
                                "experience_level": "Intermediate",
                                "question_count": 5,
                            },
                            "depends_on": [],
                        }
                    ],
                }
            )
        if feature == "task_analysis":
            return schema.model_validate(
                {
                    "task_summary": "Prepare for Python interview",
                    "complexity": "medium",
                    "detected_blocker": "Overwhelming task",
                    "blocker_explanation": "Broad interview scope feels large.",
                    "confidence_level": 0.85,
                    "confidence_label": "high",
                    "recommended_intervention": "Focus on one topic slice.",
                    "missing_information": [],
                    "action_steps": ["Review decorators", "Practice generators"],
                    "first_action": "Write 1 decorator example.",
                    "estimated_time": "30 minutes",
                    "success_criteria": "2 code snippets explained aloud.",
                    "suggested_action_tool": "generate_interview_questions",
                }
            )
        return schema.model_validate(
            {
                "title": "Python Backend Interview Sheet",
                "explanation": "Targeted Python backend questions with strong answer cues.",
                "suggested_filename": "py_backend_q.md",
                "content_markdown": (
                    "# Python Backend Interview Sheet\n\n"
                    "## 1. What is a decorator in Python?\n"
                    "**Strong answer covers:** Wraps a callable to extend behavior.\n\n"
                    "## 2. Why use generators?\n"
                    "**Strong answer covers:** Lazy yield evaluation saves memory.\n\n"
                    "## 3. When should you use async/await?\n"
                    "**Strong answer covers:** I/O-bound concurrency without blocking threads.\n"
                ),
            }
        )


def test_agent_plan_and_approvals_persist_across_restart(tmp_path):
    db_file = tmp_path / "m6.db"
    gen_dir = tmp_path / "gen"

    # Session 1: Create plan, approve, execute & verify
    db1 = Database(db_path=db_file)
    ai = _MemoryAwareStubAI()
    engine1 = ActionEngineService(ai_client=ai, db=db1, output_dir=gen_dir)
    hist1 = HistoryService(db=db1)
    orch1 = AgentOrchestratorService(action_engine=engine1, ai_client=ai, history_service=hist1)

    plan = orch1.create_plan("Prepare for Python backend interview")
    plan = orch1.approve_step(plan, "step_1")
    final = orch1.execute_approved_steps(plan)
    assert final.status == "completed"

    # Session 2: Fresh Database instance simulating app restart
    db2 = Database(db_path=db_file)
    hist2 = HistoryService(db=db2)
    plans = hist2.list_agent_plans()
    assert len(plans) == 1
    assert plans[0]["verified_steps"] == 1
    assert plans[0]["total_steps"] == 1

    detail = hist2.get_agent_plan_detail(plan.plan_id)
    assert detail is not None
    assert detail["status"] == "completed"
    assert detail["steps"][0]["status"] == "verified"
    assert detail["steps"][0]["verification"]["verified"] is True
    assert len(detail["approvals"]) == 1
    assert detail["approvals"][0]["decision"] == "approved"
    assert detail["approvals"][0]["step_id"] == "step_1"


def test_reject_and_approve_all_audit_trail(tmp_path):
    db = Database(db_path=tmp_path / "m6_audit.db")
    ai = _MemoryAwareStubAI()
    engine = ActionEngineService(ai_client=ai, db=db, output_dir=tmp_path / "gen")
    hist = HistoryService(db=db)
    orch = AgentOrchestratorService(action_engine=engine, ai_client=ai, history_service=hist)

    plan = orch.create_plan("Prepare for Python backend interview")
    plan = orch.reject_step(plan, "step_1", reason="Not needed today")
    plan = orch.approve_step(plan, "step_1")

    detail = hist.get_agent_plan_detail(plan.plan_id)
    decisions = [a["decision"] for a in detail["approvals"]]
    assert decisions == ["rejected", "approved"]
    assert detail["approvals"][0]["reason"] == "Not needed today"


def test_historical_context_retrieval_and_prompt_injection(tmp_path):
    db = Database(db_path=tmp_path / "m6_mem.db")
    hist = HistoryService(db=db)

    # Seed one related sprint + one unrelated sprint
    s1 = hist.create_sprint(
        task_name="Python interview prep — decorators",
        sprint_objective="Practice wrappers",
        steps=["Read docs", "Write 1 example", "Quiz"],
        detected_blocker="Overwhelming task",
    )
    hist.finalize_sprint(
        sprint_id=s1,
        actual_duration_sec=600,
        outcome="Made partial progress",
        reflection="Got stuck on functools.wraps syntax",
    )
    s2 = hist.create_sprint(
        task_name="Organize closet shelves",
        sprint_objective="Sort jackets",
        steps=["Empty", "Fold", "Put back"],
        detected_blocker="Low motivation",
    )
    hist.finalize_sprint(sprint_id=s2, actual_duration_sec=300, outcome="Completed the planned action")

    ctx = hist.retrieve_relevant_context("Python interview revision")
    assert len(ctx["sprints"]) == 1
    assert "Python interview" in ctx["sprints"][0]["task_name"]

    # Empty query / unrelated query returns empty string
    assert hist.format_context_for_prompt("cooking pasta recipe") == ""

    # TaskAnalyzerService must inject relevant memory into prompt
    ai = _MemoryAwareStubAI()
    analyzer = TaskAnalyzerService(ai_client=ai, db=db)
    analyzer.analyze_task("Python interview revision tomorrow", save_to_db=True)
    _, task_prompt = ai.seen_prompts[-1]
    assert "RELEVANT PAST EXECUTION HISTORY" in task_prompt
    assert "functools.wraps" in task_prompt

    # AgentOrchestratorService must also inject relevant memory into planner prompt
    engine = ActionEngineService(ai_client=ai, db=db, output_dir=tmp_path / "gen")
    orch = AgentOrchestratorService(action_engine=engine, ai_client=ai, history_service=hist)
    orch.create_plan("Prepare for Python interview with questions")
    _, plan_prompt = ai.seen_prompts[-1]
    assert "RELEVANT PAST EXECUTION HISTORY" in plan_prompt
    assert "Overwhelming task" in plan_prompt

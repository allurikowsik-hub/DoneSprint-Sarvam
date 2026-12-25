"""Unit tests for Milestone 7: Productivity Intelligence analytics and grounded AI insights."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from database.db import Database
from services.agent_orchestrator import AgentOrchestratorService
from services.action_engine import ActionEngineService
from services.history_service import HistoryService
from services.insights_service import InsightsService


class _StubInsightsAI:
    def __init__(self):
        self.last_user_payload: str = ""

    def chat_json(self, messages, schema, feature="", **kwargs):
        self.last_user_payload = messages[-1]["content"]
        return schema.model_validate(
            {
                "executive_summary": "Completed 2 of 3 finalized sprints with 1 stale abandoned session.",
                "patterns_detected": ["AI-planned sprints had a higher completion rate than manual sprints."],
                "actionable_adjustments": ["Keep sprint scopes closer to 12 minutes based on actual duration."],
                "recommended_next_experiment": "Run one 15-minute sprint on Fear of failure tasks.",
            }
        )


def test_completed_vs_abandoned_time_accuracy_and_success_patterns(tmp_path):
    db = Database(db_path=tmp_path / "m7.db")
    h = HistoryService(db=db)
    now = datetime(2026, 12, 25, 18, 0, 0, tzinfo=timezone.utc)

    # 1. Completed AI sprint (12m actual vs 15m planned, 3/3 steps)
    s1 = h.create_sprint(
        task_name="Python decorators",
        sprint_objective="Write 2 decorators",
        steps=["A", "B", "C"],
        detected_blocker="Overwhelming task",
        planned_duration_sec=900,
        source="ai",
    )
    h.update_step_status(s1, 1, True)
    h.update_step_status(s1, 2, True)
    h.update_step_status(s1, 3, True)
    h.finalize_sprint(sprint_id=s1, actual_duration_sec=720, outcome="Completed the planned action")

    # 2. Completed AI sprint (18m actual vs 15m planned -> overtime, 2/2 steps)
    s2 = h.create_sprint(
        task_name="SQL joins",
        sprint_objective="Practice 4 queries",
        steps=["A", "B"],
        detected_blocker="Overwhelming task",
        planned_duration_sec=900,
        source="ai",
    )
    h.update_step_status(s2, 1, True)
    h.update_step_status(s2, 2, True)
    h.finalize_sprint(sprint_id=s2, actual_duration_sec=1080, outcome="Completed the planned action")

    # 3. Interrupted manual sprint (6m actual vs 15m planned -> early finish, 1/4 steps)
    s3 = h.create_sprint(
        task_name="Resume summary",
        sprint_objective="Draft 3 lines",
        steps=["A", "B", "C", "D"],
        detected_blocker="Fear of failure",
        planned_duration_sec=900,
        source="manual",
    )
    h.update_step_status(s3, 1, True)
    h.finalize_sprint(sprint_id=s3, actual_duration_sec=360, outcome="Got stuck")

    # 4. Stale abandoned sprint (started 5 hours ago, never finalized)
    s4 = h.create_sprint(
        task_name="Old unfinished task",
        sprint_objective="Start",
        steps=["A"],
        detected_blocker="Distraction",
        planned_duration_sec=900,
    )
    stale_ts = (now - timedelta(hours=5)).isoformat()
    db.execute("UPDATE sprints SET start_time = ? WHERE id = ?", (stale_ts, s4))

    # 5. Recent active sprint (10 min ago -> NOT abandoned)
    s5 = h.create_sprint(
        task_name="Fresh sprint",
        sprint_objective="Work",
        steps=["A"],
        detected_blocker="Lack of clarity",
        planned_duration_sec=900,
    )
    fresh_ts = (now - timedelta(minutes=10)).isoformat()
    db.execute("UPDATE sprints SET start_time = ? WHERE id = ?", (fresh_ts, s5))

    # Add one verified agent plan record from Milestone 6
    class _PlanAI:
        def chat_json(self, messages, schema, feature="", **kwargs):
            if feature == "agent_plan":
                return schema.model_validate(
                    {
                        "summary": "README plan",
                        "steps": [
                            {
                                "step_id": "step_1",
                                "title": "Create README",
                                "tool_name": "create_project_readme",
                                "rationale": "Docs",
                                "arguments": {
                                    "project_name": "Demo",
                                    "description": "Demo productivity project",
                                    "tech_stack": "Python",
                                },
                                "depends_on": [],
                            }
                        ],
                    }
                )
            return schema.model_validate(
                {
                    "title": "Demo README",
                    "explanation": "Project docs",
                    "suggested_filename": "demo_readme.md",
                    "content_markdown": (
                        "# Demo Productivity Project\n\n"
                        "## Features\n- Fast local-first workflow tracking\n- Clear focus sprint planning\n\n"
                        "## Setup\nRun `pip install -r requirements.txt` and then `streamlit run app.py`.\n"
                    ),
                }
            )

    ai_plan = _PlanAI()
    eng = ActionEngineService(ai_client=ai_plan, db=db, output_dir=tmp_path / "gen")
    orch = AgentOrchestratorService(action_engine=eng, ai_client=ai_plan, history_service=h)
    p = orch.create_plan("Write README for Demo project")
    p = orch.approve_step(p, "step_1")
    orch.execute_approved_steps(p)

    # Compute local analytics
    ai_ins = _StubInsightsAI()
    ins = InsightsService(db=db, ai_client=ai_ins)
    data = ins.compute_local_metrics(now_dt=now)

    assert data["has_sufficient_data"] is True
    cva = data["completed_vs_abandoned"]
    assert cva["completed"] == 2
    assert cva["interrupted"] == 1
    assert cva["abandoned_stale"] == 1
    assert cva["active_recent"] == 1
    assert cva["total_attempted"] == 4
    assert cva["abandonment_rate"] == 25.0

    ta = data["time_accuracy"]
    assert ta["avg_planned_min"] == 15.0
    assert ta["avg_actual_min"] == 12.0
    assert ta["avg_variance_min"] == -3.0
    assert ta["avg_utilization_pct"] == 80.0
    assert ta["early_finish_sprints"] == 2
    assert ta["overtime_sprints"] == 1
    assert len(ta["time_series"]) == 3

    sp = data["success_patterns"]
    assert sp["best_handled_blocker"] == "Overwhelming task"
    assert sp["avg_step_rate_completed"] == 100.0
    assert sp["avg_step_rate_incomplete"] == 25.0
    assert {x["source"]: x["completion_rate"] for x in sp["by_source"]} == {"AI": 100.0, "MANUAL": 0.0}

    ag = data["agent_plan_summary"]
    assert ag["total_plans"] == 1
    assert ag["completed_plans"] == 1
    assert ag["verified_steps"] == 1
    assert ag["plan_completion_rate"] == 100.0

    # Ensure AI payload strictly receives real aggregated metrics
    report = ins.generate_ai_insights(metrics=data)
    assert report.executive_summary
    assert '"abandoned_stale": 1' in ai_ins.last_user_payload
    assert '"avg_variance_min": -3.0' in ai_ins.last_user_payload
    assert '"plan_completion_rate": 100.0' in ai_ins.last_user_payload

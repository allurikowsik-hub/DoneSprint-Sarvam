"""Unit tests for Milestone 8: Reliability, Hardened Verifiers, Retries, Dedup Guard, Cancellation, and Coach Accountability."""

from __future__ import annotations

import pytest

from database.db import Database
from services.accountability_coach import build_sprint_context_block
from services.action_engine import ActionEngineService
from services.agent_orchestrator import (
    AgentOrchestratorService,
    execution_fingerprint,
)
from services.history_service import HistoryService
from services.sarvam_client import SarvamConfigError
from services.tool_registry import get_tool_registry


class _FlakyOrDedupAI:
    def __init__(self, mode: str = "transient_once"):
        self.mode = mode
        self.exec_calls = 0

    def chat_json(self, messages, schema, feature="", **kwargs):
        if feature == "agent_plan":
            if self.mode == "duplicate":
                return schema.model_validate(
                    {
                        "summary": "Plan with accidental duplicate step.",
                        "steps": [
                            {
                                "step_id": "step_1",
                                "title": "Draft README first time",
                                "tool_name": "create_project_readme",
                                "rationale": "Docs",
                                "arguments": {
                                    "project_name": "DoneSprint",
                                    "description": "AI productivity execution partner",
                                    "tech_stack": "Python, Streamlit",
                                },
                                "depends_on": [],
                            },
                            {
                                "step_id": "step_2",
                                "title": "Draft identical README again",
                                "tool_name": "create_project_readme",
                                "rationale": "Duplicate test",
                                "arguments": {
                                    "project_name": "DoneSprint",
                                    "description": "AI productivity execution partner",
                                    "tech_stack": "Python, Streamlit",
                                },
                                "depends_on": [],
                            },
                        ],
                    }
                )
            return schema.model_validate(
                {
                    "summary": "Create DoneSprint README.",
                    "steps": [
                        {
                            "step_id": "step_1",
                            "title": "Create README",
                            "tool_name": "create_project_readme",
                            "rationale": "Docs",
                            "arguments": {
                                "project_name": "DoneSprint",
                                "description": "AI productivity execution partner",
                                "tech_stack": "Python, Streamlit",
                            },
                            "depends_on": [],
                        }
                    ],
                }
            )

        self.exec_calls += 1
        if self.mode == "transient_once" and self.exec_calls == 1:
            raise RuntimeError("Request timed out reaching Sarvam AI")
        if self.mode == "auth_error":
            raise SarvamConfigError("Sarvam API authentication failed (HTTP 401)")
        if self.mode == "always_fail":
            raise RuntimeError("Service temporarily busy (503)")

        return schema.model_validate(
            {
                "title": "DoneSprint README",
                "explanation": "Project overview and quick start setup.",
                "suggested_filename": "donesprint_readme.md",
                "content_markdown": (
                    "# DoneSprint\n\n"
                    "## Features\n- Focus sprint execution\n- Multi-step agent orchestration\n\n"
                    "## Setup\nRun `pip install -r requirements.txt` and `streamlit run app.py`.\n"
                ),
            }
        )


def test_hardened_verifiers_catch_fences_placeholders_unsafe_cmds_and_alignment(tmp_path):
    reg = get_tool_registry()
    f = tmp_path / "out.md"

    # Unbalanced code fence fails
    unbalanced = (
        "# DoneSprint\n\n## Features\n- Fast\n\n## Setup\n"
        "```bash\npip install -r requirements.txt\n"
        "Missing closing fence right here so markdown is broken.\n"
    )
    f.write_text(unbalanced, encoding="utf-8")
    res = reg.verify_output("create_project_readme", f, unbalanced, {"project_name": "DoneSprint"})
    assert res.verified is False
    assert any(c.name == "balanced_code_fences" and not c.passed for c in res.checks)

    # Unsafe shell command fails
    unsafe = (
        "# DoneSprint\n\n## Features\n- Fast\n\n## Setup\n"
        "```bash\nrm -rf /\n```\nFollow the setup steps carefully.\n"
    )
    f.write_text(unsafe, encoding="utf-8")
    res2 = reg.verify_output("create_project_readme", f, unsafe, {"project_name": "DoneSprint"})
    assert res2.verified is False
    assert any(c.name == "no_unsafe_commands" and not c.passed for c in res2.checks)

    # Placeholder stub fails
    stub = (
        "# DoneSprint\n\n## Features\n- TBD\n\n## Setup\n"
        "Run `pip install -r requirements.txt` and `streamlit run app.py` to start using this application.\n"
    )
    f.write_text(stub, encoding="utf-8")
    res3 = reg.verify_output("create_project_readme", f, stub, {"project_name": "DoneSprint"})
    assert res3.verified is False
    assert any(c.name == "no_placeholder_stubs" and not c.passed for c in res3.checks)

    # Topic mismatch fails interview verifier
    off_topic = (
        "# Cooking Quiz\n\n"
        "1. How do you boil pasta?\nStrong answer covers salted water.\n\n"
        "2. How do you make pesto?\nStrong answer covers basil and garlic.\n"
    )
    f.write_text(off_topic, encoding="utf-8")
    res4 = reg.verify_output(
        "generate_interview_questions",
        f,
        off_topic,
        {"role_or_topic": "Kubernetes DevOps", "question_count": 3},
    )
    assert res4.verified is False
    assert any(c.name == "topic_alignment" and not c.passed for c in res4.checks)


def test_transient_retry_recovers_and_logs_attempts(tmp_path):
    db = Database(db_path=tmp_path / "m8_retry.db")
    ai = _FlakyOrDedupAI(mode="transient_once")
    eng = ActionEngineService(ai_client=ai, db=db, output_dir=tmp_path / "gen")
    hist = HistoryService(db=db)
    orch = AgentOrchestratorService(action_engine=eng, ai_client=ai, history_service=hist)

    plan = orch.create_plan("Create README for DoneSprint")
    plan = orch.approve_step(plan, "step_1")
    result = orch.execute_approved_steps(plan, max_retries=1)

    assert result.status == "completed"
    assert ai.exec_calls == 2
    logs = hist.list_execution_logs(plan.plan_id)
    event_types = [l["event_type"] for l in logs]
    assert "step_started" in event_types
    assert "step_retry" in event_types
    assert "step_verified" in event_types


def test_auth_error_is_never_retried(tmp_path):
    db = Database(db_path=tmp_path / "m8_auth.db")
    ai = _FlakyOrDedupAI(mode="auth_error")
    eng = ActionEngineService(ai_client=ai, db=db, output_dir=tmp_path / "gen")
    hist = HistoryService(db=db)
    orch = AgentOrchestratorService(action_engine=eng, ai_client=ai, history_service=hist)

    plan = orch.create_plan("Create README for DoneSprint")
    plan = orch.approve_step(plan, "step_1")
    result = orch.execute_approved_steps(plan, max_retries=2)

    assert result.status == "failed"
    assert ai.exec_calls == 1  # NO retry wasted on auth error!
    inc = orch.summarize_incomplete_steps(result)
    assert len(inc) == 1 and inc[0]["step_id"] == "step_1"


def test_duplicate_execution_guard_skips_identical_step(tmp_path):
    db = Database(db_path=tmp_path / "m8_dup.db")
    ai = _FlakyOrDedupAI(mode="duplicate")
    eng = ActionEngineService(ai_client=ai, db=db, output_dir=tmp_path / "gen")
    hist = HistoryService(db=db)
    orch = AgentOrchestratorService(action_engine=eng, ai_client=ai, history_service=hist)

    plan = orch.create_plan("Create README for DoneSprint twice")
    plan = orch.approve_all_proposed(plan)
    result = orch.execute_approved_steps(plan)

    s_map = {s.step_id: s for s in result.steps}
    assert s_map["step_1"].status == "verified"
    assert s_map["step_2"].status == "skipped"
    assert "duplicate" in (s_map["step_2"].error or "").lower()
    assert ai.exec_calls == 1  # saved an entire redundant API call!
    assert execution_fingerprint("create_project_readme", s_map["step_1"].arguments) == execution_fingerprint(
        "create_project_readme", s_map["step_2"].arguments
    )
    logs = hist.list_execution_logs(plan.plan_id)
    assert any(l["event_type"] == "duplicate_skipped" for l in logs)


def test_manual_retry_and_cancel_plan_audit(tmp_path):
    db = Database(db_path=tmp_path / "m8_ctrl.db")
    ai = _FlakyOrDedupAI(mode="always_fail")
    eng = ActionEngineService(ai_client=ai, db=db, output_dir=tmp_path / "gen")
    hist = HistoryService(db=db)
    orch = AgentOrchestratorService(action_engine=eng, ai_client=ai, history_service=hist)

    plan = orch.create_plan("Create README for DoneSprint")
    plan = orch.approve_step(plan, "step_1")
    failed_plan = orch.execute_approved_steps(plan, max_retries=0)
    assert failed_plan.status == "failed"

    # Manual retry resets to approved and logs retry_requested
    retried = orch.retry_step(failed_plan, "step_1")
    assert retried.steps[0].status == "approved"
    assert retried.steps[0].error is None

    # Cancel remaining pending steps cleanly
    cancelled = orch.cancel_plan(retried, reason="Switching priorities")
    assert cancelled.steps[0].status == "rejected"
    detail = hist.get_agent_plan_detail(plan.plan_id)
    assert any(a["decision"] == "cancelled" for a in detail["approvals"])
    assert any(l["event_type"] == "plan_cancelled" for l in detail["execution_logs"])


def test_coach_context_and_cost_estimate(tmp_path):
    ctx = build_sprint_context_block(
        task_name="Python decorators",
        sprint_objective="Write 2 decorators",
        distraction_rule="No phone",
        steps=[{"step_text": "Step A", "is_completed": False}],
        time_remaining_sec=240,
        elapsed_sec=660,
        planned_sec=900,
        execution_context="Past sprint 'Python decorators' -> partial",
    )
    assert "Elapsed: 11:00 / 15:00" in ctx
    assert "Pacing Alert: <= 5 minutes left" in ctx
    assert "do NOT assume completed" in ctx
    assert "Past sprint 'Python decorators'" in ctx

    db = Database(db_path=tmp_path / "cost.db")
    db.log_api_usage("task_analysis", "sarvam-105b-conversations", prompt_tokens=100_000, completion_tokens=40_000, total_tokens=140_000)
    summary = db.get_api_usage_summary()
    # 100k * ₹10/1M + 40k * ₹25/1M = ₹1.0 + ₹1.0 = ₹2.0
    assert summary["estimated_cost_inr"] == pytest.approx(2.0)

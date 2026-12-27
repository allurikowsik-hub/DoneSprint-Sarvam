"""Tests for 3-category TaskRouter and AgentOrchestrator routing enforcement."""

from __future__ import annotations

import pytest

from database.db import Database
from services.action_engine import recommend_action_for_task
from services.agent_orchestrator import AgentOrchestratorService, OrchestrationError
from services.sarvam_client import SarvamClientService
from services.task_router import TaskRouter


class _FakeClient(SarvamClientService):
    def __init__(self) -> None:
        super().__init__(api_key="test-key")
        self.calls = 0

    def chat_completion(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("Sarvam chat_completion should not be called when TaskRouter blocks a request")


def test_recommend_action_for_task_natural_phrasing():
    assert recommend_action_for_task("Organize my project files.") == "organize_workspace_files"
    assert recommend_action_for_task("I have an interview tomorrow. Prepare me.") == "build_interview_package"
    assert recommend_action_for_task("I need to finish my project README.") == "create_project_readme"
    assert recommend_action_for_task("Help me complete my assignment.") == "create_action_guide"
    assert recommend_action_for_task("I am stuck and don't know where to start.") == "none"


def test_router_five_audit_examples_local_mode():
    router = TaskRouter()

    r1 = router.route("I have an interview tomorrow. Prepare me.")
    assert r1.category == "PARTIALLY_EXECUTABLE"
    assert r1.can_generate_plan is True
    assert "build_interview_package" in r1.suggested_tools

    # Workspace request without an explicit path requires clarification first
    r2 = router.route("Organize my project files.")
    assert r2.category == "UNAVAILABLE_CAPABILITY"
    assert r2.can_generate_plan is False
    assert r2.needs_clarification is True
    assert r2.clarification_questions

    # README deliverable is executable end-to-end
    r3 = router.route("I need to finish my project README.")
    assert r3.category == "FULLY_EXECUTABLE"
    assert r3.can_generate_plan is True
    assert "create_project_readme" in r3.suggested_tools

    # Assignment combines agent drafting/checklist with human work
    r4 = router.route("Help me complete my assignment.")
    assert r4.category == "PARTIALLY_EXECUTABLE"
    assert r4.can_generate_plan is True
    assert "create_action_guide" in r4.suggested_tools

    # Vague "stuck" request without concrete deliverable refuses blind tool hallucination
    r5 = router.route("I am stuck and don't know where to start.")
    assert r5.category == "UNAVAILABLE_CAPABILITY"
    assert r5.can_generate_plan is False
    assert r5.needs_clarification is True


def test_router_workspace_cloud_vs_local_with_path(monkeypatch):
    router = TaskRouter()
    monkeypatch.delenv("DONESPRINT_ALLOW_LOCAL_DEV", raising=False)

    cloud_res = router.route("Organize my project files in /tmp/demo_proj", is_cloud_mode=True)
    assert cloud_res.category == "UNAVAILABLE_CAPABILITY"
    assert cloud_res.can_generate_plan is False

    local_res = router.route("Organize my project files in /tmp/demo_proj", is_cloud_mode=False)
    assert local_res.category == "PARTIALLY_EXECUTABLE"
    assert local_res.can_generate_plan is True
    assert "organize_workspace_files" in local_res.suggested_tools

    audit_local = router.route(
        "Audit my workspace project",
        workspace_path="/tmp/demo_proj",
        is_cloud_mode=False,
    )
    assert audit_local.category == "FULLY_EXECUTABLE"
    assert audit_local.can_generate_plan is True
    assert "audit_project_workspace" in audit_local.suggested_tools


def test_router_blocks_unsupported_external_actions():
    router = TaskRouter()

    email_res = router.route("Send an email to my manager asking for a deadline extension")
    assert email_res.category == "UNAVAILABLE_CAPABILITY"
    assert email_res.can_generate_plan is False

    shell_res = router.route("Run a bash script to deploy this container to AWS")
    assert shell_res.category == "UNAVAILABLE_CAPABILITY"
    assert shell_res.can_generate_plan is False


def test_orchestrator_create_plan_enforces_task_router(tmp_path):
    from services.action_engine import ActionEngineService
    from services.history_service import HistoryService

    db = Database(db_path=tmp_path / "router.db", user_id="test-router-user")
    db.init_schema()
    fake = _FakeClient()
    orch = AgentOrchestratorService(
        action_engine=ActionEngineService(ai_client=fake, db=db),
        ai_client=fake,
        history_service=HistoryService(db=db),
    )

    with pytest.raises(OrchestrationError):
        orch.create_plan("I am stuck and don't know where to start.")
    assert fake.calls == 0

    with pytest.raises(OrchestrationError):
        orch.create_plan("Organize my project files.")
    assert fake.calls == 0

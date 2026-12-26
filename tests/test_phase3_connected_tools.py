"""Phase 3 Tests: Connected Workspace Tools via Central ToolRegistry & AgentOrchestrator."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from database.db import Database
from services.action_engine import ActionEngineService
from services.agent_orchestrator import AgentOrchestratorService, OrchestrationError
from services.history_service import HistoryService
from services.models import ChecklistItem, ExecutionActionRecord, TaskOutcomeContract
from services.tool_registry import ToolRegistryError, get_tool_registry


class _StubReadmeAI:
    def chat_json(self, messages, schema, feature="", temperature=0.3, max_tokens=1000):
        name = getattr(schema, "__name__", "")
        if name == "ActionProposalLLMOutput":
            return schema.model_validate(
                {
                    "title": "Project README & Fixes",
                    "explanation": "Complete README addressing audit gaps.",
                    "suggested_filename": "project_readme.md",
                    "content_markdown": (
                        "# Sample App\n\n"
                        "## Features\n- Fast API backend\n\n"
                        "## Quick Start / Installation\n```bash\npip install -r requirements.txt\npython main.py\n```\n"
                    ),
                }
            )
        raise ValueError(f"Unexpected schema {name}")


def test_project_audit_tool_connected_to_registry_and_orchestrator(tmp_path: Path):
    """audit_project_workspace inspects authorized dir, evaluates README/org, saves & verifies report."""
    proj = tmp_path / "demo_project"
    proj.mkdir()
    (proj / "README.md").write_text("# Demo\nShort stub.", encoding="utf-8")
    (proj / "notes.tmp").write_text("temp", encoding="utf-8")
    (proj / "main.py").write_text("print('hi')\n", encoding="utf-8")

    db = Database(db_path=tmp_path / "p3_audit.db", user_id="phase3-user-1")
    engine = ActionEngineService(ai_client=_StubReadmeAI(), db=db, output_dir=tmp_path / "gen")
    history = HistoryService(db=db)
    orch = AgentOrchestratorService(action_engine=engine, ai_client=_StubReadmeAI(), history_service=history)

    reg = get_tool_registry()
    # Unapproved execution rejected
    with pytest.raises(ToolRegistryError):
        reg.execute_tool(
            "audit_project_workspace",
            {"workspace_dir": str(proj)},
            user_approved=False,
            action_engine=engine,
            history_service=history,
        )
    # System root forbidden
    with pytest.raises(ToolRegistryError):
        reg.preview_tool("audit_project_workspace", {"workspace_dir": "/etc"}, action_engine=engine)

    # Multi-step plan mixing audit + dependent create_project_readme
    plan = orch.build_validated_plan(
        goal="Audit project and write a complete README",
        summary="Inspect folder first, then generate README.",
        raw_steps=[
            {
                "step_id": "step_1",
                "title": "Audit authorized workspace",
                "tool_name": "audit_project_workspace",
                "rationale": "Identify missing docs and README gaps.",
                "arguments": {"workspace_dir": str(proj), "project_goal": "Submission readiness"},
                "depends_on": [],
            },
            {
                "step_id": "step_2",
                "title": "Draft complete README",
                "tool_name": "create_project_readme",
                "rationale": "Fix minimal README found in audit.",
                "arguments": {
                    "project_name": "Sample App",
                    "description": "Demo Python project needing setup instructions.",
                    "tech_stack": "Python",
                },
                "depends_on": ["step_1"],
            },
        ],
    )
    plan = orch.approve_all_proposed(plan)
    plan = orch.execute_approved_steps(plan)
    assert plan.status == "completed"

    s1 = next(s for s in plan.steps if s.step_id == "step_1")
    assert s1.status == "verified"
    assert s1.saved_path is not None and Path(s1.saved_path).is_file()
    report_txt = Path(s1.saved_path).read_text(encoding="utf-8")
    assert "minimal" in report_txt.lower()
    assert ".gitignore" in report_txt
    assert "notes.tmp" in report_txt


def test_organize_workspace_files_preview_approve_and_verify_locations(tmp_path: Path):
    """organize_workspace_files previews without moving, requires approval, moves safely, verifies destinations."""
    ws = tmp_path / "messy_folder"
    ws.mkdir()
    (ws / "slides.pdf").write_text("%PDF-1.4\n", encoding="utf-8")
    (ws / "script.py").write_text("x = 1\n", encoding="utf-8")
    (ws / ".env").write_text("SECRET=keep_me_untouched\n", encoding="utf-8")

    db = Database(db_path=tmp_path / "p3_org.db", user_id="phase3-user-2")
    engine = ActionEngineService(db=db, output_dir=tmp_path / "gen")
    history = HistoryService(db=db)
    orch = AgentOrchestratorService(action_engine=engine, history_service=history)

    plan = orch.build_validated_plan(
        goal="Organize my messy project downloads",
        summary="Categorize files cleanly without touching secrets.",
        raw_steps=[
            {
                "step_id": "step_1",
                "title": "Organize workspace files",
                "tool_name": "organize_workspace_files",
                "rationale": "Sort PDFs and Python files into category folders safely.",
                "arguments": {"workspace_dir": str(ws)},
                "depends_on": [],
            }
        ],
    )

    # Preview MUST NOT move any files!
    staged = orch.stage_step_preview(plan, "step_1")
    assert (ws / "slides.pdf").is_file()
    assert (ws / "script.py").is_file()
    assert "slides.pdf" in staged.content_markdown
    assert ".env" in staged.content_markdown

    # Unapproved execution MUST fail!
    with pytest.raises(OrchestrationError):
        orch.approve_staged_output(plan, "step_1", staged, user_approved=False)
    assert (ws / "slides.pdf").is_file()

    # Approved execution moves files and verifies destinations
    plan = orch.approve_staged_output(plan, "step_1", staged, user_approved=True)
    assert plan.status == "completed"
    s1 = plan.steps[0]
    assert s1.status == "verified"
    assert s1.verification is not None and any(c.name == "destination_files_present" and c.passed for c in s1.verification.checks)
    assert (ws / "Documents" / "slides.pdf").is_file()
    assert (ws / "Code" / "script.py").is_file()
    assert (ws / ".env").is_file()  # Protected file untouched
    assert not (ws / "slides.pdf").exists()


def test_execute_checklist_tool_distinguishes_user_confirmed_vs_verified(tmp_path: Path):
    """execute_checklist requires user_confirmed=True for completion, blocks agent override, saves report."""
    db = Database(db_path=tmp_path / "p3_chk.db", user_id="phase3-user-3")
    engine = ActionEngineService(db=db, output_dir=tmp_path / "gen")
    history = HistoryService(db=db)
    reg = get_tool_registry()

    contract = TaskOutcomeContract(
        contract_id="ctr_chk_1",
        task_title="Ship Feature Release",
        original_instruction="Ship feature safely",
        desired_outcome="Verified code + user sign-off",
        definition_of_done="Both agent and user items complete",
        execution_records=[
            ExecutionActionRecord(
                action_id="step_1",
                tool_name="audit_project_workspace",
                actor_type="agent",
                status="verified_completed",
                verification_status="passed",
                verification_evidence=["PASS file_exists"],
            )
        ],
        checklist_items=[
            ChecklistItem(item_id="step_1", title="Run audit report", actor_type="agent", status="completed", evidence="PASS"),
            ChecklistItem(item_id="user_1", title="Review generated report", actor_type="user", status="pending"),
            ChecklistItem(item_id="user_2", title="Push release tag", actor_type="user", depends_on=["user_1"], status="pending"),
        ],
        execution_status="requires_user_action",
        created_at="2026-12-26T00:00:00+00:00",
        updated_at="2026-12-26T00:00:00+00:00",
    )
    history.save_task_contract(contract)

    # Reject completing user item without user_confirmed=True
    with pytest.raises(ToolRegistryError):
        reg.execute_tool(
            "execute_checklist",
            {
                "task_title": "Ship Feature Release",
                "contract_id": "ctr_chk_1",
                "operation": "update_item",
                "item_id": "user_1",
                "item_status": "completed",
                "user_confirmed": False,
            },
            user_approved=True,
            action_engine=engine,
            history_service=history,
        )

    # Reject completing user_2 out of dependency order
    with pytest.raises(ToolRegistryError):
        reg.execute_tool(
            "execute_checklist",
            {
                "task_title": "Ship Feature Release",
                "contract_id": "ctr_chk_1",
                "operation": "update_item",
                "item_id": "user_2",
                "item_status": "completed",
                "user_confirmed": True,
            },
            user_approved=True,
            action_engine=engine,
            history_service=history,
        )

    # Valid confirmed update on user_1
    out = reg.execute_tool(
        "execute_checklist",
        {
            "task_title": "Ship Feature Release",
            "contract_id": "ctr_chk_1",
            "operation": "update_item",
            "item_id": "user_1",
            "item_status": "completed",
            "evidence": "Verified all 3 deliverables cleanly",
            "user_confirmed": True,
        },
        user_approved=True,
        action_engine=engine,
        history_service=history,
    )
    assert out.verification is not None and out.verification.verified is True
    assert out.saved_path is not None and Path(out.saved_path).is_file()
    report_txt = Path(out.saved_path).read_text(encoding="utf-8")
    assert "Independently Verified Completion" in report_txt
    assert "User-Confirmed Completion" in report_txt
    assert "67%" in report_txt  # 2 of 3 items complete

    persisted = history.get_task_contract("ctr_chk_1")
    assert persisted is not None
    assert persisted["execution_status"] == "partially_completed"  # user_2 still pending!

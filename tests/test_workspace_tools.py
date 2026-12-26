"""Unit tests for Milestone C tools: ICS schedule export, Interview Package verifier, Checklist Executor, Project Completion Assistant, and Safe File Organizer."""

from __future__ import annotations

from pathlib import Path

import pytest

from database.db import Database
from services.action_engine import ActionEngineService, recommend_action_for_task
from services.agent_orchestrator import AgentOrchestratorService
from services.history_service import HistoryService
from services.models import ChecklistItem
from services.tool_registry import get_tool_registry
from services.workspace_tools import (
    ChecklistExecutorService,
    FileOrganizerService,
    ProjectCompletionAssistant,
    WorkspaceToolError,
    build_ics_calendar,
    validate_authorized_workspace,
    verify_ics_content,
)


class _StubScheduleAI:
    def chat_json(self, messages, schema, **kwargs):
        return schema.model_validate(
            {
                "title": "Interview Prep Time-Blocked Schedule",
                "explanation": "Two-day realistic schedule with 45-minute focus blocks.",
                "suggested_filename": "interview_schedule.md",
                "content_markdown": (
                    "# Interview Prep Schedule\n\n"
                    "| Day | Time Slot | Focus Block | Done Criteria |\n"
                    "| --- | --- | --- | --- |\n"
                    "| Day 1 | 09:00–09:45 | Python fundamentals | Answer 5 questions aloud |\n"
                    "| Day 1 | 10:00–10:45 | SQL joins & indexes | Write 3 queries |\n"
                ),
            }
        )


def test_ics_export_and_schedule_plan_verification(tmp_path):
    ics_text, count = build_ics_calendar(
        "Python Interview Prep",
        "Review Python OOP\nPractice SQL Joins\nRehearse HR STAR stories",
        start_date="2026-12-27",
        daily_start_time="09:00",
        block_minutes=45,
        days=2,
    )
    assert count == 3
    ics_file = tmp_path / "test.ics"
    ics_file.write_text(ics_text, encoding="utf-8")
    ok, evidence = verify_ics_content(ics_file, expected_min_events=3)
    assert ok is True
    assert any("3 event(s)" in e for e in evidence)

    # Full ActionEngine approve_and_save writes BOTH .md AND .ics companion file
    db = Database(db_path=tmp_path / "s.db")
    gen_dir = tmp_path / "gen"
    engine = ActionEngineService(ai_client=_StubScheduleAI(), db=db, output_dir=gen_dir)
    proposal = engine.propose_action(
        "create_schedule_plan",
        {
            "goal_title": "Python Interview Prep",
            "tasks_to_schedule": "Review Python OOP\nPractice SQL Joins",
            "export_ics": True,
        },
    )
    assert not (gen_dir / "interview_schedule.md").exists()
    assert not (gen_dir / "interview_schedule.ics").exists()

    saved = engine.approve_and_save(proposal, user_approved=True)
    assert saved.saved_path is not None
    saved_md = Path(saved.saved_path)
    saved_ics = saved_md.with_suffix(".ics")
    assert saved_md.is_file()
    assert saved_ics.is_file()
    assert len(saved.companion_files) == 1

    # ToolRegistry verifier checks BOTH Markdown and companion .ics file!
    reg = get_tool_registry()
    ver = reg.verify_output(
        "create_schedule_plan",
        saved_md,
        saved.content_markdown,
        saved.input_payload,
    )
    assert ver.verified is True
    assert any(c.name == "ics_calendar_verified" and c.passed for c in ver.checks)

    # Deleting .ics breaks verification honestly
    saved_ics.unlink()
    ver_missing = reg.verify_output(
        "create_schedule_plan",
        saved_md,
        saved.content_markdown,
        saved.input_payload,
    )
    assert ver_missing.verified is False


def test_interview_package_and_document_verifiers(tmp_path):
    reg = get_tool_registry()
    pkg_file = tmp_path / "pkg.md"
    pkg_good = (
        "# Python Backend Engineer Interview Preparation Package\n\n"
        "## Time-Boxed Preparation Schedule\n"
        "| Time | Focus |\n| --- | --- |\n| Hour 1 | Python & SQL |\n\n"
        "## Technical Questions\n"
        "1. What is a Python generator?\nStrong answer guidance: yield, lazy memory.\n"
        "2. How do SQL composite indexes work?\nStrong answer guidance: leftmost prefix.\n\n"
        "## HR & Behavioral Questions\n"
        "3. Tell me about a conflict you resolved?\nUse STAR method.\n"
        "4. What is your biggest strength in debugging?\nStrong answer covers evidence.\n\n"
        "## First 15-Minute Practice Drill\nAnswer questions 1 and 3 aloud right now.\n"
    )
    pkg_file.write_text(pkg_good, encoding="utf-8")
    assert reg.verify_output(
        "build_interview_package", pkg_file, pkg_good, {"target_role": "Python Backend Engineer", "question_count": 6}
    ).verified is True

    pkg_bad = "# Notes\n\nJust some generic short interview text with no schedule or HR section at all here today.\n"
    assert reg.verify_output(
        "build_interview_package", pkg_file, pkg_bad, {"target_role": "Python Backend Engineer", "question_count": 6}
    ).verified is False

    doc_file = tmp_path / "notes.md"
    doc_good = "# DBMS Revision Notes\n\n## Key Points\n- Normalization (1NF, 2NF, 3NF)\n- ACID transactions\n- [ ] Complete 3 SQL exercises\n"
    doc_file.write_text(doc_good, encoding="utf-8")
    assert reg.verify_output(
        "create_document", doc_file, doc_good, {"title": "DBMS Revision Notes", "objective": "Exam review"}
    ).verified is True


def test_checklist_executor_enforces_dependencies_and_persists(tmp_path):
    db = Database(db_path=tmp_path / "chk.db")
    history = HistoryService(db=db)
    orch = AgentOrchestratorService(history_service=history)
    executor = ChecklistExecutorService(history_service=history)

    contract = orch.build_outcome_contract(
        task_title="Ship portfolio",
        original_instruction="Finish portfolio site and deploy.",
        user_checklist_steps=["Draft bio"],
    )
    # Add dependent user item
    items = list(contract.checklist_items) + [
        ChecklistItem(item_id="user_2", title="Deploy site", actor_type="user", depends_on=["user_1"]),
    ]
    contract = contract.model_copy(update={"checklist_items": items})
    history.save_task_contract(contract)

    prog0 = executor.get_progress(contract)
    assert prog0.ready_item_ids == ["user_1"]
    assert prog0.unfinished_dependencies == {"user_2": ["user_1"]}

    # Completing user_2 before user_1 must be rejected!
    with pytest.raises(WorkspaceToolError):
        executor.mark_complete(contract, "user_2", evidence="tried early")

    # Mark user_1 complete -> user_2 unlocks!
    contract = executor.mark_complete(contract, "user_1", evidence="Wrote 120-word bio")
    prog1 = executor.get_progress(contract)
    assert prog1.percent == 50
    assert prog1.ready_item_ids == ["user_2"]

    # Block user_2 with reason
    contract = executor.mark_blocked(contract, "user_2", reason="Waiting on custom domain DNS")
    assert executor.get_progress(contract).blocked_ids == ["user_2"]

    # Reload from DB -> status & evidence persisted
    loaded = history.get_task_contract(contract.contract_id)
    assert loaded is not None
    assert loaded["checklist_items"][0]["evidence"] == "Wrote 120-word bio"
    assert loaded["checklist_items"][1]["status"] == "blocked"


def test_project_completion_assistant_safety_and_verification(tmp_path):
    ws = tmp_path / "my_project"
    ws.mkdir()
    (ws / "main.py").write_text("print('hi')\n", encoding="utf-8")
    (ws / ".env").write_text("SECRET=should_not_touch\n", encoding="utf-8")

    assistant = ProjectCompletionAssistant()
    # Forbidden system path must fail
    with pytest.raises(WorkspaceToolError):
        validate_authorized_workspace("/etc")

    # Out-of-root escape must fail
    with pytest.raises(WorkspaceToolError):
        validate_authorized_workspace(tmp_path.parent, allowed_root=tmp_path)

    report = assistant.inspect_project(ws, allowed_root=tmp_path)
    missing_names = [m["deliverable"] for m in report.missing_deliverables]
    assert "README.md" in missing_names
    assert ".gitignore" in missing_names
    assert report.has_tests_dir is False

    # Refuse sensitive file write
    with pytest.raises(WorkspaceToolError):
        assistant.preview_file_write(ws, ".env", "KEY=1", allowed_root=tmp_path)

    # Preview & approval-gated write
    draft = assistant.preview_file_write(ws, "README.md", "# My Project\n\nSetup: `python main.py`.\n", allowed_root=tmp_path)
    assert draft.exists_already is False
    with pytest.raises(WorkspaceToolError):
        assistant.apply_file_write(draft, user_approved=False, allowed_root=tmp_path)

    rec = assistant.apply_file_write(draft, user_approved=True, allowed_root=tmp_path)
    assert rec.status == "verified_completed"
    assert rec.verification_status == "passed"
    assert (ws / "README.md").is_file()

    # Silent overwrite refused without allow_overwrite=True
    draft2 = assistant.preview_file_write(ws, "README.md", "# Overwritten\n", allowed_root=tmp_path)
    with pytest.raises(WorkspaceToolError):
        assistant.apply_file_write(draft2, user_approved=True, allow_overwrite=False, allowed_root=tmp_path)


def test_file_organizer_preview_no_overwrite_and_verification(tmp_path):
    ws = tmp_path / "downloads"
    ws.mkdir()
    (ws / "notes.pdf").write_text("pdf-bytes", encoding="utf-8")
    (ws / "photo.png").write_text("png-bytes", encoding="utf-8")
    (ws / ".env").write_text("SAFE=1", encoding="utf-8")
    # Pre-existing collision file
    docs_dir = ws / "Documents"
    docs_dir.mkdir()
    (docs_dir / "notes.pdf").write_text("existing-original", encoding="utf-8")

    organizer = FileOrganizerService()
    plan = organizer.preview_organization(ws, allowed_root=tmp_path)
    # Preview must NOT mutate disk
    assert (ws / "notes.pdf").is_file()
    assert len(plan.moves) == 2
    assert any(".env" in s for s in plan.skipped_files)

    # Must reject unapproved move
    with pytest.raises(WorkspaceToolError):
        organizer.apply_organization(plan, user_approved=False, allowed_root=tmp_path)

    rec = organizer.apply_organization(plan, user_approved=True, allowed_root=tmp_path)
    assert rec.status == "verified_completed"
    assert rec.verification_status == "passed"
    # Collision avoided (original untouched, moved file renamed to notes_2.pdf!)
    assert (docs_dir / "notes.pdf").read_text(encoding="utf-8") == "existing-original"
    assert (docs_dir / "notes_2.pdf").is_file()
    assert (ws / "Images" / "photo.png").is_file()
    assert (ws / ".env").is_file()  # Protected dotfile never touched!


def test_recommend_action_heuristic_new_tools():
    assert recommend_action_for_task("I have an interview tomorrow and haven't started") == "build_interview_package"
    assert recommend_action_for_task("Create a time-blocked schedule for this week") == "create_schedule_plan"
    assert recommend_action_for_task("Write a meeting summary from these bullets") == "create_document"

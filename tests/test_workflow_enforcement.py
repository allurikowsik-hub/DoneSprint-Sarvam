"""Milestone 22: Automated test suite for strict sequential workflow enforcement."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.state import (
    apply_pending_navigation,
    enforce_page_access,
    hydrate_workflow_on_start,
    init_session_state,
    navigate_to,
    reset_user_session_state,
)
from database.db import Database
from services.action_engine import ActionEngineService
from services.agent_orchestrator import AgentOrchestratorService
from services.document_service import DocumentService
from services.history_service import HistoryService
from services.models import TaskAnalysisResult
from services.speech_service import SpeechService
from services.workflow_manager import (
    WorkflowGateError,
    WorkflowManager,
    WorkflowValidationError,
)


class _FakeWorkflowAI:
    """Zero-credit deterministic stub for Sarvam-105B during workflow tests."""

    def chat_json(self, messages, schema, feature="", **kwargs):
        if feature == "agent_plan":
            return schema.model_validate(
                {
                    "summary": "Generate Python interview sheet and study plan.",
                    "steps": [
                        {
                            "step_id": "step_1",
                            "title": "Generate interview questions",
                            "tool_name": "generate_interview_questions",
                            "rationale": "Provide structured technical and HR practice questions.",
                            "arguments": {
                                "role_or_topic": "Python Backend",
                                "experience_level": "Intermediate",
                                "question_count": 5,
                                "focus_areas": "FastAPI, SQL, async",
                            },
                            "depends_on": [],
                        }
                    ],
                }
            )
        return schema.model_validate(
            {
                "title": "Python Backend Interview Questions",
                "explanation": "Interview prep sheet with answer hints and practice drills.",
                "suggested_filename": "python_backend_questions.md",
                "content_markdown": (
                    "# Python Backend Interview Questions\n\n"
                    "## 1. How do FastAPI dependencies work?\n"
                    "**Strong answer covers:** `Depends` injection and clean resource lifecycles.\n\n"
                    "## 2. How do you avoid N+1 SQL queries?\n"
                    "**Strong answer covers:** Eager joins, batching, and EXPLAIN analysis.\n\n"
                    "## 3. When should you use asyncio vs threads?\n"
                    "**Strong answer covers:** I/O-bound concurrency vs CPU-bound workloads.\n"
                ),
            }
        )


def _sample_analysis() -> TaskAnalysisResult:
    return TaskAnalysisResult(
        task_summary="Prepare for Python backend interview",
        complexity="medium",
        detected_blocker="Overwhelming task",
        blocker_explanation="Interview topics feel scattered without a structured question sheet.",
        confidence_level=0.85,
        confidence_label="high",
        recommended_intervention="Start by reviewing 5 core backend questions.",
        missing_information=["Target seniority"],
        action_steps=["Generate core Q&A sheet", "Practice 3 answers aloud"],
        first_action="Answer Question 1 out loud in 60 seconds.",
        estimated_time="45 minutes",
        success_criteria="Verified question sheet saved and 1 sprint completed.",
        suggested_action_tool="generate_interview_questions",
    )


def _setup_env(tmp_path: Path, monkeypatch, user_id: str = "wf-user-1"):
    db_file = tmp_path / "wf.db"
    db = Database(db_path=db_file, user_id=user_id)
    db.init_schema()
    monkeypatch.setattr("app.state.get_db", lambda: db)
    monkeypatch.setattr("services.workflow_manager.get_db", lambda: db)
    monkeypatch.setattr("services.history_service.get_db", lambda: db)
    monkeypatch.setattr("services.action_engine.get_db", lambda: db)

    ai = _FakeWorkflowAI()
    eng = ActionEngineService(ai_client=ai, db=db, output_dir=tmp_path / "generated")
    hist = HistoryService(db=db)
    orch = AgentOrchestratorService(action_engine=eng, ai_client=ai, history_service=hist)
    wf = WorkflowManager(db=db)

    monkeypatch.setattr(st, "session_state", {})
    st.session_state["auth_user_id"] = user_id
    st.session_state["auth_session"] = {"user_id": user_id, "email": f"{user_id}@example.com", "provider": "local_dev"}
    init_session_state()
    return db, eng, hist, orch, wf


def test_01_new_user_cannot_open_task_analysis_without_submitting_task(tmp_path, monkeypatch):
    _, _, _, _, wf = _setup_env(tmp_path, monkeypatch)
    dec = wf.validate_navigation("Task Analysis")
    assert dec.allowed is False
    assert "submit your task first" in dec.reason.lower()
    assert dec.redirect_page == "Overview"

    nav_dec = navigate_to("Task Analysis")
    assert nav_dec.allowed is False
    assert st.session_state["pending_nav_page"] == "Overview"
    assert enforce_page_access("Task Analysis") is False


def test_02_cannot_open_action_center_without_confirming_task_analysis(tmp_path, monkeypatch):
    _, _, _, _, wf = _setup_env(tmp_path, monkeypatch)
    wf.submit_task("Prepare for Python backend interview")
    wf.record_analysis(_sample_analysis(), analysis_id=1)

    # Analyzed but NOT confirmed -> Stage 3 Action Center stays locked
    assert wf.validate_navigation("task_analysis").allowed is True
    ac_dec = wf.validate_navigation("AI Action Center")
    assert ac_dec.allowed is False
    assert "confirm task analysis" in ac_dec.reason.lower()
    assert enforce_page_access("AI Action Center") is False

    # Explicit confirmation unlocks Stage 3
    wf.confirm_analysis()
    assert wf.validate_navigation("AI Action Center").allowed is True
    assert enforce_page_access("AI Action Center") is True


def test_03_cannot_execute_action_without_required_approval(tmp_path, monkeypatch):
    _, _, _, orch, wf = _setup_env(tmp_path, monkeypatch)
    wf.submit_task("Prepare for Python backend interview")
    wf.record_analysis(_sample_analysis(), analysis_id=1)
    wf.confirm_analysis()

    plan = orch.create_plan("Prepare for Python backend interview")
    wf.attach_plan(plan)

    # Approval is required before execution stage opens
    exec_dec = wf.validate_navigation("execution")
    assert exec_dec.allowed is False
    assert "approval" in exec_dec.reason.lower()

    # Orchestrator also refuses to execute any unapproved step
    ran = orch.execute_approved_steps(plan)
    assert ran.steps[0].status == "proposed"
    assert ran.steps[0].saved_path is None

    # Approve step -> now execution opens and succeeds
    plan = orch.approve_step(plan, "step_1")
    wf.sync_plan_state(plan)
    assert wf.validate_navigation("execution").allowed is True

    executed = orch.execute_approved_steps(plan)
    wf.sync_plan_state(executed)
    assert executed.steps[0].status == "verified"
    assert wf.validate_navigation("focus_sprint").allowed is True


def test_04_direct_navigation_to_locked_page_is_rejected(tmp_path, monkeypatch):
    _setup_env(tmp_path, monkeypatch)

    # Simulate bypassing sidebar by mutating current_page directly in session_state
    st.session_state["current_page"] = "Focus Sprint"
    dec = apply_pending_navigation()
    assert dec.allowed is False
    assert st.session_state["current_page"] == "Overview"
    assert st.session_state["sidebar_nav_radio"] == "Overview"
    assert "submit your task" in st.session_state["workflow_block_notice"].lower()

    st.session_state["current_page"] = "Sprint History"
    dec_hist = apply_pending_navigation()
    assert dec_hist.allowed is False
    assert st.session_state["current_page"] == "Overview"


def test_05_sidebar_navigation_respects_workflow_state(tmp_path, monkeypatch):
    from services.auth_service import AuthSession, set_active_auth_context

    db_file = tmp_path / "app_nav.db"
    monkeypatch.setenv("DONESPRINT_DB_PATH", str(db_file))
    monkeypatch.setenv("DONESPRINT_ALLOW_LOCAL_DEV", "true")
    sess = AuthSession(user_id="local-dev-user", email="local@dev", provider="local_dev")
    set_active_auth_context(sess.user_id)

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.session_state["auth_session"] = sess.model_dump()
    at.session_state["auth_user_id"] = sess.user_id
    at.run(timeout=20)
    assert not at.exception

    # Sidebar must lock stages 2..7 initially
    sb_btns = {b.key: b for b in at.sidebar.button if b.key}
    assert sb_btns["sb_wf_task_intake"].disabled is False
    assert sb_btns["sb_wf_task_analysis"].disabled is True
    assert sb_btns["sb_wf_action_center"].disabled is True
    assert sb_btns["sb_wf_approval"].disabled is True
    assert sb_btns["sb_wf_execution"].disabled is True
    assert sb_btns["sb_wf_focus_sprint"].disabled is True
    assert sb_btns["sb_wf_history"].disabled is True

    # Submit task in workflow manager cleanly, rerun AppTest -> Task Analysis unlocks while AI Action Center remains locked
    db = Database(db_path=db_file, user_id="local-dev-user")
    wf = WorkflowManager(db=db)
    wf.submit_task("Prepare for Python backend interview")
    at.run(timeout=20)
    sb_btns2 = {b.key: b for b in at.sidebar.button if b.key}
    assert sb_btns2["sb_wf_task_analysis"].disabled is False
    assert sb_btns2["sb_wf_action_center"].disabled is True

    # Clicking unlocked Task Analysis button in sidebar navigates cleanly
    sb_btns2["sb_wf_task_analysis"].click().run(timeout=20)
    assert at.session_state["current_page"] == "Task Analysis"


def test_06_voice_input_cannot_bypass_task_analysis(tmp_path, monkeypatch):
    from services.sarvam_client import SarvamClientService

    db, _, _, _, wf = _setup_env(tmp_path, monkeypatch)

    class _FakeSpeechEndpoint:
        def transcribe(self, **kwargs):
            return SimpleNamespace(
                transcript="Finish my Python backend interview prep",
                language_code="en-IN",
                language_probability=0.98,
                request_id="req_1",
            )

    class _FakeSTTSDK:
        def __init__(self):
            self.speech_to_text = _FakeSpeechEndpoint()

    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 16000)

    stt = SpeechService(ai_client=SarvamClientService(api_key="test", db=db, sdk_client=_FakeSTTSDK()), db=db)
    res = stt.transcribe_audio_bytes(buf.getvalue(), filename="voice.wav", mode="codemix", language_code="en-IN")

    # Voice submit only enters Stage 1/2 (Task Analysis unconfirmed)
    wf.submit_task(res.transcript, intake_source="voice")
    assert wf.validate_navigation("task_analysis").allowed is True
    assert wf.validate_navigation("AI Action Center").allowed is False
    assert wf.validate_navigation("Focus Sprint").allowed is False


def test_07_document_upload_cannot_bypass_task_analysis(tmp_path, monkeypatch):
    db, _, _, _, wf = _setup_env(tmp_path, monkeypatch)

    doc_svc = DocumentService(db=db)
    upload_id = db.insert_row(
        "document_uploads",
        {
            "filename": "assignment.pdf",
            "safe_stored_path": str(tmp_path / "docs" / "assignment.pdf"),
            "mime_type": "application/pdf",
            "file_size_bytes": 120,
            "sha256_hash": "abc123",
            "operation": "parse",
            "language_code": "en-IN",
            "content_type": "printed",
            "model": "sarvam-vision-v1",
            "job_id": "job_1",
            "status": "completed",
            "created_at": "2026-12-27T00:00:00+00:00",
            "updated_at": "2026-12-27T00:00:00+00:00",
        },
    )
    ext_id = db.insert_row(
        "document_extractions",
        {
            "upload_id": upload_id,
            "job_id": "job_1",
            "extraction_type": "parse",
            "output_format": "md",
            "extracted_text": "# Operating Systems Assignment\nWrite a process scheduler.",
            "structured_json": "{}",
            "page_count": 1,
            "status": "completed",
            "latency_ms": 120,
            "source_reference": "doc:job_1:assignment.pdf",
            "confirmed_by_user": 0,
            "created_at": "2026-12-27T00:00:00+00:00",
        },
    )
    doc_svc.mark_extraction_confirmed(ext_id)
    wf.submit_task(
        "Complete Operating Systems scheduler assignment",
        intake_source="document",
        source_reference="doc:job_1:assignment.pdf",
    )

    # Confirming extracted document still requires Stage 2 Task Analysis confirmation!
    assert wf.validate_navigation("task_analysis").allowed is True
    assert wf.validate_navigation("AI Action Center").allowed is False
    assert wf.validate_navigation("Focus Sprint").allowed is False


def test_08_user_can_return_to_completed_earlier_stages(tmp_path, monkeypatch):
    _, _, _, orch, wf = _setup_env(tmp_path, monkeypatch)
    wf.submit_task("Prepare for Python backend interview")
    wf.record_analysis(_sample_analysis(), analysis_id=1)
    wf.confirm_analysis()
    plan = orch.create_plan("Prepare for Python backend interview")
    wf.attach_plan(plan)
    plan = orch.approve_step(plan, "step_1")
    wf.sync_plan_state(plan)
    plan = orch.execute_approved_steps(plan)
    wf.sync_plan_state(plan)

    # At Stage 6 (Focus Sprint), returning to Stages 1..5 is allowed and preserves progress
    for earlier in ("task_intake", "task_analysis", "action_center", "approval", "execution", "focus_sprint", "history"):
        assert wf.validate_navigation(earlier).allowed is True
    assert wf.get_active_task().execution_completed is True


def test_09_editing_task_invalidates_analysis_and_plan(tmp_path, monkeypatch):
    _, _, _, orch, wf = _setup_env(tmp_path, monkeypatch)
    wf.submit_task("Prepare for Python backend interview")
    wf.record_analysis(_sample_analysis(), analysis_id=1)
    wf.confirm_analysis()
    plan = orch.create_plan("Prepare for Python backend interview")
    wf.attach_plan(plan)
    assert wf.validate_navigation("approval").allowed is True

    # Edit task text -> invalidates Stage 2 confirmation & Stage 3/4 plan
    edited = wf.submit_task("Prepare for React Frontend system design interview")
    assert edited.analysis_confirmed is False
    assert edited.analysis_summary is None
    assert edited.plan_exists is False
    assert edited.plan_id is None
    assert edited.current_stage == "task_analysis"
    assert wf.validate_navigation("AI Action Center").allowed is False


def test_10_editing_analysis_invalidates_dependent_plan(tmp_path, monkeypatch):
    _, _, _, orch, wf = _setup_env(tmp_path, monkeypatch)
    wf.submit_task("Prepare for Python backend interview")
    wf.record_analysis(_sample_analysis(), analysis_id=1)
    wf.confirm_analysis()
    plan = orch.create_plan("Prepare for Python backend interview")
    wf.attach_plan(plan)
    assert wf.validate_navigation("approval").allowed is True

    # Edit analysis details -> plan becomes stale and Stage 2 needs re-confirmation
    edited = wf.edit_analysis({"first_action": "Review SQL query plans before coding."})
    assert edited.analysis_confirmed is False
    assert edited.plan_exists is False
    assert edited.plan_id is None
    assert wf.validate_navigation("AI Action Center").allowed is False
    assert wf.validate_navigation("approval").allowed is False


def test_11_changing_approved_action_inputs_requires_new_approval(tmp_path, monkeypatch):
    _, _, _, orch, wf = _setup_env(tmp_path, monkeypatch)
    wf.submit_task("Prepare for Python backend interview")
    wf.record_analysis(_sample_analysis(), analysis_id=1)
    wf.confirm_analysis()
    plan = orch.create_plan("Prepare for Python backend interview")
    wf.attach_plan(plan)

    plan = orch.approve_step(plan, "step_1")
    wf.sync_plan_state(plan)
    assert wf.validate_navigation("execution").allowed is True

    # Change arguments of approved step -> revokes approval and blocks Execution!
    updated_args = dict(plan.steps[0].arguments)
    updated_args["question_count"] = 12
    updated_plan, state = wf.invalidate_step_approval_on_edit(orch, plan, "step_1", updated_args)
    assert updated_plan.steps[0].status == "proposed"
    assert state.approvals_complete is False
    assert wf.validate_navigation("execution").allowed is False


def test_12_browser_refresh_preserves_valid_progress(tmp_path, monkeypatch):
    db, eng, hist, orch, wf = _setup_env(tmp_path, monkeypatch)
    wf.submit_task("Prepare for Python backend interview")
    wf.record_analysis(_sample_analysis(), analysis_id=7)
    wf.confirm_analysis()
    plan = orch.create_plan("Prepare for Python backend interview")
    wf.attach_plan(plan)
    plan = orch.approve_step(plan, "step_1")
    wf.sync_plan_state(plan)

    # Simulate browser refresh: clear st.session_state, keep auth_user_id, re-run init + hydrate
    reset_user_session_state(preserve_auth=True)
    st.session_state["auth_user_id"] = "wf-user-1"
    init_session_state()
    hydrate_workflow_on_start()

    restored = WorkflowManager(db=db).get_active_task(reconcile=True)
    assert restored is not None
    assert restored.analysis_confirmed is True
    assert restored.plan_exists is True
    assert restored.approvals_complete is True
    assert restored.current_stage == "execution"
    assert st.session_state["current_page"] == "AI Action Center"
    assert st.session_state["action_center_subtab"] == "execution"


def test_13_incomplete_task_can_be_resumed(tmp_path, monkeypatch):
    db, _, _, orch, wf = _setup_env(tmp_path, monkeypatch)
    t1 = wf.submit_task("Prepare for Python backend interview")
    wf.record_analysis(_sample_analysis(), analysis_id=1)
    wf.confirm_analysis()
    plan = orch.create_plan("Prepare for Python backend interview")
    wf.attach_plan(plan)

    # Switch away to a brand new task at Stage 1
    wf.start_new_task()
    t2 = wf.submit_task("Write portfolio README", force_new=True)
    assert wf.get_active_task().task_id == t2.task_id
    assert len(wf.list_incomplete_tasks()) == 2

    # Resume Task 1 -> jumps straight back to its reconciled stage ('approval'), NOT locked Stage 6
    resumed = wf.resume_task(t1.task_id)
    assert resumed.task_id == t1.task_id
    assert resumed.current_stage == "approval"
    assert wf.validate_navigation("approval").allowed is True
    assert wf.validate_navigation("focus_sprint").allowed is False


def test_14_user_a_cannot_access_user_b_workflow_state(tmp_path, monkeypatch):
    from services.auth_service import clear_active_auth_context

    db_file = tmp_path / "tenant_wf.db"
    db_a = Database(db_path=db_file, user_id="user-alpha")
    db_b = Database(db_path=db_file, user_id="user-beta")
    db_anon = Database(db_path=db_file, user_id=None)

    wf_a = WorkflowManager(db=db_a)
    wf_b = WorkflowManager(db=db_b)
    wf_anon = WorkflowManager(db=db_anon)

    task_a = wf_a.submit_task("Confidential alpha roadmap task")
    wf_a.record_analysis(_sample_analysis(), analysis_id=1)
    wf_a.confirm_analysis()

    assert wf_b.get_active_task() is None
    assert wf_b.list_tasks() == []
    with pytest.raises(WorkflowValidationError):
        wf_b.resume_task(task_a.task_id)

    clear_active_auth_context()
    assert wf_anon.get_active_task() is None
    with pytest.raises(PermissionError):
        wf_anon.submit_task("Anonymous probe task")


def test_15_completed_task_not_falsely_reopened_or_marked_complete_from_stale_state(tmp_path, monkeypatch):
    db, _, hist, orch, wf = _setup_env(tmp_path, monkeypatch)
    wf.submit_task("Prepare for Python backend interview")
    wf.record_analysis(_sample_analysis(), analysis_id=1)
    wf.confirm_analysis()

    # Cannot mark task complete before execution finishes
    with pytest.raises(WorkflowGateError):
        wf.mark_task_completed()

    plan = orch.create_plan("Prepare for Python backend interview")
    wf.attach_plan(plan)
    plan = orch.approve_step(plan, "step_1")
    wf.sync_plan_state(plan)
    executed = orch.execute_approved_steps(plan)
    wf.sync_plan_state(executed)

    completed = wf.mark_task_completed()
    assert completed.workflow_completed is True

    # Starting a new task creates a fresh task rather than reopening the completed one
    t2 = wf.submit_task("Organize study notes for DBMS exam")
    assert t2.task_id != completed.task_id
    assert t2.workflow_completed is False
    assert t2.analysis_confirmed is False
    assert t2.execution_completed is False
    # Task 1 remains untouched & completed in history
    assert wf.resume_task(completed.task_id).workflow_completed is True

    # If persisted plan is deleted from DB, reconciliation revokes stale completion!
    hist.delete_agent_plan(plan.plan_id)
    reconciled = wf.resume_task(completed.task_id)
    assert reconciled.plan_exists is False
    assert reconciled.execution_completed is False
    assert reconciled.workflow_completed is False
    assert reconciled.current_stage == "action_center"

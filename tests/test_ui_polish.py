"""Milestone 23 automated tests: Modern Inline Composer, UI Technical Detail Abstraction & Preserved Workflow."""

from __future__ import annotations

import io
import logging
import wave
from pathlib import Path
from types import SimpleNamespace

import streamlit as st
from streamlit.testing.v1 import AppTest

from app.composer_ui import (
    clear_composer_attachment,
    process_composer_document,
    transcribe_composer_audio,
)
from app.presenters import (
    format_readable_extraction_summary,
    friendly_deliverable_title,
    friendly_file_type,
    friendly_route_label,
    friendly_status,
    friendly_tool_button,
    friendly_tool_title,
    sanitize_error_for_user,
)
from database.db import Database
from services.action_engine import ActionEngineService
from services.agent_orchestrator import AgentOrchestratorService
from services.auth_service import AuthSession, set_active_auth_context
from services.document_service import DocumentService
from services.models import ActionProposal, TaskAnalysisResult
from services.sarvam_client import SarvamClientService
from services.speech_service import SpeechService
from services.workflow_manager import WorkflowManager


def _make_wav_bytes(duration_sec: float = 1.0, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(sample_rate * duration_sec)
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


def _setup_isolated_env(tmp_path: Path, monkeypatch, *, user_id: str = "ui_polish_user") -> tuple[Database, AuthSession]:
    db_file = tmp_path / "donesprint_m23.db"
    gen_dir = tmp_path / "generated"
    monkeypatch.setenv("DONESPRINT_DB_PATH", str(db_file))
    monkeypatch.setenv("DONESPRINT_GENERATED_DIR", str(gen_dir))
    monkeypatch.setenv("DONESPRINT_ALLOW_LOCAL_DEV", "true")
    monkeypatch.setenv("SARVAM_API_KEY", "test-key-not-real")
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)

    import database.db as db_mod
    import services.sarvam_client as sc_mod

    db_mod._db_singleton = None
    if hasattr(sc_mod, "_client_singleton"):
        sc_mod._client_singleton = None

    sess = AuthSession(user_id=user_id, email=f"{user_id}@donesprint.dev", provider="local_dev")
    set_active_auth_context(sess.user_id)
    db = Database(db_file)
    db.init_schema()
    return db, sess


class _FakeSTTClient:
    class _Speech:
        @staticmethod
        def transcribe(**_kwargs):
            return SimpleNamespace(
                transcript="Finish my database assignment tonight",
                language_code="en-IN",
                language_probability=0.98,
                request_id="req_test_1",
            )

    speech_to_text = _Speech()


class _FakeDocService(DocumentService):
    def __init__(self, db: Database) -> None:
        super().__init__(db=db)

    def submit_parse_job(self, file_bytes: bytes = b"", filename: str = "assignment_brief.pdf", **_kwargs) -> str:
        self._last_filename = Path(filename).name
        return "job_mock_123"

    def poll_until_terminal(self, job_id: str, **_kwargs) -> dict:
        return {"job_id": job_id, "job_state": "completed"}

    def fetch_and_save_result(self, job_id: str, output_format: str = "md", **_kwargs) -> dict:
        fname = getattr(self, "_last_filename", "assignment_brief.pdf")
        return {
            "extraction_id": 42,
            "job_id": job_id,
            "filename": fname,
            "extraction_type": "parse",
            "output_format": output_format,
            "status": "completed",
            "summary": "Build a clean REST API with three CRUD endpoints and unit tests.",
            "extracted_text": "# Assignment\n1. Create FastAPI endpoints\n2. Add SQLite/Postgres tests",
            "structured_data": {
                "course": "CS-302",
                "deadline": "Friday 5 PM",
                "deliverables": ["API routes", "Unit tests"],
            },
            "source_reference": f"doc:{job_id}:{fname}",
        }

    def analyze_document_for_execution(self, ext_data: dict):
        return SimpleNamespace(
            model_dump=lambda: {
                "document_type": "assignment",
                "title": "REST API Assignment",
                "plain_summary": "Implement 3 CRUD endpoints and write automated tests by Friday.",
                "key_requirements": ["Create FastAPI routes", "Write unit tests"],
                "likely_blocker": "Overwhelming task",
                "estimated_total_time": "2 hours",
                "first_action": "Write the API route list in 2 minutes.",
                "suggested_agent_goal": "Prepare my REST API assignment implementation plan and checklist",
            },
            suggested_agent_goal="Prepare my REST API assignment implementation plan and checklist",
            suggested_task_prompt="Prepare my REST API assignment implementation plan and checklist",
        )


def test_presenter_mappings_and_error_sanitization(caplog):
    assert friendly_tool_button("build_interview_package") == "Create my interview preparation pack"
    assert friendly_tool_button("audit_project_workspace") == "Review my project"
    assert friendly_tool_button("create_schedule_plan") == "Create my schedule"
    assert friendly_tool_title("organize_workspace_files") == "Workspace Organization Plan"
    assert friendly_file_type("schedule.ics") == "Calendar Schedule"
    assert friendly_file_type("notes.md") == "Formatted Document"

    assert friendly_status("WAITING_FOR_APPROVAL")[0] == "Needs your approval"
    assert friendly_status("EXECUTING")[0] == "Working on it"
    assert friendly_status("VERIFYING")[0] == "Checking the result"
    assert friendly_status("PARTIALLY_COMPLETED")[0] == "Partially completed"
    assert friendly_status("VERIFIED_COMPLETED")[0] == "Successfully completed"
    assert friendly_status("USER_ACTION_REQUIRED")[0] == "Your attention is needed"
    assert friendly_status("FAILED")[0] == "Something went wrong"
    assert friendly_status("ANALYZING")[0] == "Understanding your task"
    assert friendly_status("PLANNED")[0] == "Your action plan is ready"

    lbl, _, _ = friendly_route_label("FULLY_EXECUTABLE")
    assert "UNAVAILABLE" not in lbl and "FULLY_" not in lbl

    with caplog.at_level(logging.WARNING, logger="donesprint.ui"):
        msg1 = sanitize_error_for_user("HTTP 401 AuthenticationError at services/sarvam_client.py")
        msg2 = sanitize_error_for_user("FileNotFoundError: /tmp/output/secret_file.md")
        msg3 = sanitize_error_for_user("NotAllowedError: microphone permission denied", context="voice")

    for safe_msg in (msg1, msg2, msg3):
        assert "HTTP 401" not in safe_msg
        assert "AuthenticationError" not in safe_msg
        assert "services/" not in safe_msg
        assert "/tmp/" not in safe_msg
        assert "FileNotFoundError" not in safe_msg

    assert "Settings" in msg1
    assert "generated file" in msg2.lower()
    assert "microphone permission" in msg3.lower()
    assert "AuthenticationError" in caplog.text
    assert "/tmp/output/secret_file.md" in caplog.text


def test_app_composer_has_no_dropdowns_or_expanders_and_hides_technical_details(tmp_path, monkeypatch):
    _, sess = _setup_isolated_env(tmp_path, monkeypatch)
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.session_state["auth_session"] = sess.model_dump()
    at.session_state["auth_user_id"] = sess.user_id
    at.run(timeout=20)
    assert not at.exception

    # Scenario 8 & 9: No microphone or document dropdown selectboxes or legacy toggles remain
    sb_keys = {sb.key for sb in at.selectbox}
    assert "voice_mode_select" not in sb_keys
    assert "voice_lang_select" not in sb_keys
    assert "doc_ai_op" not in sb_keys
    assert "doc_ai_fmt" not in sb_keys
    assert "doc_ai_lang" not in sb_keys
    assert "ov_show_voice_tog" not in {t.key for t in at.toggle}
    assert "ov_show_doc_tog" not in {t.key for t in at.toggle}

    # Check composer controls are directly present inside real rounded container
    btn_keys = {b.key for b in at.button}
    assert "ov_mic_btn" in btn_keys
    assert "ov_run_contract_btn" in btn_keys
    ta_keys = {t.key for t in at.text_area}
    assert "ov_workspace_task_input" in ta_keys
    assert any("ds-composer-marker" in m.value for m in at.markdown)

    # Scenario 10: Rendered ordinary UI does not leak model names, .env, DB paths, or internal filenames
    all_text = "\n".join(
        [m.value for m in at.markdown]
        + [c.value for c in at.caption]
        + [b.label for b in at.button]
    )
    for forbidden in (
        "sarvam-105b",
        "saaras:v4",
        "bulbul:v4",
        "mayura:v1",
        "sarvam-translate:v1",
        "embeddinggemma",
        "sarvam-prism",
        "SARVAM_API_KEY",
        ".env",
        "generated/",
        "SQLite",
    ):
        assert forbidden not in all_text, f"Technical detail leaked in ordinary UI: {forbidden}"


def test_auth_gate_hides_env_vars_and_sqlite(tmp_path, monkeypatch):
    _setup_isolated_env(tmp_path, monkeypatch)
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=20)
    assert not at.exception
    rendered = "\n".join(
        [e.value for e in at.error]
        + [c.value for c in at.caption]
        + [m.value for m in at.markdown]
        + [ex.label for ex in at.expander]
    )
    for forbidden in ("SUPABASE_URL", "SUPABASE_PUBLISHABLE_KEY", "DONESPRINT_ALLOW_LOCAL_DEV", "SQLite", ".env"):
        assert forbidden not in rendered, f"Technical detail leaked on auth gate: {forbidden}"


def test_mic_button_starts_and_stops_recording_and_preserves_workflow(tmp_path, monkeypatch):
    _, sess = _setup_isolated_env(tmp_path, monkeypatch)
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.session_state["auth_session"] = sess.model_dump()
    at.session_state["auth_user_id"] = sess.user_id
    at.run(timeout=20)
    assert not at.exception

    btns = {b.key: b for b in at.button}
    assert "Record" in btns["ov_mic_btn"].label or "Speak" in btns["ov_mic_btn"].label

    # Scenario 1: Clicking mic starts recording and displays live indicator
    btns["ov_mic_btn"].click().run(timeout=20)
    assert at.session_state["ov_recording"] is True
    md_text = "\n".join(m.value for m in at.markdown)
    assert "Voice recorder ready" in md_text

    # Clicking again stops recording cleanly
    btns2 = {b.key: b for b in at.button}
    assert "Cancel" in btns2["ov_mic_btn"].label
    btns2["ov_mic_btn"].click().run(timeout=20)
    assert at.session_state["ov_recording"] is False


def test_voice_transcription_editable_and_follows_task_intake(tmp_path, monkeypatch):
    db, _ = _setup_isolated_env(tmp_path, monkeypatch)
    fake_client = SarvamClientService(api_key="test-key", db=db, sdk_client=_FakeSTTClient())
    stt = SpeechService(ai_client=fake_client, db=db)

    fake_state: dict = {"ov_recording": True}
    monkeypatch.setattr(st, "session_state", fake_state)

    # Scenario 2: Transcribe valid WAV audio into composer text
    ok, text = transcribe_composer_audio(
        _make_wav_bytes(),
        filename="voice.wav",
        text_key="ov_workspace_task_input",
        key_prefix="ov",
        speech_service=stt,
    )
    assert ok is True, text
    assert text == "Finish my database assignment tonight"
    assert fake_state["ov_workspace_task_input"] == "Finish my database assignment tonight"
    assert fake_state["ov_recording"] is False
    assert fake_state["ov_intake_source"] == "voice"

    # Scenario 3: User can edit transcribed text before submitting to workflow
    edited = fake_state["ov_workspace_task_input"] + " focusing on SQL joins"
    fake_state["ov_workspace_task_input"] = edited

    # Scenario 7 & 13: Submitting follows Milestone 22 Task Intake -> Analysis cannot jump to Action Center
    wf = WorkflowManager(db=db)
    wf_task = wf.submit_task(edited, intake_source="voice")
    assert wf_task.current_stage == "task_analysis"
    assert wf.validate_navigation("action_center").allowed is False
    assert wf.validate_navigation("approval").allowed is False


def test_document_upload_preview_removal_and_workflow_gate(tmp_path, monkeypatch):
    db, _ = _setup_isolated_env(tmp_path, monkeypatch)
    doc_svc = _FakeDocService(db=db)

    fake_state: dict = {
        "ov_attachment": {
            "filename": "/tmp/fake_dir/assignment_brief.pdf",
            "size_bytes": 4096,
            "mime_type": "application/pdf",
            "bytes": b"%PDF-1.4 fake",
        }
    }
    monkeypatch.setattr(st, "session_state", fake_state)

    # Scenario 4 & 5: Processing document displays clean filename summary without exposing raw paths/job IDs
    ok, ext_data, msg = process_composer_document(
        b"%PDF-1.4 fake",
        filename="/tmp/fake_dir/assignment_brief.pdf",
        mime_type="application/pdf",
        key_prefix="ov",
        doc_service=doc_svc,
    )
    assert ok is True, msg
    assert ext_data is not None
    assert fake_state["doc_source_reference"] == "assignment_brief.pdf"
    assert fake_state["ov_doc_confirmed"] is False

    summary = format_readable_extraction_summary(ext_data)
    assert summary["filename"] == "assignment_brief.pdf"
    assert "doc:" not in str(summary)
    assert "/tmp/" not in str(summary)
    assert any(k == "Deadline" and "Friday 5 PM" in v for k, v in summary["key_fields"])

    # Scenario 6: User can remove attachment before submission
    clear_composer_attachment(key_prefix="ov")
    assert "ov_attachment" not in fake_state
    assert fake_state["doc_source_reference"] == ""
    assert fake_state["last_doc_extraction"] is None

    # Scenario 7 & 13: Confirmed document task still enters Task Intake -> Analysis (no bypass!)
    wf = WorkflowManager(db=db)
    wf_task = wf.submit_task(
        ext_data["suggested_task_prompt"],
        intake_source="document",
        source_reference="assignment_brief.pdf",
    )
    assert wf_task.current_stage == "task_analysis"
    assert wf.validate_navigation("action_center").allowed is False


def test_generated_deliverable_friendly_title_and_bytes_downloadable(tmp_path, monkeypatch):
    db, _ = _setup_isolated_env(tmp_path, monkeypatch)
    engine = ActionEngineService(db=db, output_dir=tmp_path / "generated")
    proposal = ActionProposal(
        proposal_id="prop_m23",
        action_type="generate_interview_questions",
        title="Python Interview Questions",
        explanation="Tailored interview prep",
        filename="python_interview_prep.md",
        content_markdown="# Python Interview Questions\n\n## Core Python\n1. Explain decorators.\n2. Explain generators.\n",
        input_payload={"role_or_topic": "Python Developer"},
        approved=False,
    )
    saved = engine.approve_and_save(proposal, user_approved=True)
    loaded = engine.read_user_artifact_bytes(
        record_id=saved.record_id,
        filename=saved.filename,
        saved_path=saved.saved_path,
    )
    assert loaded is not None
    raw_bytes, dl_name = loaded
    assert b"Explain decorators" in raw_bytes
    assert dl_name == saved.filename

    title = friendly_deliverable_title(dl_name, tool_name="generate_interview_questions")
    assert title == "Practice Interview Questions"
    assert "generated/" not in title


def test_settings_hides_technical_telemetry_unless_developer_diagnostics_enabled(tmp_path, monkeypatch):
    _, sess = _setup_isolated_env(tmp_path, monkeypatch)
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.session_state["auth_session"] = sess.model_dump()
    at.session_state["auth_user_id"] = sess.user_id
    at.run(timeout=20)
    assert not at.exception

    # Navigate to Settings via sidebar utility button
    sb_btns = {b.key: b for b in at.button}
    sb_btns["sb_util_Settings"].click().run(timeout=20)
    assert not at.exception

    # Developer Diagnostics is off by default: DB path, model dropdown, and API telemetry hidden
    default_md = "\n".join(m.value for m in at.markdown)
    assert "SARVAM_API_KEY" not in default_md
    assert "API Telemetry" not in default_md
    assert "donesprint_m23.db" not in default_md
    assert "show_dev_diagnostics" in {t.key for t in at.toggle}

    # Toggle Developer Diagnostics on -> diagnostic cards become accessible on Settings only
    togs = {t.key: t for t in at.toggle}
    togs["show_dev_diagnostics"].set_value(True).run(timeout=20)
    assert not at.exception
    dev_md = "\n".join(m.value for m in at.markdown)
    assert "API Telemetry (Developer)" in dev_md
    assert "Storage Diagnostics" in dev_md
    assert "donesprint_m23.db" in dev_md


def test_milestone22_workflow_gates_remain_strict_after_ui_polish(tmp_path, monkeypatch):
    db, _ = _setup_isolated_env(tmp_path, monkeypatch)
    wf = WorkflowManager(db=db)
    orch = AgentOrchestratorService(action_engine=ActionEngineService(db=db))
    assert orch is not None

    # Cannot enter analysis or action center before task submission
    assert wf.validate_navigation("task_analysis").allowed is False
    assert wf.validate_navigation("action_center").allowed is False

    wf.submit_task("Prepare for my Python backend interview tomorrow", intake_source="text")
    assert wf.validate_navigation("task_analysis").allowed is True
    assert wf.validate_navigation("action_center").allowed is False

    analysis = TaskAnalysisResult(
        task_summary="Prepare for Python backend interview",
        detected_blocker="Lack of clarity",
        blocker_explanation="Unsure which topics to review first.",
        confidence_level="high",
        recommended_intervention="Review core Python + REST questions.",
        action_steps=["Review 10 questions", "Practice 2 coding prompts", "Do 1 mock answer"],
        first_action="Read question 1 now.",
        estimated_time="45 minutes",
        success_criteria="Complete 10 questions with written notes.",
        suggested_action_tool="generate_interview_questions",
    )
    wf.record_analysis(analysis, analysis_id=1)
    assert wf.validate_navigation("action_center").allowed is False
    wf.confirm_analysis()
    assert wf.validate_navigation("action_center").allowed is True


def test_composer_voice_and_example_apply_without_widget_state_exception(tmp_path, monkeypatch):
    """Real AppTest lifecycle: text_area instantiates BEFORE audio_input and example buttons."""
    from types import SimpleNamespace
    from unittest.mock import patch

    import app.composer_ui as composer_mod
    from services.speech_service import SpeechService

    _, sess = _setup_isolated_env(tmp_path, monkeypatch)

    repo_root = Path(__file__).resolve().parent.parent

    # 1. Voice transcription applied cleanly across rerun with instantiated st.text_area
    at = AppTest.from_file(str(repo_root / "app.py"), default_timeout=20)
    at.session_state["auth_session"] = sess.model_dump()
    at.session_state["auth_user_id"] = sess.user_id
    at.session_state["current_page"] = "Overview"
    at.session_state["ov_recording"] = True

    fake_wav = _make_wav_bytes(1.0)
    fake_res = SimpleNamespace(transcript="Finish my Python backend assignment today")

    with (
        patch.object(composer_mod.st, "audio_input", return_value=fake_wav),
        patch.object(SpeechService, "transcribe_audio_bytes", return_value=fake_res),
    ):
        at.run()

    assert not at.exception
    assert not at.error
    assert at.session_state["ov_recording"] is False
    assert at.session_state["ov_voice_error"] == ""
    assert any(ta.value == "Finish my Python backend assignment today" for ta in at.text_area)

    # 2. Example chip click also stages text cleanly without StreamlitAPIException
    at2 = AppTest.from_file(str(repo_root / "app.py"), default_timeout=20)
    at2.session_state["auth_session"] = sess.model_dump()
    at2.session_state["auth_user_id"] = sess.user_id
    at2.session_state["current_page"] = "Overview"
    at2.run()
    ex_btn = next(b for b in at2.button if b.key == "ov_ex_0")
    ex_btn.click().run()
    assert not at2.exception
    assert not at2.error
    assert any(len(ta.value.strip()) > 10 for ta in at2.text_area)


def test_presenter_distinguishes_widget_exception_from_voice_error():
    msg = sanitize_error_for_user(
        Exception("StreamlitAPIException: st.session_state.ov_workspace_task_input cannot be modified after the widget with key ov_workspace_task_input is instantiated."),
        context="voice",
    )
    assert "speak clearly" not in msg.lower()
    assert "input field" in msg.lower()


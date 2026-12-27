"""Focused end-to-end tests for the DoneSprint microphone-to-transcription pipeline."""

from __future__ import annotations

import io
import logging
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

import app.composer_ui as composer_mod
from database.db import reset_db_caches_for_tests
from services.auth_service import AuthSession, set_active_auth_context
from services.sarvam_client import SarvamClientService, SarvamServiceError
from services.speech_service import SpeechService
from services.workflow_manager import WorkflowManager

REPO_ROOT = Path(__file__).resolve().parent.parent


def _wav_bytes(duration_sec: float = 1.0, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(duration_sec * sample_rate))
    return buf.getvalue()


class _UploadedAudioBlob(io.BytesIO):
    def __init__(self, data: bytes, name: str, mime: str) -> None:
        super().__init__(data)
        self.name = name
        self.type = mime


def _setup_env(tmp_path: Path, monkeypatch, user_id: str = "mic_user") -> AuthSession:
    db_file = tmp_path / "mic.db"
    gen_dir = tmp_path / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DONESPRINT_DB_PATH", str(db_file))
    monkeypatch.setenv("DONESPRINT_GENERATED_DIR", str(gen_dir))
    monkeypatch.setenv("DONESPRINT_ALLOW_LOCAL_DEV", "true")
    monkeypatch.setenv("SARVAM_API_KEY", "fake-key-for-mock-tests")
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_PUBLISHABLE_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    reset_db_caches_for_tests()
    set_active_auth_context(user_id, None)
    return AuthSession(user_id=user_id, email=f"{user_id}@example.com", provider="local_dev")


def test_app_imports_workflow_request_scope_and_all_modules_cleanly():
    code = (
        "import importlib, pathlib, sys\n"
        f"sys.path.insert(0, r'{REPO_ROOT}')\n"
        "from services.workflow_manager import workflow_request_scope\n"
        "assert callable(workflow_request_scope)\n"
        "import app.ui, app.composer_ui, app.state, app.navigation, app.workspace_ui\n"
        "for folder in ('database', 'services', 'app'):\n"
        "    for p in sorted(pathlib.Path(r'" + str(REPO_ROOT) + "', folder).glob('*.py')):\n"
        "        if p.name != '__init__.py':\n"
        "            importlib.import_module(f'{folder}.{p.stem}')\n"
        "print('ALL_IMPORTS_OK')\n"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert "ALL_IMPORTS_OK" in out


def test_recording_starts_cancels_and_does_not_transcribe(tmp_path: Path, monkeypatch):
    sess = _setup_env(tmp_path, monkeypatch)
    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=20)
    at.session_state["auth_session"] = sess.model_dump()
    at.session_state["auth_user_id"] = sess.user_id
    at.session_state["current_page"] = "Overview"

    with patch.object(SpeechService, "transcribe_audio_bytes") as mock_stt:
        at.run()
        mic_btn = next(b for b in at.button if b.key == "ov_mic_btn")
        assert "Speak" in mic_btn.label
        mic_btn.click().run()
        assert at.session_state["ov_recording"] is True

        cancel_btn = next(b for b in at.button if b.key == "ov_mic_btn")
        assert "Cancel" in cancel_btn.label
        cancel_btn.click().run()
        assert at.session_state["ov_recording"] is False
        assert mock_stt.call_count == 0


def test_audio_forwarded_transcript_editable_and_not_auto_submitted(tmp_path: Path, monkeypatch):
    sess = _setup_env(tmp_path, monkeypatch)
    raw_wav = _wav_bytes(1.5)
    blob = _UploadedAudioBlob(raw_wav, "2026-12-27_audio.wav", "audio/wav")
    captured: dict = {}

    def fake_transcribe(self, audio_bytes, *, filename, mime_type, mode, language_code, **kw):
        captured.update(
            {
                "size": len(audio_bytes),
                "filename": filename,
                "mime_type": mime_type,
                "mode": mode,
                "language_code": language_code,
            }
        )
        return SimpleNamespace(transcript="Prepare for my backend interview tomorrow")

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=20)
    at.session_state["auth_session"] = sess.model_dump()
    at.session_state["auth_user_id"] = sess.user_id
    at.session_state["current_page"] = "Overview"
    at.session_state["ov_recording"] = True

    with (
        patch.object(composer_mod.st, "audio_input", return_value=blob),
        patch.object(SpeechService, "transcribe_audio_bytes", fake_transcribe),
    ):
        at.run()

    assert not at.exception
    assert captured == {
        "size": len(raw_wav),
        "filename": "2026-12-27_audio.wav",
        "mime_type": "audio/wav",
        "mode": "codemix",
        "language_code": "unknown",
    }
    assert at.session_state["ov_recording"] is False
    assert at.session_state["ov_voice_error"] == ""
    assert any(ta.value == "Prepare for my backend interview tomorrow" for ta in at.text_area)
    # Must NOT auto-submit the task or unlock Task Analysis automatically
    assert WorkflowManager().get_active_task(reconcile=False) is None
    assert at.session_state["current_page"] == "Overview"


def test_empty_audio_and_api_failure_logged_and_friendly(tmp_path: Path, monkeypatch, caplog):
    import streamlit as st

    _setup_env(tmp_path, monkeypatch)
    fake_state: dict = {"ov_workspace_task_input": "", "ov_recording": True}
    monkeypatch.setattr(st, "session_state", fake_state)

    ok_empty, msg_empty = composer_mod.transcribe_composer_audio(b"", apply_pending_only=True)
    assert ok_empty is False
    assert "no audio" in msg_empty.lower()
    assert fake_state["ov_voice_error"] == msg_empty

    with caplog.at_level(logging.ERROR, logger="donesprint.composer"):
        with patch.object(
            SpeechService,
            "transcribe_audio_bytes",
            side_effect=SarvamServiceError("Internal HTTP 502 from upstream saaras:v4 gateway"),
        ):
            ok_err, msg_err = composer_mod.transcribe_composer_audio(
                _wav_bytes(1.0),
                filename="test.wav",
                mime_type="audio/wav",
                apply_pending_only=True,
            )

    assert ok_err is False
    assert "502" not in msg_err
    assert "saaras:v4" not in msg_err.lower()
    assert fake_state["ov_recording"] is False
    assert any("Voice transcription failed" in r.message for r in caplog.records)


def test_duplicate_audio_hash_does_not_repeat_transcription(tmp_path: Path, monkeypatch):
    sess = _setup_env(tmp_path, monkeypatch)
    raw_wav = _wav_bytes(1.0)
    calls = 0

    def fake_transcribe(self, audio_bytes, **kw):
        nonlocal calls
        calls += 1
        return SimpleNamespace(transcript="Draft my project README")

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=20)
    at.session_state["auth_session"] = sess.model_dump()
    at.session_state["auth_user_id"] = sess.user_id
    at.session_state["current_page"] = "Overview"
    at.session_state["ov_recording"] = True

    with (
        patch.object(composer_mod.st, "audio_input", return_value=_UploadedAudioBlob(raw_wav, "a.wav", "audio/wav")),
        patch.object(SpeechService, "transcribe_audio_bytes", fake_transcribe),
    ):
        at.run()
        # Even if recorder stays active on a subsequent rerun with the exact same blob, do not re-call API
        at.session_state["ov_recording"] = True
        at.run()

    assert calls == 1


def test_stt_metadata_db_failure_does_not_discard_valid_transcript(tmp_path: Path, monkeypatch, caplog):
    from database.db import Database

    _setup_env(tmp_path, monkeypatch)
    db = Database(db_path=tmp_path / "mic.db", user_id="mic_user")

    class _FakeSTT:
        def transcribe(self, **kwargs):
            return SimpleNamespace(
                request_id="req_ok",
                transcript="Finish my DSA practice set",
                language_code="en-IN",
                language_probability=0.95,
            )

    fake_sdk = SimpleNamespace(speech_to_text=_FakeSTT())
    ai = SarvamClientService(api_key="test-key", db=db, sdk_client=fake_sdk)
    svc = SpeechService(ai_client=ai, db=db)

    with caplog.at_level(logging.ERROR, logger="donesprint.speech"):
        with patch.object(svc, "_save_interaction", side_effect=RuntimeError("Transient DB timeout")):
            res = svc.transcribe_audio_bytes(_wav_bytes(1.0), filename="clip.wav", mime_type="audio/wav")

    assert res.transcript == "Finish my DSA practice set"
    assert res.interaction_id is None
    assert any("Failed to persist successful STT interaction metadata" in r.message for r in caplog.records)

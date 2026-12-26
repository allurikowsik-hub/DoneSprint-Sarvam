"""Unit tests for Milestone 11 Bulbul v4 Flash Text-to-Speech service (mocked)."""

from __future__ import annotations

import base64
import io
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from database.db import Database
from services.sarvam_client import SarvamClientService, SarvamServiceError
from services.voice_service import (
    REST_MAX_CHARS,
    VoiceService,
    VoiceValidationError,
    format_agent_plan_speech,
    format_sprint_reminder_speech,
    format_task_analysis_speech,
    get_preferred_voice_settings,
    prepare_speech_text,
    strip_markdown_for_speech,
)


def _make_fake_wav(duration_sec: float = 0.5, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(duration_sec * sample_rate))
    return buf.getvalue()


def _make_service(tmp_path: Path, response: object | None = None, side_effect: Exception | None = None):
    db = Database(tmp_path / "test.db")
    sdk = MagicMock()
    if side_effect is not None:
        sdk.text_to_speech.convert.side_effect = side_effect
    else:
        sdk.text_to_speech.convert.return_value = response
    ai = SarvamClientService(api_key="test-key", db=db, sdk_client=sdk)
    svc = VoiceService(ai_client=ai, db=db, model="bulbul:v4-flash", cache_dir=tmp_path / "tts_cache")
    return svc, sdk, db


def test_strip_markdown_and_speech_formatters():
    raw = "## Hello **World**\n```python\nprint(1)\n```\nSee [Docs](https://example.com) and `code`."
    cleaned = strip_markdown_for_speech(raw)
    assert "```" not in cleaned
    assert "print(1)" not in cleaned
    assert "https://example.com" not in cleaned
    assert "Hello World" in cleaned
    assert "See Docs and code" in cleaned

    analysis_txt = format_task_analysis_speech(
        {
            "task_summary": "Finish Python backend README",
            "detected_blocker": "Overwhelming task",
            "estimated_time": "30 min",
            "recommended_intervention": "Break into sections",
            "first_action": "Write the project title",
            "action_steps": ["Create overview", "Add setup steps"],
        }
    )
    assert "Overwhelming task" in analysis_txt
    assert "Write the project title" in analysis_txt

    plan_txt = format_agent_plan_speech(
        {
            "goal": "Prepare for Python interview",
            "summary": "Creates questions and study plan",
            "status": "awaiting_approval",
            "steps": [{"title": "Interview Qs", "status": "proposed"}],
        }
    )
    assert "explicitly approve" in plan_txt

    reminder_txt = format_sprint_reminder_speech(
        {
            "task_name": "Write unit tests",
            "distraction_rule": "Phone in another room",
            "steps": [
                {"step_text": "Open test file", "is_completed": True},
                {"step_text": "Add edge case test", "is_completed": False},
            ],
        },
        remaining_sec=305,
    )
    assert "5 minutes and 5 seconds" in reminder_txt
    assert "Completed 1 of 2 steps" in reminder_txt
    assert "Add edge case test" in reminder_txt


def test_prepare_speech_text_enforces_2500_char_limit():
    with pytest.raises(VoiceValidationError):
        prepare_speech_text("   **  ")

    long_text = "This is a realistic sentence about finishing a task today. " * 60
    assert len(long_text) > REST_MAX_CHARS

    with pytest.raises(VoiceValidationError, match="2,500"):
        prepare_speech_text(long_text, auto_truncate=False)

    truncated, did_trunc = prepare_speech_text(long_text, auto_truncate=True)
    assert did_trunc is True
    assert len(truncated) <= REST_MAX_CHARS
    assert truncated.endswith(".")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"language_code": "xx-YY"},
        {"speaker": "shubh"},  # v3 speaker ID rejected for v4-flash
        {"codec": "wma"},
        {"sample_rate": 12345},
        {"codec": "opus", "sample_rate": 22050},
        {"pace": 2.5},
        {"pitch": -0.9},
        {"loudness": 0.05},
    ],
)
def test_validation_rejects_bad_parameters(tmp_path: Path, kwargs: dict):
    svc, sdk, _ = _make_service(tmp_path)
    with pytest.raises(VoiceValidationError):
        svc.synthesize("Hello sprint coach", **kwargs)
    sdk.text_to_speech.convert.assert_not_called()


def test_synthesize_decodes_audio_caches_and_persists_tts_metadata(tmp_path: Path):
    wav_bytes = _make_fake_wav(1.25)
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    resp = SimpleNamespace(audios=[b64], request_id="req-tts-001")
    svc, sdk, db = _make_service(tmp_path, response=resp)

    first = svc.synthesize(
        "**Start** with step one!",
        language_code="en-IN",
        speaker="aparna_en_companion",
        codec="wav",
        filename_stem="task summary",
    )
    assert first.audio_bytes == wav_bytes
    assert first.mime_type == "audio/wav"
    assert first.filename == "task-summary.wav"
    assert first.duration_sec == pytest.approx(1.25, abs=0.05)
    assert first.cached is False
    assert first.interaction_id is not None
    assert sdk.text_to_speech.convert.call_count == 1
    call_kwargs = sdk.text_to_speech.convert.call_args.kwargs
    assert call_kwargs["language_code"] == "en-IN"
    assert call_kwargs["speaker"] == "aparna_en_companion"
    assert call_kwargs["model"] == "bulbul:v4-flash"
    assert call_kwargs["text"] == "Start with step one!"

    rows = svc.list_recent_syntheses()
    assert len(rows) == 1
    assert rows[0]["direction"] == "tts"
    assert rows[0]["status"] == "success"
    assert rows[0]["model"] == "bulbul:v4-flash"
    assert rows[0]["request_id"] == "req-tts-001"

    usage = db.get_api_usage_summary()
    assert usage["total_calls"] == 1
    assert usage["by_feature"][0]["feature"] == "text_to_speech"

    # Second identical call hits disk cache (0 SDK calls!)
    second = svc.synthesize(
        "**Start** with step one!",
        language_code="en-IN",
        speaker="aparna_en_companion",
        codec="wav",
        filename_stem="task summary",
    )
    assert second.cached is True
    assert second.latency_ms == 0
    assert second.audio_bytes == wav_bytes
    assert sdk.text_to_speech.convert.call_count == 1


def test_empty_audio_and_api_error_are_handled_and_logged(tmp_path: Path):
    svc_empty, _, _ = _make_service(tmp_path / "empty", response=SimpleNamespace(audios=[]))
    with pytest.raises(SarvamServiceError, match="empty audio"):
        svc_empty.synthesize("Hello", save_metadata=True)
    assert svc_empty.list_recent_syntheses()[0]["status"] == "failed"

    err = Exception("Unauthorized")
    err.status_code = 401  # type: ignore[attr-defined]
    svc_err, _, _ = _make_service(tmp_path / "err", side_effect=err)
    with pytest.raises(SarvamServiceError, match="401/403"):
        svc_err.synthesize("Hello", save_metadata=True)
    failed_row = svc_err.list_recent_syntheses()[0]
    assert failed_row["status"] == "failed"
    assert "401/403" in (failed_row["error_message"] or "")


def test_preferred_voice_settings_fallback_and_persistence(tmp_path: Path):
    db = Database(tmp_path / "prefs.db")
    defaults = get_preferred_voice_settings(db)
    assert defaults["language_code"] == "en-IN"
    assert defaults["speaker"] == "aparna_en_companion"

    db.set_setting("tts_language", "te-IN")
    db.set_setting("tts_speaker", "kavitha_te_conversation")
    db.set_setting("tts_codec", "mp3")
    db.set_setting("tts_pace", "1.15")
    saved = get_preferred_voice_settings(db)
    assert saved == {
        "language_code": "te-IN",
        "speaker": "kavitha_te_conversation",
        "codec": "mp3",
        "pace": 1.15,
    }

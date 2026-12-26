"""Unit tests for Milestone 10: SpeechService (Saaras v4)."""

from __future__ import annotations

import io
import wave
from types import SimpleNamespace

import pytest

from database.db import Database
from services.sarvam_client import SarvamClientService, SarvamServiceError
from services.speech_service import (
    SpeechService,
    SpeechValidationError,
    inspect_wav_duration,
    validate_audio_payload,
)


def _make_wav_bytes(duration_sec: float, sample_rate: int = 16000) -> bytes:
    """Create a valid silent RIFF WAV clip of exact duration for deterministic testing."""
    buf = io.BytesIO()
    n_frames = int(duration_sec * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


class _FakeSTT:
    def __init__(self, reply: SimpleNamespace | Exception):
        self.reply = reply
        self.last_kwargs: dict = {}

    def transcribe(self, **kwargs):
        self.last_kwargs = kwargs
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


class _FakeSDK:
    def __init__(self, reply: SimpleNamespace | Exception):
        self.speech_to_text = _FakeSTT(reply)


def test_wav_duration_and_validation_rules():
    short_wav = _make_wav_bytes(2.5)
    assert inspect_wav_duration(short_wav) == pytest.approx(2.5, abs=0.05)
    name, mime, dur = validate_audio_payload(short_wav, "task.wav", "audio/wav")
    assert name == "task.wav"
    assert mime == "audio/wav"
    assert dur == pytest.approx(2.5, abs=0.05)

    # Empty / tiny bytes rejected
    with pytest.raises(SpeechValidationError):
        validate_audio_payload(b"", "task.wav")

    # Unsupported extension rejected
    with pytest.raises(SpeechValidationError, match="Unsupported audio format"):
        validate_audio_payload(short_wav, "malware.exe")

    # Unsupported MIME rejected
    with pytest.raises(SpeechValidationError, match="Unsupported audio MIME"):
        validate_audio_payload(short_wav, "task.wav", "text/html")

    # > 30s WAV rejected cleanly per Saaras v4 REST limit
    long_wav = _make_wav_bytes(32.0)
    with pytest.raises(SpeechValidationError, match="30-second REST limit"):
        validate_audio_payload(long_wav, "long.wav", "audio/wav")


@pytest.mark.parametrize("mode", ["transcribe", "translate", "translit", "codemix", "verbatim"])
def test_all_five_modes_and_persistence(tmp_path, mode):
    db = Database(db_path=tmp_path / f"stt_{mode}.db")
    resp = SimpleNamespace(
        request_id=f"req_{mode}",
        transcript="Repu Python interview ki prepare avvali",
        language_code="te-IN",
        language_probability=0.96,
    )
    fake_sdk = _FakeSDK(resp)
    ai = SarvamClientService(api_key="test-key", db=db, sdk_client=fake_sdk)
    svc = SpeechService(ai_client=ai, db=db)

    wav = _make_wav_bytes(2.0)
    res = svc.transcribe_audio_bytes(wav, filename="telugu.wav", mode=mode, language_code="unknown")

    assert res.model == "saaras:v4"
    assert res.mode == mode
    assert res.detected_language == "te-IN"
    assert res.language_probability == pytest.approx(0.96)
    assert res.interaction_id is not None
    assert fake_sdk.speech_to_text.last_kwargs["model"] == "saaras:v4"
    assert fake_sdk.speech_to_text.last_kwargs["mode"] == mode
    assert fake_sdk.speech_to_text.last_kwargs["language_code"] == "unknown"

    recent = svc.list_recent_transcriptions()
    assert len(recent) == 1
    assert recent[0]["status"] == "success"
    assert recent[0]["mode"] == mode
    assert db.get_api_usage_summary()["total_calls"] == 1


def test_invalid_mode_empty_transcript_and_api_error(tmp_path):
    db = Database(db_path=tmp_path / "stt_err.db")
    ai_ok = SarvamClientService(
        api_key="k",
        db=db,
        sdk_client=_FakeSDK(SimpleNamespace(request_id="r", transcript="   ", language_code="en-IN", language_probability=0.5)),
    )
    svc_ok = SpeechService(ai_client=ai_ok, db=db)
    wav = _make_wav_bytes(1.5)

    with pytest.raises(SpeechValidationError, match="Invalid transcription mode"):
        svc_ok.transcribe_audio_bytes(wav, mode="invalid_mode")  # type: ignore[arg-type]

    with pytest.raises(SarvamServiceError, match="empty transcript"):
        svc_ok.transcribe_audio_bytes(wav)

    class _AuthErr(Exception):
        status_code = 401

    ai_err = SarvamClientService(api_key="k", db=db, sdk_client=_FakeSDK(_AuthErr("secret")))
    svc_err = SpeechService(ai_client=ai_err, db=db)
    with pytest.raises(SarvamServiceError, match="401"):
        svc_err.transcribe_audio_bytes(wav)

    rows = svc_err.list_recent_transcriptions()
    assert len(rows) == 2
    assert all(r["status"] == "failed" for r in rows)

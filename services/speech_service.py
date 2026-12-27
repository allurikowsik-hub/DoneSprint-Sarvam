"""Milestone 10: Independent Speech-to-Text Service using Sarvam Saaras v4.

Uses `client.speech_to_text.transcribe(...)` via the shared `SarvamClientService`
SDK client (never forces audio through chat completions). Supports:
  - Model: saaras:v4 (configurable via SARVAM_SPEECH_MODEL)
  - Modes: transcribe, translate, translit, codemix, verbatim
  - Auto language detection (`unknown`) plus Telugu, English, and 21 other Indian languages
  - Code-mixed speech and domain keyterm prompting
  - Validation for MIME types, extensions, file size, and the 30-second REST limit
  - Metadata persistence in `voice_interactions` (no raw binary audio stored in SQLite)
"""

from __future__ import annotations

import hashlib
import io
import logging
import time
import wave
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from database.db import Database, get_db, utc_now_iso
from services.sarvam_client import (
    SarvamClientService,
    SarvamConfigError,
    SarvamServiceError,
    get_sarvam_client,
)

_LOGGER = logging.getLogger("donesprint.speech")

DEFAULT_SPEECH_MODEL = "saaras:v4"
MAX_AUDIO_BYTES = 15 * 1024 * 1024  # 15 MB safety ceiling
REST_MAX_DURATION_SEC = 30.0
DURATION_TOLERANCE_SEC = 0.5

SpeechMode = Literal["transcribe", "translate", "translit", "codemix", "verbatim"]

SPEECH_MODES: list[tuple[str, str]] = [
    ("codemix", "Code-mixed (native + English words)"),
    ("transcribe", "Transcribe (native script, normalized)"),
    ("translate", "Translate directly to English"),
    ("translit", "Transliterate (Roman / English script)"),
    ("verbatim", "Verbatim (exact words & fillers)"),
]

SUPPORTED_SPEECH_LANGUAGES: dict[str, str] = {
    "unknown": "Auto-detect",
    "te-IN": "Telugu (te-IN)",
    "en-IN": "English (en-IN)",
    "hi-IN": "Hindi (hi-IN)",
    "ta-IN": "Tamil (ta-IN)",
    "kn-IN": "Kannada (kn-IN)",
    "ml-IN": "Malayalam (ml-IN)",
    "mr-IN": "Marathi (mr-IN)",
    "bn-IN": "Bengali (bn-IN)",
    "gu-IN": "Gujarati (gu-IN)",
    "pa-IN": "Punjabi (pa-IN)",
    "od-IN": "Odia (od-IN)",
    "as-IN": "Assamese (as-IN)",
    "ur-IN": "Urdu (ur-IN)",
}

ALLOWED_AUDIO_EXTENSIONS: set[str] = {
    ".wav", ".mp3", ".aac", ".aiff", ".ogg", ".opus",
    ".flac", ".mp4", ".m4a", ".amr", ".wma", ".webm",
}

ALLOWED_AUDIO_MIME_TYPES: set[str] = {
    "audio/wav", "audio/x-wav", "audio/wave",
    "audio/mpeg", "audio/mp3",
    "audio/aac", "audio/x-aac",
    "audio/aiff", "audio/x-aiff",
    "audio/ogg", "audio/opus",
    "audio/flac", "audio/x-flac",
    "audio/mp4", "audio/m4a", "audio/x-m4a",
    "audio/amr", "audio/x-ms-wma",
    "audio/webm", "video/webm", "video/mp4",
    "application/octet-stream",
}

DEFAULT_KEYTERMS: list[str] = [
    "DoneSprint",
    "Python",
    "FastAPI",
    "Streamlit",
    "SQLite",
    "Sarvam",
    "README",
    "GitHub",
    "DSA",
]

EXTENSION_TO_MIME: dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".aac": "audio/aac",
    ".aiff": "audio/aiff",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".flac": "audio/flac",
    ".mp4": "audio/mp4",
    ".m4a": "audio/mp4",
    ".amr": "audio/amr",
    ".wma": "audio/x-ms-wma",
    ".webm": "audio/webm",
}


class SpeechValidationError(SarvamServiceError):
    """Raised when uploaded or recorded audio violates format, size, or 30s REST limits."""


class SpeechTranscriptionResult(BaseModel):
    """Validated result from Saaras v4 speech recognition."""

    transcript: str = Field(..., min_length=1)
    model: str
    mode: SpeechMode
    requested_language: str
    detected_language: Optional[str] = None
    language_probability: Optional[float] = None
    duration_sec: Optional[float] = None
    file_size_bytes: int = 0
    audio_filename: str = "recording.wav"
    request_id: Optional[str] = None
    latency_ms: int = 0
    audio_hash: str = ""
    interaction_id: Optional[int] = None


def compute_audio_hash(audio_bytes: bytes) -> str:
    return hashlib.sha256(audio_bytes).hexdigest()[:20]


def inspect_wav_duration(audio_bytes: bytes) -> Optional[float]:
    """Return exact duration in seconds for RIFF WAV audio, or None for non-WAV formats."""
    if not audio_bytes or len(audio_bytes) < 12:
        return None
    if not (audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE"):
        return None
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate <= 0:
                return None
            return round(frames / float(rate), 2)
    except (wave.Error, EOFError, ValueError):
        return None


def validate_audio_payload(
    audio_bytes: bytes,
    filename: str = "recording.wav",
    mime_type: Optional[str] = None,
) -> tuple[str, str, Optional[float]]:
    """Validate audio bytes, extension, MIME type, size, and WAV 30s REST limit."""
    if not audio_bytes or len(audio_bytes) < 44:
        raise SpeechValidationError("The audio recording is empty or too short. Please record a clear voice task.")

    if len(audio_bytes) > MAX_AUDIO_BYTES:
        mb = len(audio_bytes) / (1024 * 1024)
        raise SpeechValidationError(
            f"Audio file is {mb:.1f} MB, which exceeds the 15 MB limit. Please record a shorter clip."
        )

    safe_name = Path(filename or "recording.wav").name
    ext = Path(safe_name).suffix.lower() or ".wav"
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
        raise SpeechValidationError(
            f"Unsupported audio format '{ext}'. Supported formats: {allowed}."
        )

    normalized_mime = (mime_type or "").split(";")[0].strip().lower()
    if normalized_mime and normalized_mime not in ALLOWED_AUDIO_MIME_TYPES:
        raise SpeechValidationError(
            f"Unsupported audio MIME type '{normalized_mime}'. Upload WAV, MP3, M4A, OGG, FLAC, or WebM."
        )
    resolved_mime = normalized_mime or EXTENSION_TO_MIME.get(ext, "audio/wav")
    if resolved_mime == "application/octet-stream":
        resolved_mime = EXTENSION_TO_MIME.get(ext, "audio/wav")

    duration_sec = inspect_wav_duration(audio_bytes)
    if duration_sec is not None and duration_sec > (REST_MAX_DURATION_SEC + DURATION_TOLERANCE_SEC):
        raise SpeechValidationError(
            f"Recording is {duration_sec:.1f}s long, which exceeds Saaras v4's 30-second REST limit. "
            "Record a clip under 30 seconds or use the Batch Speech API route for longer recordings."
        )

    return safe_name, resolved_mime, duration_sec


class SpeechService:
    """Dedicated Saaras v4 Speech-to-Text service reusing SarvamClientService auth & telemetry."""

    def __init__(
        self,
        ai_client: Optional[SarvamClientService] = None,
        db: Optional[Database] = None,
        model: Optional[str] = None,
    ) -> None:
        self._ai = ai_client
        self._db = db
        self._explicit_model = model

    @property
    def ai(self) -> SarvamClientService:
        return self._ai if self._ai is not None else get_sarvam_client()

    @property
    def db(self) -> Database:
        return self._db if self._db is not None else get_db()

    def get_model(self) -> str:
        if self._explicit_model:
            return self._explicit_model.strip()
        return self.ai.resolve_model_id("SARVAM_SPEECH_MODEL", DEFAULT_SPEECH_MODEL, setting_key="sarvam_speech_model")

    def transcribe_audio_bytes(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "recording.wav",
        mime_type: Optional[str] = None,
        mode: SpeechMode = "codemix",
        language_code: str = "unknown",
        keyterms: Optional[list[str]] = None,
        save_metadata: bool = True,
    ) -> SpeechTranscriptionResult:
        """Transcribe short audio (<= 30s REST limit) using Saaras v4."""
        allowed_modes = {"transcribe", "translate", "translit", "codemix", "verbatim"}
        clean_mode = (mode or "codemix").strip().lower()
        if clean_mode not in allowed_modes:
            raise SpeechValidationError(
                f"Invalid transcription mode '{mode}'. Allowed modes: {', '.join(sorted(allowed_modes))}."
            )

        clean_lang = (language_code or "unknown").strip() or "unknown"
        safe_name, resolved_mime, duration_sec = validate_audio_payload(
            audio_bytes=audio_bytes,
            filename=filename,
            mime_type=mime_type,
        )
        audio_hash = compute_audio_hash(audio_bytes)
        model = self.get_model()

        # Respect documented keyterm limits (up to 50 terms, 64 chars each)
        clean_terms = [
            str(t).strip()[:64]
            for t in (keyterms if keyterms is not None else DEFAULT_KEYTERMS)
            if str(t).strip()
        ][:50]

        t0 = time.perf_counter()
        try:
            sdk_client = self.ai.get_sdk_client()
            kwargs: dict[str, Any] = {
                "file": (safe_name, io.BytesIO(audio_bytes), resolved_mime),
                "model": model,
                "mode": clean_mode,
            }
            if clean_lang:
                kwargs["language_code"] = clean_lang
            if clean_terms and model == "saaras:v4":
                kwargs["keyterms"] = clean_terms

            response = sdk_client.speech_to_text.transcribe(**kwargs)
            latency_ms = int((time.perf_counter() - t0) * 1000)

            transcript = str(getattr(response, "transcript", "") or "").strip()
            if not transcript:
                raise SarvamServiceError(
                    "Saaras v4 returned an empty transcript. Please speak clearly and try again."
                )

            detected_lang = getattr(response, "language_code", None)
            lang_prob = getattr(response, "language_probability", None)
            lang_prob_float = round(float(lang_prob), 3) if lang_prob is not None else None
            request_id = getattr(response, "request_id", None)

            interaction_id: Optional[int] = None
            if save_metadata:
                try:
                    interaction_id = self._save_interaction(
                        model=model,
                        mode=clean_mode,
                        language_code=str(detected_lang or clean_lang),
                        language_probability=lang_prob_float,
                        transcript=transcript,
                        audio_filename=safe_name,
                        audio_duration_sec=duration_sec,
                        file_size_bytes=len(audio_bytes),
                        request_id=str(request_id) if request_id else None,
                        latency_ms=latency_ms,
                        status="success",
                        error_message=None,
                    )
                except Exception:
                    _LOGGER.exception("Failed to persist successful STT interaction metadata")

            self.ai.record_usage(
                feature="speech_to_text",
                model=model,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                success=True,
                latency_ms=latency_ms,
            )

            return SpeechTranscriptionResult(
                transcript=transcript,
                model=model,
                mode=clean_mode,  # type: ignore[arg-type]
                requested_language=clean_lang,
                detected_language=str(detected_lang) if detected_lang else None,
                language_probability=lang_prob_float,
                duration_sec=duration_sec,
                file_size_bytes=len(audio_bytes),
                audio_filename=safe_name,
                request_id=str(request_id) if request_id else None,
                latency_ms=latency_ms,
                audio_hash=audio_hash,
                interaction_id=interaction_id,
            )
        except (SarvamConfigError, SpeechValidationError, SarvamServiceError) as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            self._safe_record_failure(
                model, clean_mode, clean_lang, safe_name, duration_sec, len(audio_bytes), latency_ms, str(exc)
            )
            raise
        except Exception as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            friendly = self.ai.translate_error(exc)
            self._safe_record_failure(
                model, clean_mode, clean_lang, safe_name, duration_sec, len(audio_bytes), latency_ms, friendly
            )
            raise SarvamServiceError(friendly) from exc

    def _safe_record_failure(
        self,
        model: str,
        mode: str,
        lang: str,
        filename: str,
        duration_sec: Optional[float],
        size_bytes: int,
        latency_ms: int,
        error_msg: str,
    ) -> None:
        try:
            self._save_interaction(
                model=model,
                mode=mode,
                language_code=lang,
                language_probability=None,
                transcript="",
                audio_filename=filename,
                audio_duration_sec=duration_sec,
                file_size_bytes=size_bytes,
                request_id=None,
                latency_ms=latency_ms,
                status="failed",
                error_message=error_msg,
            )
        except Exception:
            pass
        self.ai.record_usage(
            feature="speech_to_text",
            model=model,
            success=False,
            error_message=error_msg,
            latency_ms=latency_ms,
        )

    def _save_interaction(
        self,
        *,
        model: str,
        mode: str,
        language_code: Optional[str],
        language_probability: Optional[float],
        transcript: str,
        audio_filename: str,
        audio_duration_sec: Optional[float],
        file_size_bytes: int,
        request_id: Optional[str],
        latency_ms: int,
        status: str,
        error_message: Optional[str],
    ) -> int:
        return int(
            self.db.insert_row(
                "voice_interactions",
                {
                    "direction": "stt",
                    "model": model,
                    "mode": mode,
                    "language_code": language_code,
                    "language_probability": language_probability,
                    "transcript": transcript,
                    "audio_filename": audio_filename,
                    "audio_duration_sec": audio_duration_sec,
                    "file_size_bytes": int(file_size_bytes),
                    "request_id": request_id,
                    "latency_ms": int(latency_ms),
                    "status": status,
                    "error_message": (error_message or "")[:500] if error_message else None,
                    "created_at": utc_now_iso(),
                },
            )
            or 0
        )

    def list_recent_transcriptions(self, limit: int = 10) -> list[dict[str, Any]]:
        return self.db.select_rows(
            "voice_interactions",
            filters={"direction": "stt"},
            order_by="created_at",
            desc=True,
            limit=int(limit),
        )

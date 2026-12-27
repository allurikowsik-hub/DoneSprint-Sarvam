"""Milestone 11: Independent Text-to-Speech Service using Sarvam Bulbul v4 Flash.

Uses `client.text_to_speech.convert(...)` via the shared `SarvamClientService`
SDK client (never forces TTS through chat completions). Supports:
  - Model: bulbul:v4-flash (configurable via SARVAM_TTS_MODEL)
  - 11 supported BCP-47 languages (en-IN, te-IN, hi-IN, ta-IN, kn-IN, ml-IN,
    mr-IN, bn-IN, gu-IN, pa-IN, od-IN)
  - Curated Bulbul v4 Flash persona voices per language
  - Strict validation for the 2,500-character REST limit, pace, pitch, loudness,
    sample rate, and audio codec
  - Clean Markdown stripping so AI summaries sound natural when spoken
  - Local SHA-256 disk caching under `data/tts_cache/` (gitignored) to avoid
    redundant synthesis calls across reruns or restarts
  - Metadata persistence in `voice_interactions` (`direction='tts'`) and
    `api_usage_logs` (`feature='text_to_speech'`)
"""

from __future__ import annotations

import base64
import hashlib
import re
import time
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from database.db import BASE_DIR, Database, get_db, utc_now_iso
from services.auth_service import safe_user_dir_segment
from services.sarvam_client import (
    SarvamClientService,
    SarvamConfigError,
    SarvamServiceError,
    get_sarvam_client,
)
from services.speech_service import inspect_wav_duration

DEFAULT_TTS_MODEL = "bulbul:v4-flash"
DEFAULT_TTS_LANGUAGE = "en-IN"
DEFAULT_TTS_SPEAKER = "aparna_en_companion"
DEFAULT_TTS_CODEC = "wav"
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_PACE = 1.0
DEFAULT_PITCH = 0.0
DEFAULT_LOUDNESS = 1.0
REST_MAX_CHARS = 2500

TTS_CACHE_DIR = BASE_DIR / "data" / "tts_cache"

SUPPORTED_TTS_LANGUAGES: dict[str, str] = {
    "en-IN": "English (India)",
    "te-IN": "Telugu (te-IN)",
    "hi-IN": "Hindi (hi-IN)",
    "ta-IN": "Tamil (ta-IN)",
    "kn-IN": "Kannada (kn-IN)",
    "ml-IN": "Malayalam (ml-IN)",
    "mr-IN": "Marathi (mr-IN)",
    "bn-IN": "Bengali (bn-IN)",
    "gu-IN": "Gujarati (gu-IN)",
    "pa-IN": "Punjabi (pa-IN)",
    "od-IN": "Odia (od-IN)",
}

ALLOWED_TTS_CODECS: dict[str, str] = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "flac": "audio/flac",
    "aac": "audio/aac",
    "opus": "audio/opus",
}

UI_TTS_CODECS: list[str] = ["wav", "mp3"]

ALLOWED_SAMPLE_RATES: set[int] = {8000, 16000, 22050, 24000, 32000, 44100, 48000}
OPUS_SAMPLE_RATES: set[int] = {8000, 16000, 24000, 48000}

# Curated Bulbul v4 Flash persona IDs verified against sarvamai 0.1.52 types.
CURATED_VOICES: dict[str, list[tuple[str, str]]] = {
    "en-IN": [
        ("aparna_en_companion", "Aparna — Companion (Warm, Coach)"),
        ("dev_en_conversational", "Dev — Conversational (Clear, Calm)"),
        ("aparna_en_edtech", "Aparna — EdTech (Study & Explain)"),
        ("shubh_en_narration", "Shubh — Narration (Steady)"),
        ("roopa_en_conversational", "Roopa — Conversational"),
        ("shubh_enhi_companion", "Shubh — En/Hi Code-Mixed Companion"),
    ],
    "te-IN": [
        ("kavitha_te_conversation", "Kavitha — Conversational (Telugu)"),
        ("kavitha_te_narration", "Kavitha — Narration (Telugu)"),
        ("pooja_te_conversation", "Pooja — Conversational (Telugu)"),
        ("tarun_te_narration", "Tarun — Narration (Telugu)"),
    ],
    "hi-IN": [
        ("aayan_hi_conversational", "Aayan — Conversational (Hindi)"),
        ("kavya_hi_conversational", "Kavya — Conversational (Hindi)"),
        ("priya_hi_recovery", "Priya — Recovery (Calm, Hindi)"),
        ("rahul_hi_conversational", "Rahul — Conversational (Hindi)"),
        ("shubh_enhi_companion", "Shubh — En/Hi Code-Mixed Companion"),
    ],
    "ta-IN": [
        ("gokul_ta_narration", "Gokul — Narration (Tamil)"),
        ("vijay_ta_narration", "Vijay — Narration (Tamil)"),
        ("aravind_ta_ads", "Aravind — Clear (Tamil)"),
    ],
    "kn-IN": [
        ("chaitra_kn_conversation", "Chaitra — Conversational (Kannada)"),
        ("chetan_kn_conversation", "Chetan — Conversational (Kannada)"),
        ("suchitra_kn_narration", "Suchitra — Narration (Kannada)"),
    ],
    "ml-IN": [
        ("shubh_enhi_ads", "Shubh — Default Persona (Fallback for ml-IN)"),
        ("aparna_en_companion", "Aparna — Companion (Fallback)"),
    ],
    "mr-IN": [
        ("ishita_mr_conversational", "Ishita — Conversational (Marathi)"),
        ("nilesh_mr_conversation", "Nilesh — Conversational (Marathi)"),
        ("mrunal_mr_narration", "Mrunal — Narration (Marathi)"),
    ],
    "bn-IN": [
        ("arnab_bn_conversation", "Arnab — Conversational (Bengali)"),
        ("roopa_bn_conversational", "Roopa — Conversational (Bengali)"),
    ],
    "gu-IN": [
        ("bhavik_gu_conversation", "Bhavik — Conversational (Gujarati)"),
        ("pooja_gu_conversational", "Pooja — Conversational (Gujarati)"),
    ],
    "pa-IN": [
        ("anand_pa_conversation", "Anand — Conversational (Punjabi)"),
        ("harpreet_pa_narration", "Harpreet — Narration (Punjabi)"),
    ],
    "od-IN": [
        ("shubh_enhi_ads", "Shubh — Default Persona (Fallback for od-IN)"),
        ("aparna_en_companion", "Aparna — Companion (Fallback)"),
    ],
}

SAMPLE_GREETINGS: dict[str, str] = {
    "en-IN": "Welcome to DoneSprint. Stop planning, start finishing. Ready for your next focused sprint?",
    "te-IN": "డన్ స్ప్రింట్‌కు స్వాగతం. ఆలోచించడం ఆపండి, పూర్తి చేయడం మొదలుపెట్టండి. మీ తదుపరి ఫోకస్ స్ప్రింట్‌కు సిద్ధమా?",
    "hi-IN": "डनस्प्रिंट में आपका स्वागत है। प्लानिंग रोकें, काम पूरा करना शुरू करें। क्या आप अपने अगले फोकस स्प्रिंट के लिए तैयार हैं?",
    "ta-IN": "டன்ஸ்பிரிண்ட்டுக்கு வரவேற்கிறோம். திட்டமிடுவதை நிறுத்தி, முடிப்பதைத் தொடங்குங்கள்.",
    "kn-IN": "ಡನ್‌ಸ್ಪ್ರಿಂಟ್‌ಗೆ ಸ್ವಾಗತ. ಯೋಜಿಸುವುದನ್ನು ನಿಲ್ಲಿಸಿ, ಪೂರ್ಣಗೊಳಿಸುವುದನ್ನು ಪ್ರಾರಂಭಿಸಿ.",
    "mr-IN": "डनस्प्रिंटमध्ये आपले स्वागत आहे. नियोजन थांबवा, पूर्ण करण्यास सुरुवात करा.",
    "bn-IN": "ডানস্প্রিন্টে স্বাগতম। পরিকল্পনা থামিয়ে কাজ শেষ করা শুরু করুন।",
    "gu-IN": "ડનસ્પ્રિન્ટમાં આપનું સ્વાગત છે. આયોજન અટકાવો, પૂર્ણ કરવાનું શરૂ કરો.",
    "pa-IN": "ਡਨਸਪ੍ਰਿੰਟ ਵਿੱਚ ਤੁਹਾਡਾ ਸਵਾਗਤ ਹੈ। ਯੋਜਨਾ ਬਣਾਉਣਾ ਬੰਦ ਕਰੋ, ਕੰਮ ਪੂਰਾ ਕਰਨਾ ਸ਼ੁਰੂ ਕਰੋ।",
    "ml-IN": "Welcome to DoneSprint. Stop planning, start finishing.",
    "od-IN": "Welcome to DoneSprint. Stop planning, start finishing.",
}


class VoiceValidationError(SarvamServiceError):
    """Raised when TTS text, speaker, language, codec, or prosody parameters are invalid."""


class VoiceSynthesisResult(BaseModel):
    """Validated result from Bulbul v4 Flash text-to-speech synthesis."""

    audio_bytes: bytes = Field(..., repr=False)
    mime_type: str
    codec: str
    filename: str
    model: str
    speaker: str
    language_code: str
    sample_rate: int
    char_count: int
    duration_sec: Optional[float] = None
    file_size_bytes: int
    request_id: Optional[str] = None
    latency_ms: int = 0
    cache_key: str
    cached: bool = False
    truncated: bool = False
    spoken_text: str
    interaction_id: Optional[int] = None


def get_voices_for_language(language_code: str) -> list[tuple[str, str]]:
    """Return curated Bulbul v4 Flash voices for a language, falling back to English."""
    return CURATED_VOICES.get(language_code, CURATED_VOICES[DEFAULT_TTS_LANGUAGE])


def default_speaker_for_language(language_code: str) -> str:
    voices = get_voices_for_language(language_code)
    return voices[0][0] if voices else DEFAULT_TTS_SPEAKER


def get_preferred_voice_settings(db: Optional[Database] = None) -> dict[str, Any]:
    """Read saved TTS preferences from user_settings in a single batched query."""
    store = db if db is not None else get_db()
    vals = store.get_settings_many(("tts_language", "tts_speaker", "tts_codec", "tts_pace"))
    lang = (vals.get("tts_language") or DEFAULT_TTS_LANGUAGE).strip()
    if lang not in SUPPORTED_TTS_LANGUAGES:
        lang = DEFAULT_TTS_LANGUAGE

    valid_ids = {vid for vid, _ in get_voices_for_language(lang)}
    all_valid = {vid for items in CURATED_VOICES.values() for vid, _ in items}
    speaker = (vals.get("tts_speaker") or default_speaker_for_language(lang)).strip()
    if speaker not in valid_ids and speaker not in all_valid:
        speaker = default_speaker_for_language(lang)

    codec = (vals.get("tts_codec") or DEFAULT_TTS_CODEC).strip().lower()
    if codec not in UI_TTS_CODECS:
        codec = DEFAULT_TTS_CODEC

    try:
        pace = float(vals.get("tts_pace") or DEFAULT_PACE)
    except ValueError:
        pace = DEFAULT_PACE
    pace = max(0.5, min(2.0, round(pace, 2)))

    return {
        "language_code": lang,
        "speaker": speaker,
        "codec": codec,
        "pace": pace,
    }


def strip_markdown_for_speech(text: str) -> str:
    """Convert Markdown-formatted AI output into clean, natural spoken text."""
    if not text:
        return ""
    cleaned = str(text)
    # Remove fenced code blocks completely so TTS does not spell out syntax
    cleaned = re.sub(r"```.*?```", " ", cleaned, flags=re.DOTALL)
    # Remove HTML tags
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    # Convert markdown links [label](url) -> label
    cleaned = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", cleaned)
    # Remove heading markers and blockquote symbols at line starts
    cleaned = re.sub(r"(?m)^\s{0,3}(?:#{1,6}|>+|-|\*|\+)\s+", "", cleaned)
    # Remove bold/italic/strikethrough/inline code delimiters
    cleaned = re.sub(r"[*_~`]+", "", cleaned)
    # Collapse excessive whitespace & newlines into pauses
    cleaned = re.sub(r"\n{2,}", ". ", cleaned)
    cleaned = re.sub(r"\s*\n\s*", ". ", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip(" .")


def prepare_speech_text(
    text: str,
    *,
    max_chars: int = REST_MAX_CHARS,
    auto_truncate: bool = False,
) -> tuple[str, bool]:
    """Strip Markdown and enforce Bulbul v4 Flash's 2,500-char REST limit."""
    cleaned = strip_markdown_for_speech(text)
    if not cleaned:
        raise VoiceValidationError("Nothing to read aloud. Provide non-empty text for voice synthesis.")
    if len(cleaned) <= max_chars:
        return cleaned, False
    if not auto_truncate:
        raise VoiceValidationError(
            f"Text is {len(cleaned):,} characters, which exceeds Bulbul v4 Flash's "
            f"{max_chars:,}-character REST limit. Shorten the text before synthesizing."
        )
    # Truncate cleanly at a sentence or word boundary
    window = cleaned[: max_chars - 1]
    cut = max(window.rfind(". "), window.rfind("! "), window.rfind("? "), window.rfind("। "))
    if cut >= int(max_chars * 0.6):
        return window[: cut + 1].strip(), True
    space = window.rfind(" ")
    if space > 0:
        return window[:space].strip() + "…", True
    return window.strip() + "…", True


def compute_tts_cache_key(
    *,
    text: str,
    model: str,
    language_code: str,
    speaker: str,
    codec: str,
    sample_rate: int,
    pace: float,
    pitch: float,
    loudness: float,
) -> str:
    payload = "|".join(
        [
            model,
            language_code,
            speaker,
            codec,
            str(sample_rate),
            f"{pace:.2f}",
            f"{pitch:.2f}",
            f"{loudness:.2f}",
            text,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def validate_tts_params(
    *,
    language_code: str,
    speaker: str,
    codec: str,
    sample_rate: int,
    pace: float,
    pitch: float,
    loudness: float,
) -> tuple[str, str, str, int]:
    clean_lang = (language_code or DEFAULT_TTS_LANGUAGE).strip()
    if clean_lang not in SUPPORTED_TTS_LANGUAGES:
        allowed = ", ".join(SUPPORTED_TTS_LANGUAGES.keys())
        raise VoiceValidationError(
            f"Unsupported TTS language '{language_code}'. Supported languages: {allowed}."
        )

    clean_speaker = (speaker or default_speaker_for_language(clean_lang)).strip().lower()
    if not clean_speaker or "_" not in clean_speaker:
        raise VoiceValidationError(
            f"Invalid Bulbul v4 Flash speaker '{speaker}'. Use a v4 persona ID such as 'aparna_en_companion' or 'kavitha_te_conversation'."
        )

    clean_codec = (codec or DEFAULT_TTS_CODEC).strip().lower()
    if clean_codec not in ALLOWED_TTS_CODECS:
        allowed = ", ".join(sorted(ALLOWED_TTS_CODECS.keys()))
        raise VoiceValidationError(f"Unsupported audio codec '{codec}'. Allowed: {allowed}.")

    rate = int(sample_rate)
    if rate not in ALLOWED_SAMPLE_RATES:
        raise VoiceValidationError(
            f"Unsupported sample rate {rate} Hz. Allowed: {sorted(ALLOWED_SAMPLE_RATES)}."
        )
    if clean_codec == "opus" and rate not in OPUS_SAMPLE_RATES:
        raise VoiceValidationError(
            f"Opus codec only supports sample rates {sorted(OPUS_SAMPLE_RATES)} Hz (got {rate} Hz)."
        )

    if not (0.5 <= pace <= 2.0):
        raise VoiceValidationError(f"Speech pace must be between 0.5 and 2.0 (got {pace}).")
    if not (-0.5 <= pitch <= 0.5):
        raise VoiceValidationError(f"Speech pitch must be between -0.5 and 0.5 (got {pitch}).")
    if not (0.1 <= loudness <= 2.5):
        raise VoiceValidationError(f"Speech loudness must be between 0.1 and 2.5 (got {loudness}).")

    return clean_lang, clean_speaker, clean_codec, rate


# ─────────────────────────────────────────────────────────────────────────────
# Deterministic speech summary builders (0 extra LLM calls)
# ─────────────────────────────────────────────────────────────────────────────


def format_task_analysis_speech(res: dict[str, Any]) -> str:
    """Build a crisp spoken briefing from a task analysis result dict."""
    parts: list[str] = []
    summary = str(res.get("task_summary") or "").strip()
    if summary:
        parts.append(f"Task summary: {summary}.")
    blocker = str(res.get("detected_blocker") or "").strip()
    if blocker:
        parts.append(f"Likely blocker: {blocker}.")
    est = str(res.get("estimated_time") or "").strip()
    if est:
        parts.append(f"Estimated time: {est}.")
    intervention = str(res.get("recommended_intervention") or "").strip()
    if intervention:
        parts.append(f"Recommended approach: {intervention}.")
    first = str(res.get("first_action") or "").strip()
    if first:
        parts.append(f"Your first small step under three minutes: {first}.")
    steps = [str(s).strip() for s in (res.get("action_steps") or []) if str(s).strip()][:4]
    if steps:
        enumerated = " ".join(f"Step {i + 1}: {s}." for i, s in enumerate(steps))
        parts.append(f"Action plan: {enumerated}")
    return strip_markdown_for_speech(" ".join(parts))


def format_agent_plan_speech(plan: Any) -> str:
    """Build a spoken overview of a multi-step AgentPlan or plan dict."""
    data = plan.model_dump() if hasattr(plan, "model_dump") else dict(plan)
    goal = str(data.get("goal") or "").strip()
    summary = str(data.get("summary") or "").strip()
    steps = data.get("steps") or []
    status = str(data.get("status") or "awaiting_approval").replace("_", " ")

    parts = [f"Execution plan for: {goal}. Status: {status}."]
    if summary:
        parts.append(f"{summary}.")
    if steps:
        step_lines = [
            f"Step {idx + 1}, {s.get('title', 'action')} ({s.get('status', 'proposed').replace('_', ' ')})."
            for idx, s in enumerate(steps[:6])
        ]
        parts.append(f"There are {len(steps)} planned steps. " + " ".join(step_lines))
    if any(s.get("status") == "proposed" for s in steps):
        parts.append("Review each step and explicitly approve before DoneSprint saves any file.")
    return strip_markdown_for_speech(" ".join(parts))


def format_sprint_reminder_speech(active: dict[str, Any], remaining_sec: int) -> str:
    """Build a live spoken sprint progress update and next-step reminder."""
    task = str(active.get("task_name") or "your current task").strip()
    steps = active.get("steps") or []
    done = [s for s in steps if s.get("is_completed")]
    remaining = [s for s in steps if not s.get("is_completed")]
    mins = max(0, int(remaining_sec) // 60)
    secs = max(0, int(remaining_sec) % 60)

    time_phrase = (
        "Your sprint timer has finished. Please report your honest outcome."
        if remaining_sec <= 0
        else f"You have {mins} minutes and {secs} seconds remaining."
    )
    parts = [
        f"Sprint update for {task}. {time_phrase}",
        f"Completed {len(done)} of {len(steps)} steps.",
    ]
    if remaining:
        parts.append(f"Next unchecked step: {remaining[0].get('step_text', '')}.")
    rule = str(active.get("distraction_rule") or "").strip()
    if rule and remaining_sec > 0:
        parts.append(f"Reminder: {rule}.")
    return strip_markdown_for_speech(" ".join(parts))


class VoiceService:
    """Dedicated Bulbul v4 Flash Text-to-Speech service with caching & telemetry."""

    def __init__(
        self,
        ai_client: Optional[SarvamClientService] = None,
        db: Optional[Database] = None,
        model: Optional[str] = None,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self._ai = ai_client
        self._db = db
        self._explicit_model = model
        self._cache_dir = Path(cache_dir) if cache_dir is not None else TTS_CACHE_DIR

    @property
    def ai(self) -> SarvamClientService:
        return self._ai if self._ai is not None else get_sarvam_client()

    @property
    def db(self) -> Database:
        return self._db if self._db is not None else get_db()

    def get_model(self) -> str:
        if self._explicit_model:
            return self._explicit_model.strip()
        return self.ai.resolve_model_id("SARVAM_TTS_MODEL", DEFAULT_TTS_MODEL, setting_key="sarvam_tts_model")

    def _user_cache_dir(self) -> Path:
        uid = self.db.user_id
        if not uid:
            raise PermissionError("Authentication required to access TTS audio cache.")
        return self._cache_dir / safe_user_dir_segment(uid)

    def _cache_path(self, cache_key: str, codec: str) -> Path:
        return self._user_cache_dir() / f"{cache_key}.{codec}"

    def synthesize(
        self,
        text: str,
        *,
        language_code: Optional[str] = None,
        speaker: Optional[str] = None,
        codec: Optional[str] = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        pace: Optional[float] = None,
        pitch: float = DEFAULT_PITCH,
        loudness: float = DEFAULT_LOUDNESS,
        filename_stem: str = "donesprint-voice",
        auto_truncate: bool = False,
        use_cache: bool = True,
        save_metadata: bool = True,
    ) -> VoiceSynthesisResult:
        """Synthesize text into audio bytes via Bulbul v4 Flash with local disk caching."""
        prefs = get_preferred_voice_settings(self.db)
        raw_lang = language_code if language_code is not None else prefs["language_code"]
        raw_speaker = speaker if speaker is not None else (
            default_speaker_for_language(raw_lang) if language_code and language_code != prefs["language_code"] else prefs["speaker"]
        )
        raw_codec = codec if codec is not None else prefs["codec"]
        raw_pace = float(pace) if pace is not None else float(prefs["pace"])

        clean_lang, clean_speaker, clean_codec, clean_rate = validate_tts_params(
            language_code=raw_lang,
            speaker=raw_speaker,
            codec=raw_codec,
            sample_rate=sample_rate,
            pace=raw_pace,
            pitch=float(pitch),
            loudness=float(loudness),
        )
        spoken_text, truncated = prepare_speech_text(text, max_chars=REST_MAX_CHARS, auto_truncate=auto_truncate)
        model = self.get_model()
        mime_type = ALLOWED_TTS_CODECS[clean_codec]
        safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "-", filename_stem or "donesprint-voice").strip("-") or "donesprint-voice"
        out_filename = f"{safe_stem}.{clean_codec}"

        cache_key = compute_tts_cache_key(
            text=spoken_text,
            model=model,
            language_code=clean_lang,
            speaker=clean_speaker,
            codec=clean_codec,
            sample_rate=clean_rate,
            pace=raw_pace,
            pitch=float(pitch),
            loudness=float(loudness),
        )
        cache_file = self._cache_path(cache_key, clean_codec)

        if use_cache and cache_file.is_file():
            cached_bytes = cache_file.read_bytes()
            if cached_bytes:
                duration_sec = inspect_wav_duration(cached_bytes) if clean_codec == "wav" else None
                return VoiceSynthesisResult(
                    audio_bytes=cached_bytes,
                    mime_type=mime_type,
                    codec=clean_codec,
                    filename=out_filename,
                    model=model,
                    speaker=clean_speaker,
                    language_code=clean_lang,
                    sample_rate=clean_rate,
                    char_count=len(spoken_text),
                    duration_sec=duration_sec,
                    file_size_bytes=len(cached_bytes),
                    request_id=None,
                    latency_ms=0,
                    cache_key=cache_key,
                    cached=True,
                    truncated=truncated,
                    spoken_text=spoken_text,
                    interaction_id=None,
                )

        t0 = time.perf_counter()
        try:
            sdk_client = self.ai.get_sdk_client()
            response = sdk_client.text_to_speech.convert(
                text=spoken_text,
                language_code=clean_lang,
                speaker=clean_speaker,
                model=model,
                output_audio_codec=clean_codec,
                speech_sample_rate=clean_rate,
                pace=raw_pace,
                pitch=float(pitch),
                loudness=float(loudness),
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)

            audios = getattr(response, "audios", None)
            if not audios or not audios[0]:
                raise SarvamServiceError("Bulbul v4 Flash returned empty audio. Please try again.")

            try:
                audio_bytes = base64.b64decode(audios[0])
            except Exception as exc:
                raise SarvamServiceError("Failed to decode audio returned by Bulbul v4 Flash.") from exc

            if not audio_bytes:
                raise SarvamServiceError("Bulbul v4 Flash returned 0 bytes of audio.")

            if use_cache:
                try:
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    cache_file.write_bytes(audio_bytes)
                except OSError:
                    pass

            duration_sec = inspect_wav_duration(audio_bytes) if clean_codec == "wav" else None
            request_id = getattr(response, "request_id", None)

            interaction_id: Optional[int] = None
            if save_metadata:
                interaction_id = self._save_interaction(
                    model=model,
                    mode=f"{clean_speaker}|{clean_codec}",
                    language_code=clean_lang,
                    transcript=spoken_text[:500],
                    audio_filename=out_filename,
                    audio_duration_sec=duration_sec,
                    file_size_bytes=len(audio_bytes),
                    request_id=str(request_id) if request_id else None,
                    latency_ms=latency_ms,
                    status="success",
                    error_message=None,
                )

            self.ai.record_usage(
                feature="text_to_speech",
                model=model,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                success=True,
                latency_ms=latency_ms,
            )

            return VoiceSynthesisResult(
                audio_bytes=audio_bytes,
                mime_type=mime_type,
                codec=clean_codec,
                filename=out_filename,
                model=model,
                speaker=clean_speaker,
                language_code=clean_lang,
                sample_rate=clean_rate,
                char_count=len(spoken_text),
                duration_sec=duration_sec,
                file_size_bytes=len(audio_bytes),
                request_id=str(request_id) if request_id else None,
                latency_ms=latency_ms,
                cache_key=cache_key,
                cached=False,
                truncated=truncated,
                spoken_text=spoken_text,
                interaction_id=interaction_id,
            )
        except (SarvamConfigError, VoiceValidationError, SarvamServiceError) as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            self._safe_record_failure(model, f"{clean_speaker}|{clean_codec}", clean_lang, out_filename, latency_ms, str(exc))
            raise
        except Exception as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            friendly = self.ai.translate_error(exc)
            self._safe_record_failure(model, f"{clean_speaker}|{clean_codec}", clean_lang, out_filename, latency_ms, friendly)
            raise SarvamServiceError(friendly) from exc

    def _safe_record_failure(
        self,
        model: str,
        mode: str,
        lang: str,
        filename: str,
        latency_ms: int,
        error_msg: str,
    ) -> None:
        try:
            self._save_interaction(
                model=model,
                mode=mode,
                language_code=lang,
                transcript="",
                audio_filename=filename,
                audio_duration_sec=None,
                file_size_bytes=0,
                request_id=None,
                latency_ms=latency_ms,
                status="failed",
                error_message=error_msg,
            )
        except Exception:
            pass
        self.ai.record_usage(
            feature="text_to_speech",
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
        language_code: str,
        transcript: str,
        audio_filename: str,
        audio_duration_sec: Optional[float],
        file_size_bytes: int,
        request_id: Optional[str],
        latency_ms: int,
        status: str,
        error_message: Optional[str],
    ) -> int:
        return self.db.insert_row(
            "voice_interactions",
            {
                "direction": "tts",
                "model": model,
                "mode": mode,
                "language_code": language_code,
                "language_probability": None,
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

    def list_recent_syntheses(self, limit: int = 10) -> list[dict[str, Any]]:
        return self.db.select_rows(
            "voice_interactions",
            filters={"direction": "tts"},
            order_by="created_at",
            desc=True,
            limit=int(limit),
        )

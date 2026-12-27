"""Milestone 12: Independent Multilingual Translation Service using Mayura & Sarvam Translate.

Uses `client.text.translate(...)` and `client.text.identify_language(...)` via the
shared `SarvamClientService` SDK client (never forces translation through chat
completions). Supports:
  - `mayura:v1` (11 languages including English, auto-detect, conversational &
    code-mixed styles, 1,000-character REST limit per chunk)
  - `sarvam-translate:v1` (all 22 scheduled Indian languages + English, formal
    style, 2,000-character REST limit per chunk)
  - Safe automatic model routing when a requested language is outside Mayura's 11
  - Sentence-boundary chunking for longer texts so content is never truncated
  - International numerals by default to preserve dates, numbers, and timers
  - Original-text preservation alongside translated content
  - Structured helpers that translate ONLY user-facing prose, never internal
    tool names, step IDs, JSON keys, dependencies, or execution arguments
  - Metadata persistence in `translation_logs` and `api_usage_logs`
"""

from __future__ import annotations

import re
import time
from typing import Any, Optional

from pydantic import BaseModel, Field

from database.db import Database, get_db, utc_now_iso
from services.sarvam_client import (
    SarvamClientService,
    SarvamConfigError,
    SarvamServiceError,
    get_sarvam_client,
)

DEFAULT_TRANSLATION_MODEL = "mayura:v1"
DEFAULT_FORMAL_TRANSLATION_MODEL = "sarvam-translate:v1"
DEFAULT_PREFERRED_LANGUAGE = "en-IN"
DEFAULT_TRANSLATION_MODE = "code-mixed"

MAYURA_MAX_CHARS = 1000
SARVAM_TRANSLATE_MAX_CHARS = 2000

MAYURA_LANGUAGES: dict[str, str] = {
    "en-IN": "English (en-IN)",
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

EXTENDED_INDIAN_LANGUAGES: dict[str, str] = {
    "as-IN": "Assamese (as-IN)",
    "brx-IN": "Bodo (brx-IN)",
    "doi-IN": "Dogri (doi-IN)",
    "kok-IN": "Konkani (kok-IN)",
    "ks-IN": "Kashmiri (ks-IN)",
    "mai-IN": "Maithili (mai-IN)",
    "mni-IN": "Manipuri (mni-IN)",
    "ne-IN": "Nepali (ne-IN)",
    "sa-IN": "Sanskrit (sa-IN)",
    "sat-IN": "Santali (sat-IN)",
    "sd-IN": "Sindhi (sd-IN)",
    "ur-IN": "Urdu (ur-IN)",
}

ALL_TRANSLATION_LANGUAGES: dict[str, str] = {
    **MAYURA_LANGUAGES,
    **EXTENDED_INDIAN_LANGUAGES,
}

SUPPORTED_TRANSLATION_MODELS: list[str] = [
    "mayura:v1",
    "sarvam-translate:v1",
]

TRANSLATION_MODES: list[tuple[str, str]] = [
    ("code-mixed", "Code-mixed (keeps English tech terms natural)"),
    ("modern-colloquial", "Modern conversational"),
    ("formal", "Formal (official / professional)"),
    ("classic-colloquial", "Classic colloquial"),
]

ALLOWED_MODES: set[str] = {k for k, _ in TRANSLATION_MODES}
ALLOWED_OUTPUT_SCRIPTS: set[str] = {"roman", "fully-native", "spoken-form-in-native"}
ALLOWED_NUMERALS: set[str] = {"international", "native"}


class TranslationValidationError(SarvamServiceError):
    """Raised when translation input, language, model, or mode parameters are invalid."""


class TranslationResult(BaseModel):
    """Validated translation result keeping original text alongside translated text."""

    original_text: str
    translated_text: str
    model: str
    mode: str
    source_language: str
    detected_language: Optional[str] = None
    target_language: str
    numerals_format: str = "international"
    chunk_count: int = 1
    auto_routed_model: bool = False
    request_id: Optional[str] = None
    latency_ms: int = 0
    feature_context: str = "general"
    log_id: Optional[int] = None


def get_preferred_translation_settings(db: Optional[Database] = None) -> dict[str, str]:
    """Read saved multilingual preferences from user_settings in a single batched query."""
    store = db if db is not None else get_db()
    vals = store.get_settings_many(("preferred_language", "translation_model", "translation_mode"))
    lang = (vals.get("preferred_language") or DEFAULT_PREFERRED_LANGUAGE).strip()
    if lang not in ALL_TRANSLATION_LANGUAGES:
        lang = DEFAULT_PREFERRED_LANGUAGE

    model = (vals.get("translation_model") or DEFAULT_TRANSLATION_MODEL).strip()
    if model not in SUPPORTED_TRANSLATION_MODELS:
        model = DEFAULT_TRANSLATION_MODEL

    mode = (vals.get("translation_mode") or DEFAULT_TRANSLATION_MODE).strip()
    if mode not in ALLOWED_MODES:
        mode = DEFAULT_TRANSLATION_MODE

    return {
        "preferred_language": lang,
        "translation_model": model,
        "translation_mode": mode,
    }


def select_translation_model(
    *,
    source_language: str,
    target_language: str,
    preferred_model: str = DEFAULT_TRANSLATION_MODEL,
    mode: str = DEFAULT_TRANSLATION_MODE,
) -> tuple[str, str, bool]:
    """Choose the right Sarvam translation model respecting Mayura's 11-language boundary.

    Returns `(model, effective_mode, auto_routed)`.
    """
    src = (source_language or "auto").strip()
    tgt = (target_language or DEFAULT_PREFERRED_LANGUAGE).strip()
    req_model = (preferred_model or DEFAULT_TRANSLATION_MODEL).strip()
    req_mode = (mode or DEFAULT_TRANSLATION_MODE).strip()

    needs_extended = tgt not in MAYURA_LANGUAGES or (src != "auto" and src not in MAYURA_LANGUAGES)
    if needs_extended:
        return (
            DEFAULT_FORMAL_TRANSLATION_MODEL,
            "formal",
            req_model != DEFAULT_FORMAL_TRANSLATION_MODEL,
        )
    if req_model == DEFAULT_FORMAL_TRANSLATION_MODEL:
        return DEFAULT_FORMAL_TRANSLATION_MODEL, "formal", False
    return DEFAULT_TRANSLATION_MODEL, (req_mode if req_mode in ALLOWED_MODES else DEFAULT_TRANSLATION_MODE), False


def split_text_for_translation(text: str, max_chars: int) -> list[str]:
    """Split text cleanly at paragraph, sentence, or word boundaries within `max_chars`."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    remaining = cleaned
    while remaining:
        if len(remaining) <= max_chars:
            chunks.append(remaining.strip())
            break
        window = remaining[:max_chars]
        # Prefer paragraph break, then sentence terminator, then whitespace
        cut = max(
            window.rfind("\n\n"),
            window.rfind("\n"),
            window.rfind(". "),
            window.rfind("! "),
            window.rfind("? "),
            window.rfind("। "),
        )
        if cut >= int(max_chars * 0.4):
            piece = remaining[: cut + 1].strip()
            remaining = remaining[cut + 1 :].strip()
        else:
            space = window.rfind(" ")
            if space > 0:
                piece = remaining[:space].strip()
                remaining = remaining[space + 1 :].strip()
            else:
                piece = remaining[:max_chars].strip()
                remaining = remaining[max_chars:].strip()
        if piece:
            chunks.append(piece)
    return chunks


class TranslationService:
    """Dedicated Mayura & Sarvam Translate service with routing, chunking, and audit logging."""

    def __init__(
        self,
        ai_client: Optional[SarvamClientService] = None,
        db: Optional[Database] = None,
        mayura_model: Optional[str] = None,
        formal_model: Optional[str] = None,
    ) -> None:
        self._ai = ai_client
        self._db = db
        self._explicit_mayura = mayura_model
        self._explicit_formal = formal_model

    @property
    def ai(self) -> SarvamClientService:
        return self._ai if self._ai is not None else get_sarvam_client()

    @property
    def db(self) -> Database:
        return self._db if self._db is not None else get_db()

    def get_mayura_model(self) -> str:
        if self._explicit_mayura:
            return self._explicit_mayura.strip()
        return self.ai.resolve_model_id(
            "SARVAM_TRANSLATION_MODEL",
            DEFAULT_TRANSLATION_MODEL,
            setting_key="sarvam_translation_model",
        )

    def get_formal_model(self) -> str:
        if self._explicit_formal:
            return self._explicit_formal.strip()
        return self.ai.resolve_model_id(
            "SARVAM_FORMAL_TRANSLATION_MODEL",
            DEFAULT_FORMAL_TRANSLATION_MODEL,
            setting_key="sarvam_formal_translation_model",
        )

    def identify_language(self, text: str) -> tuple[Optional[str], Optional[str]]:
        """Identify input language and script via Sarvam Text API (`identify_language`)."""
        clean = (text or "").strip()
        if not clean:
            return None, None
        sdk_client = self.ai.get_sdk_client()
        resp = sdk_client.text.identify_language(input=clean[:500])
        lang_code = getattr(resp, "language_code", None)
        script_code = getattr(resp, "script_code", None)
        return (str(lang_code) if lang_code else None), (str(script_code) if script_code else None)

    def translate(
        self,
        text: str,
        *,
        target_language: Optional[str] = None,
        source_language: str = "auto",
        model: Optional[str] = None,
        mode: Optional[str] = None,
        output_script: Optional[str] = None,
        numerals_format: str = "international",
        feature_context: str = "general",
        save_log: bool = True,
    ) -> TranslationResult:
        """Translate text while preserving original text, numerals, and technical terms."""
        original = (text or "").strip()
        if not original:
            raise TranslationValidationError("Cannot translate empty text.")

        prefs = get_preferred_translation_settings(self.db)
        src_lang = (source_language or "auto").strip()
        tgt_lang = (target_language or prefs["preferred_language"]).strip()

        if tgt_lang not in ALL_TRANSLATION_LANGUAGES:
            raise TranslationValidationError(
                f"Unsupported target language '{tgt_lang}'. Supported count: {len(ALL_TRANSLATION_LANGUAGES)}."
            )
        if src_lang != "auto" and src_lang not in ALL_TRANSLATION_LANGUAGES:
            raise TranslationValidationError(f"Unsupported source language '{src_lang}'.")

        req_numerals = (numerals_format or "international").strip().lower()
        if req_numerals not in ALLOWED_NUMERALS:
            raise TranslationValidationError("numerals_format must be 'international' or 'native'.")

        if output_script and output_script not in ALLOWED_OUTPUT_SCRIPTS:
            raise TranslationValidationError(
                f"Invalid output_script '{output_script}'. Allowed: {sorted(ALLOWED_OUTPUT_SCRIPTS)}."
            )

        # Short-circuit identical explicit languages (0 API calls)
        if src_lang != "auto" and src_lang == tgt_lang:
            return TranslationResult(
                original_text=original,
                translated_text=original,
                model="passthrough",
                mode="none",
                source_language=src_lang,
                detected_language=src_lang,
                target_language=tgt_lang,
                numerals_format=req_numerals,
                chunk_count=1,
                feature_context=feature_context,
            )

        req_model = (model or prefs["translation_model"]).strip()
        if req_model not in SUPPORTED_TRANSLATION_MODELS:
            raise TranslationValidationError(
                f"Unsupported translation model '{req_model}'. Allowed: {SUPPORTED_TRANSLATION_MODELS}."
            )
        req_mode = (mode or prefs["translation_mode"]).strip()
        if req_mode not in ALLOWED_MODES:
            raise TranslationValidationError(f"Unsupported translation mode '{req_mode}'.")

        resolved_model, effective_mode, auto_routed = select_translation_model(
            source_language=src_lang,
            target_language=tgt_lang,
            preferred_model=req_model,
            mode=req_mode,
        )
        # Apply configured env/setting overrides for model IDs
        api_model = self.get_mayura_model() if resolved_model == DEFAULT_TRANSLATION_MODEL else self.get_formal_model()
        max_chars = MAYURA_MAX_CHARS if resolved_model == DEFAULT_TRANSLATION_MODEL else SARVAM_TRANSLATE_MAX_CHARS
        chunks = split_text_for_translation(original, max_chars=max_chars)

        t0 = time.perf_counter()
        effective_src = src_lang
        detected_lang: Optional[str] = None
        last_request_id: Optional[str] = None

        try:
            sdk_client = self.ai.get_sdk_client()

            # sarvam-translate:v1 does not accept source_language_code='auto'
            if resolved_model == DEFAULT_FORMAL_TRANSLATION_MODEL and effective_src == "auto":
                detected_lang, _ = self.identify_language(original)
                effective_src = detected_lang if (detected_lang in ALL_TRANSLATION_LANGUAGES) else "en-IN"
                if effective_src == tgt_lang:
                    return TranslationResult(
                        original_text=original,
                        translated_text=original,
                        model="passthrough",
                        mode="none",
                        source_language=src_lang,
                        detected_language=detected_lang,
                        target_language=tgt_lang,
                        numerals_format=req_numerals,
                        chunk_count=1,
                        feature_context=feature_context,
                    )

            translated_parts: list[str] = []
            for chunk in chunks:
                kwargs: dict[str, Any] = {
                    "input": chunk,
                    "source_language_code": effective_src,
                    "target_language_code": tgt_lang,
                    "model": api_model,
                    "numerals_format": req_numerals,
                }
                if resolved_model == DEFAULT_TRANSLATION_MODEL:
                    kwargs["mode"] = effective_mode
                    if output_script:
                        kwargs["output_script"] = output_script

                response = sdk_client.text.translate(**kwargs)
                part = str(getattr(response, "translated_text", "") or "").strip()
                if not part:
                    raise SarvamServiceError("Sarvam translation returned empty text. Original text preserved.")
                resp_src = getattr(response, "source_language_code", None)
                if resp_src and not detected_lang:
                    detected_lang = str(resp_src)
                req_id = getattr(response, "request_id", None)
                if req_id:
                    last_request_id = str(req_id)
                translated_parts.append(part)

            latency_ms = int((time.perf_counter() - t0) * 1000)
            merged = " ".join(translated_parts).strip()

            log_id: Optional[int] = None
            if save_log:
                log_id = self._save_log(
                    model=api_model,
                    mode=effective_mode,
                    source_language=effective_src,
                    detected_language=detected_lang,
                    target_language=tgt_lang,
                    feature_context=feature_context,
                    original_text=original[:2000],
                    translated_text=merged[:2000],
                    numerals_format=req_numerals,
                    chunk_count=len(chunks),
                    request_id=last_request_id,
                    latency_ms=latency_ms,
                    status="success",
                    error_message=None,
                )

            self.ai.record_usage(
                feature="translation",
                model=api_model,
                success=True,
                latency_ms=latency_ms,
            )

            return TranslationResult(
                original_text=original,
                translated_text=merged,
                model=api_model,
                mode=effective_mode,
                source_language=effective_src,
                detected_language=detected_lang,
                target_language=tgt_lang,
                numerals_format=req_numerals,
                chunk_count=len(chunks),
                auto_routed_model=auto_routed,
                request_id=last_request_id,
                latency_ms=latency_ms,
                feature_context=feature_context,
                log_id=log_id,
            )
        except (SarvamConfigError, TranslationValidationError, SarvamServiceError) as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            self._safe_record_failure(
                api_model, effective_mode, effective_src, tgt_lang, feature_context,
                original, req_numerals, len(chunks), latency_ms, str(exc),
            )
            raise
        except Exception as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            friendly = self.ai.translate_error(exc)
            self._safe_record_failure(
                api_model, effective_mode, effective_src, tgt_lang, feature_context,
                original, req_numerals, len(chunks), latency_ms, friendly,
            )
            raise SarvamServiceError(friendly) from exc

    # ─────────────────────────────────────────────────────────────────────────
    # Structured prose translators (NEVER alter tool names, IDs, or JSON args)
    # ─────────────────────────────────────────────────────────────────────────

    def _translate_lines_batch(
        self,
        items: list[str],
        *,
        target_language: str,
        source_language: str,
        model: Optional[str],
        mode: Optional[str],
        feature_context: str,
    ) -> tuple[list[str], TranslationResult]:
        """Translate a list of short UI strings cleanly using one or minimal calls."""
        clean_items = [str(i or "").strip() for i in items]
        non_empty_indices = [idx for idx, val in enumerate(clean_items) if val]
        if not non_empty_indices:
            dummy = TranslationResult(
                original_text="",
                translated_text="",
                model="passthrough",
                mode="none",
                source_language=source_language,
                target_language=target_language,
                feature_context=feature_context,
            )
            return clean_items, dummy

        sep = "\n|||\n"
        joined = sep.join(clean_items[idx] for idx in non_empty_indices)
        res = self.translate(
            joined,
            target_language=target_language,
            source_language=source_language,
            model=model,
            mode=mode,
            feature_context=feature_context,
        )
        parts = [p.strip() for p in re.split(r"\s*\|\|\|\s*", res.translated_text)]
        out = list(clean_items)
        if len(parts) == len(non_empty_indices):
            for idx, translated_val in zip(non_empty_indices, parts):
                out[idx] = translated_val
        else:
            # Safe fallback if separator was altered: translate each item individually
            for idx in non_empty_indices:
                single = self.translate(
                    clean_items[idx],
                    target_language=target_language,
                    source_language=source_language,
                    model=model,
                    mode=mode,
                    feature_context=feature_context,
                )
                out[idx] = single.translated_text
        return out, res

    def translate_task_analysis(
        self,
        analysis: dict[str, Any],
        *,
        target_language: str,
        source_language: str = "en-IN",
        model: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> tuple[dict[str, Any], TranslationResult]:
        """Translate user-facing Task Analysis prose while keeping keys/enums/scores intact."""
        scalar_keys = [
            "task_summary",
            "blocker_explanation",
            "recommended_intervention",
            "first_action",
            "success_criteria",
        ]
        steps = [str(s) for s in (analysis.get("action_steps") or [])]
        missing = [str(m) for m in (analysis.get("missing_information") or [])]

        batch = [str(analysis.get(k, "")) for k in scalar_keys] + steps + missing
        translated_batch, meta = self._translate_lines_batch(
            batch,
            target_language=target_language,
            source_language=source_language,
            model=model,
            mode=mode,
            feature_context="task_analysis",
        )
        out: dict[str, Any] = {}
        pos = 0
        for k in scalar_keys:
            out[k] = translated_batch[pos]
            pos += 1
        out["action_steps"] = translated_batch[pos : pos + len(steps)]
        pos += len(steps)
        out["missing_information"] = translated_batch[pos : pos + len(missing)]
        # Preserve original labels/metadata alongside translated content
        out["detected_blocker"] = analysis.get("detected_blocker", "")
        out["estimated_time"] = analysis.get("estimated_time", "")
        return out, meta

    def translate_agent_plan(
        self,
        plan_data: dict[str, Any],
        *,
        target_language: str,
        source_language: str = "en-IN",
        model: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> tuple[dict[str, Any], TranslationResult]:
        """Translate ONLY display prose of an AgentPlan (NEVER tool_name, step_id, depends_on, or arguments)."""
        steps = plan_data.get("steps") or []
        batch: list[str] = [str(plan_data.get("goal", "")), str(plan_data.get("summary", ""))]
        for step in steps:
            batch.append(str(step.get("title", "")))
            batch.append(str(step.get("rationale", "")))

        translated_batch, meta = self._translate_lines_batch(
            batch,
            target_language=target_language,
            source_language=source_language,
            model=model,
            mode=mode,
            feature_context="agent_plan",
        )
        translated_steps: dict[str, dict[str, str]] = {}
        pos = 2
        for step in steps:
            sid = str(step.get("step_id", ""))
            translated_steps[sid] = {
                "title": translated_batch[pos],
                "rationale": translated_batch[pos + 1],
            }
            pos += 2

        return {
            "goal": translated_batch[0],
            "summary": translated_batch[1],
            "steps": translated_steps,
        }, meta

    def translate_insights_report(
        self,
        report: dict[str, Any],
        *,
        target_language: str,
        source_language: str = "en-IN",
        model: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> tuple[dict[str, Any], TranslationResult]:
        """Translate Productivity Insights prose while keeping computed metrics untouched."""
        patterns = [str(p) for p in (report.get("patterns_detected") or [])]
        adjustments = [str(a) for a in (report.get("actionable_adjustments") or [])]
        batch = [
            str(report.get("executive_summary", "")),
            str(report.get("recommended_next_experiment", "")),
        ] + patterns + adjustments

        translated_batch, meta = self._translate_lines_batch(
            batch,
            target_language=target_language,
            source_language=source_language,
            model=model,
            mode=mode,
            feature_context="productivity_insights",
        )
        pos = 2
        t_patterns = translated_batch[pos : pos + len(patterns)]
        pos += len(patterns)
        t_adjustments = translated_batch[pos : pos + len(adjustments)]
        return {
            "executive_summary": translated_batch[0],
            "recommended_next_experiment": translated_batch[1],
            "patterns_detected": t_patterns,
            "actionable_adjustments": t_adjustments,
        }, meta

    def _safe_record_failure(
        self,
        model: str,
        mode: str,
        src: str,
        tgt: str,
        feature_context: str,
        original_text: str,
        numerals: str,
        chunks: int,
        latency_ms: int,
        error_msg: str,
    ) -> None:
        try:
            self._save_log(
                model=model,
                mode=mode,
                source_language=src,
                detected_language=None,
                target_language=tgt,
                feature_context=feature_context,
                original_text=original_text[:2000],
                translated_text="",
                numerals_format=numerals,
                chunk_count=chunks,
                request_id=None,
                latency_ms=latency_ms,
                status="failed",
                error_message=error_msg,
            )
        except Exception:
            pass
        self.ai.record_usage(
            feature="translation",
            model=model,
            success=False,
            error_message=error_msg,
            latency_ms=latency_ms,
        )

    def _save_log(
        self,
        *,
        model: str,
        mode: str,
        source_language: str,
        detected_language: Optional[str],
        target_language: str,
        feature_context: str,
        original_text: str,
        translated_text: str,
        numerals_format: str,
        chunk_count: int,
        request_id: Optional[str],
        latency_ms: int,
        status: str,
        error_message: Optional[str],
    ) -> int:
        return int(
            self.db.insert_row(
                "translation_logs",
                {
                    "model": model,
                    "mode": mode,
                    "source_language": source_language,
                    "detected_language": detected_language,
                    "target_language": target_language,
                    "feature_context": feature_context,
                    "original_text": original_text,
                    "translated_text": translated_text,
                    "numerals_format": numerals_format,
                    "chunk_count": int(chunk_count),
                    "request_id": request_id,
                    "latency_ms": int(latency_ms),
                    "status": status,
                    "error_message": (error_message or "")[:500] if error_message else None,
                    "created_at": utc_now_iso(),
                },
            )
            or 0
        )

    def list_recent_translations(self, limit: int = 10) -> list[dict[str, Any]]:
        return self.db.select_rows(
            "translation_logs",
            order_by="created_at",
            desc=True,
            limit=int(limit),
        )

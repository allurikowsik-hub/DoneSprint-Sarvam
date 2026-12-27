"""Unified inline Task Intake message composer for DoneSprint (Milestone 23).

Combines multiline text entry, direct microphone voice capture (Saaras v4 auto-detect),
and direct native document upload (Sarvam Vision) inside one clean, rounded composer
without dropdowns, nested expanders, or exposed technical metadata.
"""

from __future__ import annotations

import hashlib
import html
import logging
from pathlib import Path
from typing import Any, Callable, Optional

import streamlit as st

from app.presenters import (
    format_readable_extraction_summary,
    friendly_file_type,
    sanitize_error_for_user,
)
from services.document_service import DocumentService, DocumentValidationError
from services.sarvam_client import SarvamServiceError
from services.speech_service import SpeechService, SpeechValidationError, compute_audio_hash

_LOGGER = logging.getLogger("donesprint.composer")


def _extract_audio_bytes_and_name(audio_val: Any) -> tuple[bytes, str, Optional[str]]:
    if isinstance(audio_val, (bytes, bytearray)):
        return bytes(audio_val), "recording.wav", "audio/wav"
    if hasattr(audio_val, "getvalue"):
        raw = bytes(audio_val.getvalue())
    elif hasattr(audio_val, "read"):
        raw = bytes(audio_val.read())
    else:
        raw = bytes(audio_val or b"")
    fname = Path(str(getattr(audio_val, "name", "recording.wav") or "recording.wav")).name
    mime = getattr(audio_val, "type", None) or "audio/wav"
    return raw, fname, mime


def transcribe_composer_audio(
    audio_bytes: bytes,
    *,
    filename: str = "recording.wav",
    mime_type: Optional[str] = "audio/wav",
    text_key: str = "ov_workspace_task_input",
    key_prefix: str = "ov",
    speech_service: Optional[SpeechService] = None,
    apply_pending_only: bool = False,
) -> tuple[bool, str]:
    """Transcribe recorded audio and place editable text into the composer."""
    if not audio_bytes:
        msg = "No audio was captured. Please try speaking again."
        st.session_state[f"{key_prefix}_voice_error"] = msg
        return False, msg

    svc = speech_service or SpeechService()
    try:
        res = svc.transcribe_audio_bytes(
            audio_bytes,
            filename=Path(filename).name,
            mime_type=mime_type,
            mode="codemix",
            language_code="unknown",
        )
        transcript = (res.transcript or "").strip()
        if not transcript:
            msg = "We couldn't catch any words in that recording. Please try speaking again."
            st.session_state[f"{key_prefix}_voice_error"] = msg
            return False, msg

        existing = str(st.session_state.get(text_key, "") or "").strip()
        updated = transcript if not existing else f"{existing} {transcript}"
        if apply_pending_only:
            # Widget `text_key` is already instantiated in this run; apply on next rerun before st.text_area.
            st.session_state[f"{key_prefix}_pending_task_text"] = updated
        else:
            st.session_state[text_key] = updated
        st.session_state["ov_task_input_draft"] = updated
        st.session_state["task_input_draft"] = updated
        st.session_state[f"{key_prefix}_intake_source"] = "voice"
        st.session_state[f"{key_prefix}_recording"] = False
        st.session_state[f"{key_prefix}_voice_error"] = ""
        st.session_state[f"{key_prefix}_voice_notice"] = (
            "Voice note transcribed below — review or edit it before submitting."
        )
        return True, transcript
    except (SpeechValidationError, SarvamServiceError, Exception) as exc:
        _LOGGER.exception("Voice transcription failed (%s)", type(exc).__name__)
        friendly = sanitize_error_for_user(exc, context="voice")
        st.session_state[f"{key_prefix}_voice_error"] = friendly
        st.session_state[f"{key_prefix}_voice_notice"] = ""
        st.session_state[f"{key_prefix}_recording"] = False
        return False, friendly


def process_composer_document(
    file_bytes: bytes,
    *,
    filename: str,
    mime_type: Optional[str] = None,
    key_prefix: str = "ov",
    doc_service: Optional[DocumentService] = None,
) -> tuple[bool, Optional[dict[str, Any]], str]:
    """Process an uploaded document cleanly and store readable summary for user review."""
    clean_name = Path(filename or "document.pdf").name
    svc = doc_service or DocumentService()
    try:
        job_or_id = svc.submit_parse_job(
            file_bytes=file_bytes,
            filename=clean_name,
            mime_type=mime_type,
            output_format="md",
        )
        job_id = str(getattr(job_or_id, "job_id", job_or_id))
        svc.poll_until_terminal(job_id)
        ext_res = svc.fetch_and_save_result(job_id, output_format="md")
        ext_data = ext_res.model_dump() if hasattr(ext_res, "model_dump") else dict(ext_res)
        brief = svc.analyze_document_for_execution(ext_data)
        summary_dict = format_readable_extraction_summary(ext_data)
        suggested_prompt = (
            getattr(brief, "suggested_task_prompt", None)
            or getattr(brief, "suggested_agent_goal", None)
            or ""
        ).strip()

        ext_data["suggested_task_prompt"] = suggested_prompt
        ext_data["action_brief"] = brief.model_dump() if hasattr(brief, "model_dump") else dict(brief)
        ext_data["readable_summary"] = summary_dict

        st.session_state["last_doc_extraction"] = ext_data
        st.session_state["doc_source_reference"] = clean_name
        st.session_state[f"{key_prefix}_doc_error"] = ""
        st.session_state[f"{key_prefix}_doc_confirmed"] = False
        return True, ext_data, "Document processed. Review the summary and confirm below."
    except (DocumentValidationError, SarvamServiceError, Exception) as exc:
        friendly = sanitize_error_for_user(exc, context="document")
        st.session_state[f"{key_prefix}_doc_error"] = friendly
        return False, None, friendly


def clear_composer_attachment(key_prefix: str = "ov") -> None:
    """Clear attached document state before task submission."""
    st.session_state.pop(f"{key_prefix}_attachment", None)
    st.session_state.pop(f"{key_prefix}_doc_hash", None)
    st.session_state[f"{key_prefix}_doc_error"] = ""
    st.session_state[f"{key_prefix}_doc_confirmed"] = False
    st.session_state["doc_source_reference"] = ""
    st.session_state["last_doc_extraction"] = None
    if st.session_state.get(f"{key_prefix}_intake_source") == "document":
        st.session_state[f"{key_prefix}_intake_source"] = "text"


def render_task_composer(
    *,
    key_prefix: str = "ov",
    text_key: str = "ov_workspace_task_input",
    submit_key: str = "ov_run_contract_btn",
    submit_label: str = "Analyze Task →",
    placeholder: str = "Tell DoneSprint what you've been postponing, or record voice / attach a file below...",
    examples: Optional[list[str]] = None,
    right_action_fn: Optional[Callable[[], None]] = None,
) -> Optional[dict[str, Any]]:
    """Render the unified inline message composer and return submission info when clicked."""
    rec_key = f"{key_prefix}_recording"
    att_key = f"{key_prefix}_attachment"
    hash_key = f"{key_prefix}_doc_hash"
    uploader_ver_key = f"{key_prefix}_uploader_ver"

    if uploader_ver_key not in st.session_state:
        st.session_state[uploader_ver_key] = 0

    pending_text_key = f"{key_prefix}_pending_task_text"

    # Apply staged transcript/document/example text BEFORE instantiating st.text_area
    if pending_text_key in st.session_state:
        st.session_state[text_key] = str(st.session_state.pop(pending_text_key) or "")
    elif text_key not in st.session_state:
        seed = st.session_state.get("ov_task_input_draft") or st.session_state.get("task_input_draft", "")
        st.session_state[text_key] = str(seed or "")

    is_recording = bool(st.session_state.get(rec_key, False))
    marker_cls = "ds-composer-marker recording" if is_recording else "ds-composer-marker"

    with st.container(border=True):
        st.markdown(f'<span class="{marker_cls}"></span>', unsafe_allow_html=True)

        task_input = st.text_area(
            "Describe your unfinished task",
            placeholder=placeholder,
            height=88,
            key=text_key,
            label_visibility="collapsed",
        )

        # Clear recording indicator + native browser audio capture when active
        if is_recording:
            st.markdown(
                '<div class="ds-rec-indicator"><span class="ds-rec-dot"></span> '
                "Voice recorder ready — press the mic below to record (up to 30s), then press its Stop square to transcribe.</div>",
                unsafe_allow_html=True,
            )
            try:
                audio_val = st.audio_input(
                    "Speak your task",
                    key=f"{key_prefix}_audio_input",
                    label_visibility="collapsed",
                )
                if audio_val is not None:
                    audio_bytes, fname, mime = _extract_audio_bytes_and_name(audio_val)
                    ahash = compute_audio_hash(audio_bytes)
                    if ahash and ahash != st.session_state.get(f"{key_prefix}_last_audio_hash"):
                        st.session_state[f"{key_prefix}_last_audio_hash"] = ahash
                        with st.spinner("Transcribing your voice note…"):
                            ok, _ = transcribe_composer_audio(
                                audio_bytes,
                                filename=fname,
                                mime_type=mime,
                                text_key=text_key,
                                key_prefix=key_prefix,
                                apply_pending_only=True,
                            )
                        if ok:
                            st.rerun()
            except Exception as exc:
                st.session_state[f"{key_prefix}_voice_error"] = sanitize_error_for_user(exc, context="voice")
                st.session_state[rec_key] = False

        if st.session_state.get(f"{key_prefix}_voice_error"):
            st.error(st.session_state[f"{key_prefix}_voice_error"])
        elif st.session_state.get(f"{key_prefix}_voice_notice"):
            st.caption(st.session_state[f"{key_prefix}_voice_notice"])

        # Clean attachment preview chip + removal + readable extracted review
        att = st.session_state.get(att_key)
        ext = st.session_state.get("last_doc_extraction")
        if isinstance(att, dict):
            clean_name = Path(str(att.get("filename") or "document")).name
            safe_name = html.escape(clean_name)
            size_kb = max(1, round(int(att.get("size_bytes", 0)) / 1024))
            ftype = friendly_file_type(clean_name)
            ac1, ac2 = st.columns([4.6, 1.0])
            ac1.markdown(
                f'<div class="ds-attach-chip">'
                f'<span>📎 <strong>{safe_name}</strong>'
                f'<span class="ds-attach-meta">{html.escape(ftype)} · {size_kb} KB</span></span>'
                f"<span>Attached</span></div>",
                unsafe_allow_html=True,
            )
            if ac2.button("✕ Remove", key=f"{key_prefix}_remove_attachment_btn", use_container_width=True):
                clear_composer_attachment(key_prefix=key_prefix)
                st.session_state[uploader_ver_key] = int(st.session_state.get(uploader_ver_key, 0)) + 1
                st.rerun()

        if st.session_state.get(f"{key_prefix}_doc_error"):
            err_col, retry_col = st.columns([4.2, 1.3])
            err_col.error(st.session_state[f"{key_prefix}_doc_error"])
            if isinstance(att, dict) and retry_col.button("Try again", key=f"{key_prefix}_retry_doc_btn", use_container_width=True):
                with st.spinner("Reading your document…"):
                    ok, _, _ = process_composer_document(
                        att["bytes"],
                        filename=att["filename"],
                        mime_type=att.get("mime_type"),
                        key_prefix=key_prefix,
                    )
                if ok:
                    st.rerun()

        if isinstance(ext, dict) and isinstance(att, dict):
            readable = ext.get("readable_summary") or format_readable_extraction_summary(ext)
            st.markdown("**Document Details**")
            if readable.get("summary"):
                st.write(readable["summary"])
            key_fields = readable.get("key_fields") or []
            if key_fields:
                for k_lbl, v_txt in key_fields[:6]:
                    st.markdown(f"- **{k_lbl}:** {v_txt}")
            elif readable.get("preview"):
                st.caption(readable["preview"])

            brief = ext.get("action_brief") if isinstance(ext.get("action_brief"), dict) else {}
            suggested_prompt = (ext.get("suggested_task_prompt") or brief.get("suggested_task_prompt") or "").strip()
            if suggested_prompt:
                if st.button(
                    "Use document details in task box",
                    key=f"{key_prefix}_use_doc_prompt_btn",
                    use_container_width=False,
                ):
                    st.session_state[pending_text_key] = suggested_prompt
                    st.session_state["ov_task_input_draft"] = suggested_prompt
                    st.session_state["task_input_draft"] = suggested_prompt
                    st.session_state[f"{key_prefix}_intake_source"] = "document"
                    st.rerun()

            st.checkbox(
                "I have reviewed and confirm these extracted document details",
                key=f"{key_prefix}_doc_confirmed",
            )

        # Inline toolbar directly visible inside composer bottom row (ZERO dropdowns/expanders)
        bar_cols = st.columns([2.2, 1.15, 1.55, 1.25] if right_action_fn else [2.6, 1.25, 1.65])
        up_col = bar_cols[0]
        mic_col = bar_cols[1]
        send_col = bar_cols[2]

        uploaded = up_col.file_uploader(
            "Attach document",
            type=["pdf", "png", "jpg", "jpeg"],
            key=f"{key_prefix}_file_uploader_{st.session_state[uploader_ver_key]}",
            label_visibility="collapsed",
            help="Attach a PDF, PNG, or JPEG document",
        )
        if uploaded is not None:
            raw_bytes = bytes(uploaded.getvalue())
            fhash = hashlib.sha256(raw_bytes).hexdigest()[:16]
            if fhash != st.session_state.get(hash_key):
                clean_up_name = Path(str(uploaded.name or "document.pdf")).name
                st.session_state[hash_key] = fhash
                st.session_state[att_key] = {
                    "filename": clean_up_name,
                    "size_bytes": len(raw_bytes),
                    "mime_type": getattr(uploaded, "type", None),
                    "bytes": raw_bytes,
                }
                st.session_state["doc_source_reference"] = clean_up_name
                st.session_state[f"{key_prefix}_intake_source"] = "document"
                with st.spinner(f"Reading {clean_up_name}…"):
                    process_composer_document(
                        raw_bytes,
                        filename=clean_up_name,
                        mime_type=getattr(uploaded, "type", None),
                        key_prefix=key_prefix,
                    )
                st.rerun()

        mic_label = "✕ Cancel" if is_recording else "🎙 Speak"
        mic_help = "Close voice recorder without transcribing" if is_recording else "Speak your task using your microphone"
        if mic_col.button(mic_label, key=f"{key_prefix}_mic_btn", help=mic_help, use_container_width=True):
            st.session_state[rec_key] = not is_recording
            if not is_recording:
                st.session_state.pop(f"{key_prefix}_last_audio_hash", None)
            st.session_state[f"{key_prefix}_voice_error"] = ""
            st.session_state[f"{key_prefix}_voice_notice"] = ""
            st.rerun()

        submitted = send_col.button(
            submit_label,
            type="primary",
            key=submit_key,
            use_container_width=True,
        )

        if right_action_fn is not None:
            with bar_cols[3]:
                right_action_fn()

        st.markdown(
            '<div class="ds-composer-hint">Attach a PDF/image or click Speak — works in English and Indian languages.</div>',
            unsafe_allow_html=True,
        )

    if examples:
        ex_cols = st.columns(len(examples))
        for idx, ex in enumerate(examples):
            short_lbl = ex if len(ex) <= 34 else ex[:33] + "…"
            if ex_cols[idx].button(short_lbl, key=f"{key_prefix}_ex_{idx}", use_container_width=True, help=ex):
                st.session_state[pending_text_key] = ex
                st.session_state["ov_task_input_draft"] = ex
                st.session_state["task_input_draft"] = ex
                st.session_state[f"{key_prefix}_intake_source"] = "example"
                st.rerun()

    if submitted:
        cleaned = str(task_input or "").strip()
        if isinstance(ext, dict) and isinstance(att, dict) and not st.session_state.get(f"{key_prefix}_doc_confirmed", False):
            st.warning("Please review and confirm the extracted document details above before continuing.")
            return None
        if len(cleaned) < 5:
            st.warning("Please describe your task first (at least a few words).")
            return None
        st.session_state["ov_task_input_draft"] = cleaned
        st.session_state["task_input_draft"] = cleaned
        src_ref = Path(str(st.session_state.get("doc_source_reference") or "")).name if st.session_state.get("doc_source_reference") else ""
        intake_src = st.session_state.get(f"{key_prefix}_intake_source") or (
            "document" if src_ref else ("example" if examples and cleaned in examples else "text")
        )
        return {
            "submitted": True,
            "task_text": cleaned,
            "intake_source": intake_src,
            "source_reference": src_ref,
        }

    return None

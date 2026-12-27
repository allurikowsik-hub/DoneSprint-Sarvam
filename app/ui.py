"""DoneSprint dark SaaS UI components and all 7 page renderers."""

from __future__ import annotations

import html
import json
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.state import enforce_page_access, navigate_to, sync_session_from_workflow_task
from database.db import get_db
from services.accountability_coach import AccountabilityCoachService
from services.action_engine import (
    ActionEngineError,
    ActionEngineService,
    recommend_action_for_task,
)
from services.agent_orchestrator import (
    AgentOrchestratorService,
    AgentPlan,
    OrchestrationError,
)
from services.tool_registry import ToolRegistryError, get_tool_registry
from services.workflow_manager import (
    STAGE_BY_KEY,
    WorkflowGateError,
    WorkflowManager,
    WorkflowValidationError,
)
from services.focus_sprint import (
    FocusSprintService,
    compute_elapsed_seconds,
    compute_remaining_seconds,
    compute_step_progress,
    finish_timer,
    format_mm_ss,
    pause_timer,
    resume_timer,
    start_timer,
)
from services.history_service import HistoryService
from services.insights_service import MIN_SPRINTS_FOR_INSIGHTS, InsightsService
from services.models import ALLOWED_BLOCKERS, SPRINT_OUTCOMES, ActionProposal
from services.procrastination_detector import ProcrastinationDetectorService, get_blocker_meta
from services.sarvam_client import (
    SUPPORTED_MODELS,
    SarvamServiceError,
    get_sarvam_client,
)
from services.speech_service import (
    SPEECH_MODES,
    SUPPORTED_SPEECH_LANGUAGES,
    SpeechService,
    SpeechValidationError,
    compute_audio_hash,
)
from services.task_analyzer import TaskAnalyzerService
from services.voice_service import (
    SAMPLE_GREETINGS,
    SUPPORTED_TTS_LANGUAGES,
    UI_TTS_CODECS,
    VoiceService,
    VoiceValidationError,
    default_speaker_for_language,
    format_agent_plan_speech,
    format_sprint_reminder_speech,
    format_task_analysis_speech,
    get_preferred_voice_settings,
    get_voices_for_language,
)
from services.translation_service import (
    ALL_TRANSLATION_LANGUAGES,
    SUPPORTED_TRANSLATION_MODELS,
    TRANSLATION_MODES,
    TranslationService,
    TranslationValidationError,
    get_preferred_translation_settings,
)
from services.document_service import (
    CONTENT_TYPES,
    SUPPORTED_DOC_LANGUAGES,
    DocumentService,
    DocumentValidationError,
    build_task_prompt_from_extraction,
)
from services.embedding_service import EmbeddingService, EmbeddingValidationError
from services.decision_service import DecisionService, DecisionValidationError

# ─────────────────────────────────────────────────────────────────────────────
# Design System & Global CSS
# ─────────────────────────────────────────────────────────────────────────────

DARK_PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15,23,42,0.45)",
    font=dict(family="Inter, sans-serif", color="#CBD5E1", size=12),
    margin=dict(l=16, r=16, t=34, b=20),
    xaxis=dict(gridcolor="rgba(148,163,184,0.09)", zerolinecolor="rgba(148,163,184,0.12)"),
    yaxis=dict(gridcolor="rgba(148,163,184,0.09)", zerolinecolor="rgba(148,163,184,0.12)"),
)


def inject_styles() -> None:
    """Load modern dark SaaS styling from assets/styles/theme.css."""
    from pathlib import Path

    css_path = Path(__file__).resolve().parent.parent / "assets" / "styles" / "theme.css"
    css = css_path.read_text(encoding="utf-8")
    st.markdown(f"<style>\n{css}\n</style>", unsafe_allow_html=True)


def _page_header(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="ds-page-header">
            <h1 class="ds-page-title">{html.escape(title)}</h1>
            <p class="ds-page-desc">{html.escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _kpi_card(label: str, value: str, footnote: str, accent: str = "#F8FAFC") -> None:
    st.markdown(
        f"""
        <div class="ds-kpi-card">
            <div class="ds-kpi-label">{html.escape(label)}</div>
            <div class="ds-kpi-value" style="color:{accent};">{html.escape(value)}</div>
            <div class="ds-kpi-foot">{html.escape(footnote)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _status_badge_html(status: str) -> str:
    styles = {
        "completed": ("#10B981", "rgba(16,185,129,0.14)", "Completed"),
        "partial": ("#F59E0B", "rgba(245,158,11,0.14)", "Partial"),
        "interrupted": ("#FB7185", "rgba(251,113,133,0.14)", "Interrupted"),
        "in_progress": ("#38BDF8", "rgba(56,189,248,0.14)", "In progress"),
        "paused": ("#F59E0B", "rgba(245,158,11,0.14)", "Paused"),
    }
    fg, bg, label = styles.get(status, ("#94A3B8", "rgba(148,163,184,0.14)", status.title()))
    return (
        f'<span class="ds-badge" style="color:{fg};background:{bg};border-color:{fg}55;">'
        f"{html.escape(label)}</span>"
    )


def _format_timestamp(iso_str: str | None) -> str:
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        return dt.strftime("%b %d, %H:%M UTC")
    except Exception:
        return str(iso_str)[:16]


def _render_missing_key_banner() -> None:
    if not get_sarvam_client().is_configured():
        st.warning(
            "**Sarvam AI API key not detected.** Add `SARVAM_API_KEY` to your `.env` file "
            "(or environment variables) to enable live AI task analysis, action drafts, sprint generation, "
            "and accountability coaching. Manual Focus Sprints, timers, checklists, and SQLite history work immediately."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Page 1: Overview Dashboard
# ─────────────────────────────────────────────────────────────────────────────


def render_overview() -> None:
    """Milestone E landing page: 5-Question Execution Workspace."""
    from app.workspace_ui import render_execution_workspace

    render_execution_workspace(
        kpi_card_fn=_kpi_card,
        missing_key_banner_fn=_render_missing_key_banner,
        voice_panel_fn=_render_voice_input_panel,
        document_panel_fn=_render_document_upload_panel,
        listen_control_fn=_render_listen_control,
        status_badge_fn=_step_status_badge_html,
        format_timestamp_fn=_format_timestamp,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Page 2: Task Analysis & Procrastination Detection (Features 1 & 2)
# ─────────────────────────────────────────────────────────────────────────────


def _render_listen_control(
    slot_key: str,
    label: str,
    text: str,
    *,
    filename_stem: str = "donesprint-voice",
    compact: bool = True,
) -> None:
    """On-demand Bulbul v4 Flash audio button, playback widget, and download control."""
    import hashlib

    clips: dict[str, dict[str, Any]] = st.session_state.setdefault("tts_audio_clips", {})
    prefs = get_preferred_voice_settings(get_db())
    content_sig = hashlib.sha256(
        f"{prefs['language_code']}|{prefs['speaker']}|{prefs['codec']}|{prefs['pace']}|{text}".encode("utf-8")
    ).hexdigest()[:12]

    bcol, mcol = st.columns([1.15, 2.2] if compact else [1, 1.8])
    clicked = bcol.button(label, key=f"tts_btn_{slot_key}", use_container_width=True)
    if clicked:
        with st.spinner("Synthesizing voice with Bulbul v4 Flash…"):
            try:
                res = VoiceService().synthesize(
                    text,
                    filename_stem=filename_stem,
                    auto_truncate=True,
                )
                clips[slot_key] = {
                    "sig": content_sig,
                    "audio_bytes": res.audio_bytes,
                    "mime_type": res.mime_type,
                    "filename": res.filename,
                    "speaker": res.speaker,
                    "language_code": res.language_code,
                    "cached": res.cached,
                    "duration_sec": res.duration_sec,
                    "latency_ms": res.latency_ms,
                    "model": res.model,
                    "truncated": res.truncated,
                }
                st.session_state["tts_audio_clips"] = clips
            except (VoiceValidationError, SarvamServiceError) as exc:
                st.error(str(exc))

    clip = clips.get(slot_key)
    if clip and clip.get("sig") == content_sig:
        cache_lbl = "cached" if clip.get("cached") else f"{clip.get('latency_ms', 0)} ms"
        dur_lbl = f" · {clip['duration_sec']:.1f}s" if clip.get("duration_sec") else ""
        trunc_lbl = " · truncated to 2,500 chars" if clip.get("truncated") else ""
        mcol.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;padding-top:6px;">
                <span class="ds-badge" style="color:#A5B4FC;border-color:#6366F155;">{html.escape(clip['model'])}</span>
                <span class="ds-badge">{html.escape(clip['speaker'])} · {html.escape(clip['language_code'])}{dur_lbl} · {cache_lbl}{trunc_lbl}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        ac1, ac2 = st.columns([2.6, 1.0])
        ac1.audio(clip["audio_bytes"], format=clip["mime_type"])
        ac2.download_button(
            "Download",
            data=clip["audio_bytes"],
            file_name=clip["filename"],
            mime=clip["mime_type"],
            use_container_width=True,
            key=f"tts_dl_{slot_key}",
        )


def _translation_sig(prefs: dict[str, str], slot_key: str, text_fingerprint: str) -> str:
    import hashlib

    raw = f"{slot_key}|{prefs['preferred_language']}|{prefs['translation_model']}|{prefs['translation_mode']}|{text_fingerprint}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:14]


def _render_translate_text_control(
    slot_key: str,
    text: str,
    *,
    source_language: str = "en-IN",
    feature_context: str = "general",
    label_prefix: str = "🌐 Translate",
) -> None:
    """Compact on-demand translation control preserving original text alongside translated output."""
    if not text or not text.strip():
        return
    prefs = get_preferred_translation_settings(get_db())
    target_lang = prefs["preferred_language"]
    if target_lang == source_language:
        return
    cache: dict[str, dict[str, Any]] = st.session_state.setdefault("translation_cache", {})
    sig = _translation_sig(prefs, slot_key, text[:120] + str(len(text)))
    lang_short = ALL_TRANSLATION_LANGUAGES.get(target_lang, target_lang).split(" ")[0]

    if st.button(f"{label_prefix} → {lang_short}", key=f"tr_btn_{slot_key}"):
        with st.spinner(f"Translating to {lang_short}…"):
            try:
                res = TranslationService().translate(
                    text,
                    target_language=target_lang,
                    source_language=source_language,
                    feature_context=feature_context,
                )
                cache[sig] = {
                    "translated_text": res.translated_text,
                    "model": res.model,
                    "mode": res.mode,
                    "target_language": res.target_language,
                    "latency_ms": res.latency_ms,
                    "auto_routed": res.auto_routed_model,
                }
                st.session_state["translation_cache"] = cache
            except (TranslationValidationError, SarvamServiceError) as exc:
                st.error(f"{exc} Original text is preserved above.")

    entry = cache.get(sig)
    if entry:
        routed = " · auto-routed" if entry.get("auto_routed") else ""
        st.markdown(
            f"""
            <div class="ds-card" style="padding:10px 14px;border-color:rgba(56,189,248,0.35);background:rgba(15,23,42,0.75);margin-top:4px;">
                <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:5px;">
                    <span class="ds-badge" style="color:#7DD3FC;border-color:#38BDF855;">{html.escape(entry['model'])}</span>
                    <span class="ds-badge">{html.escape(entry['target_language'])} · {html.escape(entry['mode'])}{routed} · {entry['latency_ms']} ms</span>
                </div>
                <div style="font-size:0.89rem;color:#F1F5F9;line-height:1.5;">{html.escape(entry['translated_text']).replace(chr(10), '<br/>')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_analysis_result_card(res: dict[str, Any]) -> None:
    blocker = res.get("detected_blocker", "Unknown or other")
    meta = get_blocker_meta(blocker)
    conf_pct = int(round(float(res.get("confidence_level", 0.7)) * 100))

    st.markdown(
        f"""
        <div class="ds-card" style="border-color:{meta['color']}55;">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
                <div>
                    <span class="ds-badge" style="color:{meta['color']};background:{meta['color']}1A;border-color:{meta['color']}66;">
                        Blocker: {html.escape(blocker)}
                    </span>
                    <span class="ds-badge">Confidence: {conf_pct}% ({html.escape(res.get('confidence_label', 'medium'))})</span>
                    <span class="ds-badge">Complexity: {html.escape(str(res.get('complexity', 'medium')).title())}</span>
                    <span class="ds-badge">Est. {html.escape(res.get('estimated_time', '—'))}</span>
                </div>
            </div>
            <div style="font-size:1.12rem;font-weight:700;color:#F8FAFC;margin-bottom:6px;">
                {html.escape(res.get('task_summary', ''))}
            </div>
            <div class="ds-card-body" style="color:#CBD5E1;margin-bottom:12px;">
                <strong style="color:#94A3B8;">Why this feels stuck:</strong> {html.escape(res.get('blocker_explanation', ''))}
            </div>
            <div class="ds-card" style="background:rgba(15,23,42,0.75);padding:12px 14px;margin-bottom:10px;">
                <div style="font-size:0.72rem;font-weight:700;letter-spacing:0.06em;color:{meta['color']};text-transform:uppercase;">
                    Recommended Intervention
                </div>
                <div style="font-size:0.92rem;color:#F1F5F9;margin-top:4px;">
                    {html.escape(res.get('recommended_intervention', ''))}
                </div>
            </div>
            <div class="ds-first-action">
                <div class="ds-first-action-label">Start Here — First Action (&lt; 3 Minutes)</div>
                <div class="ds-first-action-text">{html.escape(res.get('first_action', ''))}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_steps, c_meta = st.columns([1.35, 1.0], gap="medium")
    with c_steps:
        steps_html = "".join(
            f"<li style='margin-bottom:7px;color:#E2E8F0;font-size:0.90rem;'>{html.escape(s)}</li>"
            for s in res.get("action_steps", [])
        )
        st.markdown(
            f"""
            <div class="ds-card">
                <div class="ds-card-title">Ordered Action Steps</div>
                <ol style="padding-left:20px;margin:0;">{steps_html}</ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_meta:
        st.markdown(
            f"""
            <div class="ds-card">
                <div class="ds-card-title">Measurable Success Criteria</div>
                <div class="ds-card-body">{html.escape(res.get('success_criteria', ''))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        missing = res.get("missing_information") or []
        if missing:
            missing_html = "".join(f"<li style='margin-bottom:5px;color:#FDE68A;font-size:0.84rem;'>{html.escape(m)}</li>" for m in missing)
            st.markdown(
                f"""
                <div class="ds-card" style="border-color:rgba(245,158,11,0.32);">
                    <div class="ds-card-title" style="color:#FCD34D;">Missing Information to Clarify</div>
                    <ul style="padding-left:18px;margin:0;">{missing_html}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    summary_speech = format_task_analysis_speech(res)
    if summary_speech:
        import hashlib

        slot_id = hashlib.sha256(summary_speech.encode("utf-8")).hexdigest()[:8]
        _render_listen_control(
            slot_key=f"analysis_{slot_id}",
            label="🔊 Listen to Summary",
            text=summary_speech,
            filename_stem="donesprint-task-analysis",
        )

    tr_prefs = get_preferred_translation_settings(get_db())
    target_lang = tr_prefs["preferred_language"]
    if target_lang != "en-IN":
        tr_cache: dict[str, dict[str, Any]] = st.session_state.setdefault("translation_cache", {})
        tr_sig = _translation_sig(tr_prefs, f"analysis_{res.get('task_summary', '')[:40]}", summary_speech[:120] + str(len(summary_speech)))
        lang_short = ALL_TRANSLATION_LANGUAGES.get(target_lang, target_lang).split(" ")[0]
        if st.button(f"🌐 Translate Analysis → {lang_short}", key=f"tr_analysis_{tr_sig}"):
            with st.spinner(f"Translating analysis to {lang_short}…"):
                try:
                    t_data, t_meta = TranslationService().translate_task_analysis(res, target_language=target_lang)
                    tr_cache[tr_sig] = {
                        "data": t_data,
                        "model": t_meta.model,
                        "mode": t_meta.mode,
                        "target_language": t_meta.target_language,
                        "latency_ms": t_meta.latency_ms,
                        "auto_routed": t_meta.auto_routed_model,
                    }
                    st.session_state["translation_cache"] = tr_cache
                except (TranslationValidationError, SarvamServiceError) as exc:
                    st.error(f"{exc} Original analysis is preserved above.")
        t_entry = tr_cache.get(tr_sig)
        if t_entry:
            td = t_entry["data"]
            t_steps = "".join(f"<li style='margin-bottom:4px;color:#E2E8F0;font-size:0.86rem;'>{html.escape(s)}</li>" for s in td.get("action_steps", []))
            routed = " · auto-routed" if t_entry.get("auto_routed") else ""
            st.markdown(
                f"""
                <div class="ds-card" style="border-color:rgba(56,189,248,0.40);background:rgba(15,23,42,0.78);margin-top:6px;">
                    <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px;">
                        <span class="ds-badge" style="color:#7DD3FC;border-color:#38BDF855;">Translated · {html.escape(t_entry['target_language'])}</span>
                        <span class="ds-badge">{html.escape(t_entry['model'])} · {html.escape(t_entry['mode'])}{routed} · {t_entry['latency_ms']} ms</span>
                    </div>
                    <div style="font-size:1.02rem;font-weight:700;color:#F8FAFC;margin-bottom:5px;">{html.escape(td.get('task_summary', ''))}</div>
                    <div class="ds-card-body" style="margin-bottom:6px;"><strong>Blocker:</strong> {html.escape(td.get('blocker_explanation', ''))}</div>
                    <div class="ds-card-body" style="margin-bottom:6px;"><strong>Intervention:</strong> {html.escape(td.get('recommended_intervention', ''))}</div>
                    <div class="ds-card-body" style="margin-bottom:6px;"><strong>First Action:</strong> {html.escape(td.get('first_action', ''))}</div>
                    <ol style="padding-left:20px;margin:4px 0 0 0;">{t_steps}</ol>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_voice_input_panel() -> None:
    """Collapsible Saaras v4 voice recording & editable transcript preview (Milestone 10)."""
    with st.expander("🎙 Speak Your Task (Saaras v4 · Telugu, English & Code-Mixed · ≤ 30s REST)", expanded=False):
        st.caption(
            "Record directly from your microphone or upload a short clip (≤ 30 seconds). "
            "Review and edit the transcript before sending it to Task Analysis or the Agent Planner."
        )

        vc1, vc2 = st.columns(2)
        mode_keys = [k for k, _ in SPEECH_MODES]
        mode_labels = dict(SPEECH_MODES)
        cur_mode = st.session_state.get("voice_mode", "codemix")
        m_idx = mode_keys.index(cur_mode) if cur_mode in mode_keys else 0
        selected_mode = vc1.selectbox(
            "Transcription mode",
            options=mode_keys,
            index=m_idx,
            format_func=lambda k: f"{k} — {mode_labels.get(k, k)}",
            key="voice_mode_select",
        )
        st.session_state["voice_mode"] = selected_mode

        lang_keys = list(SUPPORTED_SPEECH_LANGUAGES.keys())
        cur_lang = st.session_state.get("voice_language", "unknown")
        l_idx = lang_keys.index(cur_lang) if cur_lang in lang_keys else 0
        selected_lang = vc2.selectbox(
            "Spoken language",
            options=lang_keys,
            index=l_idx,
            format_func=lambda k: SUPPORTED_SPEECH_LANGUAGES.get(k, k),
            key="voice_lang_select",
        )
        st.session_state["voice_language"] = selected_lang

        rec_col, upl_col = st.columns(2)
        with rec_col:
            recorded = st.audio_input("Record voice task (≤ 30s)", key="voice_audio_recorder")
        with upl_col:
            uploaded = st.file_uploader(
                "Or upload short audio clip",
                type=["wav", "mp3", "m4a", "ogg", "opus", "flac", "webm", "aac"],
                key="voice_audio_uploader",
            )

        audio_source = recorded if recorded is not None else uploaded
        audio_bytes: bytes | None = None
        audio_name = "recording.wav"
        audio_mime: str | None = None
        if audio_source is not None:
            audio_bytes = audio_source.getvalue()
            audio_name = getattr(audio_source, "name", None) or "recording.wav"
            audio_mime = getattr(audio_source, "type", None) or None

        if st.button(
            "Transcribe with Saaras v4",
            type="primary",
            disabled=audio_bytes is None,
            use_container_width=True,
            key="voice_transcribe_btn",
        ):
            assert audio_bytes is not None
            audio_hash = compute_audio_hash(audio_bytes)
            cache_key = f"{audio_hash}:{selected_mode}:{selected_lang}"
            if st.session_state.get("last_voice_audio_hash") == cache_key and st.session_state.get("last_voice_result"):
                st.info("Showing cached transcript for this exact recording, mode, and language.")
            else:
                speech_svc = SpeechService()
                with st.spinner("Transcribing audio with Saaras v4…"):
                    try:
                        res = speech_svc.transcribe_audio_bytes(
                            audio_bytes,
                            filename=audio_name,
                            mime_type=audio_mime,
                            mode=selected_mode,  # type: ignore[arg-type]
                            language_code=selected_lang,
                        )
                        st.session_state["last_voice_result"] = res.model_dump()
                        st.session_state["last_voice_audio_hash"] = cache_key
                        st.session_state["voice_transcript_draft"] = res.transcript
                        st.session_state["voice_transcript_editor"] = res.transcript
                        st.success("Transcription ready! Review or edit it below before submitting.")
                    except (SpeechValidationError, SarvamServiceError) as exc:
                        st.error(str(exc))

        vres = st.session_state.get("last_voice_result")
        if vres:
            det_lang = vres.get("detected_language") or vres.get("requested_language") or "unknown"
            prob = vres.get("language_probability")
            prob_txt = f" ({prob * 100:.0f}%)" if prob is not None else ""
            dur_txt = f" · {vres['duration_sec']:.1f}s" if vres.get("duration_sec") is not None else ""
            st.markdown(
                f"""
                <div style="margin:8px 0 6px 0;">
                    <span class="ds-badge" style="color:#6EE7B7;border-color:#10B98155;">Model: {html.escape(str(vres.get('model', 'saaras:v4')))}</span>
                    <span class="ds-badge">Mode: {html.escape(str(vres.get('mode', 'codemix')))}</span>
                    <span class="ds-badge">Detected: {html.escape(str(det_lang))}{html.escape(prob_txt)}</span>
                    <span class="ds-badge">{vres.get('latency_ms', 0)} ms{html.escape(dur_txt)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            edited_transcript = st.text_area(
                "Review & edit transcript before submitting",
                value=st.session_state.get("voice_transcript_draft", vres.get("transcript", "")),
                height=86,
                key="voice_transcript_editor",
            )
            vb1, vb2 = st.columns([2.2, 0.8])
            with vb1:
                if st.button("Submit Voice Task to Stage 2 (Task Analysis) →", type="primary", use_container_width=True, key="voice_use_ta"):
                    final_txt = edited_transcript.strip()
                    if len(final_txt) < 5:
                        st.warning("Please enter a slightly longer task description first.")
                    else:
                        try:
                            wf = WorkflowManager()
                            wf.submit_task(final_txt, intake_source="voice")
                            st.session_state["task_input_draft"] = final_txt
                            st.session_state["ov_task_input_draft"] = final_txt
                            st.session_state["ta_task_textarea"] = final_txt
                            st.session_state["voice_transcript_draft"] = final_txt
                            st.session_state["last_analysis"] = None
                            st.session_state["agent_plan"] = None
                            navigate_to("task_analysis")
                            st.rerun()
                        except WorkflowValidationError as exc:
                            st.error(str(exc))
            with vb2:
                if st.button("Clear", use_container_width=True, key="voice_clear_btn"):
                    st.session_state["last_voice_result"] = None
                    st.session_state["last_voice_audio_hash"] = None
                    st.session_state["voice_transcript_draft"] = ""
                    st.session_state.pop("voice_transcript_editor", None)
                    st.rerun()


def _render_document_upload_panel() -> None:
    """Collapsible Sarvam Vision Document AI upload, async polling & confirmation flow (Milestone 13)."""
    doc_svc = DocumentService()
    with st.expander("📄 Upload a Document (Sarvam Vision · PDF, PNG, JPEG · Parse or Extract)", expanded=False):
        st.caption(
            "Turn assignments, project briefs, resumes, or study notes into editable tasks. "
            "DoneSprint never executes actions from unconfirmed extracted content."
        )
        uploaded = st.file_uploader(
            "Choose a PDF, PNG, or JPEG document (≤ 20 MB)",
            type=["pdf", "png", "jpg", "jpeg"],
            key="doc_ai_uploader",
        )
        dc1, dc2, dc3 = st.columns([1.2, 1.0, 1.0])
        operation = dc1.selectbox(
            "Operation",
            options=["parse", "extract"],
            format_func=lambda o: "Parse full text (Markdown/HTML/JSON)" if o == "parse" else "Extract structured task fields (JSON)",
            key="doc_ai_op",
        )
        doc_lang_keys = list(SUPPORTED_DOC_LANGUAGES.keys())
        doc_lang = dc2.selectbox(
            "Document language",
            options=doc_lang_keys,
            index=0,
            format_func=lambda k: SUPPORTED_DOC_LANGUAGES[k],
            key="doc_ai_lang",
        )
        if operation == "parse":
            ct_keys = [k for k, _ in CONTENT_TYPES]
            ct_labels = {k: lbl for k, lbl in CONTENT_TYPES}
            doc_ct = dc3.selectbox("Content type", options=ct_keys, format_func=lambda k: ct_labels[k], key="doc_ai_ct")
            out_fmt = st.radio("Parse output format", options=["md", "html", "json"], horizontal=True, key="doc_ai_fmt")
            ext_mode = "basic"
            ext_instructions = ""
        else:
            ext_mode = dc3.selectbox("Extract mode", options=["basic", "advanced"], key="doc_ai_ext_mode")
            doc_ct = "printed"
            out_fmt = "json"
            ext_instructions = st.text_input(
                "Optional extraction guidance",
                placeholder="e.g., Focus on exam dates, graded rubric items, and submission format",
                key="doc_ai_instructions",
            )

        if st.button("Submit Document to Sarvam Vision", type="primary", use_container_width=True, key="doc_ai_submit_btn"):
            if uploaded is None:
                st.warning("Upload a PDF, PNG, or JPEG file first.")
            else:
                file_bytes = uploaded.getvalue()
                with st.spinner("Submitting async Document AI job…"):
                    try:
                        if operation == "parse":
                            job = doc_svc.submit_parse_job(
                                file_bytes,
                                uploaded.name,
                                mime_type=uploaded.type,
                                language_code=doc_lang,
                                output_format=out_fmt,  # type: ignore[arg-type]
                                content_type=doc_ct,  # type: ignore[arg-type]
                            )
                        else:
                            job = doc_svc.submit_extract_job(
                                file_bytes,
                                uploaded.name,
                                mime_type=uploaded.type,
                                language_code=doc_lang,
                                instructions=ext_instructions or None,
                                mode=ext_mode,  # type: ignore[arg-type]
                            )
                        st.session_state["active_doc_job"] = job.model_dump()
                        st.session_state["last_doc_extraction"] = None
                        st.session_state["last_doc_brief"] = None
                        st.success(f"Submitted {operation} job `{job.job_id}` (status: {job.status}).")
                    except (DocumentValidationError, SarvamServiceError) as exc:
                        st.error(str(exc))

        # Active async job tracker
        active_job = st.session_state.get("active_doc_job")
        if active_job:
            st.markdown(
                f"""
                <div class="ds-card" style="padding:10px 14px;border-color:rgba(99,102,241,0.40);margin-top:8px;">
                    <span class="ds-badge" style="color:#A5B4FC;border-color:#6366F155;">Job: {html.escape(active_job['job_id'])}</span>
                    <span class="ds-badge">{html.escape(active_job['operation'])} · {html.escape(active_job['status'])}</span>
                    <span class="ds-badge">{html.escape(active_job['filename'])}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if active_job.get("error_message"):
                st.warning(active_job["error_message"])
            jc1, jc2, jc3 = st.columns(3)
            if jc1.button("↻ Check Status", use_container_width=True, key="doc_ai_check_btn"):
                with st.spinner("Checking job status…"):
                    try:
                        updated = doc_svc.check_job_status(active_job["job_id"])
                        st.session_state["active_doc_job"] = updated.model_dump()
                        if updated.status in ("completed", "partially_completed"):
                            ext = doc_svc.fetch_and_save_result(updated.job_id, output_format=out_fmt)
                            st.session_state["last_doc_extraction"] = ext.model_dump()
                            st.session_state["last_doc_brief"] = None
                            st.session_state["doc_task_prompt_draft"] = build_task_prompt_from_extraction(ext)
                        st.rerun()
                    except (DocumentValidationError, SarvamServiceError) as exc:
                        st.error(str(exc))
            if jc2.button("Poll & Fetch Result", use_container_width=True, key="doc_ai_poll_btn"):
                with st.spinner("Polling Sarvam Vision (up to 45s)…"):
                    try:
                        updated = doc_svc.poll_until_terminal(active_job["job_id"], max_wait_sec=45.0, poll_interval_sec=2.5)
                        st.session_state["active_doc_job"] = updated.model_dump()
                        if updated.status in ("completed", "partially_completed"):
                            ext = doc_svc.fetch_and_save_result(updated.job_id, output_format=out_fmt)
                            st.session_state["last_doc_extraction"] = ext.model_dump()
                            st.session_state["last_doc_brief"] = None
                            st.session_state["doc_task_prompt_draft"] = build_task_prompt_from_extraction(ext)
                        elif updated.status in ("failed", "rejected", "timed_out"):
                            st.error(updated.error_message or f"Document job ended with status: {updated.status}.")
                        st.rerun()
                    except (DocumentValidationError, SarvamServiceError) as exc:
                        st.error(str(exc))
            if jc3.button("Dismiss Job", use_container_width=True, key="doc_ai_dismiss_btn"):
                st.session_state["active_doc_job"] = None
                st.rerun()

        # Review, AI understanding, tool recommendation & explicit action handoff
        ext_data = st.session_state.get("last_doc_extraction")
        if ext_data:
            if ext_data.get("is_partial"):
                st.warning("This document job completed partially. Review carefully for missing pages before confirming.")
            st.markdown(
                f"""
                <div class="ds-card" style="border-color:rgba(16,185,129,0.40);margin-top:8px;padding:12px 14px;">
                    <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
                        <span class="ds-badge" style="color:#6EE7B7;border-color:#10B98155;">Parsed ✓ {html.escape(ext_data['source_reference'])}</span>
                        <span class="ds-badge">{ext_data.get('page_count', 0)} page(s) · {html.escape(ext_data['output_format'].upper())}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Primary intelligent step: turn raw parsed text into understanding + tool recommendations
            if st.button(
                "🧠 Understand Document & Recommend Tools / Plan",
                type="primary",
                use_container_width=True,
                key="doc_ai_understand_btn",
            ):
                with st.spinner("Reading parsed document with Sarvam-105B and matching DoneSprint tools…"):
                    try:
                        brief = doc_svc.analyze_document_for_execution(ext_data)
                        st.session_state["last_doc_brief"] = brief.model_dump()
                        st.session_state["doc_task_prompt_draft"] = brief.suggested_agent_goal
                        st.rerun()
                    except (DocumentValidationError, SarvamServiceError) as exc:
                        st.error(str(exc))

            brief_data = st.session_state.get("last_doc_brief")
            if brief_data:
                reqs_html = "".join(
                    f"<li style='margin-bottom:4px;color:#E2E8F0;font-size:0.86rem;'>{html.escape(r)}</li>"
                    for r in (brief_data.get("key_requirements") or [])
                )
                tools_html = "".join(
                    f"<div style='margin-bottom:6px;'><span class='ds-badge' style='color:#A5B4FC;border-color:#6366F155;'>"
                    f"{html.escape(t['tool_name'])}</span> "
                    f"<span style='color:#CBD5E1;font-size:0.84rem;'>{html.escape(t['reason'])}</span></div>"
                    for t in (brief_data.get("recommended_tools") or [])
                )
                deadline_badge = (
                    f"<span class='ds-badge' style='color:#FCD34D;border-color:#F59E0B55;'>Deadline: {html.escape(brief_data['deadline'])}</span>"
                    if brief_data.get("deadline")
                    else ""
                )
                st.markdown(
                    f"""
                    <div class="ds-card" style="border-color:rgba(99,102,241,0.45);margin-top:8px;">
                        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px;">
                            <span class="ds-badge" style="color:#A5B4FC;border-color:#6366F155;">{html.escape(str(brief_data.get('document_type', 'document')).title())}</span>
                            <span class="ds-badge">Blocker: {html.escape(brief_data.get('likely_blocker', 'Overwhelming task'))}</span>
                            <span class="ds-badge">Est. {html.escape(brief_data.get('estimated_total_time', '1-2 hours'))}</span>
                            {deadline_badge}
                        </div>
                        <div style="font-size:1.05rem;font-weight:700;color:#F8FAFC;margin-bottom:5px;">{html.escape(brief_data.get('title', ''))}</div>
                        <div class="ds-card-body" style="margin-bottom:8px;">{html.escape(brief_data.get('plain_summary', ''))}</div>
                        <div style="font-weight:600;color:#CBD5E1;font-size:0.84rem;margin-bottom:4px;">Key Requirements Detected</div>
                        <ul style="padding-left:18px;margin:0 0 10px 0;">{reqs_html}</ul>
                        <div style="font-weight:600;color:#CBD5E1;font-size:0.84rem;margin-bottom:4px;">Recommended DoneSprint Tools</div>
                        <div style="margin-bottom:10px;">{tools_html}</div>
                        <div class="ds-first-action" style="margin:0;">
                            <div class="ds-first-action-label">Start Here — First Action (&lt; 3 Min)</div>
                            <div class="ds-first-action-text">{html.escape(brief_data.get('first_action', ''))}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if st.button(
                    "✓ Confirm Document & Send to Task Analysis →",
                    type="primary",
                    use_container_width=True,
                    key="doc_ai_fill_ta_btn",
                ):
                    prompt_val = (brief_data.get("suggested_agent_goal") or st.session_state.get("doc_task_prompt_draft", "")).strip()
                    ctx_val = f"From {ext_data['filename']}. Requirements: {'; '.join((brief_data.get('key_requirements') or [])[:4])}"
                    if len(prompt_val) < 5:
                        st.warning("Confirm or enter a short task prompt before continuing.")
                    else:
                        doc_svc.mark_extraction_confirmed(int(ext_data["extraction_id"]))
                        ext_data["confirmed_by_user"] = True
                        st.session_state["last_doc_extraction"] = ext_data
                        WorkflowManager().submit_task(
                            prompt_val,
                            extra_context=ctx_val,
                            intake_source="document",
                            source_reference=ext_data["source_reference"],
                        )
                        st.session_state["task_input_draft"] = prompt_val
                        st.session_state["ov_task_input_draft"] = prompt_val
                        st.session_state["ta_task_textarea"] = prompt_val
                        st.session_state["task_context_draft"] = ctx_val
                        st.session_state["doc_source_reference"] = ext_data["source_reference"]
                        st.session_state["last_analysis"] = None
                        st.session_state["agent_plan"] = None
                        navigate_to("task_analysis")
                        st.rerun()

            if st.toggle("Inspect raw parsed output, download, or edit manual prompt", value=(brief_data is None), key="doc_ai_show_raw"):
                if ext_data.get("extraction_type") == "extract" and ext_data.get("structured_data"):
                    st.json(ext_data["structured_data"])
                else:
                    st.text_area(
                        "Extracted document text (read-only preview)",
                        value=ext_data.get("extracted_text", ""),
                        height=140,
                        disabled=True,
                        key="doc_ai_preview_text",
                    )
                st.download_button(
                    "Download Extracted Output",
                    data=ext_data.get("extracted_text", ""),
                    file_name=f"{ext_data['filename']}.{ext_data.get('output_format', 'md')}",
                    mime="application/json" if ext_data.get("output_format") == "json" else "text/plain",
                    key="doc_ai_dl_ext",
                )
                edited_prompt = st.text_area(
                    "Manual task prompt (editable before sending):",
                    value=st.session_state.get("doc_task_prompt_draft", ""),
                    height=80,
                    key="doc_ai_prompt_editor",
                )
                if st.button("✓ Confirm Manual Prompt & Go to Task Analysis →", use_container_width=True, key="doc_ai_send_ta"):
                    clean_p = edited_prompt.strip()
                    if len(clean_p) < 5:
                        st.warning("Enter a short task description first.")
                    else:
                        doc_svc.mark_extraction_confirmed(int(ext_data["extraction_id"]))
                        WorkflowManager().submit_task(
                            clean_p,
                            intake_source="document",
                            source_reference=ext_data["source_reference"],
                        )
                        st.session_state["task_input_draft"] = clean_p
                        st.session_state["ov_task_input_draft"] = clean_p
                        st.session_state["ta_task_textarea"] = clean_p
                        st.session_state["doc_source_reference"] = ext_data["source_reference"]
                        ext_data["confirmed_by_user"] = True
                        st.session_state["last_doc_extraction"] = ext_data
                        st.session_state["last_analysis"] = None
                        st.session_state["agent_plan"] = None
                        navigate_to("task_analysis")
                        st.rerun()

        # Recent stored extractions
        recent_docs = doc_svc.list_recent_extractions(limit=5)
        if recent_docs:
            st.markdown("<div class='ds-muted' style='margin-top:10px;font-size:0.78rem;'><strong>Recent Document Extractions:</strong></div>", unsafe_allow_html=True)
            for rd in recent_docs:
                conf = "Confirmed" if rd.get("confirmed_by_user") else "Unconfirmed"
                st.caption(f"• `{rd['filename']}` ({rd['extraction_type']}, {rd['status']}, {conf}) — `{rd['source_reference']}`")


def render_task_analysis() -> None:
    _page_header(
        "Stage 2 · Task Analysis & Procrastination Engine",
        "Review and confirm the objective, blocker, desired outcome, and first step before planning actions.",
    )
    if not enforce_page_access("task_analysis"):
        return
    _render_missing_key_banner()
    wf_ta = WorkflowManager()
    active_wf = wf_ta.get_active_task(reconcile=True)
    if active_wf and active_wf.stale_notice:
        st.info(active_wf.stale_notice)

    tab_full, tab_blocker, tab_recent = st.tabs(
        ["Full Task Analysis", "Quick Blocker Check", "Recent Analyses"]
    )

    with tab_full:
        _render_voice_input_panel()
        _render_document_upload_panel()

        if st.session_state.get("doc_source_reference"):
            sc1, sc2 = st.columns([4, 1])
            sc1.info(f"Source document attached: `{st.session_state['doc_source_reference']}`")
            if sc2.button("Clear doc", key="ta_clear_doc_ref", use_container_width=True):
                st.session_state["doc_source_reference"] = ""
                st.rerun()

        st.markdown('<div class="ds-muted" style="margin-bottom:6px;margin-top:6px;">Try an example:</div>', unsafe_allow_html=True)
        ex_cols = st.columns(4)
        examples = [
            "I need to prepare for a Python interview.",
            "I have to complete my college project.",
            "I need to study three chapters today.",
            "I want to build a portfolio website.",
        ]
        for idx, ex in enumerate(examples):
            if ex_cols[idx].button(ex[:28] + ("…" if len(ex) > 28 else ""), key=f"ta_ex_{idx}", use_container_width=True):
                st.session_state["task_input_draft"] = ex
                st.session_state["ta_task_textarea"] = ex
                st.rerun()

        task_text = st.text_area(
            "What task are you putting off or trying to start?",
            value=st.session_state.get("task_input_draft", ""),
            placeholder="Describe it naturally, e.g. 'I have an important assignment due Friday but don't know where to start.'",
            height=105,
            key="ta_task_textarea",
        )
        extra_context = st.text_input(
            "Optional context (deadline, what feels hard, or distractions around you)",
            value=st.session_state.get("task_context_draft", ""),
            placeholder="e.g., I keep switching to YouTube whenever I open the doc",
            key="ta_context_input",
        )

        col_btn, col_tr, col_pr, col_info = st.columns([1.25, 0.95, 0.95, 1.3])
        with col_btn:
            analyze_clicked = st.button("Analyze Task with Sarvam AI", type="primary", use_container_width=True, key="ta_analyze_btn")
        with col_tr:
            tr_draft_clicked = st.button("🌐 Draft → English", use_container_width=True, key="ta_translate_draft_btn")
        with col_pr:
            prism_clicked = st.button("⚡ Triage (Prism)", use_container_width=True, key="ta_prism_btn")
        with col_info:
            st.markdown(
                '<div class="ds-muted" style="padding-top:8px;">105B analyzes · Prism triages.</div>',
                unsafe_allow_html=True,
            )

        if prism_clicked and task_text.strip():
            with st.spinner("Running calibrated triage with Sarvam Prism…"):
                try:
                    triage = DecisionService().evaluate_task(task_text, extra_context=extra_context)
                    st.session_state["last_prism_triage"] = triage.model_dump()
                except (DecisionValidationError, SarvamServiceError) as exc:
                    st.error(str(exc))

        p_res = st.session_state.get("last_prism_triage")
        if p_res:
            clar_txt = f"Yes ({int(round(p_res['needs_clarification_prob']*100))}%)" if p_res.get("needs_clarification") else f"No ({int(round(p_res['needs_clarification_prob']*100))}%)"
            st.markdown(
                f"""
                <div class="ds-card" style="padding:10px 14px;border-color:rgba(245,158,11,0.38);background:rgba(15,23,42,0.78);margin-top:6px;">
                    <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:4px;">
                        <span class="ds-badge" style="color:#FCD34D;border-color:#F59E0B55;">⚡ sarvam-prism · {p_res.get('latency_ms', 0)} ms · {p_res.get('input_tokens', 0)} in / 0 out tokens</span>
                        <span class="ds-badge">Advisory only — approval required</span>
                    </div>
                    <div style="font-size:0.84rem;color:#E2E8F0;line-height:1.6;">
                        <strong>Category:</strong> <code>{html.escape(p_res['task_category'])}</code> ({int(round(p_res['task_category_prob']*100))}%) ·
                        <strong>Tool Route:</strong> <code>{html.escape(p_res['recommended_tool'])}</code> ({int(round(p_res['recommended_tool_prob']*100))}%) ·
                        <strong>Modality:</strong> <code>{html.escape(p_res['input_modality'])}</code> ({int(round(p_res['input_modality_prob']*100))}%)<br/>
                        <strong>Ambiguity:</strong> {html.escape(p_res['ambiguity_label'])} ({p_res['ambiguity_score']}/4) ·
                        <strong>Risk:</strong> {html.escape(p_res['risk_label'])} ({p_res['risk_score']}/3) ·
                        <strong>Needs Clarification:</strong> {clar_txt}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if tr_draft_clicked and task_text.strip():
            with st.spinner("Translating task draft to English (preserving original)…"):
                try:
                    t_res = TranslationService().translate(
                        task_text,
                        source_language="auto",
                        target_language="en-IN",
                        model="mayura:v1",
                        mode="modern-colloquial",
                        feature_context="task_input",
                    )
                    st.session_state["task_input_translation"] = t_res.model_dump()
                except (TranslationValidationError, SarvamServiceError) as exc:
                    st.error(f"{exc} Original draft preserved.")

        draft_tr = st.session_state.get("task_input_translation")
        if draft_tr and draft_tr.get("original_text"):
            st.markdown(
                f"""
                <div class="ds-card" style="padding:10px 14px;border-color:rgba(56,189,248,0.35);margin-top:6px;">
                    <div class="ds-muted" style="font-size:0.75rem;margin-bottom:4px;">
                        Original preserved ({html.escape(str(draft_tr.get('detected_language') or draft_tr.get('source_language', 'auto')))}):
                        {html.escape(draft_tr['original_text'])}
                    </div>
                    <div style="font-size:0.90rem;color:#F1F5F9;"><strong>English:</strong> {html.escape(draft_tr['translated_text'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            dt1, dt2 = st.columns([1.2, 2.8])
            if dt1.button("Use English Draft", key="ta_apply_draft_tr", use_container_width=True):
                st.session_state["task_input_draft"] = draft_tr["translated_text"]
                st.session_state["ta_task_textarea"] = draft_tr["translated_text"]
                st.rerun()

        if analyze_clicked:
            st.session_state["task_input_draft"] = task_text
            st.session_state["ov_task_input_draft"] = task_text
            st.session_state["task_context_draft"] = extra_context
            analyzer = TaskAnalyzerService()
            with st.spinner("Analyzing task structure and likely procrastination blocker…"):
                try:
                    wf_ta.submit_task(
                        task_text,
                        extra_context=extra_context,
                        source_reference=st.session_state.get("doc_source_reference", ""),
                    )
                    result, analysis_id = analyzer.analyze_task(task_text, extra_context=extra_context, save_to_db=True)
                    payload = result.model_dump()
                    payload["raw_task"] = task_text.strip()
                    payload["analysis_id"] = analysis_id
                    st.session_state["last_analysis"] = payload
                    st.session_state["agent_plan"] = None
                    active_wf = wf_ta.record_analysis(
                        result,
                        analysis_id=analysis_id,
                        raw_task=task_text.strip(),
                        extra_context=extra_context,
                    )
                    ext_cur = st.session_state.get("last_doc_extraction")
                    if isinstance(ext_cur, dict) and ext_cur.get("extraction_id") and st.session_state.get("doc_source_reference"):
                        try:
                            DocumentService().mark_extraction_confirmed(
                                int(ext_cur["extraction_id"]),
                                linked_analysis_id=analysis_id,
                            )
                        except Exception:
                            pass
                    st.success("Analysis ready. Review details below and click Confirm Task Analysis to continue.")
                except (ValueError, WorkflowValidationError, WorkflowGateError, SarvamServiceError) as exc:
                    st.error(str(exc))

        active_wf = wf_ta.get_active_task(reconcile=True)
        last = (
            {
                **active_wf.analysis_summary,
                "raw_task": active_wf.task_text,
                "analysis_id": active_wf.analysis_id,
            }
            if (active_wf and active_wf.analysis_summary)
            else st.session_state.get("last_analysis")
        )
        if last:
            st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
            _render_analysis_result_card(last)

            route_preview = AgentOrchestratorService().evaluate_task_route(
                last.get("raw_task") or last.get("task_summary", ""),
                suggested_tool=last.get("suggested_action_tool"),
                extra_context=st.session_state.get("doc_source_reference", ""),
            )
            st.markdown(
                f"""
                <div class="ds-card" style="padding:12px 16px;border-color:rgba(99,102,241,0.35);">
                    <div class="ds-card-title" style="margin-bottom:4px;">Automation vs. Your Action</div>
                    <div class="ds-muted" style="font-size:0.84rem;">
                        <strong>Can be automated:</strong> {html.escape('; '.join(route_preview.agent_can_do) or 'Guidance & checklist creation')}<br/>
                        <strong>Requires you:</strong> {html.escape('; '.join(route_preview.user_must_do) or 'Reviewing outputs & completing manual steps')}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander("✏️ Edit Analysis Details Before Confirming (invalidates any prior plan)"):
                ed_sum = st.text_input("Objective / summary", value=str(last.get("task_summary", "")), key="ta_ed_sum")
                ed_blk = st.selectbox(
                    "Detected blocker",
                    ALLOWED_BLOCKERS,
                    index=ALLOWED_BLOCKERS.index(last.get("detected_blocker"))
                    if last.get("detected_blocker") in ALLOWED_BLOCKERS
                    else len(ALLOWED_BLOCKERS) - 1,
                    key="ta_ed_blk",
                )
                ed_int = st.text_input("Recommended intervention", value=str(last.get("recommended_intervention", "")), key="ta_ed_int")
                ed_fa = st.text_input("First actionable step", value=str(last.get("first_action", "")), key="ta_ed_fa")
                ed_sc = st.text_input("Measurable success criteria", value=str(last.get("success_criteria", "")), key="ta_ed_sc")
                if st.button("Save Analysis Edits", key="ta_save_edits_btn"):
                    try:
                        updated_wf = wf_ta.edit_analysis(
                            {
                                "task_summary": ed_sum.strip(),
                                "detected_blocker": ed_blk,
                                "recommended_intervention": ed_int.strip(),
                                "first_action": ed_fa.strip(),
                                "success_criteria": ed_sc.strip(),
                            }
                        )
                        if updated_wf.analysis_summary:
                            st.session_state["last_analysis"] = {
                                **updated_wf.analysis_summary,
                                "raw_task": updated_wf.task_text,
                                "analysis_id": updated_wf.analysis_id,
                            }
                        st.session_state["agent_plan"] = None
                        st.rerun()
                    except (WorkflowGateError, WorkflowValidationError) as exc:
                        st.error(str(exc))

            is_confirmed = bool(active_wf and active_wf.analysis_confirmed)
            ac_gate = wf_ta.validate_navigation("action_center")
            sprint_gate = wf_ta.validate_navigation("focus_sprint")

            if is_confirmed:
                st.success("✓ Task Analysis confirmed. You can now open Stage 3 (AI Action Center).")
            else:
                st.info("Review the diagnosis above and click **Confirm Task Analysis** to unlock AI Action Center.")

            suggested = last.get("suggested_action_tool", "none")
            if suggested == "none":
                suggested = recommend_action_for_task(last.get("raw_task", ""))

            reg = get_tool_registry()
            has_reg_tool = reg.has_tool(suggested)

            act_c1, act_c2, act_c3 = st.columns(3)
            with act_c1:
                if not is_confirmed:
                    if st.button("Confirm Task Analysis", type="primary", use_container_width=True, key="ta_confirm_btn"):
                        try:
                            wf_ta.confirm_analysis()
                            st.rerun()
                        except WorkflowGateError as exc:
                            st.error(str(exc))
                else:
                    if st.button("Proceed to 3. AI Action Center →", type="primary", use_container_width=True, key="ta_go_ac_btn"):
                        if has_reg_tool:
                            st.session_state["action_prefill_tool"] = suggested
                        st.session_state["action_prefill_topic"] = last.get("raw_task") or last.get("task_summary", "")
                        navigate_to("action_center")
                        st.rerun()
            with act_c2:
                tool_label = reg.get(suggested).display_name if has_reg_tool else "AI Action Center"
                if st.button(
                    f"Plan Deliverable: {tool_label} →",
                    disabled=not ac_gate.allowed,
                    help=None if ac_gate.allowed else ac_gate.reason,
                    use_container_width=True,
                    key="ta_send_action",
                ):
                    if has_reg_tool:
                        st.session_state["action_prefill_tool"] = suggested
                    st.session_state["action_prefill_topic"] = last.get("raw_task") or last.get("task_summary", "")
                    navigate_to("action_center")
                    st.rerun()
            with act_c3:
                if st.button(
                    "Convert to 15-Min Focus Sprint →" if sprint_gate.allowed else "🔒 Focus Sprint (Finish Execution First)",
                    disabled=not sprint_gate.allowed,
                    help=None if sprint_gate.allowed else sprint_gate.reason,
                    use_container_width=True,
                    key="ta_send_sprint",
                ):
                    st.session_state["sprint_prefill_task"] = last.get("raw_task") or last.get("task_summary", "")
                    st.session_state["sprint_prefill_blocker"] = last.get("detected_blocker", "Unknown or other")
                    st.session_state["sprint_prefill_hint"] = last.get("first_action", "")
                    st.session_state["sprint_prefill_analysis_id"] = last.get("analysis_id")
                    navigate_to("focus_sprint")
                    st.rerun()

    with tab_blocker:
        st.markdown(
            '<div class="ds-muted" style="margin-bottom:10px;">Run the standalone 8-category Procrastination Detection Engine: '
            + " · ".join(f"<strong>{html.escape(b)}</strong>" for b in ALLOWED_BLOCKERS)
            + "</div>",
            unsafe_allow_html=True,
        )
        b_task = st.text_input("Task you're avoiding", placeholder="e.g., Write my resume summary", key="bd_task")
        b_note = st.text_input("What happens when you try to start?", placeholder="e.g., I keep rewriting the first sentence and closing the tab", key="bd_note")
        if st.button("Detect Blocker", type="primary", key="bd_run_btn"):
            detector = ProcrastinationDetectorService()
            with st.spinner("Classifying blocker…"):
                try:
                    report = detector.detect_blocker(b_task, feeling_note=b_note)
                    st.session_state["last_blocker_report"] = report.model_dump()
                except (ValueError, SarvamServiceError) as exc:
                    st.error(str(exc))

        brep = st.session_state.get("last_blocker_report")
        if brep:
            _render_analysis_result_card(brep)

    with tab_recent:
        rows = TaskAnalyzerService().get_recent_analyses(limit=15)
        if not rows:
            st.info("No saved task analyses yet. Run your first analysis in the first tab.")
        else:
            for r in rows:
                with st.expander(f"{r['task_summary'][:80]} — {r['detected_blocker']} ({_format_timestamp(r['created_at'])})"):
                    st.write(f"**Original input:** {r['raw_task']}")
                    st.write(f"**First action:** {r['first_action']}")
                    st.write(f"**Intervention:** {r['recommended_intervention']}")
                    st.write(f"**Success criteria:** {r['success_criteria']}")
                    if st.button("Load into Task Intake / Re-Analyze", key=f"ta_load_{r['id']}"):
                        wf_ta.submit_task(r["raw_task"], force_new=True)
                        st.session_state["task_input_draft"] = r["raw_task"]
                        st.session_state["ov_task_input_draft"] = r["raw_task"]
                        st.session_state["ta_task_textarea"] = r["raw_task"]
                        st.session_state["last_analysis"] = None
                        st.session_state["agent_plan"] = None
                        navigate_to("task_analysis")
                        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Page 3: AI Action Center (Feature 3)
# ─────────────────────────────────────────────────────────────────────────────


def _step_status_badge_html(status: str) -> str:
    styles = {
        "proposed": ("#94A3B8", "rgba(148,163,184,0.14)", "Proposed"),
        "approved": ("#38BDF8", "rgba(56,189,248,0.14)", "Approved"),
        "running": ("#A5B4FC", "rgba(99,102,241,0.18)", "Running"),
        "completed": ("#FCD34D", "rgba(245,158,11,0.14)", "Completed (Verifying)"),
        "verified": ("#10B981", "rgba(16,185,129,0.16)", "Verified"),
        "failed": ("#FB7185", "rgba(251,113,133,0.16)", "Failed"),
        "rejected": ("#94A3B8", "rgba(100,116,139,0.14)", "Rejected"),
        "skipped": ("#F59E0B", "rgba(245,158,11,0.12)", "Skipped"),
    }
    fg, bg, label = styles.get(status, ("#94A3B8", "rgba(148,163,184,0.14)", status.title()))
    return (
        f'<span class="ds-badge" style="color:{fg};background:{bg};border-color:{fg}55;">'
        f"{html.escape(label)}</span>"
    )


def _render_agent_plan_tab(engine: ActionEngineService) -> None:
    orchestrator = AgentOrchestratorService(action_engine=engine)
    wf = WorkflowManager(db=engine.db)
    active_wf = wf.get_active_task(reconcile=True)

    st.markdown(
        """
        <div class="ds-card" style="padding:14px 16px;">
            <div class="ds-card-title">Multi-Step Execution Agent (Stage 3 Plan → Stage 4 Approval → Stage 5 Execute &amp; Verify)</div>
            <div class="ds-muted">
                Build a plan from your confirmed Task Analysis, review &amp; decide every approval-required step,
                then execute sequentially and verify every output before Focus Sprint.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if active_wf and active_wf.stale_notice:
        st.info(active_wf.stale_notice)

    # Sub-stage visual indicator for Stages 3 -> 4 -> 5
    app_gate = wf.validate_navigation("approval")
    exec_gate = wf.validate_navigation("execution")
    sprint_gate = wf.validate_navigation("focus_sprint")
    cur_subtab = st.session_state.get("action_center_subtab", "plan")

    sc1, sc2, sc3 = st.columns(3)
    if sc1.button(
        "3. Plan",
        type="primary" if cur_subtab == "plan" else "secondary",
        use_container_width=True,
        key="ac_sub_plan",
    ):
        st.session_state["action_center_subtab"] = "plan"
        st.rerun()
    if sc2.button(
        "4. Approval" if app_gate.allowed else "🔒 4. Approval",
        type="primary" if cur_subtab == "approval" else "secondary",
        disabled=not app_gate.allowed,
        help=None if app_gate.allowed else app_gate.reason,
        use_container_width=True,
        key="ac_sub_app",
    ):
        st.session_state["action_center_subtab"] = "approval"
        st.rerun()
    if sc3.button(
        "5. Execute & Verify" if exec_gate.allowed else "🔒 5. Execute & Verify",
        type="primary" if cur_subtab == "execution" else "secondary",
        disabled=not exec_gate.allowed,
        help=None if exec_gate.allowed else exec_gate.reason,
        use_container_width=True,
        key="ac_sub_exec",
    ):
        st.session_state["action_center_subtab"] = "execution"
        st.rerun()

    default_goal = (
        active_wf.task_text
        if (active_wf and active_wf.task_text)
        else st.session_state.get("action_prefill_topic", "")
    )
    goal_input = st.text_area(
        "Confirmed goal for execution planning",
        value=default_goal,
        placeholder="e.g., Prepare me for a Python backend interview AND create a 5-day revision study plan",
        height=88,
        key="agent_goal_input",
    )
    goal_ctx = st.text_input(
        "Optional constraints (deadline, stack, level)",
        placeholder="e.g., Intermediate level, 45 min/day, focus on FastAPI and SQL",
        key="agent_goal_context",
    )

    pc1, pc2 = st.columns([1.4, 1])
    with pc1:
        plan_clicked = st.button("Create Multi-Step Agent Plan", type="primary", use_container_width=True, key="agent_create_plan_btn")
    with pc2:
        if st.session_state.get("agent_plan"):
            if st.button("Clear Current Plan", use_container_width=True, key="agent_clear_plan_btn"):
                st.session_state["agent_plan"] = None
                st.rerun()

    if plan_clicked:
        ac_gate = wf.validate_navigation("action_center")
        if not ac_gate.allowed:
            st.error(ac_gate.reason)
        else:
            with st.spinner("Planning validated multi-step execution with Sarvam AI…"):
                try:
                    ctx_extra = goal_ctx.strip()
                    if active_wf and active_wf.analysis_summary:
                        blocker_lbl = active_wf.analysis_summary.get("detected_blocker", "")
                        if blocker_lbl:
                            ctx_extra = f"{ctx_extra} Blocker: {blocker_lbl}.".strip()
                    plan = orchestrator.create_plan(goal_input, extra_context=ctx_extra)
                    wf.attach_plan(plan)
                    st.session_state["agent_plan"] = plan.model_dump()
                    st.session_state["action_center_subtab"] = "approval"
                    st.success(f"Created validated {len(plan.steps)}-step plan. Decide approvals below before execution.")
                    st.rerun()
                except (OrchestrationError, WorkflowGateError, SarvamServiceError) as exc:
                    st.error(str(exc))

    raw_plan = st.session_state.get("agent_plan")
    if not raw_plan and active_wf and active_wf.plan_id and active_wf.plan_exists:
        raw_plan = HistoryService(db=engine.db).get_agent_plan_detail(active_wf.plan_id)
        if raw_plan:
            st.session_state["agent_plan"] = raw_plan
    if not raw_plan:
        return

    plan = AgentPlan.model_validate(raw_plan)
    order_str = " → ".join(plan.execution_order)
    st.markdown(
        f"""
        <div class="ds-card" style="border-color:rgba(99,102,241,0.42);margin-top:12px;">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:6px;">
                <span class="ds-badge" style="color:#A5B4FC;border-color:#6366F155;">Plan ID: {html.escape(plan.plan_id)}</span>
                <span class="ds-badge">Status: {html.escape(plan.status.replace('_', ' ').title())}</span>
                <span class="ds-badge">Order: {html.escape(order_str)}</span>
            </div>
            <div style="font-weight:700;color:#F8FAFC;margin-bottom:4px;">{html.escape(plan.goal)}</div>
            <div class="ds-muted">{html.escape(plan.summary)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_listen_control(
        slot_key=f"agent_plan_{plan.plan_id}",
        label="🔊 Read Plan Aloud",
        text=format_agent_plan_speech(plan),
        filename_stem=f"donesprint-plan-{plan.plan_id[:8]}",
    )

    tr_prefs = get_preferred_translation_settings(get_db())
    target_lang = tr_prefs["preferred_language"]
    if target_lang != "en-IN":
        tr_cache: dict[str, dict[str, Any]] = st.session_state.setdefault("translation_cache", {})
        tr_sig = _translation_sig(tr_prefs, f"agent_plan_{plan.plan_id}", plan.goal + str(len(plan.steps)))
        lang_short = ALL_TRANSLATION_LANGUAGES.get(target_lang, target_lang).split(" ")[0]
        if st.button(f"🌐 Translate Plan Prose → {lang_short}", key=f"tr_plan_{plan.plan_id}"):
            with st.spinner(f"Translating plan display text to {lang_short} (tools & args stay unchanged)…"):
                try:
                    t_plan, t_meta = TranslationService().translate_agent_plan(plan.model_dump(), target_language=target_lang)
                    tr_cache[tr_sig] = {
                        "data": t_plan,
                        "model": t_meta.model,
                        "mode": t_meta.mode,
                        "target_language": t_meta.target_language,
                        "latency_ms": t_meta.latency_ms,
                    }
                    st.session_state["translation_cache"] = tr_cache
                except (TranslationValidationError, SarvamServiceError) as exc:
                    st.error(f"{exc} Original plan preserved.")
        tp_entry = tr_cache.get(tr_sig)
        if tp_entry:
            tp = tp_entry["data"]
            step_rows = "".join(
                f"<li style='margin-bottom:4px;color:#E2E8F0;font-size:0.84rem;'><strong>{html.escape(sid)}</strong> — {html.escape(info['title'])}: {html.escape(info['rationale'])}</li>"
                for sid, info in (tp.get("steps") or {}).items()
            )
            st.markdown(
                f"""
                <div class="ds-card" style="padding:12px 14px;border-color:rgba(56,189,248,0.38);background:rgba(15,23,42,0.78);margin-bottom:10px;">
                    <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
                        <span class="ds-badge" style="color:#7DD3FC;border-color:#38BDF855;">Display Translation · {html.escape(tp_entry['target_language'])}</span>
                        <span class="ds-badge">{html.escape(tp_entry['model'])} · {tp_entry['latency_ms']} ms · tool names &amp; JSON untouched</span>
                    </div>
                    <div style="font-weight:700;color:#F8FAFC;margin-bottom:4px;">{html.escape(tp.get('goal', ''))}</div>
                    <div class="ds-muted" style="margin-bottom:6px;">{html.escape(tp.get('summary', ''))}</div>
                    <ul style="padding-left:18px;margin:0;">{step_rows}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if st.button("⚡ Score Plan Quality & Risk (Prism)", key=f"prism_plan_{plan.plan_id}"):
        with st.spinner("Evaluating plan quality and risk with Sarvam Prism…"):
            try:
                pq = DecisionService().evaluate_plan_quality(plan.model_dump())
                st.session_state["last_prism_plan_score"] = {"plan_id": plan.plan_id, **pq.model_dump()}
            except (DecisionValidationError, SarvamServiceError) as exc:
                st.error(str(exc))

    p_score = st.session_state.get("last_prism_plan_score")
    if p_score and p_score.get("plan_id") == plan.plan_id:
        rev_lbl = "Recommended" if p_score.get("needs_human_review") else "Standard"
        st.markdown(
            f"""
            <div class="ds-card" style="padding:10px 14px;border-color:rgba(245,158,11,0.38);background:rgba(15,23,42,0.78);margin-bottom:10px;">
                <span class="ds-badge" style="color:#FCD34D;border-color:#F59E0B55;">⚡ sarvam-prism · {p_score.get('latency_ms', 0)} ms</span>
                <span class="ds-badge">Quality: {p_score['plan_quality_score']}/4 ({html.escape(p_score['plan_quality_label'])})</span>
                <span class="ds-badge">Realistic: {int(round(p_score['scope_realistic_prob']*100))}%</span>
                <span class="ds-badge">Risk: {html.escape(p_score['risk_label'])}</span>
                <span class="ds-badge">Review: {rev_lbl} · Never auto-executes</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for step in plan.steps:
        badge = _step_status_badge_html(step.status)
        deps_txt = ", ".join(step.depends_on) if step.depends_on else "None"
        side_effect_desc = (
            "workspace file move (approval required)"
            if step.tool_name == "organize_workspace_files"
            else (
                "workspace read + report save (approval required)"
                if step.tool_name == "audit_project_workspace"
                else (
                    "checklist persistence (approval required)"
                    if step.tool_name == "execute_checklist"
                    else "file save (approval required)"
                )
            )
        )
        st.markdown(
            f"""
            <div class="ds-card" style="padding:14px 16px;margin-bottom:8px;">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                    <div style="font-weight:700;color:#F1F5F9;">{html.escape(step.step_id)} · {html.escape(step.title)}</div>
                    <div>{badge}</div>
                </div>
                <div class="ds-muted" style="margin-top:5px;font-size:0.81rem;">
                    Tool: <code>{html.escape(step.tool_name)}</code> · Depends on: <code>{html.escape(deps_txt)}</code>
                    · Side effect: <strong>{side_effect_desc}</strong>
                </div>
                <div class="ds-card-body" style="margin-top:6px;font-size:0.85rem;">{html.escape(step.rationale)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander(f"Inspect / edit arguments & verification for {step.step_id}"):
            st.json(step.arguments)
            edited_args_raw = st.text_area(
                "Edit action inputs (JSON — changing an approved step requires fresh approval)",
                value=json.dumps(step.arguments, indent=2),
                height=120,
                key=f"ag_edit_args_{plan.plan_id}_{step.step_id}",
            )
            if st.button(f"Update Inputs ({step.step_id})", key=f"ag_save_args_{plan.plan_id}_{step.step_id}"):
                try:
                    parsed_args = json.loads(edited_args_raw)
                    if not isinstance(parsed_args, dict):
                        raise ValueError("Action inputs must be a JSON object.")
                    updated_plan, _ = wf.invalidate_step_approval_on_edit(
                        orchestrator,
                        plan,
                        step.step_id,
                        parsed_args,
                    )
                    st.session_state["agent_plan"] = updated_plan.model_dump()
                    st.info("Action inputs updated. Please approve this step before executing.")
                    st.rerun()
                except (ValueError, json.JSONDecodeError, OrchestrationError, ToolRegistryError) as exc:
                    st.error(f"Could not update action inputs: {exc}")

            if step.verification:
                st.write(f"**Verification:** {step.verification.summary}")
                for chk in step.verification.checks:
                    mark = "✅" if chk.passed else "❌"
                    st.caption(f"{mark} `{chk.name}` — {chk.detail}")
            if step.error:
                st.error(step.error)
            if step.filename and step.saved_path:
                from app.workspace_ui import render_artifact_downloads

                st.caption(f"Saved file: `generated/{step.filename}`")
                render_artifact_downloads(
                    step.saved_path,
                    filename=step.filename,
                    key_prefix=f"ag_step_{plan.plan_id}_{step.step_id}",
                    show_preview=True,
                )

        if step.status == "proposed":
            sc1, sc2, _ = st.columns([1, 1, 2])
            if sc1.button(f"Approve {step.step_id}", key=f"ag_app_{step.step_id}", use_container_width=True):
                plan = orchestrator.approve_step(plan, step.step_id)
                wf.sync_plan_state(plan)
                st.session_state["agent_plan"] = plan.model_dump()
                st.rerun()
            if sc2.button(f"Reject {step.step_id}", key=f"ag_rej_{step.step_id}", use_container_width=True):
                plan = orchestrator.reject_step(plan, step.step_id)
                wf.sync_plan_state(plan)
                st.session_state["agent_plan"] = plan.model_dump()
                st.rerun()
        elif step.status in ("failed", "skipped"):
            rc1, _ = st.columns([1.2, 2.8])
            if rc1.button(f"↻ Retry {step.step_id}", key=f"ag_retry_{step.step_id}", use_container_width=True):
                plan = orchestrator.retry_step(plan, step.step_id)
                wf.sync_plan_state(plan)
                st.session_state["agent_plan"] = plan.model_dump()
                st.rerun()

    incomplete = orchestrator.summarize_incomplete_steps(plan)
    if incomplete and plan.status in ("partial", "failed"):
        lines_txt = "\n".join(f"- **`{i['step_id']}`** ({i['status']}): {i['reason']}" for i in incomplete)
        st.warning(f"**Incomplete steps reported honestly ({len(incomplete)}):**\n{lines_txt}")

    has_proposed = any(s.status == "proposed" for s in plan.steps)
    has_approved = any(s.status == "approved" for s in plan.steps)
    exec_gate_now = wf.validate_navigation("execution")
    ac1, ac2, ac3 = st.columns(3)
    with ac1:
        if has_proposed:
            if st.button("Approve All Proposed", use_container_width=True, key="agent_approve_all"):
                plan = orchestrator.approve_all_proposed(plan)
                wf.sync_plan_state(plan)
                st.session_state["agent_plan"] = plan.model_dump()
                st.session_state["action_center_subtab"] = "execution"
                st.rerun()
    with ac2:
        if has_approved:
            if st.button(
                "▶ Execute & Verify" if exec_gate_now.allowed else "🔒 Complete Pending Approvals First",
                type="primary",
                disabled=not exec_gate_now.allowed,
                help=None if exec_gate_now.allowed else exec_gate_now.reason,
                use_container_width=True,
                key="agent_exec_btn",
            ):
                with st.spinner("Executing approved steps sequentially and verifying outputs…"):
                    updated = orchestrator.execute_approved_steps(plan)
                    wf.sync_plan_state(updated)
                    st.session_state["agent_plan"] = updated.model_dump()
                    st.session_state["action_center_subtab"] = "execution"
                st.rerun()
    with ac3:
        if has_proposed or has_approved:
            if st.button("Cancel Pending Steps", use_container_width=True, key="agent_cancel_btn"):
                plan = orchestrator.cancel_plan(plan)
                wf.sync_plan_state(plan)
                st.session_state["agent_plan"] = plan.model_dump()
                st.info("Cancelled all pending steps; verified outputs remain intact.")
                st.rerun()

    # Stage 6 handoff once Stage 5 execution & verification has reached terminal state
    sprint_gate_now = wf.validate_navigation("focus_sprint")
    if sprint_gate_now.allowed:
        st.success("✓ Execution & Verification stage complete. Stage 6 (Focus Sprint) and Stage 7 (History) are unlocked.")
        hc1, hc2 = st.columns(2)
        if hc1.button("Proceed to 6. Focus Sprint →", type="primary", use_container_width=True, key="ac_go_sprint_btn"):
            if active_wf and active_wf.analysis_summary:
                st.session_state["sprint_prefill_task"] = active_wf.task_text
                st.session_state["sprint_prefill_blocker"] = active_wf.analysis_summary.get("detected_blocker", "Unknown or other")
                st.session_state["sprint_prefill_hint"] = active_wf.analysis_summary.get("first_action", "")
                st.session_state["sprint_prefill_analysis_id"] = active_wf.analysis_id
            navigate_to("focus_sprint")
            st.rerun()
        if hc2.button("View 7. History →", use_container_width=True, key="ac_go_hist_btn"):
            navigate_to("history")
            st.rerun()


def _render_agent_history_section(history: HistoryService) -> None:
    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="ds-card-title">Previous Agent Executions, Approvals &amp; Logs</div>', unsafe_allow_html=True)
    saved_plans = history.list_agent_plans(limit=15)
    if not saved_plans:
        st.caption("No persisted multi-step agent plans yet. Create a plan above to save execution history.")
        return

    for row in saved_plans:
        hdr = (
            f"{row['plan_id']} · {row['goal'][:60]}  ·  {row['status'].upper()}  ·  "
            f"{row.get('verified_steps', 0)}/{row.get('total_steps', 0)} verified  ·  {_format_timestamp(row['created_at'])}"
        )
        with st.expander(hdr):
            detail = history.get_agent_plan_detail(row["plan_id"])
            if not detail:
                continue
            st.write(f"**Summary:** {detail['summary']}")
            st.write(f"**Execution order:** `{' → '.join(detail['execution_order'])}`")
            for st_row in detail.get("steps", []):
                ver_txt = ""
                if st_row.get("verification"):
                    ver_txt = f" — {st_row['verification'].get('summary', '')}"
                err_txt = f" (Error: {st_row['error']})" if st_row.get("error") else ""
                st.write(
                    f"- **`{st_row['step_id']}`** ({st_row['tool_name']}) → **{st_row['status'].upper()}**{ver_txt}{err_txt}"
                )
            if detail.get("approvals"):
                st.markdown("**Approval Audit Log:**")
                for ap in detail["approvals"]:
                    st.caption(
                        f"• `{ap['step_id']}` → **{ap['decision']}** at {_format_timestamp(ap['decided_at'])}"
                        + (f" ({ap['reason']})" if ap.get("reason") else "")
                    )
            if detail.get("execution_logs"):
                st.markdown("**Structured Execution Log:**")
                for lg in detail["execution_logs"]:
                    sid_lbl = f"`{lg['step_id']}` " if lg.get("step_id") else ""
                    st.caption(
                        f"• [{lg['event_type']} · attempt {lg['attempt']}] {sid_lbl}{lg['status'].upper()} — {lg['message']}"
                    )
            bc1, bc2 = st.columns([1.4, 1])
            with bc1:
                if st.button("Attach Plan to Current Confirmed Task", key=f"ag_hist_load_{row['plan_id']}", use_container_width=True):
                    loaded_plan = AgentPlan.model_validate(
                        {
                            "plan_id": detail["plan_id"],
                            "goal": detail["goal"],
                            "summary": detail["summary"],
                            "steps": detail["steps"],
                            "execution_order": detail["execution_order"],
                            "status": detail["status"],
                            "created_at": detail["created_at"],
                        }
                    )
                    try:
                        WorkflowManager(db=history.db).attach_plan(loaded_plan)
                        st.session_state["agent_plan"] = loaded_plan.model_dump()
                        st.rerun()
                    except WorkflowGateError as exc:
                        st.error(str(exc))
            with bc2:
                if st.button("Delete Plan Record", key=f"ag_hist_del_{row['plan_id']}", use_container_width=True):
                    history.delete_agent_plan(row["plan_id"])
                    if (st.session_state.get("agent_plan") or {}).get("plan_id") == row["plan_id"]:
                        st.session_state["agent_plan"] = None
                    st.success("Deleted persisted agent plan record.")
                    st.rerun()


def render_action_center() -> None:
    _page_header(
        "Stages 3–5 · AI Action Center, Approval & Execution",
        "Build a validated plan, decide approvals, and execute with real verification. Nothing saves until approved.",
    )
    if not enforce_page_access("action_center"):
        return
    _render_missing_key_banner()

    engine = ActionEngineService()
    reg = get_tool_registry()
    tools = reg.list_tools()
    tool_names = [t.name for t in tools]

    tab_agent, tab_create, tab_saved = st.tabs(
        ["Multi-Step Agent Plan", "Draft / Run Tool", "Saved Deliverables"]
    )

    with tab_agent:
        _render_agent_plan_tab(engine)
        _render_agent_history_section(HistoryService())

    with tab_create:
        # Tool selector cards (clean wrapped grid, max 4 per row)
        cols_per_row = 4 if len(tools) >= 4 else max(1, len(tools))
        for start in range(0, len(tools), cols_per_row):
            chunk = tools[start : start + cols_per_row]
            tcols = st.columns(cols_per_row)
            for idx, tool in enumerate(chunk):
                selected = st.session_state.get("action_prefill_tool") == tool.name
                border = "#6366F1" if selected else "rgba(148,163,184,0.16)"
                bg = "rgba(99,102,241,0.14)" if selected else "rgba(17,24,39,0.85)"
                badge_txt = "WORKSPACE" if tool.tool_kind == "workspace" else "DELIVERABLE"
                with tcols[idx]:
                    st.markdown(
                        f"""
                        <div class="ds-card" style="border-color:{border};background:{bg};padding:12px 14px;min-height:118px;margin-bottom:8px;">
                            <div style="font-size:0.65rem;letter-spacing:0.06em;color:#93C5FD;font-weight:700;">{badge_txt}</div>
                            <div style="font-weight:700;color:#F8FAFC;font-size:0.88rem;margin-top:2px;">{html.escape(tool.display_name)}</div>
                            <div class="ds-muted" style="font-size:0.77rem;margin-top:4px;">{html.escape(tool.description)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        default_idx = (
            tool_names.index(st.session_state["action_prefill_tool"])
            if st.session_state.get("action_prefill_tool") in tool_names
            else 0
        )
        chosen_tool = st.selectbox(
            "Select controlled tool",
            options=tool_names,
            index=default_idx,
            format_func=lambda k: reg.get(k).display_name,
            key="ac_tool_select",
        )
        st.session_state["action_prefill_tool"] = chosen_tool

        prefill_topic = st.session_state.get("action_prefill_topic", "")

        with st.form("ac_action_form"):
            raw_inputs: dict[str, Any] = {}
            if chosen_tool == "generate_interview_questions":
                c1, c2 = st.columns(2)
                role = c1.text_input("Role or topic", value=prefill_topic, placeholder="e.g., Python Backend Developer")
                level = c2.selectbox("Experience level", ["Beginner", "Intermediate", "Senior"], index=1)
                c3, c4 = st.columns([1, 2])
                count = c3.slider("Number of questions", min_value=3, max_value=20, value=10)
                focus = c4.text_input("Focus areas (optional)", placeholder="e.g., OOP, async/await, REST APIs, SQL")
                raw_inputs = {
                    "role_or_topic": role,
                    "experience_level": level,
                    "question_count": count,
                    "focus_areas": focus,
                }
            elif chosen_tool == "create_project_readme":
                c1, c2 = st.columns(2)
                pname = c1.text_input("Project name", value=prefill_topic[:60], placeholder="e.g., DoneSprint AI")
                stack = c2.text_input("Tech stack", placeholder="e.g., Python, Streamlit, SQLite, Sarvam AI")
                desc = st.text_area("What does the project do?", placeholder="Concise description of the problem it solves…", height=80)
                feats = st.text_input("Key features (comma-separated, optional)", placeholder="Task analysis, Focus sprint, Accountability coach")
                setup = st.text_input("Setup notes (optional)", placeholder="e.g., pip install -r requirements.txt && streamlit run app.py")
                raw_inputs = {
                    "project_name": pname,
                    "description": desc,
                    "tech_stack": stack,
                    "key_features": feats,
                    "setup_notes": setup,
                }
            elif chosen_tool == "create_study_plan":
                c1, c2 = st.columns(2)
                subj = c1.text_input("Subject or exam goal", value=prefill_topic[:80], placeholder="e.g., Data Structures & Algorithms Exam")
                level = c2.selectbox("Current level", ["Beginner", "Intermediate", "Exam Review"], index=1)
                topics = st.text_area("Chapters / topics to cover", placeholder="e.g., Arrays, Trees, Graphs, Dynamic Programming", height=80)
                c3, c4 = st.columns(2)
                days = c3.slider("Timeframe (days)", min_value=1, max_value=60, value=7)
                mins = c4.slider("Daily study minutes", min_value=15, max_value=240, value=60, step=15)
                raw_inputs = {
                    "subject_or_goal": subj,
                    "topics": topics,
                    "timeframe_days": days,
                    "daily_minutes": mins,
                    "current_level": level,
                }
            elif chosen_tool == "create_action_guide":
                c1, c2 = st.columns([2, 1])
                doc_title = c1.text_input(
                    "Document or task title",
                    value=prefill_topic[:100],
                    placeholder="e.g., Backend Engineer Resume Refinement",
                )
                doc_type = c2.selectbox(
                    "Document type",
                    ["Resume / CV", "Assignment / Report", "Project Brief", "SOP / Essay", "General Document"],
                    index=0,
                )
                task_goal = st.text_area(
                    "What should this guide help you finish?",
                    placeholder="e.g., Turn my projects and internship bullets into a cohesive career narrative and rewrite summary + top 3 bullets.",
                    height=80,
                )
                key_points = st.text_area(
                    "Key points / requirements / raw notes (optional)",
                    placeholder="Paste bullet points, rubric requirements, or key sections to cover…",
                    height=90,
                )
                target_outcome = st.text_input(
                    "Target outcome or audience (optional)",
                    placeholder="e.g., Ready for SDE internship applications this week",
                )
                raw_inputs = {
                    "document_title": doc_title,
                    "task_goal": task_goal,
                    "key_points_or_requirements": key_points,
                    "target_outcome": target_outcome,
                    "document_type": doc_type,
                }
            elif chosen_tool == "create_document":
                c1, c2 = st.columns([2, 1])
                title = c1.text_input("Document title", value=prefill_topic[:100], placeholder="e.g., DBMS Exam Revision Notes")
                doc_kind = c2.selectbox("Document kind", ["Action Plan", "Study Notes", "Project Plan", "Meeting Summary", "Checklist", "General Notes"])
                objective = st.text_area("Objective", placeholder="What should this document make clear or help you finish?", height=75)
                src_pts = st.text_area("Source notes / bullet points (optional)", placeholder="Paste raw notes or requirements…", height=85)
                audience = st.text_input("Audience (optional)", placeholder="e.g., Myself before Friday's exam")
                raw_inputs = {
                    "title": title,
                    "doc_kind": doc_kind,
                    "objective": objective,
                    "source_points": src_pts,
                    "audience": audience,
                }
            elif chosen_tool == "build_interview_package":
                c1, c2, c3 = st.columns([2, 1, 1])
                t_role = c1.text_input("Target role", value=prefill_topic[:100], placeholder="e.g., Python Backend Developer")
                i_lvl = c2.selectbox("Experience level", ["Beginner", "Intermediate", "Senior"], index=1, key="pkg_lvl")
                i_hrs = c3.number_input("Hours until interview", min_value=1, max_value=336, value=18, step=1)
                t_focus = st.text_input("Technical focus areas (optional)", placeholder="e.g., Python, FastAPI, SQL, System Design")
                bg = st.text_area("Background / resume highlights (optional)", placeholder="Briefly summarize projects or experience…", height=75)
                q_cnt = st.slider("Number of questions", min_value=4, max_value=18, value=8, key="pkg_qcnt")
                raw_inputs = {
                    "target_role": t_role,
                    "experience_level": i_lvl,
                    "hours_until_interview": int(i_hrs),
                    "tech_focus": t_focus,
                    "background_summary": bg,
                    "question_count": q_cnt,
                }
            elif chosen_tool == "create_schedule_plan":
                c1, c2 = st.columns([2, 1])
                g_title = c1.text_input("Schedule title", value=prefill_topic[:100], placeholder="e.g., Interview Prep Sprint Plan")
                s_date = c2.text_input("Start date YYYY-MM-DD (optional)", placeholder="Leave blank for today")
                tasks_txt = st.text_area("Tasks to schedule (one per line)", placeholder="Review Python fundamentals\nPractice 4 SQL queries\nRehearse 3 HR STAR stories\nRun 15-min mock drill", height=95)
                c3, c4, c5, c6 = st.columns([1, 1, 1, 1])
                s_time = c3.text_input("Daily start (HH:MM)", value="09:00")
                b_min = c4.number_input("Block (min)", min_value=15, max_value=180, value=45, step=5)
                s_days = c5.number_input("Days", min_value=1, max_value=14, value=2, step=1)
                exp_ics = c6.checkbox("Export .ics", value=True)
                raw_inputs = {
                    "goal_title": g_title,
                    "tasks_to_schedule": tasks_txt,
                    "start_date": s_date,
                    "daily_start_time": s_time,
                    "block_minutes": int(b_min),
                    "days": int(s_days),
                    "export_ics": bool(exp_ics),
                }
            elif chosen_tool == "audit_project_workspace":
                ws_dir = st.text_input(
                    "Authorized project folder path",
                    placeholder="e.g., /home/user/my_project",
                )
                p_goal = st.text_input(
                    "Audit goal (optional)",
                    value=prefill_topic[:120],
                    placeholder="e.g., Check README completeness and submission readiness",
                )
                max_f = st.slider("Max files to scan", min_value=20, max_value=400, value=120, step=20)
                raw_inputs = {
                    "workspace_dir": ws_dir,
                    "project_goal": p_goal,
                    "max_files": int(max_f),
                }
            elif chosen_tool == "organize_workspace_files":
                ws_dir = st.text_input(
                    "Authorized folder path to organize",
                    placeholder="e.g., /home/user/Downloads/project_dump",
                )
                raw_inputs = {
                    "workspace_dir": ws_dir,
                }
            elif chosen_tool == "execute_checklist":
                c1, c2 = st.columns([2, 1])
                chk_title = c1.text_input(
                    "Task checklist title",
                    value=prefill_topic[:120],
                    placeholder="e.g., Release Readiness Checklist",
                )
                op = c2.selectbox(
                    "Operation",
                    ["create_or_sync", "update_item", "progress_report"],
                    index=0,
                )
                items_txt = st.text_area(
                    "Checklist items (one per line, for create/sync)",
                    placeholder="Draft outline\nReview edge cases\nWrite final summary",
                    height=80,
                )
                c3, c4 = st.columns(2)
                cid = c3.text_input("Existing Contract ID (optional)", placeholder="e.g., ctr_12ab34cd")
                iid = c4.text_input("Item ID to update (when update_item)", placeholder="e.g., user_1")
                c5, c6 = st.columns(2)
                istatus = c5.selectbox("New item status", ["completed", "in_progress", "blocked", "pending"], index=0)
                uconf = c6.checkbox("I confirm this item status update & evidence", value=False)
                ev = st.text_input("Supporting evidence note (optional)", placeholder="e.g., Reviewed 10 questions cleanly")
                raw_inputs = {
                    "task_title": chk_title,
                    "items": [ln.strip() for ln in items_txt.splitlines() if ln.strip()],
                    "contract_id": cid.strip() or None,
                    "operation": op,
                    "item_id": iid.strip() or None,
                    "item_status": istatus if op == "update_item" else None,
                    "evidence": ev,
                    "user_confirmed": bool(uconf),
                }

            submitted = st.form_submit_button("Preview Action Before Approval", type="primary", use_container_width=True)

        if submitted:
            with st.spinner("Validating schema & generating safe preview…"):
                try:
                    preview_out = reg.preview_tool(
                        chosen_tool,
                        raw_inputs,
                        action_engine=engine,
                        history_service=HistoryService(),
                    )
                    raw_prop = (preview_out.structured_data or {}).get("proposal")
                    if raw_prop:
                        proposal = ActionProposal.model_validate(raw_prop)
                    else:
                        import uuid

                        proposal = ActionProposal(
                            proposal_id=str(uuid.uuid4())[:8],
                            action_type=chosen_tool,  # type: ignore[arg-type]
                            title=preview_out.title,
                            explanation=preview_out.summary,
                            filename=preview_out.filename,
                            content_markdown=preview_out.content_markdown,
                            input_payload=dict(preview_out.input_payload),
                            approved=False,
                        )
                    st.session_state["pending_proposal"] = proposal.model_dump()
                    st.session_state["last_approved_action"] = None
                    st.success("Preview ready! Review it below and explicitly approve before anything is executed or saved.")
                except (ActionEngineError, ToolRegistryError, SarvamServiceError) as exc:
                    st.error(str(exc))

        # Review & Approval Gate
        pending_raw = st.session_state.get("pending_proposal")
        if pending_raw:
            proposal = ActionProposal.model_validate(pending_raw)
            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="ds-card" style="border-color:rgba(245,158,11,0.45);">
                    <div style="font-size:0.72rem;font-weight:700;letter-spacing:0.08em;color:#FCD34D;text-transform:uppercase;">
                        Awaiting Your Explicit Approval — Not Executed or Saved Yet
                    </div>
                    <div style="font-size:1.15rem;font-weight:700;color:#F8FAFC;margin:4px 0;">{html.escape(proposal.title)}</div>
                    <div class="ds-muted">{html.escape(proposal.explanation)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            custom_fname = st.text_input("Output filename (saved inside user generated/)", value=proposal.filename, key="ac_review_fname")
            pv_tab, ed_tab = st.tabs(["Preview", "Edit Before Executing"])
            with pv_tab:
                st.markdown(proposal.content_markdown)
            with ed_tab:
                edited_md = st.text_area(
                    "Editable Markdown content",
                    value=proposal.content_markdown,
                    height=320,
                    key=f"ac_edit_md_{proposal.proposal_id}",
                )

            confirm_check = st.checkbox(
                "I have reviewed this action and explicitly approve executing & saving the verified output.",
                key=f"ac_confirm_chk_{proposal.proposal_id}",
            )
            ab1, ab2 = st.columns([1.4, 1])
            with ab1:
                if st.button(
                    "Approve, Execute & Verify",
                    type="primary",
                    disabled=not confirm_check,
                    use_container_width=True,
                    key="ac_approve_btn",
                ):
                    try:
                        t_def = reg.get(proposal.action_type)
                        exec_out = reg.execute_tool(
                            proposal.action_type,
                            proposal.input_payload,
                            user_approved=True,
                            staged_proposal=(proposal if t_def.tool_kind == "deliverable" else None),
                            edited_markdown=edited_md if t_def.tool_kind == "deliverable" else None,
                            custom_filename=custom_fname,
                            action_engine=engine,
                            history_service=HistoryService(),
                        )
                        saved_prop = proposal.model_copy(
                            update={
                                "filename": exec_out.filename,
                                "content_markdown": exec_out.content_markdown,
                                "approved": True,
                                "saved_path": exec_out.saved_path,
                                "companion_files": exec_out.companion_files,
                                "record_id": exec_out.record_id,
                            }
                        )
                        st.session_state["last_approved_action"] = saved_prop.model_dump()
                        st.session_state["pending_proposal"] = None
                        if exec_out.verification and exec_out.verification.verified:
                            try:
                                WorkflowManager(db=engine.db).record_single_tool_execution(
                                    tool_name=proposal.action_type,
                                    title=exec_out.title,
                                    filename=exec_out.filename,
                                    verified=True,
                                    verification_summary=exec_out.verification.summary,
                                )
                            except (WorkflowGateError, PermissionError):
                                pass
                            st.success(f"Approved, saved & verified: `generated/{exec_out.filename}` ({exec_out.verification.summary})")
                        elif exec_out.verification:
                            st.warning(f"Saved `generated/{exec_out.filename}`, verification partial: {exec_out.verification.summary}")
                        st.rerun()
                    except (ActionEngineError, ToolRegistryError) as exc:
                        st.error(str(exc))
            with ab2:
                if st.button("Cancel & Discard Preview", use_container_width=True, key="ac_cancel_btn"):
                    st.session_state["pending_proposal"] = None
                    st.info("Preview discarded. Nothing was executed or written to disk.")
                    st.rerun()

        last_saved = st.session_state.get("last_approved_action")
        if last_saved:
            from app.workspace_ui import render_artifact_downloads

            st.success(f"Approved and saved to `generated/{last_saved['filename']}`.")
            if last_saved.get("saved_path"):
                render_artifact_downloads(
                    last_saved["saved_path"],
                    filename=last_saved["filename"],
                    key_prefix="ac_dl_last",
                    show_preview=False,
                )
            else:
                st.download_button(
                    label=f"⬇ Download {last_saved['filename']}",
                    data=last_saved["content_markdown"].encode("utf-8"),
                    file_name=last_saved["filename"],
                    mime="text/markdown",
                    type="primary",
                    key="ac_dl_last",
                )

    with tab_saved:
        saved_rows = engine.list_saved_actions(limit=30)
        if not saved_rows:
            st.info("No approved deliverables yet. Preview and approve a tool in the second tab.")
        else:
            for row in saved_rows:
                tool_disp = reg.get(row["action_type"]) if reg.has_tool(row["action_type"]) else None
                label_type = tool_disp.display_name if tool_disp else row["action_type"]
                with st.expander(f"{row['filename']} · {row['title']} ({_format_timestamp(row['approved_at'])})"):
                    st.caption(f"Tool: {label_type} · Local path: `generated/{row['filename']}`")
                    st.markdown(row["content_markdown"])
                    d1, d2 = st.columns([2, 1])
                    with d1:
                        dl_loaded = engine.read_user_artifact_bytes(
                            record_id=row["id"],
                            filename=row["filename"],
                            saved_path=row.get("file_path"),
                        )
                        dl_bytes = dl_loaded[0] if dl_loaded else row["content_markdown"].encode("utf-8")
                        dl_name = dl_loaded[1] if dl_loaded else row["filename"]
                        st.download_button(
                            label=f"Download {dl_name}",
                            data=dl_bytes,
                            file_name=dl_name,
                            mime="text/markdown",
                            key=f"ac_dl_{row['id']}",
                        )
                    with d2:
                        if st.button("Delete File", key=f"ac_del_{row['id']}", use_container_width=True):
                            engine.delete_saved_action(row["id"])
                            st.success("Deleted saved deliverable.")
                            st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Page 4: 15-Minute Focus Sprint + Live Accountability Coach (Features 4 & 5)
# ─────────────────────────────────────────────────────────────────────────────


@st.fragment(run_every="1s")
def _live_timer_fragment() -> None:
    """Real-time local countdown timer — NEVER calls the AI API."""
    active = st.session_state.get("active_sprint")
    if not active or active.get("finalized"):
        return

    rem = compute_remaining_seconds(active)
    planned = max(1, int(active.get("planned_duration_sec", 900)))
    status = active.get("timer_status", "idle")

    if status == "running" and rem <= 0:
        st.session_state["active_sprint"] = finish_timer(active, auto_expired=True)
        st.rerun(scope="app")
        return

    elapsed = max(0, planned - rem)
    pct_time = min(1.0, max(0.0, elapsed / planned))

    label_map = {
        "idle": ("READY TO START", "#94A3B8"),
        "running": ("LIVE FOCUS SPRINT", "#10B981"),
        "paused": ("PAUSED", "#F59E0B"),
        "ended": ("ENDED EARLY — REFLECT BELOW", "#FB7185"),
        "completed_timer": ("TIME COMPLETE — REPORT OUTCOME", "#38BDF8"),
    }
    status_label, status_color = label_map.get(status, ("SPRINT", "#94A3B8"))

    st.markdown(
        f"""
        <div class="ds-timer-box">
            <div class="ds-timer-status" style="color:{status_color};">● {status_label}</div>
            <div class="ds-timer-digits">{format_mm_ss(rem)}</div>
            <div class="ds-timer-sub">
                Elapsed: {format_mm_ss(elapsed)} / {format_mm_ss(planned)} · Local clock (0 AI calls)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(pct_time)


def _send_coach_message(user_msg: str) -> None:
    active = st.session_state.get("active_sprint")
    if not active:
        return
    clean = user_msg.strip()
    if not clean:
        return

    rem = compute_remaining_seconds(active)
    history_svc = HistoryService()
    coach_svc = AccountabilityCoachService()

    # Persist user message immediately
    active["chat_history"].append({"role": "user", "content": clean})
    history_svc.add_coach_message(active["sprint_id"], "user", clean, time_remaining_sec=rem)

    try:
        elapsed = compute_elapsed_seconds(active)
        planned = int(active.get("planned_duration_sec", 900))
        exec_ctx = history_svc.format_context_for_prompt(active["task_name"], limit=2)
        reply = coach_svc.reply(
            user_message=clean,
            task_name=active["task_name"],
            sprint_objective=active["sprint_objective"],
            distraction_rule=active["distraction_rule"],
            steps=active["steps"],
            time_remaining_sec=rem,
            chat_history=active["chat_history"],
            detected_blocker=active.get("detected_blocker", "Unknown or other"),
            success_criteria=active.get("success_criteria", ""),
            elapsed_sec=elapsed,
            planned_sec=planned,
            execution_context=exec_ctx,
        )
        active["chat_history"].append({"role": "assistant", "content": reply})
        history_svc.add_coach_message(active["sprint_id"], "assistant", reply, time_remaining_sec=rem)
        active["coach_error"] = None
    except (ValueError, SarvamServiceError) as exc:
        active["coach_error"] = str(exc)

    st.session_state["active_sprint"] = active


def _render_sprint_planner() -> None:
    last_summary = st.session_state.get("last_sprint_summary")
    if last_summary:
        st.success(last_summary)
        _render_listen_control(
            slot_key="sprint_completion_summary",
            label="🔊 Hear Summary",
            text=last_summary,
            filename_stem="donesprint-completion-summary",
        )
        if st.button("Dismiss Notice", key="fs_dismiss_summary"):
            st.session_state["last_sprint_summary"] = None
            st.rerun()

    st.markdown(
        """
        <div class="ds-card">
            <div class="ds-card-title">Set Up Your Next Focus Sprint</div>
            <div class="ds-muted">
                Convert a task into a realistic, time-boxed 15-minute execution slice with 3–5 checkable steps and a distraction rule.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    mode_ai, mode_manual = st.tabs(["AI Sprint Plan (Sarvam)", "Quick Manual Sprint (0 AI Credits)"])

    with mode_ai:
        c1, c2 = st.columns([2.2, 1])
        task_name = c1.text_input(
            "Task for this sprint",
            value=st.session_state.get("sprint_prefill_task", ""),
            placeholder="e.g., Prepare for Python interview — decorators and generators",
            key="fs_ai_task",
        )
        duration_min = c2.selectbox(
            "Sprint duration (minutes)",
            options=[10, 15, 20, 25, 30, 45],
            index=[10, 15, 20, 25, 30, 45].index(st.session_state.get("default_sprint_minutes", 15))
            if st.session_state.get("default_sprint_minutes", 15) in [10, 15, 20, 25, 30, 45]
            else 1,
            key="fs_ai_duration",
        )
        b_idx = (
            ALLOWED_BLOCKERS.index(st.session_state.get("sprint_prefill_blocker", "Unknown or other"))
            if st.session_state.get("sprint_prefill_blocker") in ALLOWED_BLOCKERS
            else len(ALLOWED_BLOCKERS) - 1
        )
        c3, c4 = st.columns([1, 2])
        blocker = c3.selectbox("Likely blocker", ALLOWED_BLOCKERS, index=b_idx, key="fs_ai_blocker")
        hint = c4.text_input(
            "Context / starting hint (optional)",
            value=st.session_state.get("sprint_prefill_hint", ""),
            placeholder="e.g., Start with 3 short code snippets",
            key="fs_ai_hint",
        )

        if st.button("Generate Focus Sprint Plan", type="primary", use_container_width=True, key="fs_gen_btn"):
            svc = FocusSprintService()
            with st.spinner("Designing a realistic 15-minute execution slice…"):
                try:
                    plan = svc.generate_sprint_plan(
                        task_name=task_name,
                        duration_minutes=duration_min,
                        detected_blocker=blocker,
                        analysis_hint=hint,
                    )
                    st.session_state["draft_sprint_plan"] = {
                        "task_name": task_name.strip(),
                        "duration_min": int(duration_min),
                        "detected_blocker": blocker,
                        "analysis_id": st.session_state.get("sprint_prefill_analysis_id"),
                        "source": "ai",
                        **plan.model_dump(),
                    }
                    st.success("Sprint plan ready! Review it below and launch your session.")
                except (ValueError, SarvamServiceError) as exc:
                    st.error(str(exc))

    with mode_manual:
        mc1, mc2 = st.columns([2.2, 1])
        m_task = mc1.text_input("Task name", value=st.session_state.get("sprint_prefill_task", ""), placeholder="e.g., Finish database schema draft", key="fs_m_task")
        m_dur = mc2.selectbox("Duration (min)", [5, 10, 15, 20, 25, 30], index=2, key="fs_m_dur")
        m_obj = st.text_input("Sprint objective (optional)", placeholder="What tangible output exists after this sprint?", key="fs_m_obj")
        m_steps_raw = st.text_area(
            "Action steps (one per line, 3–5 steps)",
            placeholder="Outline tables on paper\nWrite CREATE TABLE statements\nVerify foreign keys and indexes",
            height=96,
            key="fs_m_steps",
        )
        m_rule = st.text_input(
            "Distraction-control rule",
            value="Phone in another room; only 1 work window open until the timer hits 00:00.",
            key="fs_m_rule",
        )
        if st.button("Prepare Manual Sprint", type="primary", use_container_width=True, key="fs_m_build"):
            if not m_task.strip():
                st.error("Enter a task name first.")
            else:
                plan = FocusSprintService.build_manual_plan(
                    task_name=m_task,
                    steps_text=m_steps_raw.splitlines(),
                    objective=m_obj,
                    distraction_rule=m_rule,
                )
                st.session_state["draft_sprint_plan"] = {
                    "task_name": m_task.strip(),
                    "duration_min": int(m_dur),
                    "detected_blocker": st.session_state.get("sprint_prefill_blocker", "Unknown or other"),
                    "analysis_id": st.session_state.get("sprint_prefill_analysis_id"),
                    "source": "manual",
                    **plan.model_dump(),
                }
                st.success("Manual sprint ready! Launch below.")

    draft = st.session_state.get("draft_sprint_plan")
    if draft:
        steps_li = "".join(f"<li style='margin-bottom:5px;color:#E2E8F0;'>{html.escape(s)}</li>" for s in draft["steps"])
        st.markdown(
            f"""
            <div class="ds-card" style="border-color:rgba(16,185,129,0.42);margin-top:14px;">
                <div style="font-size:0.72rem;font-weight:700;letter-spacing:0.08em;color:#6EE7B7;text-transform:uppercase;">
                    Ready to Launch · {draft['duration_min']}-Minute Sprint ({draft['source'].upper()})
                </div>
                <div style="font-size:1.15rem;font-weight:700;color:#F8FAFC;margin:4px 0 8px 0;">
                    {html.escape(draft['sprint_objective'])}
                </div>
                <div class="ds-distraction-rule"><strong>Distraction Rule:</strong> {html.escape(draft['distraction_rule'])}</div>
                <ol style="padding-left:20px;margin:0 0 10px 0;">{steps_li}</ol>
                <div class="ds-muted"><strong>Success criteria:</strong> {html.escape(draft['success_criteria'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        lc1, lc2 = st.columns([1.6, 1])
        with lc1:
            if st.button("▶ Start Focus Sprint Now", type="primary", use_container_width=True, key="fs_launch_btn"):
                history_svc = HistoryService()
                planned_sec = int(draft["duration_min"]) * 60
                sprint_id = history_svc.create_sprint(
                    task_name=draft["task_name"],
                    sprint_objective=draft["sprint_objective"],
                    steps=draft["steps"],
                    distraction_rule=draft["distraction_rule"],
                    success_criteria=draft["success_criteria"],
                    detected_blocker=draft.get("detected_blocker", "Unknown or other"),
                    planned_duration_sec=planned_sec,
                    analysis_id=draft.get("analysis_id"),
                    source=draft.get("source", "ai"),
                )
                state_obj = {
                    "sprint_id": sprint_id,
                    "task_name": draft["task_name"],
                    "sprint_objective": draft["sprint_objective"],
                    "distraction_rule": draft["distraction_rule"],
                    "success_criteria": draft["success_criteria"],
                    "detected_blocker": draft.get("detected_blocker", "Unknown or other"),
                    "planned_duration_sec": planned_sec,
                    "timer_status": "idle",
                    "timer_started_epoch": None,
                    "paused_at_epoch": None,
                    "total_paused_sec": 0.0,
                    "awaiting_reflection": False,
                    "finalized": False,
                    "steps": [
                        {"step_order": i + 1, "step_text": s, "is_completed": False}
                        for i, s in enumerate(draft["steps"])
                    ],
                    "chat_history": [],
                    "coach_error": None,
                }
                st.session_state["active_sprint"] = start_timer(state_obj)
                try:
                    WorkflowManager(db=history_svc.db).record_sprint_started(sprint_id)
                except (WorkflowGateError, PermissionError):
                    pass
                st.session_state["draft_sprint_plan"] = None
                st.session_state["last_sprint_summary"] = None
                st.rerun()
        with lc2:
            if st.button("Discard Draft", use_container_width=True, key="fs_discard_draft"):
                st.session_state["draft_sprint_plan"] = None
                st.rerun()


def _render_active_sprint() -> None:
    active = st.session_state["active_sprint"]
    history_svc = HistoryService()

    # Header bar
    st.markdown(
        f"""
        <div class="ds-card" style="padding:14px 18px;margin-bottom:12px;">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                <div>
                    <div class="ds-muted" style="font-size:0.74rem;text-transform:uppercase;letter-spacing:0.06em;">Current Task</div>
                    <div style="font-size:1.15rem;font-weight:700;color:#F8FAFC;">{html.escape(active['task_name'])}</div>
                </div>
                <span class="ds-badge">Blocker: {html.escape(active.get('detected_blocker', 'Unknown or other'))}</span>
            </div>
            <div class="ds-muted" style="margin-top:6px;"><strong style="color:#CBD5E1;">Objective:</strong> {html.escape(active['sprint_objective'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.15, 1.0], gap="large")

    # LEFT: Timer + Controls + Distraction Rule + Checklist + Reflection
    with col_left:
        if active.get("timer_status") == "running":
            _live_timer_fragment()
        else:
            rem = compute_remaining_seconds(active)
            planned = max(1, int(active.get("planned_duration_sec", 900)))
            elapsed = max(0, planned - rem)
            status = active.get("timer_status", "idle")
            lbl = {"idle": ("READY", "#94A3B8"), "paused": ("PAUSED", "#F59E0B"), "ended": ("ENDED EARLY", "#FB7185"), "completed_timer": ("TIME COMPLETE", "#38BDF8")}.get(status, ("SPRINT", "#94A3B8"))
            st.markdown(
                f"""
                <div class="ds-timer-box">
                    <div class="ds-timer-status" style="color:{lbl[1]};">● {lbl[0]}</div>
                    <div class="ds-timer-digits">{format_mm_ss(rem)}</div>
                    <div class="ds-timer-sub">Elapsed: {format_mm_ss(elapsed)} / {format_mm_ss(planned)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(1.0, max(0.0, elapsed / planned)))

        # Timer controls (never call AI!)
        status = active.get("timer_status", "idle")
        if not active.get("awaiting_reflection"):
            tc1, tc2, tc3 = st.columns(3)
            with tc1:
                if status == "idle":
                    if st.button("▶ Start", type="primary", use_container_width=True, key="fs_btn_start"):
                        st.session_state["active_sprint"] = start_timer(active)
                        st.rerun()
                elif status == "running":
                    if st.button("⏸ Pause", use_container_width=True, key="fs_btn_pause"):
                        st.session_state["active_sprint"] = pause_timer(active)
                        st.rerun()
                elif status == "paused":
                    if st.button("▶ Resume", type="primary", use_container_width=True, key="fs_btn_resume"):
                        st.session_state["active_sprint"] = resume_timer(active)
                        st.rerun()
            with tc2:
                if st.button("⏹ End Early", use_container_width=True, key="fs_btn_end"):
                    st.session_state["active_sprint"] = finish_timer(active, auto_expired=False)
                    st.rerun()
            with tc3:
                if st.button("✓ Reflect & Save", type="primary" if status != "paused" else "secondary", use_container_width=True, key="fs_btn_reflect"):
                    st.session_state["active_sprint"] = finish_timer(active, auto_expired=False)
                    st.rerun()

        st.markdown(
            f'<div class="ds-distraction-rule"><strong>Distraction-Control Rule:</strong> {html.escape(active.get("distraction_rule", ""))}</div>',
            unsafe_allow_html=True,
        )
        _render_listen_control(
            slot_key=f"sprint_reminder_{active['sprint_id']}",
            label="🔊 Progress Update",
            text=format_sprint_reminder_speech(active, compute_remaining_seconds(active)),
            filename_stem=f"donesprint-reminder-{active['sprint_id']}",
        )

        # Interactive Checklist (100% local + SQLite persisted)
        done_cnt, total_cnt, pct = compute_step_progress(active["steps"])
        rem_cnt = total_cnt - done_cnt
        st.markdown(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:4px;">
                <span style="font-weight:700;color:#F1F5F9;font-size:0.95rem;">Sprint Checklist</span>
                <span style="font-family:'JetBrains Mono',monospace;font-size:0.82rem;color:#A5B4FC;">
                    {pct}% · {done_cnt} done · {rem_cnt} left
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(pct / 100.0)

        changed_any = False
        for step in active["steps"]:
            chk_key = f"fs_step_{active['sprint_id']}_{step['step_order']}"
            new_val = st.checkbox(
                step["step_text"],
                value=bool(step["is_completed"]),
                key=chk_key,
            )
            if new_val != bool(step["is_completed"]):
                step["is_completed"] = new_val
                history_svc.update_step_status(active["sprint_id"], step["step_order"], new_val)
                changed_any = True
        if changed_any:
            st.session_state["active_sprint"] = active
            st.rerun()

        if active.get("success_criteria"):
            st.caption(f"Success criteria: {active['success_criteria']}")

        # Completion Reflection (Never marks task complete automatically!)
        if active.get("awaiting_reflection"):
            st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
            st.markdown(
                """
                <div class="ds-card" style="border-color:rgba(99,102,241,0.48);">
                    <div class="ds-card-title">Completion Reflection (Required to Save)</div>
                    <div class="ds-muted">DoneSprint never auto-marks a task complete. Report what actually happened:</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.form("fs_reflection_form"):
                outcome = st.radio("Sprint outcome", SPRINT_OUTCOMES, index=0)
                note = st.text_area(
                    "Short explanation (what worked, what blocked you, or next step)",
                    placeholder="e.g., Finished first 2 sections; stuck on edge-case test.",
                    height=78,
                )
                save_ref = st.form_submit_button("Save Sprint to History", type="primary", use_container_width=True)
            if save_ref:
                actual_sec = int(active.get("final_elapsed_sec", compute_elapsed_seconds(active)))
                done_cnt, total_cnt, _ = compute_step_progress(active["steps"])
                history_svc.finalize_sprint(
                    sprint_id=active["sprint_id"],
                    actual_duration_sec=actual_sec,
                    outcome=outcome,
                    reflection=note,
                    completed_steps=done_cnt,
                    total_steps=total_cnt,
                )
                if "completed" in (outcome or "").lower():
                    try:
                        WorkflowManager(db=history_svc.db).mark_task_completed()
                    except (WorkflowGateError, PermissionError):
                        pass
                st.session_state["last_sprint_summary"] = (
                    f"Saved sprint '{active['task_name']}' ({format_mm_ss(actual_sec)}, "
                    f"{done_cnt}/{total_cnt} steps, outcome: {outcome})."
                )
                st.session_state["active_sprint"] = None
                st.session_state["cached_ai_insights"] = None
                st.rerun()

    # RIGHT: Interactive AI Accountability Coach (Feature 5)
    with col_right:
        st.markdown(
            """
            <div class="ds-card" style="padding:14px 16px 12px 16px;margin-bottom:8px;">
                <div class="ds-card-title" style="margin-bottom:2px;">Live AI Accountability Coach</div>
                <div class="ds-muted" style="font-size:0.79rem;">
                    Aware of your task, objective, checked steps, remaining steps, and live timer.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Quick update chips
        st.markdown('<div class="ds-muted" style="font-size:0.74rem;margin-bottom:4px;">Quick check-in:</div>', unsafe_allow_html=True)
        chips = [
            ("Completed step 1", "I completed the first step."),
            ("I'm stuck", "I am stuck on the current step and need help simplifying it."),
            ("Got distracted", "I got distracted and need a quick reset."),
            ("5 min left", "I only have a few minutes left. What should I finish right now?"),
        ]
        qcols = st.columns(2)
        for idx, (lbl, prompt_msg) in enumerate(chips):
            if qcols[idx % 2].button(lbl, key=f"coach_chip_{idx}", use_container_width=True):
                with st.spinner("Coach is checking your sprint state…"):
                    _send_coach_message(prompt_msg)
                st.rerun()

        # Chat transcript
        messages = active.get("chat_history", [])
        if not messages:
            st.markdown(
                """
                <div class="ds-chat-ai">
                    <div class="ds-chat-role">DoneSprint Coach</div>
                    Sprint is live. Start with the first unchecked step — ping me anytime if you finish one, get stuck, or drift off.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            bubbles = []
            for m in messages:
                role = m.get("role", "assistant")
                safe_txt = html.escape(str(m.get("content", ""))).replace("\n", "<br/>")
                if role == "user":
                    bubbles.append(f'<div class="ds-chat-user"><div class="ds-chat-role">You</div>{safe_txt}</div>')
                else:
                    bubbles.append(f'<div class="ds-chat-ai"><div class="ds-chat-role">DoneSprint Coach</div>{safe_txt}</div>')
            st.markdown(f'<div class="ds-chat-wrap">{"".join(bubbles)}</div>', unsafe_allow_html=True)
            assistant_msgs = [str(m.get("content", "")).strip() for m in messages if m.get("role") == "assistant" and str(m.get("content", "")).strip()]
            if assistant_msgs:
                _render_listen_control(
                    slot_key=f"coach_reply_{active['sprint_id']}_{len(assistant_msgs)}",
                    label="🔊 Hear Coach Reply",
                    text=assistant_msgs[-1],
                    filename_stem=f"donesprint-coach-{active['sprint_id']}",
                )
                _render_translate_text_control(
                    slot_key=f"coach_reply_{active['sprint_id']}_{len(assistant_msgs)}",
                    text=assistant_msgs[-1],
                    source_language="en-IN",
                    feature_context="accountability_coach",
                    label_prefix="🌐 Translate Reply",
                )

        if active.get("coach_error"):
            st.error(active["coach_error"])

        with st.form("fs_coach_form", clear_on_submit=True):
            coach_input = st.text_input(
                "Message your coach",
                placeholder="e.g., I finished step 2, or I don't know how to start step 3",
                label_visibility="collapsed",
            )
            send_clicked = st.form_submit_button("Send Update to Coach", type="primary", use_container_width=True)
        if send_clicked and coach_input.strip():
            with st.spinner("Coach is responding with live sprint context…"):
                _send_coach_message(coach_input)
            st.rerun()


def render_focus_sprint() -> None:
    _page_header(
        "Stage 6 · 15-Minute Focus Sprint",
        "Focused execution for remaining manual work with a local timer, interactive checklist, and live coach.",
    )
    if not enforce_page_access("focus_sprint"):
        return
    active = st.session_state.get("active_sprint")
    if active and not active.get("finalized"):
        _render_active_sprint()
    else:
        _render_missing_key_banner()
        _render_sprint_planner()


# ─────────────────────────────────────────────────────────────────────────────
# Page 5: Sprint History & Progress Tracking (Feature 6)
# ─────────────────────────────────────────────────────────────────────────────


def render_sprint_history() -> None:
    history = HistoryService()
    backend_name = "Supabase Postgres (RLS-isolated)" if history.db.is_supabase_mode else "SQLite"
    _page_header(
        "Stage 7 · Sprint History & Task Review",
        f"Persistent {backend_name} record of completed tasks, incomplete tasks to resume, sprints, and coach logs.",
    )
    if not enforce_page_access("history"):
        return

    wf_hist = WorkflowManager(db=history.db)
    wf_tasks = wf_hist.list_tasks(include_completed=True)
    if wf_tasks:
        with st.expander("📋 Workflow Tasks (Execution Results & Resume Incomplete)", expanded=True):
            for t in wf_tasks[:10]:
                status_lbl = "✓ COMPLETED" if t.workflow_completed else f"IN PROGRESS ({t.current_stage.replace('_', ' ')})"
                ev_n = len(t.verification_evidence or [])
                c1, c2 = st.columns([3.2, 1.0])
                c1.markdown(
                    f"**{html.escape(t.task_text[:72])}** · `{status_lbl}` · Verified checks: {ev_n}"
                )
                btn_lbl = "Review Task →" if t.workflow_completed else "Resume Task →"
                if c2.button(btn_lbl, key=f"hist_wf_res_{t.task_id}", use_container_width=True):
                    resumed = wf_hist.resume_task(t.task_id)
                    sync_session_from_workflow_task(resumed)
                    navigate_to(resumed.current_stage)
                    st.rerun()

    stats = history.get_statistics()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _kpi_card("Total Sprints", str(stats["total_sprints"]), f"{stats['in_progress_sprints']} active/unfinalized", "#F8FAFC")
    with c2:
        _kpi_card("Completed", str(stats["completed_sprints"]), f"{stats['completion_rate']:.0f}% completion rate", "#6EE7B7")
    with c3:
        _kpi_card("Partial / Interrupted", f"{stats['partial_sprints']} / {stats['interrupted_sprints']}", "Honest recorded outcomes", "#FCD34D")
    with c4:
        _kpi_card("Focus Time", f"{stats['total_focus_min']:.1f} min", f"{stats['completed_steps']}/{stats['total_steps']} steps done", "#A5B4FC")

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # Charts (only shown when real finalized data exists)
    if stats["total_sprints"] > 0:
        ch1, ch2 = st.columns([1.45, 1.0], gap="medium")
        with ch1:
            df_daily = pd.DataFrame(stats["daily_series"])
            fig_bar = go.Figure()
            fig_bar.add_trace(
                go.Bar(
                    x=df_daily["date"].astype(str),
                    y=df_daily["focus_minutes"],
                    name="Focus Minutes",
                    marker_color="#6366F1",
                    text=[f"{v:.1f}m" for v in df_daily["focus_minutes"]],
                    textposition="auto",
                )
            )
            fig_bar.update_layout(title="Focus Minutes Over Time", height=270, bargap=0.52, **DARK_PLOT_LAYOUT)
            fig_bar.update_xaxes(type="category")
            st.plotly_chart(fig_bar, use_container_width=True)
        with ch2:
            mix_df = pd.DataFrame(
                [
                    {"Outcome": "Completed", "Count": stats["completed_sprints"]},
                    {"Outcome": "Partial", "Count": stats["partial_sprints"]},
                    {"Outcome": "Interrupted", "Count": stats["interrupted_sprints"]},
                ]
            )
            mix_df = mix_df[mix_df["Count"] > 0]
            fig_pie = px.pie(
                mix_df,
                names="Outcome",
                values="Count",
                hole=0.58,
                color="Outcome",
                color_discrete_map={
                    "Completed": "#10B981",
                    "Partial": "#F59E0B",
                    "Interrupted": "#FB7185",
                },
                title="Outcome Breakdown",
            )
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter, sans-serif", color="#CBD5E1", size=12),
                margin=dict(l=12, r=12, t=36, b=12),
                height=270,
                legend=dict(orientation="h", y=-0.08),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

    # Filters & Export
    f1, f2, f3 = st.columns([1, 1.2, 1])
    status_filter = f1.selectbox("Filter status", ["All", "Completed", "Partial", "Interrupted", "In_progress"], key="hist_status_f")
    blocker_filter = f2.selectbox("Filter blocker", ["All"] + ALLOWED_BLOCKERS, key="hist_blocker_f")

    sprints = history.list_sprints(status_filter=status_filter, blocker_filter=blocker_filter, limit=200)
    with f3:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if sprints:
            df_export = pd.DataFrame(sprints)
            st.download_button(
                "⬇ Export CSV",
                data=df_export.to_csv(index=False).encode("utf-8"),
                file_name="donesprint_history.csv",
                mime="text/csv",
                use_container_width=True,
                key="hist_export_csv",
            )

    if not sprints:
        st.info("No sprint records match your current filter. Finish a Focus Sprint to populate history.")
        return

    st.markdown(f'<div class="ds-muted" style="margin:6px 0 8px 0;">Showing {len(sprints)} record(s)</div>', unsafe_allow_html=True)
    for sp in sprints:
        dur_min = round(int(sp.get("actual_duration_sec") or 0) / 60.0, 1)
        planned_min = round(int(sp.get("planned_duration_sec") or 900) / 60.0, 0)
        header = (
            f"{sp['task_name'][:65]}  ·  {sp['status'].upper()}  ·  "
            f"{sp['completed_steps']}/{sp['total_steps']} steps  ·  {dur_min}m  ·  {_format_timestamp(sp['start_time'])}"
        )
        with st.expander(header):
            detail = history.get_sprint_detail(sp["id"])
            if not detail:
                continue
            d1, d2 = st.columns([1.4, 1])
            with d1:
                st.write(f"**Objective:** {detail['sprint_objective']}")
                st.write(f"**Blocker:** {detail['detected_blocker']} · **Source:** {detail['source'].upper()}")
                st.write(f"**Duration:** {dur_min} min actual / {planned_min:.0f} min planned")
                st.write(f"**Outcome:** {detail.get('outcome') or 'Not yet finalized'}")
                if detail.get("reflection"):
                    st.write(f"**Reflection:** {detail['reflection']}")
            with d2:
                st.write("**Checklist Steps:**")
                for st_row in detail.get("steps", []):
                    mark = "☑" if st_row["is_completed"] else "☐"
                    st.write(f"{mark} {st_row['step_text']}")

            if detail.get("messages"):
                st.markdown("**Coach Transcript:**")
                for msg in detail["messages"]:
                    prefix = "You" if msg["role"] == "user" else "Coach"
                    st.caption(f"**{prefix}:** {msg['content']}")

            if st.button("Delete Record", key=f"hist_del_{sp['id']}"):
                history.delete_sprint(sp["id"])
                st.session_state["cached_ai_insights"] = None
                st.success("Sprint record deleted.")
                st.rerun()

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
    emb_svc = EmbeddingService()
    mem_stats = emb_svc.get_memory_stats()
    bt = mem_stats["by_type"]
    st.markdown(
        f"""
        <div class="ds-card" style="border-color:rgba(139,92,246,0.38);">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:6px;">
                <div class="ds-card-title" style="color:#C4B5FD;margin:0;">🧠 Semantic Long-Term Memory (EmbeddingGemma 2 · 768-dim)</div>
                <span class="ds-badge">{mem_stats['total_memories']} indexed ({bt.get('task_analysis', 0)} analyses · {bt.get('sprint', 0)} sprints · {bt.get('agent_plan', 0)} plans)</span>
            </div>
            <div class="ds-muted" style="font-size:0.81rem;">
                Index past tasks, sprint reflections, and agent outcomes once so DoneSprint remembers similar blockers by meaning — not just keyword matches.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    mc1, mc2 = st.columns([1.2, 2.2])
    if mc1.button("Index / Sync Memory", type="primary", use_container_width=True, key="sem_reindex_btn"):
        with st.spinner("Batch-embedding new/updated records with EmbeddingGemma 2…"):
            try:
                summary = emb_svc.reindex_all_history()
                st.success(
                    f"Indexed {summary['indexed']} new/updated record(s), skipped {summary['skipped']} unchanged"
                    + (f", failed {summary['failed']}." if summary["failed"] else ".")
                )
                st.rerun()
            except (EmbeddingValidationError, SarvamServiceError) as exc:
                st.error(str(exc))

    sem_query = mc2.text_input(
        "Search past experiences by meaning",
        placeholder="e.g., nervous about coding job test tomorrow, or database homework",
        label_visibility="collapsed",
        key="sem_search_query",
    )
    if st.button("🔍 Search Semantic Memory", key="sem_search_btn") and sem_query.strip():
        with st.spinner("Searching 768-dim vectors via cosine similarity…"):
            try:
                matches = emb_svc.search_similar(sem_query.strip(), top_k=5, min_score=0.25)
                if not matches:
                    st.info("No indexed memories matched yet. Click **Index / Sync Memory** first.")
                else:
                    for m in matches:
                        pct = int(round(m.similarity * 100))
                        blk = m.metadata.get("detected_blocker") or m.metadata.get("status") or ""
                        st.markdown(
                            f"""
                            <div class="ds-card" style="padding:10px 14px;margin-bottom:6px;border-color:rgba(139,92,246,0.28);">
                                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
                                    <div style="font-weight:600;color:#F1F5F9;">{html.escape(m.title)}</div>
                                    <span class="ds-badge" style="color:#C4B5FD;border-color:#8B5CF655;">{pct}% match · {html.escape(m.source_type)} #{html.escape(m.source_id)}</span>
                                </div>
                                <div class="ds-muted" style="font-size:0.79rem;margin-top:4px;">{html.escape(blk)} — {html.escape(m.content_snippet[:170])}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
            except (EmbeddingValidationError, SarvamServiceError) as exc:
                st.error(str(exc))


# ─────────────────────────────────────────────────────────────────────────────
# Page 6: Productivity Insights (Feature 7)
# ─────────────────────────────────────────────────────────────────────────────


def render_productivity_insights() -> None:
    insights_svc = InsightsService()
    backend_name = "Supabase Postgres (RLS-isolated)" if insights_svc.db.is_supabase_mode else "SQLite"
    _page_header(
        "Personalized Productivity Insights",
        f"Patterns computed strictly from your real {backend_name} history — zero fabricated numbers or unsupported diagnoses.",
    )
    data = insights_svc.compute_local_metrics()
    stats = data["stats"]

    if not data["has_sufficient_data"]:
        needed = max(0, MIN_SPRINTS_FOR_INSIGHTS - stats["total_sprints"])
        st.markdown(
            f"""
            <div class="ds-card" style="border-color:rgba(245,158,11,0.38);">
                <div class="ds-card-title" style="color:#FCD34D;">Insufficient History for Reliable Insights</div>
                <div class="ds-card-body">
                    You currently have <strong>{stats['total_sprints']}</strong> finalized sprint(s).
                    Complete <strong>{needed} more</strong> Focus Sprint(s) (minimum {MIN_SPRINTS_FOR_INSIGHTS})
                    so DoneSprint can detect real patterns instead of guessing.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(1.0, stats["total_sprints"] / MIN_SPRINTS_FOR_INSIGHTS))
        ins_sprint_gate = WorkflowManager(db=insights_svc.db).validate_navigation("focus_sprint")
        if ins_sprint_gate.allowed:
            if st.button("Start a Focus Sprint →", type="primary", key="ins_go_sprint"):
                navigate_to("focus_sprint")
                st.rerun()
        else:
            req_meta = STAGE_BY_KEY.get(ins_sprint_gate.redirect_stage, {})
            if st.button(f"Continue Workflow ({req_meta.get('label', 'Next Stage')}) →", type="primary", key="ins_go_req"):
                navigate_to(ins_sprint_gate.redirect_stage)
                st.rerun()
        return

    # Real KPI summary row
    cva = data["completed_vs_abandoned"]
    ta = data["time_accuracy"]
    ag = data["agent_plan_summary"]
    sp = data["success_patterns"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _kpi_card(
            "Completed vs Abandoned",
            f"{cva['completed']} / {cva['abandoned_stale']}",
            f"{cva['partial']} partial · {cva['interrupted']} interrupted",
            "#6EE7B7",
        )
    with c2:
        _kpi_card(
            "Time Utilization",
            f"{ta['avg_utilization_pct']:.0f}%",
            f"Avg {ta['avg_actual_min']:.1f}m actual vs {ta['avg_planned_min']:.1f}m planned",
            "#A5B4FC",
        )
    with c3:
        top_blocker = data["blocker_breakdown"][0]["blocker"] if data["blocker_breakdown"] else "—"
        _kpi_card(
            "Top Blocker",
            top_blocker[:18],
            f"{data['blocker_breakdown'][0]['count']} occurrence(s)" if data["blocker_breakdown"] else "—",
            "#FCD34D",
        )
    with c4:
        if ag["total_plans"] > 0:
            _kpi_card(
                "Agent Verified Steps",
                f"{ag['verified_steps']}/{ag['total_agent_steps']}",
                f"{ag['completed_plans']}/{ag['total_plans']} plans completed",
                "#38BDF8",
            )
        else:
            best_p = data["best_period"]["period"].split(" ")[0] if data["best_period"] else "Need 4+"
            best_sub = f"{data['best_period']['rate']:.0f}% completion" if data["best_period"] else "More time data needed"
            _kpi_card("Best Window", best_p, best_sub, "#38BDF8")

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # Estimated (Planned) vs Actual Time Chart
    if ta["time_series"]:
        tdf = pd.DataFrame(ta["time_series"])
        fig_time = go.Figure()
        fig_time.add_trace(
            go.Bar(name="Planned (min)", x=tdf["label"], y=tdf["planned_min"], marker_color="rgba(148,163,184,0.55)")
        )
        fig_time.add_trace(
            go.Bar(name="Actual (min)", x=tdf["label"], y=tdf["actual_min"], marker_color="#6366F1")
        )
        fig_time.update_layout(
            title=f"Estimated vs. Actual Focus Time (avg variance: {ta['avg_variance_min']:+.1f} min)",
            barmode="group",
            height=290,
            legend=dict(orientation="h", y=1.08),
            **DARK_PLOT_LAYOUT,
        )
        fig_time.update_xaxes(type="category")
        st.plotly_chart(fig_time, use_container_width=True)

    # Charts: Blockers & Interruption Reasons
    ch1, ch2 = st.columns(2, gap="medium")
    with ch1:
        if data["blocker_breakdown"]:
            bdf = pd.DataFrame(data["blocker_breakdown"][:8])
            fig_b = px.bar(
                bdf,
                x="count",
                y="blocker",
                orientation="h",
                title="Most Common Blockers (Tasks + Sprints)",
                color="count",
                color_continuous_scale=["#4F46E5", "#A855F7"],
            )
            fig_b.update_layout(showlegend=False, coloraxis_showscale=False, height=270, **DARK_PLOT_LAYOUT)
            st.plotly_chart(fig_b, use_container_width=True)
    with ch2:
        if data["interruption_reasons"]:
            idf = pd.DataFrame(data["interruption_reasons"])
            fig_i = px.bar(
                idf,
                x="reason",
                y="count",
                title="Reasons for Partial / Interrupted Sprints",
                color_discrete_sequence=["#FB7185"],
            )
            fig_i.update_layout(height=270, **DARK_PLOT_LAYOUT)
            st.plotly_chart(fig_i, use_container_width=True)
        else:
            st.markdown(
                """
                <div class="ds-card" style="height:270px;display:flex;align-items:center;justify-content:center;">
                    <div class="ds-muted" style="text-align:center;">Zero partial or interrupted sprints recorded so far.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Success Patterns Table & AI vs Manual Comparison
    sp1, sp2 = st.columns(2, gap="medium")
    with sp1:
        if sp["by_blocker"]:
            b_rows = "".join(
                f"""
                <tr style="border-top:1px solid rgba(148,163,184,0.12);">
                    <td style="padding:6px 6px;color:#E2E8F0;font-size:0.80rem;">{html.escape(str(r['blocker']))}</td>
                    <td style="padding:6px 6px;color:#94A3B8;text-align:right;font-family:'JetBrains Mono',monospace;font-size:0.78rem;">{r['completed']}/{r['total']}</td>
                    <td style="padding:6px 6px;color:#6EE7B7;text-align:right;font-family:'JetBrains Mono',monospace;font-size:0.78rem;">{r['completion_rate']:.0f}%</td>
                </tr>
                """
                for r in sp["by_blocker"][:6]
            )
            st.markdown(
                f"""
                <div class="ds-card">
                    <div class="ds-card-title">Success Rate by Blocker</div>
                    <table style="width:100%;border-collapse:collapse;">
                        <thead><tr>
                            <th style="text-align:left;padding:4px 6px;color:#64748B;font-size:0.70rem;text-transform:uppercase;">Blocker</th>
                            <th style="text-align:right;padding:4px 6px;color:#64748B;font-size:0.70rem;text-transform:uppercase;">Done</th>
                            <th style="text-align:right;padding:4px 6px;color:#64748B;font-size:0.70rem;text-transform:uppercase;">Rate</th>
                        </tr></thead>
                        <tbody>{b_rows}</tbody>
                    </table>
                </div>
                """,
                unsafe_allow_html=True,
            )
    with sp2:
        src_rows = "".join(
            f"""
            <tr style="border-top:1px solid rgba(148,163,184,0.12);">
                <td style="padding:6px 6px;color:#E2E8F0;font-size:0.80rem;">{html.escape(str(r['source']))}</td>
                <td style="padding:6px 6px;color:#94A3B8;text-align:right;font-family:'JetBrains Mono',monospace;font-size:0.78rem;">{r['completed']}/{r['total']}</td>
                <td style="padding:6px 6px;color:#A5B4FC;text-align:right;font-family:'JetBrains Mono',monospace;font-size:0.78rem;">{r['completion_rate']:.0f}%</td>
            </tr>
            """
            for r in sp["by_source"]
        )
        done_step_txt = f"{sp['avg_step_rate_completed']:.0f}%" if sp["avg_step_rate_completed"] is not None else "—"
        inc_step_txt = f"{sp['avg_step_rate_incomplete']:.0f}%" if sp["avg_step_rate_incomplete"] is not None else "—"
        st.markdown(
            f"""
            <div class="ds-card">
                <div class="ds-card-title">Success Patterns (AI vs. Manual)</div>
                <table style="width:100%;border-collapse:collapse;">
                    <thead><tr>
                        <th style="text-align:left;padding:4px 6px;color:#64748B;font-size:0.70rem;text-transform:uppercase;">Source</th>
                        <th style="text-align:right;padding:4px 6px;color:#64748B;font-size:0.70rem;text-transform:uppercase;">Done</th>
                        <th style="text-align:right;padding:4px 6px;color:#64748B;font-size:0.70rem;text-transform:uppercase;">Rate</th>
                    </tr></thead>
                    <tbody>{src_rows}</tbody>
                </table>
                <div class="ds-muted" style="margin-top:8px;font-size:0.78rem;">
                    Avg steps finished: <strong style="color:#6EE7B7;">{done_step_txt}</strong> (completed) vs. <strong style="color:#FCD34D;">{inc_step_txt}</strong> (incomplete)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Patterns & postponed tasks
    p1, p2 = st.columns(2, gap="medium")
    with p1:
        trend_text = data["consistency_trend"] or "Complete 4+ sprints to compute earlier-vs-recent consistency trend."
        st.markdown(
            f"""
            <div class="ds-card">
                <div class="ds-card-title">Execution Consistency Trend</div>
                <div class="ds-card-body">{html.escape(trend_text)}</div>
                <div class="ds-muted" style="margin-top:6px;font-size:0.78rem;">
                    Early finishes: <strong>{ta['early_finish_sprints']}</strong> · Overtime: <strong>{ta['overtime_sprints']}</strong> · Abandonment rate: <strong>{cva['abandonment_rate']:.0f}%</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p2:
        postponed = data["repeated_postponed_tasks"]
        if postponed:
            items_html = "".join(
                f"<li style='color:#E2E8F0;font-size:0.86rem;margin-bottom:4px;'>{html.escape(x['task'])} — <span style='color:#FCD34D;'>{x['non_completed_count']} incomplete</span></li>"
                for x in postponed
            )
            st.markdown(
                f"""
                <div class="ds-card">
                    <div class="ds-card-title">Tasks Requiring Multiple Attempts</div>
                    <ul style="padding-left:18px;margin:0;">{items_html}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="ds-card">
                    <div class="ds-card-title">Tasks Requiring Multiple Attempts</div>
                    <div class="ds-muted">No postponed or repeated incomplete tasks recorded.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Optional AI Synthesis (conserves credits — fires only on explicit click)
    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    _render_missing_key_banner()
    if st.button("Generate AI Coaching Summary from Real Data", type="primary", key="ins_gen_ai_btn"):
        with st.spinner("Synthesizing data-grounded insights with Sarvam AI…"):
            try:
                report = insights_svc.generate_ai_insights(metrics=data)
                st.session_state["cached_ai_insights"] = report.model_dump()
            except (ValueError, SarvamServiceError) as exc:
                st.error(str(exc))

    cached = st.session_state.get("cached_ai_insights")
    if cached:
        pat_li = "".join(f"<li style='margin-bottom:5px;color:#E2E8F0;'>{html.escape(p)}</li>" for p in cached.get("patterns_detected", []))
        adj_li = "".join(f"<li style='margin-bottom:5px;color:#E2E8F0;'>{html.escape(a)}</li>" for a in cached.get("actionable_adjustments", []))
        st.markdown(
            f"""
            <div class="ds-card" style="border-color:rgba(99,102,241,0.45);margin-top:12px;">
                <div class="ds-card-title" style="color:#A5B4FC;">AI Coaching Insights (Grounded in Your Records)</div>
                <div class="ds-card-body" style="margin-bottom:10px;">{html.escape(cached.get('executive_summary', ''))}</div>
                <div style="font-weight:600;color:#CBD5E1;font-size:0.86rem;margin-bottom:4px;">Observed Patterns</div>
                <ul style="padding-left:18px;margin-top:0;">{pat_li}</ul>
                <div style="font-weight:600;color:#CBD5E1;font-size:0.86rem;margin-bottom:4px;">Practical Adjustments</div>
                <ul style="padding-left:18px;margin-top:0;">{adj_li}</ul>
                <div class="ds-first-action" style="margin:8px 0 0 0;">
                    <div class="ds-first-action-label">Recommended Next 15-Minute Experiment</div>
                    <div class="ds-first-action-text">{html.escape(cached.get('recommended_next_experiment', ''))}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        tr_prefs = get_preferred_translation_settings(get_db())
        target_lang = tr_prefs["preferred_language"]
        if target_lang != "en-IN":
            tr_cache: dict[str, dict[str, Any]] = st.session_state.setdefault("translation_cache", {})
            tr_sig = _translation_sig(tr_prefs, "insights_report", str(cached.get("executive_summary", ""))[:100])
            lang_short = ALL_TRANSLATION_LANGUAGES.get(target_lang, target_lang).split(" ")[0]
            if st.button(f"🌐 Translate Insights → {lang_short}", key=f"tr_ins_{tr_sig}"):
                with st.spinner(f"Translating insights to {lang_short}…"):
                    try:
                        t_rep, t_meta = TranslationService().translate_insights_report(cached, target_language=target_lang)
                        tr_cache[tr_sig] = {
                            "data": t_rep,
                            "model": t_meta.model,
                            "mode": t_meta.mode,
                            "target_language": t_meta.target_language,
                            "latency_ms": t_meta.latency_ms,
                        }
                        st.session_state["translation_cache"] = tr_cache
                    except (TranslationValidationError, SarvamServiceError) as exc:
                        st.error(f"{exc} Original insights preserved above.")
            ti_entry = tr_cache.get(tr_sig)
            if ti_entry:
                td = ti_entry["data"]
                tp_li = "".join(f"<li style='margin-bottom:4px;color:#E2E8F0;'>{html.escape(p)}</li>" for p in td.get("patterns_detected", []))
                ta_li = "".join(f"<li style='margin-bottom:4px;color:#E2E8F0;'>{html.escape(a)}</li>" for a in td.get("actionable_adjustments", []))
                st.markdown(
                    f"""
                    <div class="ds-card" style="border-color:rgba(56,189,248,0.40);background:rgba(15,23,42,0.78);margin-top:8px;">
                        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
                            <span class="ds-badge" style="color:#7DD3FC;border-color:#38BDF855;">Translated Insights · {html.escape(ti_entry['target_language'])}</span>
                            <span class="ds-badge">{html.escape(ti_entry['model'])} · {html.escape(ti_entry['mode'])} · {ti_entry['latency_ms']} ms</span>
                        </div>
                        <div class="ds-card-body" style="margin-bottom:8px;">{html.escape(td.get('executive_summary', ''))}</div>
                        <ul style="padding-left:18px;margin:0 0 6px 0;">{tp_li}</ul>
                        <ul style="padding-left:18px;margin:0 0 6px 0;">{ta_li}</ul>
                        <div class="ds-card-body"><strong>Next 15-min Experiment:</strong> {html.escape(td.get('recommended_next_experiment', ''))}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ─────────────────────────────────────────────────────────────────────────────
# Page 7: Settings & Credit Monitor
# ─────────────────────────────────────────────────────────────────────────────


def render_settings() -> None:
    _page_header(
        "Settings & Usage",
        "Manage Sarvam AI model configuration, sprint defaults, and monitor local API usage.",
    )
    db = get_db()
    ai_client = get_sarvam_client()
    configured = ai_client.is_configured()

    col1, col2 = st.columns([1.2, 1.0], gap="large")
    with col1:
        status_badge = (
            '<span class="ds-badge" style="color:#10B981;background:rgba(16,185,129,0.14);border-color:#10B98166;">SARVAM_API_KEY Loaded</span>'
            if configured
            else '<span class="ds-badge" style="color:#F59E0B;background:rgba(245,158,11,0.14);border-color:#F59E0B66;">SARVAM_API_KEY Missing</span>'
        )
        st.markdown(
            f"""
            <div class="ds-card">
                <div class="ds-card-title">Sarvam AI Connection</div>
                <div style="margin-bottom:8px;">{status_badge}</div>
                <div class="ds-muted">
                    API credentials are read strictly from <code>.env</code> / environment variables and are never displayed, stored in SQLite, or exposed to the browser.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        current_model = ai_client.get_model()
        m_idx = SUPPORTED_MODELS.index(current_model) if current_model in SUPPORTED_MODELS else 0
        selected_model = st.selectbox("Active Sarvam model", SUPPORTED_MODELS, index=m_idx, key="set_model")
        default_dur = st.slider(
            "Default Focus Sprint duration (minutes)",
            min_value=5,
            max_value=45,
            value=int(st.session_state.get("default_sprint_minutes", 15)),
            step=5,
            key="set_dur",
        )

        # Milestone 11: Voice Assistant (Bulbul v4 Flash) settings
        st.markdown(
            """
            <div class="ds-card" style="padding:14px 16px;margin-top:8px;">
                <div class="ds-card-title" style="margin-bottom:2px;">Voice Assistant (Bulbul v4 Flash · TTS)</div>
                <div class="ds-muted" style="font-size:0.80rem;">
                    Choose the speaking language, persona voice, format, and pace used by every "🔊 Listen" button.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        tts_prefs = get_preferred_voice_settings(db)
        tts_lang_keys = list(SUPPORTED_TTS_LANGUAGES.keys())
        tl_idx = tts_lang_keys.index(tts_prefs["language_code"]) if tts_prefs["language_code"] in tts_lang_keys else 0
        vc_l, vc_f = st.columns([1.6, 1.0])
        selected_tts_lang = vc_l.selectbox(
            "Voice language",
            options=tts_lang_keys,
            index=tl_idx,
            format_func=lambda k: f"{SUPPORTED_TTS_LANGUAGES[k]}",
            key="set_tts_lang",
        )
        lang_voices = get_voices_for_language(selected_tts_lang)
        voice_ids = [vid for vid, _ in lang_voices]
        voice_labels = {vid: vlabel for vid, vlabel in lang_voices}
        default_vid = tts_prefs["speaker"] if tts_prefs["speaker"] in voice_ids else default_speaker_for_language(selected_tts_lang)
        v_idx = voice_ids.index(default_vid) if default_vid in voice_ids else 0
        selected_tts_speaker = st.selectbox(
            "Voice persona",
            options=voice_ids,
            index=v_idx,
            format_func=lambda vid: voice_labels.get(vid, vid),
            key=f"set_tts_speaker_{selected_tts_lang}",
        )
        tc_idx = UI_TTS_CODECS.index(tts_prefs["codec"]) if tts_prefs["codec"] in UI_TTS_CODECS else 0
        selected_tts_codec = vc_f.selectbox(
            "Audio format",
            options=UI_TTS_CODECS,
            index=tc_idx,
            format_func=lambda c: c.upper(),
            key="set_tts_codec",
        )
        selected_tts_pace = st.slider(
            "Speaking pace",
            min_value=0.75,
            max_value=1.50,
            value=float(max(0.75, min(1.50, tts_prefs["pace"]))),
            step=0.05,
            key="set_tts_pace",
        )

        # Milestone 12: Multilingual Intelligence settings
        st.markdown(
            """
            <div class="ds-card" style="padding:14px 16px;margin-top:8px;">
                <div class="ds-card-title" style="margin-bottom:2px;">Multilingual Intelligence (Mayura &amp; Sarvam Translate)</div>
                <div class="ds-muted" style="font-size:0.80rem;">
                    Preferred language for display translations (22 Indian languages + English). Tool names &amp; JSON arguments are never translated.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        tr_prefs = get_preferred_translation_settings(db)
        tr_lang_keys = list(ALL_TRANSLATION_LANGUAGES.keys())
        trl_idx = tr_lang_keys.index(tr_prefs["preferred_language"]) if tr_prefs["preferred_language"] in tr_lang_keys else 0
        mc1, mc2 = st.columns([1.3, 1.0])
        selected_pref_lang = mc1.selectbox(
            "Preferred language",
            options=tr_lang_keys,
            index=trl_idx,
            format_func=lambda k: ALL_TRANSLATION_LANGUAGES[k],
            key="set_pref_lang",
        )
        tm_idx = SUPPORTED_TRANSLATION_MODELS.index(tr_prefs["translation_model"]) if tr_prefs["translation_model"] in SUPPORTED_TRANSLATION_MODELS else 0
        selected_tr_model = mc2.selectbox(
            "Translation engine",
            options=SUPPORTED_TRANSLATION_MODELS,
            index=tm_idx,
            key="set_tr_model",
        )
        mode_keys = [k for k, _ in TRANSLATION_MODES]
        mode_labels = {k: lbl for k, lbl in TRANSLATION_MODES}
        tmode_idx = mode_keys.index(tr_prefs["translation_mode"]) if tr_prefs["translation_mode"] in mode_keys else 0
        selected_tr_mode = st.selectbox(
            "Translation style (used by mayura:v1; sarvam-translate:v1 is always formal)",
            options=mode_keys,
            index=tmode_idx,
            format_func=lambda k: mode_labels[k],
            key="set_tr_mode",
        )

        sb1, sb2, sb3 = st.columns(3)
        with sb1:
            if st.button("Save Preferences", type="primary", use_container_width=True, key="set_save_btn"):
                db.set_setting("sarvam_model", selected_model)
                db.set_setting("default_sprint_minutes", str(default_dur))
                db.set_setting("tts_language", selected_tts_lang)
                db.set_setting("tts_speaker", selected_tts_speaker)
                db.set_setting("tts_codec", selected_tts_codec)
                db.set_setting("tts_pace", f"{selected_tts_pace:.2f}")
                db.set_setting("preferred_language", selected_pref_lang)
                db.set_setting("translation_model", selected_tr_model)
                db.set_setting("translation_mode", selected_tr_mode)
                st.session_state["default_sprint_minutes"] = int(default_dur)
                st.success(
                    f"Saved preferences: model '{selected_model}', sprint {default_dur}m, voice '{selected_tts_speaker}', language '{selected_pref_lang}' ({selected_tr_model})."
                )
        with sb2:
            if st.button("Test Connection", use_container_width=True, key="set_ping_btn"):
                with st.spinner("Testing Sarvam API…"):
                    ok, msg = ai_client.test_connection()
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)
        with sb3:
            if st.button("🔊 Preview Voice", use_container_width=True, key="set_tts_preview_btn"):
                greeting = SAMPLE_GREETINGS.get(selected_tts_lang, SAMPLE_GREETINGS["en-IN"])
                with st.spinner("Generating voice preview…"):
                    try:
                        prev = VoiceService().synthesize(
                            greeting,
                            language_code=selected_tts_lang,
                            speaker=selected_tts_speaker,
                            codec=selected_tts_codec,
                            pace=selected_tts_pace,
                            filename_stem=f"donesprint-preview-{selected_tts_lang}",
                        )
                        st.session_state["tts_preview_clip"] = {
                            "audio_bytes": prev.audio_bytes,
                            "mime_type": prev.mime_type,
                            "filename": prev.filename,
                            "speaker": prev.speaker,
                            "language_code": prev.language_code,
                            "duration_sec": prev.duration_sec,
                            "cached": prev.cached,
                            "latency_ms": prev.latency_ms,
                        }
                    except (VoiceValidationError, SarvamServiceError) as exc:
                        st.error(str(exc))

        preview_clip = st.session_state.get("tts_preview_clip")
        if preview_clip:
            p_dur = f" · {preview_clip['duration_sec']:.1f}s" if preview_clip.get("duration_sec") else ""
            p_cache = "cached" if preview_clip.get("cached") else f"{preview_clip.get('latency_ms', 0)} ms"
            st.caption(f"Preview: `{preview_clip['speaker']}` · `{preview_clip['language_code']}`{p_dur} · {p_cache}")
            pa1, pa2 = st.columns([2.6, 1.0])
            pa1.audio(preview_clip["audio_bytes"], format=preview_clip["mime_type"])
            pa2.download_button(
                "Download",
                data=preview_clip["audio_bytes"],
                file_name=preview_clip["filename"],
                mime=preview_clip["mime_type"],
                use_container_width=True,
                key="set_tts_preview_dl",
            )

    with col2:
        usage = db.get_api_usage_summary()
        st.markdown(
            f"""
            <div class="ds-card">
                <div class="ds-card-title">API Credit Usage Log (Local)</div>
                <div class="ds-muted" style="margin-bottom:10px;">Tracks calls made by this app to help protect your ~1,000 hackathon credit budget.</div>
                <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;">
                    <div>
                        <div class="ds-kpi-label">Total Calls</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-size:1.35rem;font-weight:700;color:#F8FAFC;">{usage['total_calls']}</div>
                    </div>
                    <div>
                        <div class="ds-kpi-label">Total Tokens</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-size:1.35rem;font-weight:700;color:#A5B4FC;">{usage['total_tokens']:,}</div>
                        <div class="ds-muted" style="font-size:0.70rem;">est. ₹{usage.get('estimated_cost_inr', 0.0):.4f} (105B chat only)</div>
                    </div>
                    <div>
                        <div class="ds-kpi-label">Succeeded / Failed</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-size:1.05rem;font-weight:600;color:#6EE7B7;">{usage['successful_calls']} / <span style='color:#FB7185;'>{usage['failed_calls']}</span></div>
                    </div>
                    <div>
                        <div class="ds-kpi-label">Avg Latency</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-size:1.05rem;font-weight:600;color:#FCD34D;">{usage['avg_latency_ms']:.0f} ms</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if usage["by_feature"]:
            rows_html = "".join(
                f"""
                <tr style="border-top:1px solid rgba(148,163,184,0.12);">
                    <td style="padding:7px 6px;color:#E2E8F0;font-family:'JetBrains Mono',monospace;font-size:0.75rem;word-break:break-word;">{html.escape(str(item['feature']))}</td>
                    <td style="padding:7px 6px;color:#94A3B8;text-align:right;font-family:'JetBrains Mono',monospace;font-size:0.76rem;white-space:nowrap;">{int(item['calls'])}</td>
                    <td style="padding:7px 6px;color:#A5B4FC;text-align:right;font-family:'JetBrains Mono',monospace;font-size:0.76rem;white-space:nowrap;">{int(item['tokens']):,}</td>
                </tr>
                """
                for item in usage["by_feature"]
            )
            st.markdown(
                f"""
                <div class="ds-card" style="padding:14px 16px;margin-top:10px;overflow-x:auto;">
                    <div class="ds-card-title" style="margin-bottom:6px;">Usage Breakdown by Feature</div>
                    <table style="width:100%;border-collapse:collapse;table-layout:fixed;">
                        <thead>
                            <tr>
                                <th style="width:62%;text-align:left;padding:4px 6px;color:#64748B;font-size:0.70rem;text-transform:uppercase;letter-spacing:0.06em;">Feature</th>
                                <th style="width:16%;text-align:right;padding:4px 6px;color:#64748B;font-size:0.70rem;text-transform:uppercase;letter-spacing:0.06em;">Calls</th>
                                <th style="width:22%;text-align:right;padding:4px 6px;color:#64748B;font-size:0.70rem;text-transform:uppercase;letter-spacing:0.06em;">Tokens</th>
                            </tr>
                        </thead>
                        <tbody>{rows_html}</tbody>
                    </table>
                </div>
                """,
                unsafe_allow_html=True,
            )

        storage_title = "Cloud Persistence & Storage" if db.is_supabase_mode else "Local Storage"
        storage_detail = (
            "Database: <code>Supabase Postgres + RLS (auth.uid() scoped)</code>"
            if db.is_supabase_mode
            else f"SQLite DB path: <code>{html.escape(str(db.db_path))}</code>"
        )
        deliverables_loc = (
            "<code>donesprint-artifacts/&lt;user_id&gt;/generated/</code>"
            if db.is_supabase_mode
            else "<code>generated/</code>"
        )
        st.markdown(
            f"""
            <div class="ds-card" style="margin-top:10px;">
                <div class="ds-card-title">{storage_title}</div>
                <div class="ds-muted">{storage_detail}</div>
                <div class="ds-muted" style="margin-top:4px;">Approved deliverables location: {deliverables_loc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        recent_decisions = DecisionService(db=db).list_recent_decisions(limit=5)
        if recent_decisions:
            d_rows = "".join(
                f"""
                <tr style="border-top:1px solid rgba(148,163,184,0.12);">
                    <td style="padding:6px;color:#E2E8F0;font-family:'JetBrains Mono',monospace;font-size:0.72rem;word-break:break-word;">{html.escape(str(d['decision_type']))}</td>
                    <td style="padding:6px;color:#FCD34D;text-align:right;font-family:'JetBrains Mono',monospace;font-size:0.72rem;white-space:nowrap;">{int(round(float(d['top_probability'] or 0.0)*100))}%</td>
                    <td style="padding:6px;color:#94A3B8;text-align:right;font-family:'JetBrains Mono',monospace;font-size:0.72rem;white-space:nowrap;">{int(d.get('latency_ms') or 0)} ms</td>
                </tr>
                """
                for d in recent_decisions
            )
            st.markdown(
                f"""
                <div class="ds-card" style="padding:14px 16px;margin-top:10px;overflow-x:auto;">
                    <div class="ds-card-title" style="margin-bottom:6px;">Recent Prism Decisions (Audit Log)</div>
                    <table style="width:100%;border-collapse:collapse;table-layout:fixed;">
                        <thead>
                            <tr>
                                <th style="width:58%;text-align:left;padding:4px 6px;color:#64748B;font-size:0.68rem;text-transform:uppercase;">Decision</th>
                                <th style="width:20%;text-align:right;padding:4px 6px;color:#64748B;font-size:0.68rem;text-transform:uppercase;">Top Prob</th>
                                <th style="width:22%;text-align:right;padding:4px 6px;color:#64748B;font-size:0.68rem;text-transform:uppercase;">Latency</th>
                            </tr>
                        </thead>
                        <tbody>{d_rows}</tbody>
                    </table>
                </div>
                """,
                unsafe_allow_html=True,
            )

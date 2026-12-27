"""DoneSprint dark SaaS UI components and all 7 page renderers."""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from app.composer_ui import render_task_composer
from app.presenters import (
    friendly_argument_label,
    friendly_deliverable_title,
    friendly_file_type,
    friendly_status,
    friendly_status_label,
    friendly_tool_button,
    friendly_tool_description,
    friendly_tool_title,
    is_developer_mode,
    sanitize_error_for_user,
)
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
            "**Assistant connection needed.** Open **Settings** to check your workspace setup, "
            "or continue using manual Focus Sprints, timers, and checklists right away."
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
    """On-demand spoken audio button, playback widget, and download control."""
    import hashlib

    clips: dict[str, dict[str, Any]] = st.session_state.setdefault("tts_audio_clips", {})
    prefs = get_preferred_voice_settings(get_db())
    content_sig = hashlib.sha256(
        f"{prefs['language_code']}|{prefs['speaker']}|{prefs['codec']}|{prefs['pace']}|{text}".encode("utf-8")
    ).hexdigest()[:12]

    bcol, mcol = st.columns([1.15, 2.2] if compact else [1, 1.8])
    clicked = bcol.button(label, key=f"tts_btn_{slot_key}", use_container_width=True)
    if clicked:
        with st.spinner("Preparing audio playback…"):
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
                st.error(sanitize_error_for_user(exc, context="voice"))

    clip = clips.get(slot_key)
    if clip and clip.get("sig") == content_sig:
        dur_lbl = f" · {clip['duration_sec']:.1f}s" if clip.get("duration_sec") else ""
        lang_disp = SUPPORTED_TTS_LANGUAGES.get(str(clip.get("language_code") or ""), str(clip.get("language_code") or ""))
        mcol.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;padding-top:6px;">
                <span class="ds-badge" style="color:#A5B4FC;border-color:#6366F155;">Audio Ready · {html.escape(lang_disp)}{dur_lbl}</span>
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
                st.error(f"{sanitize_error_for_user(exc, context='translation')} Original text is preserved above.")

    entry = cache.get(sig)
    if entry:
        lang_disp = ALL_TRANSLATION_LANGUAGES.get(str(entry.get("target_language") or ""), str(entry.get("target_language") or ""))
        st.markdown(
            f"""
            <div class="ds-card" style="padding:10px 14px;border-color:rgba(56,189,248,0.35);background:rgba(15,23,42,0.75);margin-top:4px;">
                <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:5px;">
                    <span class="ds-badge" style="color:#7DD3FC;border-color:#38BDF855;">Translated · {html.escape(lang_disp)}</span>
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
                    st.error(f"{sanitize_error_for_user(exc, context='translation')} Original analysis is preserved above.")
        t_entry = tr_cache.get(tr_sig)
        if t_entry:
            td = t_entry["data"]
            t_steps = "".join(f"<li style='margin-bottom:4px;color:#E2E8F0;font-size:0.86rem;'>{html.escape(s)}</li>" for s in td.get("action_steps", []))
            lang_disp = ALL_TRANSLATION_LANGUAGES.get(str(t_entry.get("target_language") or ""), str(t_entry.get("target_language") or ""))
            st.markdown(
                f"""
                <div class="ds-card" style="border-color:rgba(56,189,248,0.40);background:rgba(15,23,42,0.78);margin-top:6px;">
                    <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px;">
                        <span class="ds-badge" style="color:#7DD3FC;border-color:#38BDF855;">Translated · {html.escape(lang_disp)}</span>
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
    """Legacy wrapper delegating to the unified inline message composer (no dropdowns)."""
    return None


def _render_document_upload_panel() -> None:
    """Legacy wrapper delegating to the unified inline message composer (no dropdowns)."""
    return None


def render_task_analysis() -> None:
    _page_header(
        "Stage 2 · Task Analysis & Blocker Check",
        "Review and confirm what you want to finish, why it feels stuck, and your first small step.",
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
        examples = [
            "I need to prepare for a Python interview.",
            "I have to complete my college project.",
            "I need to study three chapters today.",
            "I want to build a portfolio website.",
        ]

        ta_composer = render_task_composer(
            key_prefix="ta",
            text_key="ta_task_textarea",
            submit_key="ta_analyze_btn",
            submit_label="Analyze Task",
            placeholder="Describe it naturally, e.g. 'I have an important assignment due Friday but don't know where to start.'",
            examples=examples,
        )

        extra_context = st.text_input(
            "Optional context (deadline, what feels hard, or distractions around you)",
            value=st.session_state.get("task_context_draft", ""),
            placeholder="e.g., I keep switching tabs whenever I open the document",
            key="ta_context_input",
        )
        task_text = str(st.session_state.get("ta_task_textarea", "") or "")

        col_tr, col_pr, col_spacer = st.columns([1.15, 1.15, 2.2])
        with col_tr:
            tr_draft_clicked = st.button("🌐 Translate Draft → English", use_container_width=True, key="ta_translate_draft_btn")
        with col_pr:
            prism_clicked = st.button("Check Clarity & Priority", use_container_width=True, key="ta_prism_btn")

        if prism_clicked and task_text.strip():
            with st.spinner("Checking task clarity and next best step…"):
                try:
                    triage = DecisionService().evaluate_task(task_text, extra_context=extra_context)
                    st.session_state["last_prism_triage"] = triage.model_dump()
                except (DecisionValidationError, SarvamServiceError) as exc:
                    st.error(sanitize_error_for_user(exc, context="clarity check"))

        p_res = st.session_state.get("last_prism_triage")
        if p_res:
            clar_txt = "May help to add a few details" if p_res.get("needs_clarification") else "Clear enough to start"
            rec_tool_title = friendly_tool_title(p_res.get("recommended_tool"))
            st.markdown(
                f"""
                <div class="ds-card" style="padding:10px 14px;border-color:rgba(245,158,11,0.38);background:rgba(15,23,42,0.78);margin-top:6px;">
                    <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:4px;">
                        <span class="ds-badge" style="color:#FCD34D;border-color:#F59E0B55;">Quick Clarity Check</span>
                        <span class="ds-badge">{html.escape(clar_txt)}</span>
                    </div>
                    <div style="font-size:0.84rem;color:#E2E8F0;line-height:1.6;">
                        <strong>Suggested starting aid:</strong> {html.escape(rec_tool_title)} ·
                        <strong>Clarity:</strong> {html.escape(str(p_res.get('ambiguity_label', 'Clear')).replace('_', ' ').title())} ·
                        <strong>Scope risk:</strong> {html.escape(str(p_res.get('risk_label', 'Low')).replace('_', ' ').title())}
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
                    st.error(f"{sanitize_error_for_user(exc, context='translation')} Original draft preserved.")

        draft_tr = st.session_state.get("task_input_translation")
        if draft_tr and draft_tr.get("original_text"):
            orig_lang = ALL_TRANSLATION_LANGUAGES.get(
                str(draft_tr.get("detected_language") or draft_tr.get("source_language") or ""),
                "Original",
            )
            st.markdown(
                f"""
                <div class="ds-card" style="padding:10px 14px;border-color:rgba(56,189,248,0.35);margin-top:6px;">
                    <div class="ds-muted" style="font-size:0.75rem;margin-bottom:4px;">
                        Original preserved ({html.escape(orig_lang)}):
                        {html.escape(draft_tr['original_text'])}
                    </div>
                    <div style="font-size:0.90rem;color:#F1F5F9;"><strong>English:</strong> {html.escape(draft_tr['translated_text'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            dt1, _dt2 = st.columns([1.2, 2.8])
            if dt1.button("Use English Draft", key="ta_apply_draft_tr", use_container_width=True):
                st.session_state["task_input_draft"] = draft_tr["translated_text"]
                st.session_state["ta_task_textarea"] = draft_tr["translated_text"]
                st.rerun()

        if ta_composer and ta_composer.get("submitted"):
            cleaned_ta = str(ta_composer["task_text"]).strip()
            st.session_state["task_input_draft"] = cleaned_ta
            st.session_state["ov_task_input_draft"] = cleaned_ta
            st.session_state["task_context_draft"] = extra_context
            analyzer = TaskAnalyzerService()
            with st.spinner("Understanding your task and what might be blocking progress…"):
                try:
                    wf_ta.submit_task(
                        cleaned_ta,
                        extra_context=extra_context,
                        intake_source=str(ta_composer.get("intake_source") or "text"),  # type: ignore[arg-type]
                        source_reference=str(ta_composer.get("source_reference") or ""),
                    )
                    result, analysis_id = analyzer.analyze_task(cleaned_ta, extra_context=extra_context, save_to_db=True)
                    payload = result.model_dump()
                    payload["raw_task"] = cleaned_ta
                    payload["analysis_id"] = analysis_id
                    st.session_state["last_analysis"] = payload
                    st.session_state["agent_plan"] = None
                    active_wf = wf_ta.record_analysis(
                        result,
                        analysis_id=analysis_id,
                        raw_task=cleaned_ta,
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
                    st.error(sanitize_error_for_user(exc, context="task analysis"))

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
                    <div class="ds-card-title" style="margin-bottom:4px;">What DoneSprint Prepares vs. Your Part</div>
                    <div class="ds-muted" style="font-size:0.84rem;">
                        <strong>DoneSprint prepares:</strong> {html.escape('; '.join(route_preview.agent_can_do) or 'Guidance & checklist creation')}<br/>
                        <strong>Your part:</strong> {html.escape('; '.join(route_preview.user_must_do) or 'Reviewing outputs & completing manual steps')}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander("✏️ Edit Analysis Details Before Confirming"):
                ed_sum = st.text_input("Objective / summary", value=str(last.get("task_summary", "")), key="ta_ed_sum")
                ed_blk = st.selectbox(
                    "Detected blocker",
                    ALLOWED_BLOCKERS,
                    index=ALLOWED_BLOCKERS.index(last.get("detected_blocker"))
                    if last.get("detected_blocker") in ALLOWED_BLOCKERS
                    else len(ALLOWED_BLOCKERS) - 1,
                    key="ta_ed_blk",
                )
                ed_int = st.text_input("Recommended approach", value=str(last.get("recommended_intervention", "")), key="ta_ed_int")
                ed_fa = st.text_input("First actionable step", value=str(last.get("first_action", "")), key="ta_ed_fa")
                ed_sc = st.text_input("How we know it's done", value=str(last.get("success_criteria", "")), key="ta_ed_sc")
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
                        st.error(sanitize_error_for_user(exc, context="updating analysis"))

            is_confirmed = bool(active_wf and active_wf.analysis_confirmed)
            ac_gate = wf_ta.validate_navigation("action_center")
            sprint_gate = wf_ta.validate_navigation("focus_sprint")

            if is_confirmed:
                st.success("✓ Task Analysis confirmed. You can now open Stage 3 (AI Action Center).")
            else:
                st.info("Review the breakdown above and click **Confirm Task Analysis** to unlock AI Action Center.")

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
                            st.error(sanitize_error_for_user(exc, context="confirming analysis"))
                else:
                    if st.button("Proceed to 3. AI Action Center →", type="primary", use_container_width=True, key="ta_go_ac_btn"):
                        if has_reg_tool:
                            st.session_state["action_prefill_tool"] = suggested
                        st.session_state["action_prefill_topic"] = last.get("raw_task") or last.get("task_summary", "")
                        navigate_to("action_center")
                        st.rerun()
            with act_c2:
                btn_txt = friendly_tool_button(suggested) if has_reg_tool else "Open AI Action Center →"
                if st.button(
                    btn_txt,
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
            '<div class="ds-muted" style="margin-bottom:10px;">Quickly identify why a task feels stuck across 8 common patterns: '
            + " · ".join(f"<strong>{html.escape(b)}</strong>" for b in ALLOWED_BLOCKERS)
            + "</div>",
            unsafe_allow_html=True,
        )
        b_task = st.text_input("Task you're avoiding", placeholder="e.g., Write my resume summary", key="bd_task")
        b_note = st.text_input("What happens when you try to start?", placeholder="e.g., I keep rewriting the first sentence and closing the tab", key="bd_note")
        if st.button("Check What's Blocking Me", type="primary", key="bd_run_btn"):
            detector = ProcrastinationDetectorService()
            with st.spinner("Identifying what might be getting in the way…"):
                try:
                    report = detector.detect_blocker(b_task, feeling_note=b_note)
                    st.session_state["last_blocker_report"] = report.model_dump()
                except (ValueError, SarvamServiceError) as exc:
                    st.error(sanitize_error_for_user(exc, context="blocker check"))

        brep = st.session_state.get("last_blocker_report")
        if brep:
            _render_analysis_result_card(brep)

    with tab_recent:
        rows = TaskAnalyzerService().get_recent_analyses(limit=15)
        if not rows:
            st.info("No saved task analyses yet. Analyze your first task in the first tab.")
        else:
            for r in rows:
                with st.expander(f"{r['task_summary'][:80]} — {r['detected_blocker']} ({_format_timestamp(r['created_at'])})"):
                    st.write(f"**Original input:** {r['raw_task']}")
                    st.write(f"**First action:** {r['first_action']}")
                    st.write(f"**Approach:** {r['recommended_intervention']}")
                    st.write(f"**Goal:** {r['success_criteria']}")
                    if st.button("Open & Re-Analyze Task", key=f"ta_load_{r['id']}"):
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
    label, fg, bg = friendly_status(status)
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
            <div class="ds-card-title">Action Plan &amp; Approvals</div>
            <div class="ds-muted">
                Build your action plan from your confirmed Task Analysis, review each step,
                and approve before saving any files.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if active_wf and active_wf.stale_notice:
        st.info(active_wf.stale_notice)

    # Sub-stage visual indicator for Stages 3 -> 4 -> 5
    app_gate = wf.validate_navigation("approval", task=active_wf)
    exec_gate = wf.validate_navigation("execution", task=active_wf)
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
        "What you want to complete",
        value=default_goal,
        placeholder="e.g., Prepare me for a Python backend interview AND create a 5-day revision study plan",
        height=88,
        key="agent_goal_input",
    )
    goal_ctx = st.text_input(
        "Optional preferences (deadline, focus areas, experience level)",
        placeholder="e.g., Intermediate level, 45 min/day, focus on APIs and SQL",
        key="agent_goal_context",
    )

    pc1, pc2 = st.columns([1.4, 1])
    with pc1:
        plan_clicked = st.button("Build My Action Plan", type="primary", use_container_width=True, key="agent_create_plan_btn")
    with pc2:
        if st.session_state.get("agent_plan"):
            if st.button("Start Fresh Plan", use_container_width=True, key="agent_clear_plan_btn"):
                st.session_state["agent_plan"] = None
                st.rerun()

    if plan_clicked:
        ac_gate = wf.validate_navigation("action_center")
        if not ac_gate.allowed:
            st.error(ac_gate.reason)
        else:
            with st.spinner("Putting together your step-by-step action plan…"):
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
                    st.success(f"Your {len(plan.steps)}-step action plan is ready. Review and approve steps below.")
                    st.rerun()
                except (OrchestrationError, WorkflowGateError, SarvamServiceError) as exc:
                    st.error(sanitize_error_for_user(exc, context="planning"))

    raw_plan = st.session_state.get("agent_plan")
    if not raw_plan and active_wf and active_wf.plan_id and active_wf.plan_exists:
        from services.workflow_manager import get_cached_plan_detail

        raw_plan = get_cached_plan_detail(engine.db, active_wf.plan_id)
        if raw_plan:
            st.session_state["agent_plan"] = raw_plan
    if not raw_plan:
        return

    plan = AgentPlan.model_validate(raw_plan)
    step_title_by_id = {s.step_id: s.title for s in plan.steps}
    step_num_by_id = {s.step_id: f"Step {i}" for i, s in enumerate(plan.steps, 1)}
    order_str = " → ".join(step_num_by_id.get(sid, sid) for sid in plan.execution_order)
    plan_status_lbl, p_fg, p_bg = friendly_status(plan.status)
    if plan.status == "completed":
        plan_status_lbl = "Files ready · your part comes next"
    st.markdown(
        f"""
        <div class="ds-card" style="border-color:rgba(99,102,241,0.42);margin-top:12px;">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:6px;">
                <span class="ds-badge" style="color:{p_fg};background:{p_bg};border-color:{p_fg}55;">{html.escape(plan_status_lbl)}</span>
                <span class="ds-badge">{len(plan.steps)} step(s) · {html.escape(order_str)}</span>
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
        if st.button(f"🌐 Translate Plan → {lang_short}", key=f"tr_plan_{plan.plan_id}"):
            with st.spinner(f"Translating your plan to {lang_short}…"):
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
                    st.error(f"{sanitize_error_for_user(exc, context='translation')} Original plan preserved.")
        tp_entry = tr_cache.get(tr_sig)
        if tp_entry:
            tp = tp_entry["data"]
            step_rows = "".join(
                f"<li style='margin-bottom:4px;color:#E2E8F0;font-size:0.84rem;'><strong>{html.escape(step_num_by_id.get(sid, 'Step'))}</strong> — {html.escape(info['title'])}: {html.escape(info['rationale'])}</li>"
                for sid, info in (tp.get("steps") or {}).items()
            )
            lang_disp = ALL_TRANSLATION_LANGUAGES.get(str(tp_entry.get("target_language") or ""), str(tp_entry.get("target_language") or ""))
            st.markdown(
                f"""
                <div class="ds-card" style="padding:12px 14px;border-color:rgba(56,189,248,0.38);background:rgba(15,23,42,0.78);margin-bottom:10px;">
                    <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
                        <span class="ds-badge" style="color:#7DD3FC;border-color:#38BDF855;">Translated Plan · {html.escape(lang_disp)}</span>
                    </div>
                    <div style="font-weight:700;color:#F8FAFC;margin-bottom:4px;">{html.escape(tp.get('goal', ''))}</div>
                    <div class="ds-muted" style="margin-bottom:6px;">{html.escape(tp.get('summary', ''))}</div>
                    <ul style="padding-left:18px;margin:0;">{step_rows}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if st.button("Check Plan Quality & Scope", key=f"prism_plan_{plan.plan_id}"):
        with st.spinner("Reviewing plan quality and realism…"):
            try:
                pq = DecisionService().evaluate_plan_quality(plan.model_dump())
                st.session_state["last_prism_plan_score"] = {"plan_id": plan.plan_id, **pq.model_dump()}
            except (DecisionValidationError, SarvamServiceError) as exc:
                st.error(sanitize_error_for_user(exc, context="plan check"))

    p_score = st.session_state.get("last_prism_plan_score")
    if p_score and p_score.get("plan_id") == plan.plan_id:
        rev_lbl = "Suggested review" if p_score.get("needs_human_review") else "Ready to proceed"
        st.markdown(
            f"""
            <div class="ds-card" style="padding:10px 14px;border-color:rgba(245,158,11,0.38);background:rgba(15,23,42,0.78);margin-bottom:10px;">
                <span class="ds-badge" style="color:#FCD34D;border-color:#F59E0B55;">Plan Check</span>
                <span class="ds-badge">Quality: {html.escape(p_score['plan_quality_label'])}</span>
                <span class="ds-badge">Realistic scope: {int(round(p_score['scope_realistic_prob']*100))}%</span>
                <span class="ds-badge">Risk: {html.escape(p_score['risk_label'])}</span>
                <span class="ds-badge">{rev_lbl}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for idx, step in enumerate(plan.steps, 1):
        badge = _step_status_badge_html(step.status)
        if step.status in ("completed", "verified") and step.verification and step.verification.verified:
            badge = badge.replace("Successfully completed", "File created and checked")
        deps_friendly = ", ".join(step_title_by_id.get(d, "earlier step") for d in step.depends_on)
        tool_friendly = friendly_tool_title(step.tool_name)
        dep_note = f" · After: {html.escape(deps_friendly)}" if deps_friendly else ""
        st.markdown(
            f"""
            <div class="ds-card" style="padding:14px 16px;margin-bottom:8px;">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                    <div style="font-weight:700;color:#F1F5F9;">Step {idx} · {html.escape(step.title)}</div>
                    <div>{badge}</div>
                </div>
                <div class="ds-muted" style="margin-top:5px;font-size:0.81rem;">
                    {html.escape(tool_friendly)}{dep_note} · {'Needs your approval before saving' if step.requires_approval else 'Automatic step'}
                </div>
                <div class="ds-card-body" style="margin-top:6px;font-size:0.85rem;">{html.escape(step.rationale)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander(f"Review or customize details · Step {idx}"):
            edited_args: dict[str, Any] = dict(step.arguments)
            for arg_k, arg_v in step.arguments.items():
                lbl = friendly_argument_label(arg_k)
                wkey = f"ag_ed_{plan.plan_id}_{step.step_id}_{arg_k}"
                if isinstance(arg_v, bool):
                    edited_args[arg_k] = st.checkbox(lbl, value=arg_v, key=wkey)
                elif isinstance(arg_v, int):
                    edited_args[arg_k] = int(st.number_input(lbl, value=arg_v, step=1, key=wkey))
                elif isinstance(arg_v, float):
                    edited_args[arg_k] = float(st.number_input(lbl, value=arg_v, key=wkey))
                elif isinstance(arg_v, list):
                    joined = "\n".join(str(x) for x in arg_v)
                    txt_val = st.text_area(f"{lbl} (one per line)", value=joined, height=76, key=wkey)
                    edited_args[arg_k] = [ln.strip() for ln in txt_val.splitlines() if ln.strip()]
                else:
                    s_val = "" if arg_v is None else str(arg_v)
                    if len(s_val) > 90:
                        edited_args[arg_k] = st.text_area(lbl, value=s_val, height=84, key=wkey)
                    else:
                        edited_args[arg_k] = st.text_input(lbl, value=s_val, key=wkey)

            if st.button(f"Save Changes to Step {idx}", key=f"ag_save_args_{plan.plan_id}_{step.step_id}"):
                try:
                    updated_plan, _ = wf.invalidate_step_approval_on_edit(
                        orchestrator,
                        plan,
                        step.step_id,
                        edited_args,
                    )
                    st.session_state["agent_plan"] = updated_plan.model_dump()
                    st.info("Step details updated. Please review and approve before running.")
                    st.rerun()
                except (ValueError, OrchestrationError, ToolRegistryError) as exc:
                    st.error(sanitize_error_for_user(exc, context="updating step details"))

            if step.verification:
                if step.verification.verified:
                    st.success("Verified — the generated result passed all checks.")
                else:
                    st.warning("Verification incomplete — please review this step.")
                if is_developer_mode():
                    st.caption(step.verification.summary)
                    for chk in step.verification.checks:
                        mark = "✅" if chk.passed else "❌"
                        st.caption(f"{mark} `{chk.name}` — {chk.detail}")
            if step.error:
                st.error(sanitize_error_for_user(step.error, context="step execution"))
        if step.filename and step.saved_path:
            from app.workspace_ui import render_artifact_downloads

            render_artifact_downloads(
                step.saved_path,
                filename=step.filename,
                key_prefix=f"ag_step_{plan.plan_id}_{step.step_id}",
                show_preview=True,
                display_title=friendly_deliverable_title(step.filename, tool_name=step.tool_name, fallback=step.title),
                description=friendly_tool_description(step.tool_name),
                tool_name=step.tool_name,
            )

        if step.status == "proposed":
            sc1, sc2, _ = st.columns([1, 1, 2])
            if sc1.button(f"Approve Step {idx}", key=f"ag_app_{step.step_id}", use_container_width=True):
                plan = orchestrator.approve_step(plan, step.step_id)
                wf.sync_plan_state(plan)
                st.session_state["agent_plan"] = plan.model_dump()
                st.rerun()
            if sc2.button(f"Decline Step {idx}", key=f"ag_rej_{step.step_id}", use_container_width=True):
                plan = orchestrator.reject_step(plan, step.step_id)
                wf.sync_plan_state(plan)
                st.session_state["agent_plan"] = plan.model_dump()
                st.rerun()
        elif step.status in ("failed", "skipped"):
            rc1, _ = st.columns([1.2, 2.8])
            if rc1.button(f"↻ Try Step {idx} Again", key=f"ag_retry_{step.step_id}", use_container_width=True):
                plan = orchestrator.retry_step(plan, step.step_id)
                wf.sync_plan_state(plan)
                st.session_state["agent_plan"] = plan.model_dump()
                st.rerun()

    incomplete = orchestrator.summarize_incomplete_steps(plan)
    if incomplete and plan.status in ("partial", "failed"):
        lines_txt = "\n".join(
            f"- **{step_title_by_id.get(i['step_id'], 'Step')}** ({friendly_status_label(i['status'])}): {sanitize_error_for_user(i['reason'], context='step')}"
            for i in incomplete
        )
        st.warning(f"**Some steps still need attention ({len(incomplete)}):**\n{lines_txt}")

    has_proposed = any(s.status == "proposed" for s in plan.steps)
    has_approved = any(s.status == "approved" for s in plan.steps)
    exec_gate_now = wf.validate_navigation("execution")
    ac1, ac2, ac3 = st.columns(3)
    with ac1:
        if has_proposed:
            if st.button("Approve All Steps", use_container_width=True, key="agent_approve_all"):
                plan = orchestrator.approve_all_proposed(plan)
                wf.sync_plan_state(plan)
                st.session_state["agent_plan"] = plan.model_dump()
                st.session_state["action_center_subtab"] = "execution"
                st.rerun()
    with ac2:
        if has_approved:
            if st.button(
                "▶ Run Approved Steps" if exec_gate_now.allowed else "🔒 Decide All Approvals First",
                type="primary",
                disabled=not exec_gate_now.allowed,
                help=None if exec_gate_now.allowed else exec_gate_now.reason,
                use_container_width=True,
                key="agent_exec_btn",
            ):
                with st.spinner("Working on your approved steps and checking the results…"):
                    updated = orchestrator.execute_approved_steps(plan)
                    wf.sync_plan_state(updated)
                    st.session_state["agent_plan"] = updated.model_dump()
                    st.session_state["action_center_subtab"] = "execution"
                st.rerun()
    with ac3:
        if has_proposed or has_approved:
            if st.button("Cancel Remaining Steps", use_container_width=True, key="agent_cancel_btn"):
                plan = orchestrator.cancel_plan(plan)
                wf.sync_plan_state(plan)
                st.session_state["agent_plan"] = plan.model_dump()
                st.info("Cancelled remaining pending steps; completed documents are kept safe.")
                st.rerun()

    # Stage 6 handoff once Stage 5 execution & verification has reached terminal state
    sprint_gate_now = wf.validate_navigation("focus_sprint")
    if sprint_gate_now.allowed:
        st.success("✓ Your plan steps are complete. Focus Sprint and History are now unlocked.")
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
    st.markdown('<div class="ds-card-title">Recent Action Plans</div>', unsafe_allow_html=True)
    saved_plans = history.list_agent_plans_with_details(limit=15)
    if not saved_plans:
        st.caption("No saved action plans yet. Build a plan above to get started.")
        return

    for row in saved_plans:
        hdr = (
            f"{row['goal'][:64]}  ·  {friendly_status_label(row['status'])}  ·  "
            f"{row.get('verified_steps', 0)}/{row.get('total_steps', 0)} completed  ·  {_format_timestamp(row['created_at'])}"
        )
        with st.expander(hdr):
            detail = row
            st.write(f"**Summary:** {detail['summary']}")
            for idx, st_row in enumerate(detail.get("steps", []), 1):
                st_lbl = friendly_status_label(st_row.get("status"))
                t_lbl = friendly_tool_title(st_row.get("tool_name"))
                st.write(f"- **Step {idx}** ({t_lbl}) — {st_lbl}")
            if is_developer_mode() and detail.get("approvals"):
                st.markdown("**Approval Audit Log (Developer):**")
                for ap in detail["approvals"]:
                    st.caption(
                        f"• `{ap['step_id']}` → **{ap['decision']}** at {_format_timestamp(ap['decided_at'])}"
                        + (f" ({ap['reason']})" if ap.get("reason") else "")
                    )
            if is_developer_mode() and detail.get("execution_logs"):
                st.markdown("**Structured Execution Log (Developer):**")
                for lg in detail["execution_logs"]:
                    sid_lbl = f"`{lg['step_id']}` " if lg.get("step_id") else ""
                    st.caption(
                        f"• [{lg['event_type']} · attempt {lg['attempt']}] {sid_lbl}{lg['status'].upper()} — {lg['message']}"
                    )
            bc1, bc2 = st.columns([1.4, 1])
            with bc1:
                if st.button("Open Plan for Current Task", key=f"ag_hist_load_{row['plan_id']}", use_container_width=True):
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
                        st.error(sanitize_error_for_user(exc, context="loading plan"))
            with bc2:
                if st.button("Remove Plan", key=f"ag_hist_del_{row['plan_id']}", use_container_width=True):
                    history.delete_agent_plan(row["plan_id"])
                    if (st.session_state.get("agent_plan") or {}).get("plan_id") == row["plan_id"]:
                        st.session_state["agent_plan"] = None
                    st.success("Plan removed.")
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
                badge_txt = "WORKSPACE ACTION" if tool.tool_kind == "workspace" else "DOCUMENT & PLAN"
                card_label = friendly_tool_title(tool.name)
                card_desc = friendly_tool_description(tool.name)
                with tcols[idx]:
                    st.markdown(
                        f"""
                        <div class="ds-card" style="border-color:{border};background:{bg};padding:12px 14px;min-height:118px;margin-bottom:8px;">
                            <div style="font-size:0.65rem;letter-spacing:0.06em;color:#93C5FD;font-weight:700;">{badge_txt}</div>
                            <div style="font-weight:700;color:#F8FAFC;font-size:0.88rem;margin-top:2px;">{html.escape(card_label)}</div>
                            <div class="ds-muted" style="font-size:0.77rem;margin-top:4px;">{html.escape(card_desc)}</div>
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
            "Choose what to create",
            options=tool_names,
            index=default_idx,
            format_func=lambda k: friendly_tool_title(k),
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
                pname = c1.text_input("Project name", value=prefill_topic[:60], placeholder="e.g., DoneSprint")
                stack = c2.text_input("Tools & technologies", placeholder="e.g., Python, web interface, database")
                desc = st.text_area("What does the project do?", placeholder="Concise description of the problem it solves…", height=80)
                feats = st.text_input("Key features (comma-separated, optional)", placeholder="Task analysis, Focus sprint, Accountability coach")
                setup = st.text_input("Setup notes (optional)", placeholder="e.g., install steps or quick start command")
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
                op_labels = {
                    "create_or_sync": "Create checklist",
                    "update_item": "Update a step",
                    "progress_report": "Summarize progress",
                }
                op = c2.selectbox(
                    "What would you like to do?",
                    ["create_or_sync", "update_item", "progress_report"],
                    index=0,
                    format_func=lambda k: op_labels.get(k, k),
                )
                items_txt = st.text_area(
                    "Checklist items (one per line)",
                    placeholder="Draft outline\nReview edge cases\nWrite final summary",
                    height=80,
                )
                cid = None
                iid = None
                istatus = "completed"
                uconf = False
                ev = ""
                if op == "update_item":
                    c4, c5 = st.columns(2)
                    iid = c4.text_input("Step reference (e.g., step 1)", placeholder="user_1")
                    status_labels = {
                        "completed": "Completed",
                        "in_progress": "Working on it",
                        "blocked": "Blocked",
                        "pending": "Not started",
                    }
                    istatus = c5.selectbox(
                        "New status",
                        ["completed", "in_progress", "blocked", "pending"],
                        index=0,
                        format_func=lambda k: status_labels.get(k, k),
                    )
                    uconf = st.checkbox("I confirm this progress update", value=False)
                    ev = st.text_input("Progress note (optional)", placeholder="e.g., Reviewed 10 practice questions")
                raw_inputs = {
                    "task_title": chk_title,
                    "items": [ln.strip() for ln in items_txt.splitlines() if ln.strip()],
                    "contract_id": (st.session_state.get("active_contract_id") or None) if op == "update_item" else None,
                    "operation": op,
                    "item_id": iid.strip() if isinstance(iid, str) and iid.strip() else None,
                    "item_status": istatus if op == "update_item" else None,
                    "evidence": ev,
                    "user_confirmed": bool(uconf),
                }

            submitted = st.form_submit_button("Preview Draft Before Saving", type="primary", use_container_width=True)

        if submitted:
            with st.spinner("Preparing a draft for your review…"):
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
                    st.error(sanitize_error_for_user(exc, context="action preview"))

        # Review & Approval Gate
        pending_raw = st.session_state.get("pending_proposal")
        if pending_raw:
            proposal = ActionProposal.model_validate(pending_raw)
            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="ds-card" style="border-color:rgba(245,158,11,0.45);">
                    <div style="font-size:0.72rem;font-weight:700;letter-spacing:0.08em;color:#FCD34D;text-transform:uppercase;">
                        Needs Your Approval — Draft Ready for Review
                    </div>
                    <div style="font-size:1.15rem;font-weight:700;color:#F8FAFC;margin:4px 0;">{html.escape(proposal.title)}</div>
                    <div class="ds-muted">{html.escape(proposal.explanation)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            custom_fname = st.text_input("Document file name", value=proposal.filename, key="ac_review_fname")
            pv_tab, ed_tab = st.tabs(["Preview", "Edit Before Saving"])
            with pv_tab:
                st.markdown(proposal.content_markdown)
            with ed_tab:
                edited_md = st.text_area(
                    "Edit document content",
                    value=proposal.content_markdown,
                    height=320,
                    key=f"ac_edit_md_{proposal.proposal_id}",
                )

            confirm_check = st.checkbox(
                "I have reviewed this draft and approve creating & saving my document.",
                key=f"ac_confirm_chk_{proposal.proposal_id}",
            )
            ab1, ab2 = st.columns([1.4, 1])
            with ab1:
                if st.button(
                    friendly_tool_button(proposal.action_type),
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
                            st.success(f"Successfully completed: **{friendly_tool_title(proposal.action_type)}** is ready to download.")
                        elif exec_out.verification:
                            st.warning(f"Partially completed: **{friendly_tool_title(proposal.action_type)}** was saved, with checks to review.")
                        st.rerun()
                    except (ActionEngineError, ToolRegistryError) as exc:
                        st.error(sanitize_error_for_user(exc, context="action execution"))
            with ab2:
                if st.button("Discard Draft", use_container_width=True, key="ac_cancel_btn"):
                    st.session_state["pending_proposal"] = None
                    st.info("Draft discarded. Nothing was saved.")
                    st.rerun()

        last_saved = st.session_state.get("last_approved_action")
        if last_saved:
            from app.workspace_ui import render_artifact_downloads

            st.success(f"**{friendly_tool_title(last_saved.get('action_type'))}** is ready.")
            if last_saved.get("saved_path"):
                render_artifact_downloads(
                    last_saved["saved_path"],
                    filename=last_saved["filename"],
                    key_prefix="ac_dl_last",
                    show_preview=False,
                    display_title=friendly_deliverable_title(
                        last_saved.get("filename"),
                        tool_name=last_saved.get("action_type"),
                        fallback=str(last_saved.get("title") or ""),
                    ),
                    description=friendly_tool_description(last_saved.get("action_type")),
                    tool_name=last_saved.get("action_type"),
                )
            else:
                st.download_button(
                    label="⬇ Download document",
                    data=last_saved["content_markdown"].encode("utf-8"),
                    file_name=last_saved["filename"],
                    mime="text/markdown",
                    type="primary",
                    key="ac_dl_last",
                )

    with tab_saved:
        saved_rows = engine.list_saved_actions(limit=30)
        if not saved_rows:
            st.info("No saved documents yet. Preview and approve an item in the second tab.")
        else:
            for row in saved_rows:
                card_title = friendly_deliverable_title(
                    row["filename"],
                    tool_name=row["action_type"],
                    fallback=str(row.get("title") or ""),
                )
                type_label = friendly_tool_title(row["action_type"])
                file_fmt = friendly_file_type(row["filename"])
                with st.expander(f"{card_title} · {type_label} ({_format_timestamp(row['approved_at'])})"):
                    st.caption(f"{file_fmt} · Ready to download")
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
                            label="⬇ Download document",
                            data=dl_bytes,
                            file_name=dl_name,
                            mime="text/markdown",
                            key=f"ac_dl_{row['id']}",
                        )
                        if row["action_type"] == "create_schedule_plan":
                            ics = engine.read_user_artifact_bytes(
                                filename=str(Path(row["filename"]).with_suffix(".ics"))
                            )
                            if ics:
                                st.download_button(
                                    label="⬇ Download calendar schedule",
                                    data=ics[0],
                                    file_name=ics[1],
                                    mime="text/calendar",
                                    key=f"ac_dl_ics_{row['id']}",
                                )
                    with d2:
                        if st.button("Remove File", key=f"ac_del_{row['id']}", use_container_width=True):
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
        active["coach_error"] = sanitize_error_for_user(exc, context="coach")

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

    mode_ai, mode_manual = st.tabs(["AI Sprint Plan", "Quick Manual Sprint"])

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
                    st.error(sanitize_error_for_user(exc, context="sprint plan"))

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
    _page_header(
        "Stage 7 · Sprint History & Task Review",
        "Review your completed tasks, resume unfinished work, and browse past focus sessions.",
    )
    if not enforce_page_access("history"):
        return

    wf_hist = WorkflowManager(db=history.db)
    wf_tasks = wf_hist.list_tasks(include_completed=True)
    if wf_tasks:
        with st.expander("📋 Recent Tasks (Review & Resume)", expanded=True):
            for t in wf_tasks[:10]:
                status_lbl = "Completed" if t.workflow_completed else "In progress"
                ev_n = len(t.verification_evidence or [])
                checks_note = f" · {ev_n} check(s) recorded" if ev_n else ""
                c1, c2 = st.columns([3.2, 1.0])
                c1.markdown(f"**{html.escape(t.task_text[:72])}** · {status_lbl}{checks_note}")
                btn_lbl = "Review Task →" if t.workflow_completed else "Resume Task →"
                if c2.button(btn_lbl, key=f"hist_wf_res_{t.task_id}", use_container_width=True):
                    resumed = wf_hist.resume_task(t.task_id)
                    sync_session_from_workflow_task(resumed)
                    navigate_to(resumed.current_stage)
                    st.rerun()

    cur_status_f = str(st.session_state.get("hist_status_f", "All"))
    cur_blocker_f = str(st.session_state.get("hist_blocker_f", "All"))
    is_unfiltered = cur_status_f == "All" and cur_blocker_f == "All"
    sprints = history.list_sprints_with_details(
        status_filter=cur_status_f,
        blocker_filter=cur_blocker_f,
        limit=200,
    )
    if is_unfiltered and len(sprints) < 200:
        stats = history.get_statistics(rows=sprints)
    else:
        stats = history.get_statistics()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _kpi_card("Total Sprints", str(stats["total_sprints"]), f"{stats['in_progress_sprints']} active / unfinished", "#F8FAFC")
    with c2:
        _kpi_card("Completed", str(stats["completed_sprints"]), f"{stats['completion_rate']:.0f}% completion rate", "#6EE7B7")
    with c3:
        _kpi_card("Partial / Paused Early", f"{stats['partial_sprints']} / {stats['interrupted_sprints']}", "Honest recorded outcomes", "#FCD34D")
    with c4:
        _kpi_card("Focus Time", f"{stats['total_focus_min']:.1f} min", f"{stats['completed_steps']}/{stats['total_steps']} steps done", "#A5B4FC")

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # Charts (only shown when real finalized data exists; lazy-imports pandas & plotly)
    if stats["total_sprints"] > 0:
        import pandas as pd
        import plotly.express as px
        import plotly.graph_objects as go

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

    if status_filter != cur_status_f or blocker_filter != cur_blocker_f:
        sprints = history.list_sprints_with_details(status_filter=status_filter, blocker_filter=blocker_filter, limit=200)
    with f3:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if sprints:
            import pandas as pd

            export_rows = [{k: v for k, v in sp.items() if k not in ("steps", "messages")} for sp in sprints]
            df_export = pd.DataFrame(export_rows)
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
            f"{sp['task_name'][:65]}  ·  {friendly_status_label(sp['status'])}  ·  "
            f"{sp['completed_steps']}/{sp['total_steps']} steps  ·  {dur_min}m  ·  {_format_timestamp(sp['start_time'])}"
        )
        with st.expander(header):
            detail = sp
            d1, d2 = st.columns([1.4, 1])
            with d1:
                st.write(f"**Objective:** {detail['sprint_objective']}")
                st.write(f"**Likely blocker:** {detail['detected_blocker']}")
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
                st.markdown("**Coach Conversation:**")
                for msg in detail["messages"]:
                    prefix = "You" if msg["role"] == "user" else "Coach"
                    st.caption(f"**{prefix}:** {msg['content']}")

            if st.button("Remove Session", key=f"hist_del_{sp['id']}"):
                history.delete_sprint(sp["id"])
                st.session_state["cached_ai_insights"] = None
                st.success("Focus session removed.")
                st.rerun()

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
    emb_svc = EmbeddingService()
    mem_stats = emb_svc.get_memory_stats()
    bt = mem_stats["by_type"]
    st.markdown(
        f"""
        <div class="ds-card" style="border-color:rgba(139,92,246,0.38);">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:6px;">
                <div class="ds-card-title" style="color:#C4B5FD;margin:0;">🧠 Smart Past-Task Search</div>
                <span class="ds-badge">{mem_stats['total_memories']} saved ({bt.get('task_analysis', 0)} tasks · {bt.get('sprint', 0)} sprints · {bt.get('agent_plan', 0)} plans)</span>
            </div>
            <div class="ds-muted" style="font-size:0.81rem;">
                Search past tasks, sprint reflections, and action plans by meaning so you can pick up where you left off.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    mc1, mc2 = st.columns([1.2, 2.2])
    if mc1.button("Refresh Search Index", type="primary", use_container_width=True, key="sem_reindex_btn"):
        with st.spinner("Updating your past-task search index…"):
            try:
                summary = emb_svc.reindex_all_history()
                st.success(
                    f"Updated {summary['indexed']} item(s)"
                    + (f" ({summary['skipped']} already up to date)." if summary["skipped"] else ".")
                )
                st.rerun()
            except (EmbeddingValidationError, SarvamServiceError) as exc:
                st.error(sanitize_error_for_user(exc, context="memory search"))

    sem_query = mc2.text_input(
        "Search past experiences by meaning",
        placeholder="e.g., nervous about coding job test tomorrow, or database homework",
        label_visibility="collapsed",
        key="sem_search_query",
    )
    if st.button("🔍 Search Past Work", key="sem_search_btn") and sem_query.strip():
        with st.spinner("Looking through your past work…"):
            try:
                matches = emb_svc.search_similar(sem_query.strip(), top_k=5, min_score=0.25)
                if not matches:
                    st.info("No matching items found yet. Try refreshing your search index first.")
                else:
                    src_names = {
                        "task_analysis": "Task Analysis",
                        "sprint": "Focus Sprint",
                        "agent_plan": "Action Plan",
                    }
                    for m in matches:
                        pct = int(round(m.similarity * 100))
                        blk = m.metadata.get("detected_blocker") or friendly_status_label(m.metadata.get("status") or "")
                        src_lbl = src_names.get(m.source_type, "Saved item")
                        st.markdown(
                            f"""
                            <div class="ds-card" style="padding:10px 14px;margin-bottom:6px;border-color:rgba(139,92,246,0.28);">
                                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
                                    <div style="font-weight:600;color:#F1F5F9;">{html.escape(m.title)}</div>
                                    <span class="ds-badge" style="color:#C4B5FD;border-color:#8B5CF655;">{pct}% match · {html.escape(src_lbl)}</span>
                                </div>
                                <div class="ds-muted" style="font-size:0.79rem;margin-top:4px;">{html.escape(blk)} — {html.escape(m.content_snippet[:170])}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
            except (EmbeddingValidationError, SarvamServiceError) as exc:
                st.error(sanitize_error_for_user(exc, context="memory search"))


# ─────────────────────────────────────────────────────────────────────────────
# Page 6: Productivity Insights (Feature 7)
# ─────────────────────────────────────────────────────────────────────────────


def render_productivity_insights() -> None:
    insights_svc = InsightsService()
    _page_header(
        "Personalized Productivity Insights",
        "Patterns computed strictly from your real sprint and task history — no guessed numbers.",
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

    # Estimated (Planned) vs Actual Time Chart (lazy-imports pandas & plotly)
    if ta["time_series"] or data["blocker_breakdown"] or data["interruption_reasons"]:
        import pandas as pd
        import plotly.express as px
        import plotly.graph_objects as go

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
    if st.button("Generate Coaching Summary from My Data", type="primary", key="ins_gen_ai_btn"):
        with st.spinner("Creating your personalized productivity summary…"):
            try:
                report = insights_svc.generate_ai_insights(metrics=data)
                st.session_state["cached_ai_insights"] = report.model_dump()
            except (ValueError, SarvamServiceError) as exc:
                st.error(sanitize_error_for_user(exc, context="insights"))

    cached = st.session_state.get("cached_ai_insights")
    if cached:
        pat_li = "".join(f"<li style='margin-bottom:5px;color:#E2E8F0;'>{html.escape(p)}</li>" for p in cached.get("patterns_detected", []))
        adj_li = "".join(f"<li style='margin-bottom:5px;color:#E2E8F0;'>{html.escape(a)}</li>" for a in cached.get("actionable_adjustments", []))
        st.markdown(
            f"""
            <div class="ds-card" style="border-color:rgba(99,102,241,0.45);margin-top:12px;">
                <div class="ds-card-title" style="color:#A5B4FC;">Personalized Coaching Summary</div>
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
            if st.button(f"🌐 Translate Summary → {lang_short}", key=f"tr_ins_{tr_sig}"):
                with st.spinner(f"Translating summary to {lang_short}…"):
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
                        st.error(f"{sanitize_error_for_user(exc, context='translation')} Original summary preserved above.")
            ti_entry = tr_cache.get(tr_sig)
            if ti_entry:
                td = ti_entry["data"]
                tp_li = "".join(f"<li style='margin-bottom:4px;color:#E2E8F0;'>{html.escape(p)}</li>" for p in td.get("patterns_detected", []))
                ta_li = "".join(f"<li style='margin-bottom:4px;color:#E2E8F0;'>{html.escape(a)}</li>" for a in td.get("actionable_adjustments", []))
                lang_disp = ALL_TRANSLATION_LANGUAGES.get(str(ti_entry.get("target_language") or ""), str(ti_entry.get("target_language") or ""))
                st.markdown(
                    f"""
                    <div class="ds-card" style="border-color:rgba(56,189,248,0.40);background:rgba(15,23,42,0.78);margin-top:8px;">
                        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
                            <span class="ds-badge" style="color:#7DD3FC;border-color:#38BDF855;">Translated Summary · {html.escape(lang_disp)}</span>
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
        "Settings & Preferences",
        "Customize your assistant's speaking voice, language preferences, and default sprint length.",
    )
    db = get_db()
    ai_client = get_sarvam_client()
    configured = ai_client.is_configured()

    col1, col2 = st.columns([1.25, 1.0], gap="large")
    with col1:
        status_badge = (
            '<span class="ds-badge" style="color:#10B981;background:rgba(16,185,129,0.14);border-color:#10B98166;">Assistant Connected</span>'
            if configured
            else '<span class="ds-badge" style="color:#F59E0B;background:rgba(245,158,11,0.14);border-color:#F59E0B66;">Setup Needed</span>'
        )
        st.markdown(
            f"""
            <div class="ds-card">
                <div class="ds-card-title">Assistant Connection</div>
                <div style="margin-bottom:8px;">{status_badge}</div>
                <div class="ds-muted">
                    Your workspace credentials stay private on the server and are never shown in your browser.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        default_dur = st.slider(
            "Default Focus Sprint duration (minutes)",
            min_value=5,
            max_value=45,
            value=int(st.session_state.get("default_sprint_minutes", 15)),
            step=5,
            key="set_dur",
        )

        st.markdown(
            """
            <div class="ds-card" style="padding:14px 16px;margin-top:8px;">
                <div class="ds-card-title" style="margin-bottom:2px;">Voice Playback</div>
                <div class="ds-muted" style="font-size:0.80rem;">
                    Choose the speaking language, voice, and speed used whenever you listen to plans or coaching.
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

        st.markdown(
            """
            <div class="ds-card" style="padding:14px 16px;margin-top:8px;">
                <div class="ds-card-title" style="margin-bottom:2px;">Language &amp; Translation</div>
                <div class="ds-muted" style="font-size:0.80rem;">
                    Pick your preferred reading language across English and 22 Indian languages.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        tr_prefs = get_preferred_translation_settings(db)
        tr_lang_keys = list(ALL_TRANSLATION_LANGUAGES.keys())
        trl_idx = tr_lang_keys.index(tr_prefs["preferred_language"]) if tr_prefs["preferred_language"] in tr_lang_keys else 0
        selected_pref_lang = st.selectbox(
            "Preferred language",
            options=tr_lang_keys,
            index=trl_idx,
            format_func=lambda k: ALL_TRANSLATION_LANGUAGES[k],
            key="set_pref_lang",
        )
        mode_keys = [k for k, _ in TRANSLATION_MODES]
        mode_labels = {k: lbl for k, lbl in TRANSLATION_MODES}
        tmode_idx = mode_keys.index(tr_prefs["translation_mode"]) if tr_prefs["translation_mode"] in mode_keys else 0
        selected_tr_mode = st.selectbox(
            "Translation tone",
            options=mode_keys,
            index=tmode_idx,
            format_func=lambda k: mode_labels[k],
            key="set_tr_mode",
        )

        current_model = ai_client.get_model()
        selected_model = current_model
        selected_tr_model = tr_prefs["translation_model"]

        sb1, sb2, sb3 = st.columns(3)
        with sb1:
            save_clicked = st.button("Save Preferences", type="primary", use_container_width=True, key="set_save_btn")
        with sb2:
            if st.button("Check Connection", use_container_width=True, key="set_ping_btn"):
                with st.spinner("Checking connection…"):
                    ok, msg = ai_client.test_connection()
                if ok:
                    st.success("Your AI assistant is connected and ready.")
                else:
                    st.error(sanitize_error_for_user(msg, context="connection"))
        with sb3:
            if st.button("🔊 Preview Voice", use_container_width=True, key="set_tts_preview_btn"):
                greeting = SAMPLE_GREETINGS.get(selected_tts_lang, SAMPLE_GREETINGS["en-IN"])
                with st.spinner("Preparing voice preview…"):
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
                        st.error(sanitize_error_for_user(exc, context="voice"))

        preview_clip = st.session_state.get("tts_preview_clip")
        if preview_clip:
            p_dur = f" ({preview_clip['duration_sec']:.1f}s)" if preview_clip.get("duration_sec") else ""
            st.caption(f"Voice sample ready{p_dur}")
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
        st.markdown(
            """
            <div class="ds-card">
                <div class="ds-card-title">Your Private Workspace</div>
                <div class="ds-muted">
                    Your tasks, prepared documents, focus sprints, and voice clips are stored privately for your account.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        show_diag = st.toggle(
            "Developer Diagnostics",
            value=bool(st.session_state.get("show_dev_diagnostics", False)),
            key="show_dev_diagnostics",
            help="Show technical model names, storage paths, and usage logs for debugging.",
        )

        if show_diag:
            m_idx = SUPPORTED_MODELS.index(current_model) if current_model in SUPPORTED_MODELS else 0
            selected_model = st.selectbox("Active Sarvam model", SUPPORTED_MODELS, index=m_idx, key="set_model")
            tm_idx = SUPPORTED_TRANSLATION_MODELS.index(tr_prefs["translation_model"]) if tr_prefs["translation_model"] in SUPPORTED_TRANSLATION_MODELS else 0
            selected_tr_model = st.selectbox(
                "Translation engine",
                options=SUPPORTED_TRANSLATION_MODELS,
                index=tm_idx,
                key="set_tr_model",
            )

            usage = db.get_api_usage_summary()
            st.markdown(
                f"""
                <div class="ds-card" style="margin-top:8px;">
                    <div class="ds-card-title">API Telemetry (Developer)</div>
                    <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;">
                        <div>
                            <div class="ds-kpi-label">Total Calls</div>
                            <div style="font-family:'JetBrains Mono',monospace;font-size:1.25rem;font-weight:700;color:#F8FAFC;">{usage['total_calls']}</div>
                        </div>
                        <div>
                            <div class="ds-kpi-label">Total Tokens</div>
                            <div style="font-family:'JetBrains Mono',monospace;font-size:1.25rem;font-weight:700;color:#A5B4FC;">{usage['total_tokens']:,}</div>
                        </div>
                        <div>
                            <div class="ds-kpi-label">Succeeded / Failed</div>
                            <div style="font-family:'JetBrains Mono',monospace;font-size:1.0rem;font-weight:600;color:#6EE7B7;">{usage['successful_calls']} / <span style='color:#FB7185;'>{usage['failed_calls']}</span></div>
                        </div>
                        <div>
                            <div class="ds-kpi-label">Avg Latency</div>
                            <div style="font-family:'JetBrains Mono',monospace;font-size:1.0rem;font-weight:600;color:#FCD34D;">{usage['avg_latency_ms']:.0f} ms</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            storage_detail = (
                "Database: <code>Supabase Postgres + RLS</code>"
                if db.is_supabase_mode
                else f"SQLite DB path: <code>{html.escape(str(db.db_path))}</code>"
            )
            st.markdown(
                f"""
                <div class="ds-card" style="margin-top:8px;">
                    <div class="ds-card-title">Storage Diagnostics</div>
                    <div class="ds-muted">{storage_detail}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if save_clicked:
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
        st.success("Your preferences have been saved.")

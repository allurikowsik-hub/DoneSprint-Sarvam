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

from app.state import navigate_to
from database.db import get_db
from services.accountability_coach import AccountabilityCoachService
from services.action_engine import (
    ACTION_REGISTRY,
    ActionEngineError,
    ActionEngineService,
    recommend_action_for_task,
)
from services.agent_orchestrator import (
    AgentOrchestratorService,
    AgentPlan,
    OrchestrationError,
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
from services.task_analyzer import TaskAnalyzerService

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
    history = HistoryService()
    stats = history.get_statistics()
    active = st.session_state.get("active_sprint")
    last_analysis = st.session_state.get("last_analysis")

    # Hero card
    st.markdown(
        """
        <div class="ds-hero">
            <span class="ds-hero-kicker">AI Execution Partner · Powered by Sarvam AI</span>
            <h1 class="ds-hero-title">Stop planning. Start finishing.</h1>
            <p class="ds-hero-sub">
                Drop a task you have been putting off. DoneSprint diagnoses the blocker, builds a realistic
                15-minute execution sprint, drafts starter deliverables, and coaches you live until you ship real progress.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_missing_key_banner()

    # KPI Row (100% real SQLite records)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        focus_display = f"{stats['total_focus_min']:.0f} min" if stats["total_focus_min"] >= 1 else f"{stats['total_focus_sec']} sec"
        _kpi_card("Total Focus Time", focus_display, f"Avg {stats['avg_focus_min']:.1f} min / sprint", "#A5B4FC")
    with c2:
        _kpi_card("Completed Sprints", str(stats["completed_sprints"]), f"{stats['partial_sprints']} partial · {stats['interrupted_sprints']} interrupted", "#6EE7B7")
    with c3:
        _kpi_card("Completion Rate", f"{stats['completion_rate']:.0f}%", f"{stats['completed_steps']}/{stats['total_steps']} steps finished", "#F8FAFC")
    with c4:
        _kpi_card("Total Sprints", str(stats["total_sprints"]), "Finalized persistent sessions", "#FCD34D")

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # Primary Workspace Row: Quick-Start / Next Action + Workflow Launchers
    left, right = st.columns([1.35, 1.0], gap="large")

    with left:
        if active and not active.get("finalized"):
            rem = compute_remaining_seconds(active)
            done_cnt, total_cnt, pct = compute_step_progress(active.get("steps", []))
            st.markdown(
                f"""
                <div class="ds-first-action">
                    <div class="ds-first-action-label">Active Focus Sprint In Progress</div>
                    <div class="ds-first-action-text">{html.escape(active.get('task_name', ''))}</div>
                    <div class="ds-muted" style="margin-top:6px;">
                        Objective: {html.escape(active.get('sprint_objective', ''))}<br/>
                        Progress: {done_cnt}/{total_cnt} steps ({pct}%) · Remaining: {format_mm_ss(rem)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Resume Focus Sprint →", type="primary", use_container_width=True, key="ov_resume_sprint"):
                navigate_to("Focus Sprint")
                st.rerun()
        elif last_analysis:
            meta = get_blocker_meta(last_analysis.get("detected_blocker", "Unknown or other"))
            st.markdown(
                f"""
                <div class="ds-card">
                    <div class="ds-card-title">Current Analyzed Task & First Action</div>
                    <div style="margin-bottom:8px;">
                        <span class="ds-badge" style="color:{meta['color']};border-color:{meta['color']}55;">
                            Blocker: {html.escape(last_analysis.get('detected_blocker', 'Unknown or other'))}
                        </span>
                        <span class="ds-badge">Est. {html.escape(last_analysis.get('estimated_time', '—'))}</span>
                    </div>
                    <div style="font-weight:600;color:#F8FAFC;margin-bottom:8px;">
                        {html.escape(last_analysis.get('task_summary', ''))}
                    </div>
                    <div class="ds-first-action" style="margin:8px 0 0 0;">
                        <div class="ds-first-action-label">Next Micro-Action (&lt; 3 min)</div>
                        <div class="ds-first-action-text">{html.escape(last_analysis.get('first_action', ''))}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            b1, b2 = st.columns(2)
            with b1:
                if st.button("Start 15-Min Focus Sprint →", type="primary", use_container_width=True, key="ov_start_from_analysis"):
                    st.session_state["sprint_prefill_task"] = last_analysis.get("raw_task") or last_analysis.get("task_summary", "")
                    st.session_state["sprint_prefill_blocker"] = last_analysis.get("detected_blocker", "Unknown or other")
                    st.session_state["sprint_prefill_hint"] = last_analysis.get("first_action", "")
                    st.session_state["sprint_prefill_analysis_id"] = last_analysis.get("analysis_id")
                    navigate_to("Focus Sprint")
                    st.rerun()
            with b2:
                if st.button("Analyze Another Task", use_container_width=True, key="ov_analyze_another"):
                    navigate_to("Task Analysis")
                    st.rerun()
        else:
            st.markdown(
                """
                <div class="ds-card">
                    <div class="ds-card-title">Quick-Start a Task</div>
                    <div class="ds-muted">Enter something you have been delaying to analyze it or jump straight into a 15-minute sprint.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            quick_task = st.text_input(
                "Task you want to finish",
                placeholder="e.g., Prepare for my Python interview tomorrow",
                key="ov_quick_task_input",
                label_visibility="collapsed",
            )
            qb1, qb2 = st.columns(2)
            with qb1:
                if st.button("Analyze & Detect Blocker", type="primary", use_container_width=True, key="ov_go_analyze"):
                    if quick_task.strip():
                        st.session_state["task_input_draft"] = quick_task.strip()
                    navigate_to("Task Analysis")
                    st.rerun()
            with qb2:
                if st.button("Launch 15-Min Sprint", use_container_width=True, key="ov_go_sprint"):
                    if quick_task.strip():
                        st.session_state["sprint_prefill_task"] = quick_task.strip()
                    navigate_to("Focus Sprint")
                    st.rerun()

        # Recent Activity
        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="ds-card-title">Recent Sprint Activity</div>', unsafe_allow_html=True)
        recent = stats.get("recent_activity", [])
        if not recent:
            st.markdown(
                """
                <div class="ds-card">
                    <div class="ds-card-body ds-muted">
                        No sprint history yet. Complete your first 15-minute Focus Sprint and it will appear here automatically.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            for item in recent[:5]:
                dur_min = round(int(item.get("actual_duration_sec") or 0) / 60.0, 1)
                badge = _status_badge_html(item.get("status", "in_progress"))
                st.markdown(
                    f"""
                    <div class="ds-card" style="padding:12px 16px;margin-bottom:8px;">
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;">
                            <div style="font-weight:600;color:#F1F5F9;font-size:0.90rem;">{html.escape(item.get('task_name', '')[:64])}</div>
                            <div>{badge}</div>
                        </div>
                        <div class="ds-muted" style="margin-top:4px;font-size:0.78rem;">
                            {item.get('completed_steps', 0)}/{item.get('total_steps', 0)} steps · {dur_min} min · {html.escape(item.get('detected_blocker', 'Unknown or other'))} · {_format_timestamp(item.get('start_time'))}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with right:
        st.markdown('<div class="ds-card-title">Core Execution Workflow</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="ds-card" style="padding:14px 16px;">
                <div style="font-weight:700;color:#A5B4FC;font-size:0.84rem;">01 · Task Analysis & Blocker Engine</div>
                <div class="ds-muted" style="margin-top:3px;">Identify why you are stuck across 8 procrastination categories and get one tiny starting step.</div>
            </div>
            <div class="ds-card" style="padding:14px 16px;">
                <div style="font-weight:700;color:#6EE7B7;font-size:0.84rem;">02 · AI Action Execution Center</div>
                <div class="ds-muted" style="margin-top:3px;">Draft interview questions, project READMEs, or study plans — review and approve before saving.</div>
            </div>
            <div class="ds-card" style="padding:14px 16px;">
                <div style="font-weight:700;color:#FCD34D;font-size:0.84rem;">03 · 15-Minute Focus Sprint + Coach</div>
                <div class="ds-muted" style="margin-top:3px;">Run a real countdown timer, check off steps, and message your live context-aware accountability coach.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Quick nav buttons
        if st.button("Open AI Action Center →", use_container_width=True, key="ov_btn_actions"):
            navigate_to("AI Action Center")
            st.rerun()
        if st.button("View Productivity Insights →", use_container_width=True, key="ov_btn_insights"):
            navigate_to("Productivity Insights")
            st.rerun()

        # Productivity summary box
        summary_msg = (
            f"You have completed {stats['completed_sprints']} of {stats['total_sprints']} recorded sprints "
            f"({stats['completion_rate']:.0f}% completion rate) and checked off {stats['completed_steps']} action steps."
            if stats["total_sprints"] > 0
            else "Complete at least 3 sprints to unlock data-grounded productivity insights and trends."
        )
        st.markdown(
            f"""
            <div class="ds-card" style="margin-top:10px;background:rgba(15,23,42,0.7);">
                <div class="ds-card-title">Productivity Summary</div>
                <div class="ds-card-body ds-muted">{html.escape(summary_msg)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Page 2: Task Analysis & Procrastination Detection (Features 1 & 2)
# ─────────────────────────────────────────────────────────────────────────────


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


def render_task_analysis() -> None:
    _page_header(
        "Task Analysis & Procrastination Engine",
        "Turn a vague or overwhelming task into a clear blocker diagnosis, practical intervention, and concrete first action.",
    )
    _render_missing_key_banner()

    tab_full, tab_blocker, tab_recent = st.tabs(
        ["Full Task Analysis", "Quick Blocker Check", "Recent Analyses"]
    )

    with tab_full:
        st.markdown('<div class="ds-muted" style="margin-bottom:6px;">Try an example:</div>', unsafe_allow_html=True)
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

        col_btn, col_info = st.columns([1, 2])
        with col_btn:
            analyze_clicked = st.button("Analyze Task with Sarvam AI", type="primary", use_container_width=True, key="ta_analyze_btn")
        with col_info:
            st.markdown(
                '<div class="ds-muted" style="padding-top:8px;">Uses 1 credit-efficient Sarvam call for both task breakdown &amp; blocker detection.</div>',
                unsafe_allow_html=True,
            )

        if analyze_clicked:
            st.session_state["task_input_draft"] = task_text
            st.session_state["task_context_draft"] = extra_context
            analyzer = TaskAnalyzerService()
            with st.spinner("Analyzing task structure and likely procrastination blocker…"):
                try:
                    result, analysis_id = analyzer.analyze_task(task_text, extra_context=extra_context, save_to_db=True)
                    payload = result.model_dump()
                    payload["raw_task"] = task_text.strip()
                    payload["analysis_id"] = analysis_id
                    st.session_state["last_analysis"] = payload
                    st.success("Task analyzed and saved to your local workspace.")
                except (ValueError, SarvamServiceError) as exc:
                    st.error(str(exc))

        last = st.session_state.get("last_analysis")
        if last:
            st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
            _render_analysis_result_card(last)

            suggested = last.get("suggested_action_tool", "none")
            if suggested == "none":
                suggested = recommend_action_for_task(last.get("raw_task", ""))

            act_c1, act_c2 = st.columns(2)
            with act_c1:
                if st.button("Convert to 15-Min Focus Sprint →", type="primary", use_container_width=True, key="ta_send_sprint"):
                    st.session_state["sprint_prefill_task"] = last.get("raw_task") or last.get("task_summary", "")
                    st.session_state["sprint_prefill_blocker"] = last.get("detected_blocker", "Unknown or other")
                    st.session_state["sprint_prefill_hint"] = last.get("first_action", "")
                    st.session_state["sprint_prefill_analysis_id"] = last.get("analysis_id")
                    navigate_to("Focus Sprint")
                    st.rerun()
            with act_c2:
                tool_label = ACTION_REGISTRY[suggested].display_name if suggested in ACTION_REGISTRY else "Open AI Action Center"
                if st.button(f"Draft Deliverable: {tool_label} →", use_container_width=True, key="ta_send_action"):
                    if suggested in ACTION_REGISTRY:
                        st.session_state["action_prefill_tool"] = suggested
                    st.session_state["action_prefill_topic"] = last.get("raw_task") or last.get("task_summary", "")
                    navigate_to("AI Action Center")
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
                    if st.button("Load into Focus Sprint", key=f"ta_load_{r['id']}"):
                        st.session_state["sprint_prefill_task"] = r["raw_task"]
                        st.session_state["sprint_prefill_blocker"] = r["detected_blocker"]
                        st.session_state["sprint_prefill_hint"] = r["first_action"]
                        st.session_state["sprint_prefill_analysis_id"] = r["id"]
                        navigate_to("Focus Sprint")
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
    st.markdown(
        """
        <div class="ds-card" style="padding:14px 16px;">
            <div class="ds-card-title">Multi-Step Execution Agent (Plan → Approve → Execute → Verify)</div>
            <div class="ds-muted">
                Describe an unfinished goal. DoneSprint selects registered tools, models step dependencies,
                waits for your explicit approval before saving anything, runs steps in order, and verifies every output.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    goal_input = st.text_area(
        "What unfinished goal should DoneSprint plan and execute?",
        value=st.session_state.get("action_prefill_topic", ""),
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
        with st.spinner("Planning validated multi-step execution with Sarvam AI…"):
            try:
                plan = orchestrator.create_plan(goal_input, extra_context=goal_ctx)
                st.session_state["agent_plan"] = plan.model_dump()
                st.success(f"Created validated {len(plan.steps)}-step plan awaiting your approval.")
            except (OrchestrationError, SarvamServiceError) as exc:
                st.error(str(exc))

    raw_plan = st.session_state.get("agent_plan")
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

    for step in plan.steps:
        badge = _step_status_badge_html(step.status)
        deps_txt = ", ".join(step.depends_on) if step.depends_on else "None"
        st.markdown(
            f"""
            <div class="ds-card" style="padding:14px 16px;margin-bottom:8px;">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                    <div style="font-weight:700;color:#F1F5F9;">{html.escape(step.step_id)} · {html.escape(step.title)}</div>
                    <div>{badge}</div>
                </div>
                <div class="ds-muted" style="margin-top:5px;font-size:0.81rem;">
                    Tool: <code>{html.escape(step.tool_name)}</code> · Depends on: <code>{html.escape(deps_txt)}</code>
                    · Side effect: <strong>file save (approval required)</strong>
                </div>
                <div class="ds-card-body" style="margin-top:6px;font-size:0.85rem;">{html.escape(step.rationale)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander(f"Inspect arguments & verification for {step.step_id}"):
            st.json(step.arguments)
            if step.verification:
                st.write(f"**Verification:** {step.verification.summary}")
                for chk in step.verification.checks:
                    mark = "✅" if chk.passed else "❌"
                    st.caption(f"{mark} `{chk.name}` — {chk.detail}")
            if step.error:
                st.error(step.error)
            if step.filename and step.saved_path:
                st.caption(f"Saved file: `generated/{step.filename}`")

        if step.status == "proposed":
            sc1, sc2, _ = st.columns([1, 1, 2])
            if sc1.button(f"Approve {step.step_id}", key=f"ag_app_{step.step_id}", use_container_width=True):
                plan = orchestrator.approve_step(plan, step.step_id)
                st.session_state["agent_plan"] = plan.model_dump()
                st.rerun()
            if sc2.button(f"Reject {step.step_id}", key=f"ag_rej_{step.step_id}", use_container_width=True):
                plan = orchestrator.reject_step(plan, step.step_id)
                st.session_state["agent_plan"] = plan.model_dump()
                st.rerun()
        elif step.status in ("failed", "skipped"):
            rc1, _ = st.columns([1.2, 2.8])
            if rc1.button(f"↻ Retry {step.step_id}", key=f"ag_retry_{step.step_id}", use_container_width=True):
                plan = orchestrator.retry_step(plan, step.step_id)
                st.session_state["agent_plan"] = plan.model_dump()
                st.rerun()

    incomplete = orchestrator.summarize_incomplete_steps(plan)
    if incomplete and plan.status in ("partial", "failed"):
        lines_txt = "\n".join(f"- **`{i['step_id']}`** ({i['status']}): {i['reason']}" for i in incomplete)
        st.warning(f"**Incomplete steps reported honestly ({len(incomplete)}):**\n{lines_txt}")

    has_proposed = any(s.status == "proposed" for s in plan.steps)
    has_approved = any(s.status == "approved" for s in plan.steps)
    ac1, ac2, ac3 = st.columns(3)
    with ac1:
        if has_proposed:
            if st.button("Approve All Proposed", use_container_width=True, key="agent_approve_all"):
                plan = orchestrator.approve_all_proposed(plan)
                st.session_state["agent_plan"] = plan.model_dump()
                st.rerun()
    with ac2:
        if has_approved:
            if st.button("▶ Execute & Verify", type="primary", use_container_width=True, key="agent_exec_btn"):
                with st.spinner("Executing approved steps sequentially and verifying outputs…"):
                    updated = orchestrator.execute_approved_steps(plan)
                    st.session_state["agent_plan"] = updated.model_dump()
                st.rerun()
    with ac3:
        if has_proposed or has_approved:
            if st.button("Cancel Pending Steps", use_container_width=True, key="agent_cancel_btn"):
                plan = orchestrator.cancel_plan(plan)
                st.session_state["agent_plan"] = plan.model_dump()
                st.info("Cancelled all pending steps; verified outputs remain intact.")
                st.rerun()


def _render_agent_history_section(history: HistoryService) -> None:
    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="ds-card-title">Previous Agent Executions, Approvals &amp; Logs</div>', unsafe_allow_html=True)
    saved_plans = history.list_agent_plans(limit=15)
    if not saved_plans:
        st.caption("No persisted multi-step agent plans yet. Create a plan above and it will be saved automatically in SQLite.")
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
                if st.button("Load Plan into Workspace", key=f"ag_hist_load_{row['plan_id']}", use_container_width=True):
                    st.session_state["agent_plan"] = {
                        "plan_id": detail["plan_id"],
                        "goal": detail["goal"],
                        "summary": detail["summary"],
                        "steps": detail["steps"],
                        "execution_order": detail["execution_order"],
                        "status": detail["status"],
                        "created_at": detail["created_at"],
                    }
                    st.rerun()
            with bc2:
                if st.button("Delete Plan Record", key=f"ag_hist_del_{row['plan_id']}", use_container_width=True):
                    history.delete_agent_plan(row["plan_id"])
                    if (st.session_state.get("agent_plan") or {}).get("plan_id") == row["plan_id"]:
                        st.session_state["agent_plan"] = None
                    st.success("Deleted persisted agent plan record.")
                    st.rerun()


def render_action_center() -> None:
    _page_header(
        "AI Action Center",
        "Run validated multi-step agent plans or draft single deliverables. Nothing executes or saves until you approve.",
    )
    _render_missing_key_banner()

    engine = ActionEngineService()
    tools = engine.list_tools()
    tool_names = [t.name for t in tools]

    tab_agent, tab_create, tab_saved = st.tabs(
        ["Multi-Step Agent Plan", "Draft New Deliverable", "Saved Deliverables"]
    )

    with tab_agent:
        _render_agent_plan_tab(engine)
        _render_agent_history_section(HistoryService())

    with tab_create:
        # Tool selector cards
        tcols = st.columns(len(tools))
        for idx, tool in enumerate(tools):
            selected = st.session_state.get("action_prefill_tool") == tool.name
            border = "#6366F1" if selected else "rgba(148,163,184,0.16)"
            bg = "rgba(99,102,241,0.14)" if selected else "rgba(17,24,39,0.85)"
            with tcols[idx]:
                st.markdown(
                    f"""
                    <div class="ds-card" style="border-color:{border};background:{bg};padding:14px 16px;min-height:112px;">
                        <div style="font-weight:700;color:#F8FAFC;font-size:0.92rem;">{html.escape(tool.display_name)}</div>
                        <div class="ds-muted" style="font-size:0.80rem;margin-top:5px;">{html.escape(tool.description)}</div>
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
            "Select controlled AI action",
            options=tool_names,
            index=default_idx,
            format_func=lambda k: ACTION_REGISTRY[k].display_name,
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

            submitted = st.form_submit_button("Generate Proposal for Review", type="primary", use_container_width=True)

        if submitted:
            with st.spinner("Validating schema and drafting proposal with Sarvam AI…"):
                try:
                    proposal = engine.propose_action(chosen_tool, raw_inputs)
                    st.session_state["pending_proposal"] = proposal.model_dump()
                    st.session_state["last_approved_action"] = None
                    st.success("Proposal generated! Review it below and explicitly approve to save.")
                except (ActionEngineError, SarvamServiceError) as exc:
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
                        Awaiting Your Explicit Approval — Not Saved Yet
                    </div>
                    <div style="font-size:1.15rem;font-weight:700;color:#F8FAFC;margin:4px 0;">{html.escape(proposal.title)}</div>
                    <div class="ds-muted">{html.escape(proposal.explanation)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            custom_fname = st.text_input("Output filename (saved inside generated/)", value=proposal.filename, key="ac_review_fname")
            pv_tab, ed_tab = st.tabs(["Preview Markdown", "Edit Before Saving"])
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
                "I have reviewed this generated deliverable and approve saving it locally.",
                key=f"ac_confirm_chk_{proposal.proposal_id}",
            )
            ab1, ab2 = st.columns([1.4, 1])
            with ab1:
                if st.button(
                    "Approve & Save Deliverable",
                    type="primary",
                    disabled=not confirm_check,
                    use_container_width=True,
                    key="ac_approve_btn",
                ):
                    try:
                        saved = engine.approve_and_save(
                            proposal,
                            user_approved=True,
                            edited_markdown=edited_md,
                            custom_filename=custom_fname,
                        )
                        st.session_state["last_approved_action"] = saved.model_dump()
                        st.session_state["pending_proposal"] = None
                        st.success(f"Approved and saved to `generated/{saved.filename}`.")
                        st.rerun()
                    except ActionEngineError as exc:
                        st.error(str(exc))
            with ab2:
                if st.button("Cancel & Discard Proposal", use_container_width=True, key="ac_cancel_btn"):
                    st.session_state["pending_proposal"] = None
                    st.info("Proposal discarded. Nothing was written to disk.")
                    st.rerun()

        last_saved = st.session_state.get("last_approved_action")
        if last_saved:
            st.success(f"Approved and saved locally to `generated/{last_saved['filename']}`.")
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
            st.info("No approved deliverables yet. Draft and approve an action in the first tab.")
        else:
            for row in saved_rows:
                tool_disp = ACTION_REGISTRY.get(row["action_type"], None)
                label_type = tool_disp.display_name if tool_disp else row["action_type"]
                with st.expander(f"{row['filename']} · {row['title']} ({_format_timestamp(row['approved_at'])})"):
                    st.caption(f"Tool: {label_type} · Local path: `generated/{row['filename']}`")
                    st.markdown(row["content_markdown"])
                    d1, d2 = st.columns([2, 1])
                    with d1:
                        st.download_button(
                            label=f"Download {row['filename']}",
                            data=row["content_markdown"].encode("utf-8"),
                            file_name=row["filename"],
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
        "15-Minute Focus Sprint",
        "Focused execution with a deterministic local timer, interactive checklist, and live accountability coach.",
    )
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
    _page_header(
        "Sprint History & Progress Tracking",
        "Persistent SQLite record of every focus sprint, reflection, checklist step, and coach exchange.",
    )
    history = HistoryService()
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


# ─────────────────────────────────────────────────────────────────────────────
# Page 6: Productivity Insights (Feature 7)
# ─────────────────────────────────────────────────────────────────────────────


def render_productivity_insights() -> None:
    _page_header(
        "Personalized Productivity Insights",
        "Patterns computed strictly from your real SQLite history — zero fabricated numbers or unsupported diagnoses.",
    )
    insights_svc = InsightsService()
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
        if st.button("Start a Focus Sprint →", type="primary", key="ins_go_sprint"):
            navigate_to("Focus Sprint")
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

        sb1, sb2 = st.columns(2)
        with sb1:
            if st.button("Save Preferences", type="primary", use_container_width=True, key="set_save_btn"):
                db.set_setting("sarvam_model", selected_model)
                db.set_setting("default_sprint_minutes", str(default_dur))
                st.session_state["default_sprint_minutes"] = int(default_dur)
                st.success(f"Saved model '{selected_model}' and default sprint duration ({default_dur} min).")
        with sb2:
            if st.button("Test Connection", use_container_width=True, key="set_ping_btn"):
                with st.spinner("Testing Sarvam API…"):
                    ok, msg = ai_client.test_connection()
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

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
                        <div class="ds-muted" style="font-size:0.70rem;">est. ₹{usage.get('estimated_cost_inr', 0.0):.4f}</div>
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

        st.markdown(
            f"""
            <div class="ds-card" style="margin-top:10px;">
                <div class="ds-card-title">Local Storage</div>
                <div class="ds-muted">SQLite DB path: <code>{html.escape(str(db.db_path))}</code></div>
                <div class="ds-muted" style="margin-top:4px;">Approved deliverables directory: <code>generated/</code></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

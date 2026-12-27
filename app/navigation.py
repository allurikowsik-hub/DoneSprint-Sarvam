"""Sidebar workflow navigation, stage locks, branding, live sprint badge, and API status."""

from __future__ import annotations

import html
import streamlit as st

try:
    from app.state import apply_pending_navigation, navigate_to, sign_out_session
except ImportError:
    import importlib
    import app.state as _stale_app_state

    importlib.reload(_stale_app_state)
    from app.state import apply_pending_navigation, navigate_to, sign_out_session

from services.auth_service import SupabaseAuthService
from services.focus_sprint import compute_remaining_seconds, format_mm_ss
from services.sarvam_client import get_sarvam_client
from services.workflow_manager import STAGE_BY_KEY, WorkflowManager

NAV_LABELS: dict[str, str] = {
    "Overview": "1. Task Intake",
    "Task Analysis": "2. Task Analysis",
    "AI Action Center": "3. AI Action Center",
    "Focus Sprint": "6. Focus Sprint",
    "Sprint History": "7. History",
    "Productivity Insights": "◈  Productivity Insights",
    "Settings": "⚙  Settings",
}


def render_sidebar() -> str:
    """Render workflow-enforced sidebar and return the validated active page key."""
    apply_pending_navigation()
    wf = WorkflowManager()
    stage_infos = wf.get_stage_statuses()
    active_task = wf.get_active_task(reconcile=True)

    current_page = st.session_state.get("current_page", "Overview")
    current_subtab = st.session_state.get("action_center_subtab", "plan")

    with st.sidebar:
        st.markdown(
            """
            <div class="ds-brand">
                <div class="ds-logo-mark">DS</div>
                <div>
                    <div class="ds-brand-title">DoneSprint</div>
                    <div class="ds-brand-tagline">Stop planning. Start finishing.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Current workflow stage pill
        cur_stage_key = active_task.current_stage if active_task else "task_intake"
        cur_meta = STAGE_BY_KEY.get(cur_stage_key, {"label": "1. Task Intake", "step_num": 1})
        task_badge_line = (
            html.escape((active_task.task_text or "")[:34])
            if active_task and active_task.task_submitted
            else "No active task yet"
        )
        done_pill = " · COMPLETED" if (active_task and active_task.workflow_completed) else ""
        st.markdown(
            f"""
            <div class="ds-sidebar-footer" style="margin-bottom:10px;border-color:rgba(99,102,241,0.35);">
                <div class="ds-status-row">
                    <span class="ds-dot" style="background:{'#10B981' if (active_task and active_task.workflow_completed) else '#6366F1'};"></span>
                    <span class="ds-status-text" style="font-size:0.78rem;">Current Stage{done_pill}</span>
                </div>
                <div style="font-weight:700;color:#F8FAFC;font-size:0.86rem;margin-top:2px;">
                    {html.escape(cur_meta['label'])}
                </div>
                <div class="ds-status-sub" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
                    {task_badge_line}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Active Sprint live indicator badge (only clickable when Focus Sprint is unlocked)
        active = st.session_state.get("active_sprint")
        sprint_nav = wf.validate_navigation("focus_sprint")
        if active and not active.get("finalized"):
            rem = compute_remaining_seconds(active)
            status = active.get("timer_status", "idle")
            dot_color = "#10B981" if status == "running" else "#F59E0B"
            label_state = "RUNNING" if status == "running" else ("PAUSED" if status == "paused" else "READY")
            safe_task = html.escape((active.get("task_name") or "Active Sprint")[:32])
            st.markdown(
                f"""
                <div class="ds-active-pill">
                    <div class="ds-active-pill-top">
                        <span class="ds-dot" style="background:{dot_color};"></span>
                        <span>ACTIVE SPRINT · {label_state}</span>
                        <span class="ds-pill-time">{format_mm_ss(rem)}</span>
                    </div>
                    <div class="ds-active-pill-task">{safe_task}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                "Jump to Active Sprint →",
                key="sb_jump_sprint",
                disabled=not sprint_nav.allowed,
                help=None if sprint_nav.allowed else sprint_nav.reason,
                use_container_width=True,
            ):
                navigate_to("focus_sprint")
                st.rerun()

        st.markdown('<div class="ds-nav-section-label">WORKFLOW STAGES</div>', unsafe_allow_html=True)

        first_lock_reason = ""
        for s_info in stage_infos:
            if not s_info.unlocked and not first_lock_reason:
                first_lock_reason = s_info.lock_reason

            if s_info.status == "locked":
                prefix = "🔒"
            elif s_info.status == "completed":
                prefix = "✓"
            elif s_info.status == "current":
                prefix = "●"
            else:
                prefix = "○"

            is_viewing = current_page == s_info.page and (
                s_info.subtab is None or current_subtab == s_info.subtab
            )
            btn_label = f"{prefix}  {s_info.label}"
            if st.button(
                btn_label,
                key=f"sb_wf_{s_info.stage}",
                type="primary" if is_viewing else "secondary",
                disabled=not s_info.unlocked,
                help=s_info.lock_reason if not s_info.unlocked else "Unlocked — click to open",
                use_container_width=True,
            ):
                dec = navigate_to(s_info.stage)
                if not dec.allowed:
                    st.warning(dec.reason)
                st.rerun()

        if first_lock_reason:
            st.caption(f"🔒 Next step required: {first_lock_reason}")

        st.markdown('<div class="ds-nav-section-label" style="margin-top:10px;">INSIGHTS &amp; SETTINGS</div>', unsafe_allow_html=True)
        for util_page, util_lbl in (
            ("Productivity Insights", "◈  Productivity Insights"),
            ("Settings", "⚙  Settings"),
        ):
            if st.button(
                util_lbl,
                key=f"sb_util_{util_page}",
                type="primary" if current_page == util_page else "secondary",
                use_container_width=True,
            ):
                navigate_to(util_page)
                st.rerun()

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

        # Footer API status indicator (never exposes key value!)
        ai_client = get_sarvam_client()
        configured = ai_client.is_configured()
        model_name = html.escape(ai_client.get_model())
        status_color = "#10B981" if configured else "#F59E0B"
        status_text = "Sarvam AI Ready" if configured else "API Key Needed"
        sub_text = model_name if configured else "Add SARVAM_API_KEY in .env"

        st.markdown(
            f"""
            <div class="ds-sidebar-footer">
                <div class="ds-status-row">
                    <span class="ds-dot" style="background:{status_color};"></span>
                    <span class="ds-status-text">{status_text}</span>
                </div>
                <div class="ds-status-sub">{sub_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        auth_raw = st.session_state.get("auth_session") or {}
        user_email = html.escape(str(auth_raw.get("email") or auth_raw.get("user_id") or "Signed in"))
        provider_label = "Local Dev" if auth_raw.get("provider") == "local_dev" else "Supabase Cloud"
        st.markdown(
            f"""
            <div class="ds-sidebar-footer" style="margin-top:8px;">
                <div class="ds-status-text" style="font-size:0.78rem;overflow:hidden;text-overflow:ellipsis;">
                    {user_email}
                </div>
                <div class="ds-status-sub">{provider_label} · Private workspace</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Sign Out", key="sb_sign_out_btn", use_container_width=True):
            token = str(auth_raw.get("access_token") or "")
            if token and auth_raw.get("provider") == "supabase":
                SupabaseAuthService().sign_out(token)
            sign_out_session()
            st.rerun()

    return str(st.session_state.get("current_page", "Overview"))

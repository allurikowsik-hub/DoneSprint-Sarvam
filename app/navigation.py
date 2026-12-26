"""Sidebar navigation, branding, live sprint indicator, and API status pill."""

from __future__ import annotations

import html
import streamlit as st

try:
    from app.state import NAV_PAGES, apply_pending_navigation, navigate_to, sign_out_session
except ImportError:
    import importlib
    import app.state as _stale_app_state

    importlib.reload(_stale_app_state)
    from app.state import NAV_PAGES, apply_pending_navigation, navigate_to, sign_out_session
from services.auth_service import SupabaseAuthService
from services.focus_sprint import compute_remaining_seconds, format_mm_ss
from services.sarvam_client import get_sarvam_client

NAV_LABELS: dict[str, str] = {
    "Overview": "⌂  Overview",
    "Task Analysis": "◎  Task Analysis",
    "AI Action Center": "⚡  AI Action Center",
    "Focus Sprint": "◷  Focus Sprint",
    "Sprint History": "▤  Sprint History",
    "Productivity Insights": "◈  Productivity Insights",
    "Settings": "⚙  Settings",
}


def render_sidebar() -> str:
    """Render the polished dark SaaS sidebar and return the active page key."""
    apply_pending_navigation()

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

        # Active Sprint live indicator badge
        active = st.session_state.get("active_sprint")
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
            if st.button("Jump to Active Sprint →", key="sb_jump_sprint", use_container_width=True):
                navigate_to("Focus Sprint")
                st.rerun()

        st.markdown('<div class="ds-nav-section-label">WORKSPACE</div>', unsafe_allow_html=True)

        current_index = (
            NAV_PAGES.index(st.session_state["current_page"])
            if st.session_state["current_page"] in NAV_PAGES
            else 0
        )
        selected = st.radio(
            "Navigation",
            options=NAV_PAGES,
            index=current_index,
            format_func=lambda k: NAV_LABELS.get(k, k),
            key="sidebar_nav_radio",
            label_visibility="collapsed",
        )
        st.session_state["current_page"] = selected

        st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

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

    return selected

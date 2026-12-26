"""Phase 2: Authentication gate UI & token refresh handling for DoneSprint."""

from __future__ import annotations

import html
import os
import time
from typing import Optional

import streamlit as st

try:
    from app.state import set_authenticated_session, sign_out_session
except ImportError:
    import importlib
    import app.state as _stale_app_state

    importlib.reload(_stale_app_state)
    from app.state import set_authenticated_session, sign_out_session

from services.auth_service import AuthError, AuthSession, SupabaseAuthService


def ensure_authenticated_session() -> Optional[AuthSession]:
    """Validate and silently refresh active session token if needed. Returns None when unauthenticated."""
    raw = st.session_state.get("auth_session")
    if not isinstance(raw, dict) or not raw.get("user_id"):
        return None
    try:
        session = AuthSession.model_validate(raw)
    except Exception:
        sign_out_session()
        return None

    # Refresh Supabase JWT automatically when within 90s of expiration
    if session.provider == "supabase" and session.expires_at:
        try:
            now_epoch = int(time.time())
            if now_epoch >= int(session.expires_at) - 90:
                if session.refresh_token:
                    refreshed = SupabaseAuthService().refresh_session(session.refresh_token)
                    set_authenticated_session(refreshed)
                    return refreshed
                sign_out_session()
                st.session_state["auth_notice"] = "Your session expired. Please sign in again."
                return None
        except AuthError as exc:
            sign_out_session()
            st.session_state["auth_notice"] = f"Session expired: {exc}"
            return None

    return session


def render_auth_gate() -> None:
    """Render the fail-closed DoneSprint sign-in/signup workspace before exposing private data."""
    auth = SupabaseAuthService()
    st.markdown(
        """
        <div style="max-width:560px;margin:28px auto 12px auto;">
            <div style="display:flex;align-items:center;gap:12px;margin-bottom:10px;">
                <div class="ds-logo-mark">DS</div>
                <div>
                    <div class="ds-brand-title" style="font-size:1.35rem;">DoneSprint</div>
                    <div class="ds-brand-tagline">Stop planning. Start finishing.</div>
                </div>
            </div>
            <h2 style="margin:8px 0 4px 0;">Sign in to your private execution workspace</h2>
            <p class="ds-muted" style="margin-bottom:14px;">
                Your tasks, focus sprints, generated deliverables, documents, and semantic memory
                are strictly isolated to your account.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, center, _ = st.columns([1, 2.2, 1])
    with center:
        notice = st.session_state.get("auth_notice")
        if notice:
            st.info(str(notice))

        if auth.is_configured():
            tab_in, tab_up, tab_reset = st.tabs(["Sign In", "Create Account", "Reset Password"])

            with tab_in:
                with st.form("ds_signin_form", clear_on_submit=False):
                    email = st.text_input("Email address", placeholder="you@example.com", key="auth_in_email")
                    password = st.text_input("Password", type="password", key="auth_in_pw")
                    submitted = st.form_submit_button("Sign In →", type="primary", use_container_width=True)
                if submitted:
                    try:
                        session = auth.sign_in(email, password)
                        set_authenticated_session(session)
                        st.rerun()
                    except AuthError as exc:
                        st.error(str(exc))

            with tab_up:
                with st.form("ds_signup_form", clear_on_submit=False):
                    up_email = st.text_input("Email address", placeholder="you@example.com", key="auth_up_email")
                    up_pw = st.text_input(
                        "Password (min 6 characters)",
                        type="password",
                        key="auth_up_pw",
                    )
                    up_pw2 = st.text_input("Confirm password", type="password", key="auth_up_pw2")
                    up_submit = st.form_submit_button("Create Private Account", type="primary", use_container_width=True)
                if up_submit:
                    if up_pw != up_pw2:
                        st.error("Passwords do not match.")
                    else:
                        try:
                            session, msg = auth.sign_up(up_email, up_pw)
                            if session is not None:
                                set_authenticated_session(session)
                                st.rerun()
                            else:
                                st.session_state["auth_notice"] = msg
                                st.success(msg)
                        except AuthError as exc:
                            st.error(str(exc))

            with tab_reset:
                with st.form("ds_reset_form"):
                    reset_email = st.text_input("Account email", placeholder="you@example.com", key="auth_rst_email")
                    rst_submit = st.form_submit_button("Send Password Reset Link", use_container_width=True)
                if rst_submit:
                    try:
                        msg = auth.send_password_reset(reset_email)
                        st.success(msg)
                    except AuthError as exc:
                        st.error(str(exc))
        else:
            st.error(
                "Authentication is not configured (`SUPABASE_URL` and `SUPABASE_PUBLISHABLE_KEY` are missing). "
                "Private workspaces remain locked until Supabase Auth is configured."
            )

        # Explicit opt-in local-dev escape hatch ONLY when explicitly enabled in environment
        if os.getenv("DONESPRINT_ALLOW_LOCAL_DEV", "").strip().lower() == "true":
            with st.expander("Local Offline Dev Mode (DONESPRINT_ALLOW_LOCAL_DEV=true)"):
                st.caption(
                    "For offline local development only. Stores scoped rows in local SQLite under the chosen dev ID."
                )
                dev_id = st.text_input("Local dev user ID", value="local-dev-user", key="auth_dev_uid")
                if st.button("Continue as Local Dev User", key="auth_dev_btn", use_container_width=True):
                    clean_id = (dev_id or "").strip()
                    if not clean_id:
                        st.error("Provide a non-empty local dev ID.")
                    else:
                        session = AuthSession(
                            user_id=clean_id,
                            email=f"{clean_id}@local.dev",
                            provider="local_dev",
                        )
                        set_authenticated_session(session)
                        st.rerun()
        elif not auth.is_configured():
            safe_hint = html.escape("SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY")
            st.caption(f"Add `{safe_hint}` in `.env` or Streamlit Cloud Secrets and reload.")

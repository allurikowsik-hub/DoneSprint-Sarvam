"""Phase 2: Supabase Auth Service & Request/Session User Identity Resolution.

Uses Supabase GoTrue REST API (`/auth/v1/*`) via `httpx` with ONLY the public
`SUPABASE_URL` and `SUPABASE_PUBLISHABLE_KEY` (never exposes `service_role`).
"""

from __future__ import annotations

import os
import re
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Literal, Optional

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
LEGACY_UNASSIGNED_USER = "__legacy_unassigned__"

_active_user_id_var: ContextVar[Optional[str]] = ContextVar("donesprint_user_id", default=None)
_active_token_var: ContextVar[Optional[str]] = ContextVar("donesprint_access_token", default=None)


class AuthError(Exception):
    """Raised on authentication, signup, token refresh, or missing-identity errors."""


class AuthSession(BaseModel):
    """Verified authenticated user session."""

    user_id: str
    email: str
    access_token: str = ""
    refresh_token: str = ""
    expires_at: Optional[int] = None
    provider: Literal["supabase", "local_dev"] = "supabase"


_ENV_LOADED = False


def _ensure_dotenv_loaded() -> None:
    global _ENV_LOADED
    if not _ENV_LOADED:
        load_dotenv(BASE_DIR / ".env", override=False)
        _ENV_LOADED = True


def _read_st_secret(name: str) -> str:
    try:
        import streamlit as st

        if hasattr(st, "secrets") and name in st.secrets:
            val = st.secrets[name]
            return str(val).strip() if val is not None else ""
    except Exception:
        pass
    return ""


def resolve_supabase_config() -> tuple[str, str]:
    """Return `(supabase_url, publishable_key)` without ever checking service_role keys."""
    _ensure_dotenv_loaded()
    url = os.getenv("SUPABASE_URL", "").strip()
    if not url:
        url = _read_st_secret("SUPABASE_URL")
    url = url.rstrip("/")

    key = os.getenv("SUPABASE_PUBLISHABLE_KEY", "").strip()
    if not key:
        key = _read_st_secret("SUPABASE_PUBLISHABLE_KEY")
    if not key:
        key = os.getenv("SUPABASE_ANON_KEY", "").strip()
    if not key:
        key = _read_st_secret("SUPABASE_ANON_KEY")
    return url, key


def safe_user_dir_segment(user_id: str) -> str:
    """Convert any user_id into a strictly single-segment filesystem folder name."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (user_id or "").strip()).strip("._-")
    if not cleaned or cleaned in {".", ".."} or cleaned == LEGACY_UNASSIGNED_USER:
        raise PermissionError("A valid authenticated user identity is required for user file storage.")
    return cleaned[:80]


def set_active_auth_context(user_id: Optional[str], access_token: Optional[str] = None) -> None:
    """Set ContextVar user scope for headless/non-Streamlit code paths."""
    _active_user_id_var.set((user_id or "").strip() or None)
    _active_token_var.set((access_token or "").strip() or None)


def clear_active_auth_context() -> None:
    _active_user_id_var.set(None)
    _active_token_var.set(None)


def get_streamlit_auth_session() -> Optional[AuthSession]:
    """Read current authenticated session from Streamlit session_state if inside Streamlit."""
    try:
        import streamlit as st
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        if get_script_run_ctx() is None:
            return None
        raw = st.session_state.get("auth_session")
        if isinstance(raw, dict) and raw.get("user_id"):
            return AuthSession.model_validate(raw)
    except Exception:
        return None
    return None


def get_active_auth_identity() -> tuple[Optional[str], Optional[str]]:
    """Return `(user_id, access_token)` from active Streamlit session first, then ContextVar."""
    st_sess = get_streamlit_auth_session()
    if st_sess is not None:
        return st_sess.user_id, (st_sess.access_token or None)
    return _active_user_id_var.get(), _active_token_var.get()


class SupabaseAuthService:
    """Stateless GoTrue HTTP auth client (email/password signup, login, refresh, logout)."""

    def __init__(
        self,
        supabase_url: Optional[str] = None,
        publishable_key: Optional[str] = None,
        timeout: float = 15.0,
    ) -> None:
        cfg_url, cfg_key = resolve_supabase_config()
        self.url = (supabase_url if supabase_url is not None else cfg_url).rstrip("/")
        self.publishable_key = publishable_key if publishable_key is not None else cfg_key
        self.timeout = timeout

    def is_configured(self) -> bool:
        return bool(self.url and self.publishable_key and "supabase" in self.url.lower())

    def _headers(self, access_token: Optional[str] = None) -> dict[str, str]:
        hdrs = {
            "apikey": self.publishable_key,
            "Content-Type": "application/json",
        }
        if access_token:
            hdrs["Authorization"] = f"Bearer {access_token}"
        return hdrs

    @staticmethod
    def _extract_error(resp: httpx.Response, fallback: str) -> str:
        try:
            body = resp.json()
            if isinstance(body, dict):
                msg = body.get("error_description") or body.get("msg") or body.get("message") or body.get("error")
                if msg:
                    return str(msg)[:240]
        except Exception:
            pass
        return f"{fallback} (HTTP {resp.status_code})."

    def _http(self) -> httpx.Client:
        from database.supabase_backend import get_shared_http_client

        return get_shared_http_client()

    def sign_up(self, email: str, password: str) -> tuple[Optional[AuthSession], str]:
        """Register a new user. Returns `(AuthSession, message)` or `(None, confirm_email_msg)`."""
        if not self.is_configured():
            raise AuthError("Supabase Auth is not configured (missing SUPABASE_URL / SUPABASE_PUBLISHABLE_KEY).")
        clean_email = (email or "").strip().lower()
        if "@" not in clean_email or len(password or "") < 6:
            raise AuthError("Enter a valid email address and a password of at least 6 characters.")

        resp = self._http().post(
            f"{self.url}/auth/v1/signup",
            headers=self._headers(),
            json={"email": clean_email, "password": password},
            timeout=self.timeout,
        )
        if resp.status_code >= 400:
            raise AuthError(self._extract_error(resp, "Account signup failed"))

        data: dict[str, Any] = resp.json()
        access_token = str(data.get("access_token") or "").strip()
        user_obj = data.get("user") if isinstance(data.get("user"), dict) else data
        user_id = str((user_obj or {}).get("id") or "").strip()

        if access_token and user_id:
            session = AuthSession(
                user_id=user_id,
                email=str((user_obj or {}).get("email") or clean_email),
                access_token=access_token,
                refresh_token=str(data.get("refresh_token") or ""),
                expires_at=data.get("expires_at"),
                provider="supabase",
            )
            return session, "Account created and signed in!"

        return None, (
            f"Account created for {clean_email}. Check your inbox for the verification email, "
            "confirm your address, and then sign in."
        )

    def sign_in(self, email: str, password: str) -> AuthSession:
        """Sign in with email & password and return a verified AuthSession."""
        if not self.is_configured():
            raise AuthError("Supabase Auth is not configured (missing SUPABASE_URL / SUPABASE_PUBLISHABLE_KEY).")
        clean_email = (email or "").strip().lower()
        if not clean_email or not password:
            raise AuthError("Email and password are required.")

        resp = self._http().post(
            f"{self.url}/auth/v1/token?grant_type=password",
            headers=self._headers(),
            json={"email": clean_email, "password": password},
            timeout=self.timeout,
        )
        if resp.status_code >= 400:
            raise AuthError(self._extract_error(resp, "Sign-in failed"))

        data: dict[str, Any] = resp.json()
        user_obj = data.get("user") or {}
        user_id = str(user_obj.get("id") or "").strip()
        access_token = str(data.get("access_token") or "").strip()
        if not user_id or not access_token:
            raise AuthError("Supabase did not return a valid authenticated user session.")

        return AuthSession(
            user_id=user_id,
            email=str(user_obj.get("email") or clean_email),
            access_token=access_token,
            refresh_token=str(data.get("refresh_token") or ""),
            expires_at=data.get("expires_at"),
            provider="supabase",
        )

    def refresh_session(self, refresh_token: str) -> AuthSession:
        """Refresh an expiring JWT access token."""
        if not self.is_configured() or not refresh_token:
            raise AuthError("Cannot refresh session without a valid refresh token.")
        resp = self._http().post(
            f"{self.url}/auth/v1/token?grant_type=refresh_token",
            headers=self._headers(),
            json={"refresh_token": refresh_token},
            timeout=self.timeout,
        )
        if resp.status_code >= 400:
            raise AuthError(self._extract_error(resp, "Session expired — please sign in again"))
        data = resp.json()
        user_obj = data.get("user") or {}
        return AuthSession(
            user_id=str(user_obj.get("id") or ""),
            email=str(user_obj.get("email") or ""),
            access_token=str(data.get("access_token") or ""),
            refresh_token=str(data.get("refresh_token") or refresh_token),
            expires_at=data.get("expires_at"),
            provider="supabase",
        )

    def get_user(self, access_token: str) -> dict[str, Any]:
        """Verify access_token directly against Supabase `/auth/v1/user`."""
        if not self.is_configured() or not access_token:
            raise AuthError("Authentication token missing.")
        resp = self._http().get(
            f"{self.url}/auth/v1/user",
            headers=self._headers(access_token=access_token),
            timeout=self.timeout,
        )
        if resp.status_code >= 400:
            raise AuthError(self._extract_error(resp, "Session invalid or expired"))
        return dict(resp.json())

    def send_password_reset(self, email: str) -> str:
        """Trigger Supabase password recovery email."""
        if not self.is_configured():
            raise AuthError("Supabase Auth is not configured.")
        clean_email = (email or "").strip().lower()
        if "@" not in clean_email:
            raise AuthError("Enter a valid email address.")
        resp = self._http().post(
            f"{self.url}/auth/v1/recover",
            headers=self._headers(),
            json={"email": clean_email},
            timeout=self.timeout,
        )
        if resp.status_code >= 400:
            raise AuthError(self._extract_error(resp, "Password reset request failed"))
        return f"If an account exists for {clean_email}, a password reset link has been sent."

    def sign_out(self, access_token: str) -> None:
        """Revoke the active Supabase session server-side."""
        if not self.is_configured() or not access_token:
            return
        try:
            self._http().post(
                f"{self.url}/auth/v1/logout",
                headers=self._headers(access_token=access_token),
                timeout=self.timeout,
            )
        except Exception:
            pass

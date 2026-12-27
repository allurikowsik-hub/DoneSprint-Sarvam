"""Single reusable Sarvam AI client service for DoneSprint.

All AI-powered features route through this module. Handles credential checks,
structured JSON parsing, Pydantic validation, error handling, and local API
usage logging (for tracking the hackathon credit budget).
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Optional, Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

from database.db import Database, get_db

BASE_DIR = Path(__file__).resolve().parent.parent
PROMPTS_DIR = BASE_DIR / "prompts"

# Load .env once without overriding externally supplied environment variables.
load_dotenv(BASE_DIR / ".env", override=False)

SUPPORTED_MODELS: list[str] = [
    "sarvam-105b-conversations",
    "sarvam-105b",
]
DEFAULT_MODEL = "sarvam-105b-conversations"

T = TypeVar("T", bound=BaseModel)


class SarvamServiceError(Exception):
    """Base user-safe exception for Sarvam AI failures."""


class SarvamConfigError(SarvamServiceError):
    """Raised when SARVAM_API_KEY is missing or placeholder."""


class SarvamResponseError(SarvamServiceError):
    """Raised when the model returns empty, invalid JSON, or schema-invalid output."""


from functools import lru_cache


@lru_cache(maxsize=32)
def load_prompt(filename: str) -> str:
    """Load and cache a static prompt template text file from the prompts/ directory."""
    path = PROMPTS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {filename}")
    return path.read_text(encoding="utf-8").strip()


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from raw model output, handling fences, <think> tags, and raw newlines."""
    if not raw_text or not raw_text.strip():
        raise SarvamResponseError("Sarvam AI returned an empty response. Please try again.")

    text = raw_text.strip()
    # Strip reasoning blocks if the model emits them before JSON
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()

    def _try_parse(candidate: str) -> Optional[dict[str, Any]]:
        for strict_mode in (True, False):
            try:
                parsed = json.loads(candidate, strict=strict_mode)
                if isinstance(parsed, dict):
                    return parsed
                raise SarvamResponseError("AI response JSON was not an object as expected.")
            except json.JSONDecodeError:
                continue
        return None

    # First try parsing as-is so inner ```json ... ``` blocks inside content_markdown never hijack valid outer JSON
    if text.startswith("{") and text.endswith("}"):
        direct = _try_parse(text)
        if direct is not None:
            return direct

    # Strip outer ```json ... ``` or ``` ... ``` fences using greedy match so inner code blocks stay intact
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    direct = _try_parse(text)
    if direct is not None:
        return direct

    # Fallback: slice from first '{' to last '}'
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        sliced = _try_parse(candidate)
        if sliced is not None:
            return sliced
        try:
            json.loads(candidate, strict=False)
        except json.JSONDecodeError as exc:
            raise SarvamResponseError(
                f"AI returned malformed JSON that could not be parsed ({exc.msg}). Please retry."
            ) from exc

    raise SarvamResponseError("AI response did not contain valid JSON. Please retry.")


def _extract_content_and_usage(response: Any) -> tuple[str, int, int, int]:
    """Safely extract message content and token counts from SDK response objects."""
    choices = getattr(response, "choices", None)
    if not choices:
        raise SarvamResponseError("Sarvam AI returned no choices. Please try again.")

    first = choices[0]
    message = getattr(first, "message", None)
    content = getattr(message, "content", None) if message is not None else None
    if content is None or not str(content).strip():
        raise SarvamResponseError("Sarvam AI returned an empty message. Please try again.")

    usage = getattr(response, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
    total_tokens = int(getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens)) if usage else 0
    return str(content).strip(), prompt_tokens, completion_tokens, total_tokens


class SarvamClientService:
    """Reusable client wrapper around the official sarvamai Python SDK."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        db: Optional[Database] = None,
        timeout: float = 45.0,
        sdk_client: Optional[Any] = None,
    ) -> None:
        self._explicit_api_key = api_key
        self._explicit_model = model
        self._db = db
        self.timeout = timeout
        self._sdk_client = sdk_client

    @property
    def db(self) -> Database:
        return self._db if self._db is not None else get_db()

    @staticmethod
    def _read_st_secret(name: str) -> str:
        """Read a key from Streamlit Cloud secrets when running inside Streamlit."""
        try:
            import streamlit as st

            if hasattr(st, "secrets") and name in st.secrets:
                val = st.secrets[name]
                return str(val).strip() if val is not None else ""
        except Exception:
            pass
        return ""

    def _resolve_api_key(self) -> str:
        load_dotenv(BASE_DIR / ".env", override=False)
        if self._explicit_api_key is not None:
            key = self._explicit_api_key.strip()
        else:
            key = os.getenv("SARVAM_API_KEY", "").strip() or self._read_st_secret("SARVAM_API_KEY")
        if not key or key.lower() in {"your_api_key", "your_sarvam_api_key_here", "replace_me"}:
            raise SarvamConfigError(
                "Sarvam API key is missing. Add SARVAM_API_KEY to your .env file, environment variables, or Streamlit Cloud Secrets, then reload the app."
            )
        return key

    def get_model(self) -> str:
        if self._explicit_model:
            return self._explicit_model.strip()
        try:
            saved = self.db.get_setting("sarvam_model")
            if saved and saved.strip():
                return saved.strip()
        except Exception:
            pass
        return (
            os.getenv("SARVAM_MODEL", "").strip()
            or self._read_st_secret("SARVAM_MODEL")
            or DEFAULT_MODEL
        )

    def is_configured(self) -> bool:
        try:
            self._resolve_api_key()
            return True
        except SarvamConfigError:
            return False

    def get_sdk_client(self) -> Any:
        """Public accessor returning the shared initialized SarvamAI SDK client."""
        return self._get_client()

    def get_doc_ai_sdk_client(self) -> Any:
        """Return a SarvamAI SDK client strictly using `api-subscription-key` (no Bearer header).

        Sarvam's `/doc-ai/v1/*` endpoints reject `Authorization: Bearer` tokens, so
        Document AI calls must omit the Bearer header to match the official API spec.
        """
        if self._sdk_client is not None:
            return self._sdk_client
        api_key = self._resolve_api_key()
        from sarvamai import SarvamAI

        return SarvamAI(
            api_subscription_key=api_key,
            timeout=self.timeout,
        )

    def resolve_model_id(self, env_var: str, default: str, setting_key: Optional[str] = None) -> str:
        """Resolve a non-secret Sarvam model ID from settings, env, or Streamlit secrets."""
        load_dotenv(BASE_DIR / ".env", override=False)
        if setting_key:
            try:
                saved = self.db.get_setting(setting_key)
                if saved and saved.strip():
                    return saved.strip()
            except Exception:
                pass
        return (
            os.getenv(env_var, "").strip()
            or self._read_st_secret(env_var)
            or default
        )

    def record_usage(
        self,
        *,
        feature: str,
        model: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        success: bool = True,
        error_message: Optional[str] = None,
        latency_ms: int = 0,
    ) -> None:
        """Public telemetry hook so multimodal services log into api_usage_logs uniformly."""
        self._safe_log(feature, model, prompt_tokens, completion_tokens, total_tokens, success, error_message, latency_ms)

    def translate_error(self, exc: Exception) -> str:
        """Public user-safe error translator for multimodal services."""
        return self._translate_exception(exc)

    def post_token_factory_json(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        """POST JSON to a Sarvam Token Factory `/v2/*` endpoint using encapsulated Bearer auth."""
        import httpx

        api_key = self._resolve_api_key()
        clean_path = "/" + str(path or "").lstrip("/")
        url = f"https://api.sarvam.ai{clean_path}"
        resp = httpx.post(
            url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout if timeout is not None else self.timeout,
        )
        if resp.status_code >= 400:
            detail = ""
            try:
                err_payload = resp.json()
                if isinstance(err_payload, dict):
                    inner = err_payload.get("error") if isinstance(err_payload.get("error"), dict) else {}
                    parts = [
                        str(err_payload.get("code") or inner.get("code") or "").strip(),
                        str(
                            err_payload.get("message")
                            or err_payload.get("detail")
                            or inner.get("message")
                            or ""
                        ).strip(),
                    ]
                    detail = " — ".join(p for p in parts if p)
            except Exception:
                detail = (resp.text or "").strip()[:180]
            err = Exception(f"Token Factory HTTP {resp.status_code}")
            err.status_code = resp.status_code  # type: ignore[attr-defined]
            if detail:
                err.body = detail[:220]  # type: ignore[attr-defined]
            raise err
        data = resp.json()
        if not isinstance(data, dict):
            raise SarvamResponseError("Token Factory returned a non-object JSON payload.")
        return data

    def _get_client(self) -> Any:
        if self._sdk_client is not None:
            return self._sdk_client
        api_key = self._resolve_api_key()
        from sarvamai import SarvamAI

        self._sdk_client = SarvamAI(
            api_subscription_key=api_key,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=self.timeout,
        )
        return self._sdk_client

    def _call_completions(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> Any:
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        if model == "sarvam-105b":
            # Disable reasoning trace by default to keep latency low & conserve credits
            kwargs["reasoning_effort"] = None

        chat = client.chat
        if hasattr(chat, "completions_v2"):
            return chat.completions_v2(**kwargs)
        return chat.completions(**kwargs)

    def chat_text(
        self,
        messages: list[dict[str, str]],
        *,
        feature: str = "general_chat",
        temperature: float = 0.5,
        max_tokens: int = 450,
    ) -> str:
        """Send a chat completion request and return validated plain text."""
        model = self.get_model()
        t0 = time.perf_counter()
        try:
            response = self._call_completions(
                messages=messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=False,
            )
            content, p_tok, c_tok, t_tok = _extract_content_and_usage(response)
            latency_ms = int((time.perf_counter() - t0) * 1000)
            self._safe_log(feature, model, p_tok, c_tok, t_tok, True, None, latency_ms)
            return content
        except SarvamServiceError as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            self._safe_log(feature, model, 0, 0, 0, False, str(exc), latency_ms)
            raise
        except Exception as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            friendly = self._translate_exception(exc)
            self._safe_log(feature, model, 0, 0, 0, False, friendly, latency_ms)
            raise SarvamServiceError(friendly) from exc

    def chat_json(
        self,
        messages: list[dict[str, str]],
        schema: Type[T],
        *,
        feature: str = "structured_json",
        temperature: float = 0.3,
        max_tokens: int = 900,
    ) -> T:
        """Send a JSON-mode request, extract JSON, and validate strictly via Pydantic."""
        model = self.get_model()
        t0 = time.perf_counter()
        try:
            response = self._call_completions(
                messages=messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=True,
            )
            choices = getattr(response, "choices", None) or []
            finish_reason = getattr(choices[0], "finish_reason", None) if choices else None
            if str(finish_reason or "").lower() == "length":
                raise SarvamResponseError(
                    "AI output was cut off before finishing JSON (token limit reached). Please retry or request a shorter deliverable."
                )
            content, p_tok, c_tok, t_tok = _extract_content_and_usage(response)
            data = extract_json_object(content)
            try:
                validated = schema.model_validate(data)
            except ValidationError as exc:
                first_err = exc.errors()[0] if exc.errors() else {"msg": "validation failed"}
                loc = ".".join(str(x) for x in first_err.get("loc", []))
                raise SarvamResponseError(
                    f"AI response did not match the expected structure ({loc}: {first_err.get('msg')}). Please retry."
                ) from exc

            latency_ms = int((time.perf_counter() - t0) * 1000)
            self._safe_log(feature, model, p_tok, c_tok, t_tok, True, None, latency_ms)
            return validated
        except SarvamServiceError as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            self._safe_log(feature, model, 0, 0, 0, False, str(exc), latency_ms)
            raise
        except Exception as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            friendly = self._translate_exception(exc)
            self._safe_log(feature, model, 0, 0, 0, False, friendly, latency_ms)
            raise SarvamServiceError(friendly) from exc

    def test_connection(self) -> tuple[bool, str]:
        """Minimal low-token ping to verify API credentials and connectivity."""
        try:
            reply = self.chat_text(
                messages=[
                    {"role": "system", "content": "Reply with exactly: OK"},
                    {"role": "user", "content": "Ping"},
                ],
                feature="connection_test",
                temperature=0.0,
                max_tokens=16,
            )
            return True, f"Connected to {self.get_model()} (reply: {reply[:40]})."
        except SarvamServiceError as exc:
            return False, str(exc)

    def _safe_log(
        self,
        feature: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        success: bool,
        error_message: Optional[str],
        latency_ms: int,
    ) -> None:
        try:
            self.db.log_api_usage(
                feature=feature,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                success=success,
                error_message=error_message,
                latency_ms=latency_ms,
            )
        except Exception:
            # Never let usage telemetry break a real user flow
            pass

    @staticmethod
    def _extract_error_detail(exc: Exception) -> str:
        """Safely pull error code/message/request_id from SDK exception body without leaking keys."""
        body = getattr(exc, "body", None)
        parts: list[str] = []
        if isinstance(body, dict):
            err = body.get("error") if isinstance(body.get("error"), dict) else body
            code = err.get("code")
            msg = err.get("message") or err.get("detail")
            req_id = err.get("request_id") or body.get("request_id")
            if code:
                parts.append(str(code))
            if msg:
                parts.append(str(msg)[:180])
            if req_id:
                parts.append(f"request_id={req_id}")
        elif isinstance(body, str) and body.strip():
            parts.append(body.strip()[:180])
        detail = " · ".join(parts)
        # Extra safeguard: never echo anything resembling an API key
        detail = re.sub(r"sk_[A-Za-z0-9_-]+", "[REDACTED]", detail)
        return detail

    @staticmethod
    def _translate_exception(exc: Exception) -> str:
        """Convert SDK/network exceptions into actionable, non-leaking user messages."""
        status_code = getattr(exc, "status_code", None)
        name = type(exc).__name__
        detail = SarvamClientService._extract_error_detail(exc)
        suffix = f" ({detail})" if detail else ""
        if status_code == 401:
            return f"Sarvam API authentication failed (HTTP 401). Verify your SARVAM_API_KEY in .env or Streamlit Cloud Secrets{suffix}."
        if status_code == 403:
            return f"Sarvam API access forbidden (HTTP 403). Verify your SARVAM_API_KEY, permissions, or model access in .env / Streamlit Cloud Secrets{suffix}."
        if status_code == 402:
            return f"Sarvam API credits exhausted (HTTP 402). Add credits in the Sarvam Dashboard{suffix}."
        if status_code == 413:
            return f"Uploaded file is too large for Sarvam AI (HTTP 413){suffix}."
        if status_code == 429:
            return f"Sarvam API rate limit reached (HTTP 429). Wait a few seconds and try again{suffix}."
        if status_code == 503 or status_code == 502 or status_code == 504:
            return f"Sarvam AI service is temporarily busy (HTTP {status_code}). Please retry in a moment."
        if status_code == 400:
            return f"Sarvam AI rejected the request parameters (HTTP 400){suffix}."
        if "Timeout" in name or "timed out" in str(exc).lower():
            return "Request to Sarvam AI timed out. Check your internet connection and try again."
        if "Connect" in name or "network" in str(exc).lower() or "dns" in str(exc).lower():
            return "Could not reach Sarvam AI servers. Verify your network connection."
        return f"Sarvam AI request failed ({name}){suffix}. Please try again."


def get_sarvam_client() -> SarvamClientService:
    """Factory returning a SarvamClientService wired to the app database."""
    return SarvamClientService(db=get_db())

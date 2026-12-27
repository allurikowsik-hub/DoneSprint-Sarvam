"""Phase 2: Supabase PostgREST + Private Storage Backend.

Every database and storage call passes the authenticated user's JWT
(`Authorization: Bearer <access_token>`) alongside the public publishable key so
PostgreSQL Row-Level Security (`auth.uid() = user_id`) and Storage bucket RLS
enforce tenant isolation at the database & storage engine level.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Iterable, Optional

import httpx

DEFAULT_STORAGE_BUCKET = "donesprint-artifacts"

_SHARED_HTTP_LOCK = threading.Lock()
_SHARED_HTTP_CLIENT: Optional[httpx.Client] = None


def get_shared_http_client() -> httpx.Client:
    """Return a process-wide pooled httpx.Client with ZERO default auth headers.

    Every caller MUST pass per-request `Authorization` / `apikey` headers so
    connections are safely reused across users without credential leakage.
    """
    global _SHARED_HTTP_CLIENT
    client = _SHARED_HTTP_CLIENT
    if client is None or client.is_closed:
        with _SHARED_HTTP_LOCK:
            client = _SHARED_HTTP_CLIENT
            if client is None or client.is_closed:
                client = httpx.Client(
                    limits=httpx.Limits(
                        max_connections=20,
                        max_keepalive_connections=10,
                        keepalive_expiry=30.0,
                    ),
                    timeout=httpx.Timeout(20.0, connect=8.0),
                )
                _SHARED_HTTP_CLIENT = client
    return client


def close_shared_http_client() -> None:
    """Close and reset the shared pooled httpx.Client (cleanup / tests)."""
    global _SHARED_HTTP_CLIENT
    with _SHARED_HTTP_LOCK:
        client = _SHARED_HTTP_CLIENT
        _SHARED_HTTP_CLIENT = None
    if client is not None and not client.is_closed:
        client.close()


class SupabaseBackendError(Exception):
    """Raised when a Supabase PostgREST or Storage request fails."""


def _sanitize_bucket_name() -> str:
    return (os.getenv("SUPABASE_STORAGE_BUCKET", DEFAULT_STORAGE_BUCKET) or DEFAULT_STORAGE_BUCKET).strip()


class SupabasePostgRESTBackend:
    """Typed table CRUD + private Storage client scoped strictly by user JWT."""

    def __init__(
        self,
        *,
        supabase_url: str,
        publishable_key: str,
        user_id: str,
        access_token: str,
        timeout: float = 20.0,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        if not supabase_url or not publishable_key:
            raise SupabaseBackendError("Supabase URL and publishable key are required.")
        if not user_id or not access_token:
            raise PermissionError("Authenticated Supabase user session is required.")
        self.url = supabase_url.rstrip("/")
        self.publishable_key = publishable_key
        self.user_id = user_id
        self.access_token = access_token
        self.timeout = timeout
        self._http = http_client

    def _headers(self, extra: Optional[dict[str, str]] = None) -> dict[str, str]:
        hdrs = {
            "apikey": self.publishable_key,
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
        }
        if extra:
            hdrs.update(extra)
        return hdrs

    def _request(
        self,
        method: str,
        url: str,
        *,
        params: Optional[dict[str, str]] = None,
        json_body: Any = None,
        content: Optional[bytes] = None,
        headers: Optional[dict[str, str]] = None,
    ) -> httpx.Response:
        client = self._http if self._http is not None else get_shared_http_client()
        return client.request(
            method,
            url,
            params=params,
            json=json_body,
            content=content,
            headers=headers,
            timeout=self.timeout,
        )

    @staticmethod
    def _raise_for_status(resp: httpx.Response, context: str) -> None:
        if resp.status_code < 400:
            return
        if resp.status_code in (401, 403):
            raise PermissionError(f"Supabase authorization failed ({resp.status_code}) during {context}.")
        detail = ""
        try:
            payload = resp.json()
            if isinstance(payload, dict):
                detail = str(payload.get("message") or payload.get("error") or payload.get("details") or "")[:220]
        except Exception:
            detail = (resp.text or "")[:180]
        raise SupabaseBackendError(f"Supabase {context} failed (HTTP {resp.status_code}): {detail}")

    @staticmethod
    def _build_params(
        *,
        user_id: str,
        filters: Optional[dict[str, Any]] = None,
        in_filters: Optional[dict[str, Iterable[Any]]] = None,
        like_filters: Optional[dict[str, str]] = None,
        order_by: Optional[str] = None,
        desc: bool = False,
        limit: Optional[int] = None,
        columns: str = "*",
    ) -> dict[str, str]:
        params: dict[str, str] = {"select": columns, "user_id": f"eq.{user_id}"}
        if filters:
            for k, v in filters.items():
                if v is None:
                    params[k] = "is.null"
                else:
                    params[k] = f"eq.{v}"
        if in_filters:
            for k, vals in in_filters.items():
                joined = ",".join(str(x) for x in vals)
                params[k] = f"in.({joined})"
        if like_filters:
            for k, pat in like_filters.items():
                params[k] = f"like.{pat.replace('%', '*')}"
        if order_by:
            params["order"] = f"{order_by}.{'desc' if desc else 'asc'}"
        if limit is not None:
            params["limit"] = str(int(limit))
        return params

    def select_rows(
        self,
        table: str,
        *,
        filters: Optional[dict[str, Any]] = None,
        in_filters: Optional[dict[str, Iterable[Any]]] = None,
        like_filters: Optional[dict[str, str]] = None,
        order_by: Optional[str] = None,
        desc: bool = False,
        limit: Optional[int] = None,
        columns: str = "*",
    ) -> list[dict[str, Any]]:
        params = self._build_params(
            user_id=self.user_id,
            filters=filters,
            in_filters=in_filters,
            like_filters=like_filters,
            order_by=order_by,
            desc=desc,
            limit=limit,
            columns=columns,
        )
        resp = self._request("GET", f"{self.url}/rest/v1/{table}", params=params, headers=self._headers())
        self._raise_for_status(resp, f"select {table}")
        data = resp.json()
        return list(data) if isinstance(data, list) else []

    def count_rows(
        self,
        table: str,
        *,
        filters: Optional[dict[str, Any]] = None,
        in_filters: Optional[dict[str, Iterable[Any]]] = None,
    ) -> int:
        params = self._build_params(
            user_id=self.user_id,
            filters=filters,
            in_filters=in_filters,
            columns="user_id",
            limit=1,
        )
        resp = self._request(
            "HEAD",
            f"{self.url}/rest/v1/{table}",
            params=params,
            headers=self._headers({"Prefer": "count=exact"}),
        )
        self._raise_for_status(resp, f"count {table}")
        cr = resp.headers.get("Content-Range") or resp.headers.get("content-range") or ""
        if "/" in cr:
            tail = cr.split("/")[-1].strip()
            if tail.isdigit():
                return int(tail)
        return 0

    def insert_row(self, table: str, data: dict[str, Any], *, pk_col: str = "id") -> Any:
        payload = {**data, "user_id": self.user_id}
        resp = self._request(
            "POST",
            f"{self.url}/rest/v1/{table}",
            json_body=payload,
            headers=self._headers({"Prefer": "return=representation"}),
        )
        self._raise_for_status(resp, f"insert {table}")
        rows = resp.json()
        if isinstance(rows, list) and rows:
            return rows[0].get(pk_col, 0)
        return 0

    def insert_rows(self, table: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        payload = [{**r, "user_id": self.user_id} for r in rows]
        resp = self._request(
            "POST",
            f"{self.url}/rest/v1/{table}",
            json_body=payload,
            headers=self._headers({"Prefer": "return=minimal"}),
        )
        self._raise_for_status(resp, f"bulk insert {table}")

    def upsert_row(self, table: str, data: dict[str, Any], *, on_conflict: str, pk_col: str = "id") -> Any:
        payload = {**data, "user_id": self.user_id}
        resp = self._request(
            "POST",
            f"{self.url}/rest/v1/{table}",
            params={"on_conflict": on_conflict},
            json_body=payload,
            headers=self._headers({"Prefer": "resolution=merge-duplicates,return=representation"}),
        )
        self._raise_for_status(resp, f"upsert {table}")
        rows = resp.json()
        if isinstance(rows, list) and rows:
            return rows[0].get(pk_col, 0)
        return 0

    def update_rows(self, table: str, data: dict[str, Any], *, filters: dict[str, Any]) -> int:
        if not filters:
            raise SupabaseBackendError("update_rows requires explicit filters.")
        params = self._build_params(user_id=self.user_id, filters=filters)
        params.pop("select", None)
        clean_data = {k: v for k, v in data.items() if k != "user_id"}
        resp = self._request(
            "PATCH",
            f"{self.url}/rest/v1/{table}",
            params=params,
            json_body=clean_data,
            headers=self._headers({"Prefer": "return=representation"}),
        )
        self._raise_for_status(resp, f"update {table}")
        rows = resp.json()
        return len(rows) if isinstance(rows, list) else 0

    def delete_rows(self, table: str, *, filters: dict[str, Any]) -> int:
        if not filters:
            raise SupabaseBackendError("delete_rows requires explicit filters.")
        params = self._build_params(user_id=self.user_id, filters=filters)
        params.pop("select", None)
        resp = self._request(
            "DELETE",
            f"{self.url}/rest/v1/{table}",
            params=params,
            headers=self._headers({"Prefer": "return=representation"}),
        )
        self._raise_for_status(resp, f"delete {table}")
        rows = resp.json()
        return len(rows) if isinstance(rows, list) else 0

    # ── Private Per-User Storage (bucket: donesprint-artifacts) ──

    def _storage_object_path(self, relative_key: str) -> str:
        rel = relative_key.lstrip("/").replace("..", "")
        if not rel.startswith(f"{self.user_id}/"):
            rel = f"{self.user_id}/{rel}"
        return rel

    def upload_storage_bytes(
        self,
        relative_key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> str:
        bucket = _sanitize_bucket_name()
        obj_path = self._storage_object_path(relative_key)
        hdrs = {
            "apikey": self.publishable_key,
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": content_type,
            "x-upsert": "true",
        }
        resp = self._request(
            "POST",
            f"{self.url}/storage/v1/object/{bucket}/{obj_path}",
            content=data,
            headers=hdrs,
        )
        self._raise_for_status(resp, f"storage upload {obj_path}")
        return obj_path

    def download_storage_bytes(self, relative_key: str) -> Optional[bytes]:
        bucket = _sanitize_bucket_name()
        obj_path = self._storage_object_path(relative_key)
        hdrs = {
            "apikey": self.publishable_key,
            "Authorization": f"Bearer {self.access_token}",
        }
        resp = self._request(
            "GET",
            f"{self.url}/storage/v1/object/authenticated/{bucket}/{obj_path}",
            headers=hdrs,
        )
        if resp.status_code == 404:
            return None
        if resp.status_code == 400:
            payload: Any = {}
            try:
                payload = resp.json()
            except Exception:
                payload = {}
            status_code = str(payload.get("statusCode", "")) if isinstance(payload, dict) else ""
            err_text = (
                f"{status_code} {payload.get('error', '')} {payload.get('message', '')} {resp.text or ''}"
                if isinstance(payload, dict)
                else (resp.text or "")
            ).lower()
            if status_code == "404" or "not found" in err_text or "not_found" in err_text:
                return None
        self._raise_for_status(resp, f"storage download {obj_path}")
        return resp.content

    def delete_storage_object(self, relative_key: str) -> None:
        bucket = _sanitize_bucket_name()
        obj_path = self._storage_object_path(relative_key)
        hdrs = {
            "apikey": self.publishable_key,
            "Authorization": f"Bearer {self.access_token}",
        }
        try:
            self._request("DELETE", f"{self.url}/storage/v1/object/{bucket}/{obj_path}", headers=hdrs)
        except Exception:
            pass

"""Database abstraction for DoneSprint supporting scoped Supabase Postgres + SQLite fallback.

Multi-user security guarantees:
  1. Every user-owned table has an explicit `user_id` column.
  2. When Supabase Auth + Postgres is active, all reads/writes pass the
     authenticated user's JWT so Postgres RLS enforces row isolation.
  3. In SQLite (local tests / offline dev), every scoped CRUD call requires a
     non-empty `user_id` (fails closed otherwise), and any legacy pre-Phase-2
     SQLite rows are quarantined under `'__legacy_unassigned__'` rather than
     assigned to an arbitrary user.
"""

from __future__ import annotations

import os
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Iterable, Optional

from database.supabase_backend import SupabasePostgRESTBackend
from services.auth_service import (
    LEGACY_UNASSIGNED_USER,
    get_active_auth_identity,
    resolve_supabase_config,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "donesprint.db"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"

_SQLITE_INIT_LOCK = threading.Lock()
_INITIALIZED_SQLITE_PATHS: dict[Path, tuple[int, int]] = {}
_SCHEMA_SQL_CACHE: Optional[str] = None
_THREAD_LOCAL = threading.local()


def _file_identity(path: Path) -> Optional[tuple[int, int]]:
    try:
        st = path.stat()
        return (st.st_dev, st.st_ino)
    except OSError:
        return None


def _load_schema_sql() -> str:
    global _SCHEMA_SQL_CACHE
    if _SCHEMA_SQL_CACHE is None:
        _SCHEMA_SQL_CACHE = SCHEMA_PATH.read_text(encoding="utf-8")
    return _SCHEMA_SQL_CACHE


def _get_thread_conn_map() -> dict[Path, tuple[Optional[tuple[int, int]], sqlite3.Connection]]:
    conns = getattr(_THREAD_LOCAL, "conns", None)
    if conns is None:
        conns = {}
        _THREAD_LOCAL.conns = conns
    return conns


def close_sqlite_connections() -> None:
    """Close reusable thread-local SQLite connections owned by the current thread."""
    conns = getattr(_THREAD_LOCAL, "conns", None)
    if not conns:
        return
    for _, conn in list(conns.values()):
        try:
            conn.close()
        except Exception:
            pass
    conns.clear()


def reset_db_caches_for_tests() -> None:
    """Clear schema-init markers and current thread's pooled SQLite connections."""
    close_sqlite_connections()
    with _SQLITE_INIT_LOCK:
        _INITIALIZED_SQLITE_PATHS.clear()


USER_SCOPED_TABLES: tuple[str, ...] = (
    "task_analyses",
    "sprints",
    "sprint_steps",
    "coach_messages",
    "generated_actions",
    "api_usage_logs",
    "user_settings",
    "agent_plans",
    "agent_plan_steps",
    "agent_approvals",
    "agent_execution_logs",
    "voice_interactions",
    "translation_logs",
    "document_uploads",
    "document_extractions",
    "semantic_memories",
    "ai_decision_logs",
    "task_contracts",
    "task_checklist_items",
)

_VALID_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def _safe_ident(name: str) -> str:
    if not _VALID_IDENT_RE.match(name or ""):
        raise ValueError(f"Invalid SQL identifier: {name!r}")
    return name


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class Database:
    """User-scoped persistence layer dispatching to Supabase PostgREST or local SQLite."""

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        *,
        user_id: Optional[str] = None,
        access_token: Optional[str] = None,
        supabase_backend: Optional[SupabasePostgRESTBackend] = None,
        default_local_user: Optional[str] = None,
    ) -> None:
        env_path = os.getenv("DONESPRINT_DB_PATH")
        if db_path is not None:
            self.db_path = Path(db_path)
        elif env_path:
            p = Path(env_path)
            self.db_path = p if p.is_absolute() else BASE_DIR / p
        else:
            self.db_path = DEFAULT_DB_PATH

        self._pinned_user_id = (user_id or "").strip() or None
        self._pinned_access_token = (access_token or "").strip() or None
        self._supabase = supabase_backend
        self._default_local_user = (default_local_user or "").strip() or None
        self._resolved_db_path = self.db_path.resolve()

        # Skip local SQLite directory creation & schema init completely when Supabase is active.
        if not self._should_use_supabase_now():
            self._ensure_sqlite_ready()

    def _should_use_supabase_now(self) -> bool:
        if self._supabase is not None:
            return True
        url, key = resolve_supabase_config()
        if not (url and key):
            return False
        uid = self.user_id
        tok = self.access_token
        return bool(uid and tok)

    def _ensure_sqlite_ready(self) -> None:
        resolved = self._resolved_db_path
        cur_id = _file_identity(resolved)
        if cur_id is not None and _INITIALIZED_SQLITE_PATHS.get(resolved) == cur_id:
            return
        with _SQLITE_INIT_LOCK:
            cur_id = _file_identity(resolved)
            if cur_id is not None and _INITIALIZED_SQLITE_PATHS.get(resolved) == cur_id:
                return
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.init_schema()

    @property
    def user_id(self) -> Optional[str]:
        if self._pinned_user_id:
            return self._pinned_user_id
        ctx_uid, _ = get_active_auth_identity()
        if ctx_uid:
            return ctx_uid
        return self._default_local_user

    @property
    def access_token(self) -> Optional[str]:
        if self._pinned_access_token:
            return self._pinned_access_token
        _, ctx_tok = get_active_auth_identity()
        return ctx_tok

    @property
    def is_supabase_mode(self) -> bool:
        return self._get_supabase_backend() is not None

    def _require_user_id(self) -> str:
        uid = self.user_id
        if not uid or uid == LEGACY_UNASSIGNED_USER:
            raise PermissionError("Authentication required before reading or writing user records.")
        return uid

    def _get_supabase_backend(self) -> Optional[SupabasePostgRESTBackend]:
        if self._supabase is not None:
            return self._supabase
        url, key = resolve_supabase_config()
        if not (url and key):
            return None
        uid = self.user_id
        tok = self.access_token
        if uid and tok:
            return SupabasePostgRESTBackend(
                supabase_url=url,
                publishable_key=key,
                user_id=uid,
                access_token=tok,
            )
        return None

    def with_user(self, user_id: str, access_token: Optional[str] = None) -> "Database":
        """Return a view of the same DB scoped strictly to `user_id`."""
        return Database(
            db_path=self.db_path,
            user_id=user_id,
            access_token=access_token,
        )

    def _get_sqlite_conn(self) -> sqlite3.Connection:
        resolved = self._resolved_db_path
        conns = _get_thread_conn_map()
        cur_id = _file_identity(resolved)
        cached = conns.get(resolved)
        if cached is not None:
            cached_id, conn = cached
            if cached_id == cur_id:
                try:
                    # Lightweight liveness check only fails if closed externally
                    if conn.in_transaction:
                        conn.rollback()
                    return conn
                except sqlite3.ProgrammingError:
                    pass
            try:
                conn.close()
            except Exception:
                pass
            conns.pop(resolved, None)

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 15000;")
        new_id = _file_identity(resolved)
        conns[resolved] = (new_id, conn)
        return conn

    @contextmanager
    def connect(self) -> Generator[sqlite3.Connection, None, None]:
        self._ensure_sqlite_ready()
        conn = self._get_sqlite_conn()
        try:
            yield conn
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
            raise

    def init_schema(self) -> None:
        schema_sql = _load_schema_sql()
        resolved = self._resolved_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._get_sqlite_conn()
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            # Migrate legacy single-user tables BEFORE schema.sql creates indexes on `user_id`
            self._migrate_legacy_sqlite_tables(conn)
            conn.executescript(schema_sql)
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
            raise
        cur_id = _file_identity(resolved)
        if cur_id is not None:
            _INITIALIZED_SQLITE_PATHS[resolved] = cur_id
            _get_thread_conn_map()[resolved] = (cur_id, conn)

    def _migrate_legacy_sqlite_tables(self, conn: sqlite3.Connection) -> None:
        """Safely migrate pre-Phase-2 SQLite tables without assigning legacy rows to any real user."""
        existing = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
        }
        if not existing:
            return

        # 1. Special composite PK / UNIQUE rebuilds for user_settings and semantic_memories
        if "user_settings" in existing:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(user_settings)").fetchall()}
            if "user_id" not in cols:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS user_settings__v2 (
                        user_id TEXT NOT NULL DEFAULT '__legacy_unassigned__',
                        key TEXT NOT NULL,
                        value TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (user_id, key)
                    )
                    """
                )
                conn.execute(
                    f"""
                    INSERT OR IGNORE INTO user_settings__v2 (user_id, key, value, updated_at)
                    SELECT '{LEGACY_UNASSIGNED_USER}', key, value, updated_at FROM user_settings
                    """
                )
                conn.execute("DROP TABLE user_settings")
                conn.execute("ALTER TABLE user_settings__v2 RENAME TO user_settings")

        if "semantic_memories" in existing:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(semantic_memories)").fetchall()}
            if "user_id" not in cols:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS semantic_memories__v2 (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id TEXT NOT NULL DEFAULT '__legacy_unassigned__',
                        source_type TEXT NOT NULL,
                        source_id TEXT NOT NULL,
                        title TEXT NOT NULL DEFAULT '',
                        content_text TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        model TEXT NOT NULL DEFAULT 'embeddinggemma-2',
                        dimensions INTEGER NOT NULL DEFAULT 768,
                        embedding_json TEXT NOT NULL,
                        metadata_json TEXT NOT NULL DEFAULT '{}',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        UNIQUE(user_id, source_type, source_id)
                    )
                    """
                )
                conn.execute(
                    f"""
                    INSERT INTO semantic_memories__v2 (
                        user_id, source_type, source_id, title, content_text, content_hash,
                        model, dimensions, embedding_json, metadata_json, created_at, updated_at
                    )
                    SELECT '{LEGACY_UNASSIGNED_USER}', source_type, source_id, title, content_text, content_hash,
                           model, dimensions, embedding_json, metadata_json, created_at, updated_at
                    FROM semantic_memories
                    """
                )
                conn.execute("DROP TABLE semantic_memories")
                conn.execute("ALTER TABLE semantic_memories__v2 RENAME TO semantic_memories")

        # 2. Additive `user_id` column on all remaining existing tables
        for tbl in USER_SCOPED_TABLES:
            if tbl in existing and tbl not in ("user_settings", "semantic_memories"):
                cols = {r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
                if "user_id" not in cols:
                    conn.execute(
                        f"ALTER TABLE {tbl} ADD COLUMN user_id TEXT NOT NULL DEFAULT '{LEGACY_UNASSIGNED_USER}'"
                    )

    # ── Legacy raw SQLite helpers (kept for schema/test inspection only) ──

    def execute(self, query: str, params: Iterable[Any] = ()) -> int:
        with self.connect() as conn:
            cursor = conn.execute(query, tuple(params))
            return int(cursor.lastrowid or 0)

    def executemany(self, query: str, seq_of_params: Iterable[Iterable[Any]]) -> None:
        with self.connect() as conn:
            conn.executemany(query, [tuple(p) for p in seq_of_params])

    def fetch_one(self, query: str, params: Iterable[Any] = ()) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(query, tuple(params)).fetchone()
            return dict(row) if row is not None else None

    def fetch_all(self, query: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
            return [dict(r) for r in rows]

    # ── Strict User-Scoped Repository Operations (SQLite + Supabase RLS) ──

    def insert_row(self, table: str, data: dict[str, Any], *, pk_col: str = "id") -> Any:
        uid = self._require_user_id()
        tbl = _safe_ident(table)
        sb = self._get_supabase_backend()
        if sb is not None:
            return sb.insert_row(tbl, data, pk_col=pk_col)

        payload = {**data, "user_id": uid}
        cols = [_safe_ident(k) for k in payload.keys()]
        placeholders = ", ".join("?" for _ in cols)
        vals = [payload[k] for k in cols]
        with self.connect() as conn:
            cursor = conn.execute(
                f"INSERT INTO {tbl} ({', '.join(cols)}) VALUES ({placeholders})",
                tuple(vals),
            )
            return payload.get(pk_col) if pk_col != "id" and pk_col in payload else int(cursor.lastrowid or 0)

    def insert_rows(self, table: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        uid = self._require_user_id()
        tbl = _safe_ident(table)
        sb = self._get_supabase_backend()
        if sb is not None:
            sb.insert_rows(tbl, rows)
            return

        cols = [_safe_ident(k) for k in rows[0].keys()] + (["user_id"] if "user_id" not in rows[0] else [])
        placeholders = ", ".join("?" for _ in cols)
        values = []
        for r in rows:
            row_map = {**r, "user_id": uid}
            values.append(tuple(row_map.get(c) for c in cols))
        with self.connect() as conn:
            conn.executemany(
                f"INSERT INTO {tbl} ({', '.join(cols)}) VALUES ({placeholders})",
                values,
            )

    def upsert_row(
        self,
        table: str,
        data: dict[str, Any],
        *,
        conflict_cols: list[str],
        pk_col: str = "id",
    ) -> Any:
        uid = self._require_user_id()
        tbl = _safe_ident(table)
        sb = self._get_supabase_backend()
        if sb is not None:
            return sb.upsert_row(tbl, data, on_conflict=",".join(conflict_cols), pk_col=pk_col)

        payload = {**data, "user_id": uid}
        cols = [_safe_ident(k) for k in payload.keys()]
        c_cols = [_safe_ident(c) for c in conflict_cols]
        placeholders = ", ".join("?" for _ in cols)
        update_cols = [c for c in cols if c not in c_cols and c != "user_id"]
        updates = ", ".join(f"{c} = excluded.{c}" for c in update_cols)
        vals = [payload[k] for k in cols]
        with self.connect() as conn:
            if updates:
                sql = (
                    f"INSERT INTO {tbl} ({', '.join(cols)}) VALUES ({placeholders}) "
                    f"ON CONFLICT({', '.join(c_cols)}) DO UPDATE SET {updates}"
                )
            else:
                sql = (
                    f"INSERT INTO {tbl} ({', '.join(cols)}) VALUES ({placeholders}) "
                    f"ON CONFLICT({', '.join(c_cols)}) DO NOTHING"
                )
            cursor = conn.execute(sql, tuple(vals))
            return payload.get(pk_col) if pk_col != "id" and pk_col in payload else int(cursor.lastrowid or 0)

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
        uid = self._require_user_id()
        tbl = _safe_ident(table)
        sb = self._get_supabase_backend()
        if sb is not None:
            return sb.select_rows(
                tbl,
                filters=filters,
                in_filters=in_filters,
                like_filters=like_filters,
                order_by=order_by,
                desc=desc,
                limit=limit,
                columns=columns,
            )

        clauses = ["user_id = ?"]
        params: list[Any] = [uid]
        if filters:
            for k, v in filters.items():
                col = _safe_ident(k)
                if v is None:
                    clauses.append(f"{col} IS NULL")
                else:
                    clauses.append(f"{col} = ?")
                    params.append(v)
        if in_filters:
            for k, vals in in_filters.items():
                col = _safe_ident(k)
                val_list = list(vals)
                if not val_list:
                    return []
                ph = ", ".join("?" for _ in val_list)
                clauses.append(f"{col} IN ({ph})")
                params.extend(val_list)
        if like_filters:
            for k, pat in like_filters.items():
                col = _safe_ident(k)
                clauses.append(f"{col} LIKE ?")
                params.append(pat)

        col_sql = "*" if columns.strip() == "*" else ", ".join(_safe_ident(c.strip()) for c in columns.split(","))
        sql = f"SELECT {col_sql} FROM {tbl} WHERE {' AND '.join(clauses)}"
        if order_by:
            sql += f" ORDER BY {_safe_ident(order_by)} {'DESC' if desc else 'ASC'}"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        return self.fetch_all(sql, params)

    def select_one(
        self,
        table: str,
        *,
        filters: Optional[dict[str, Any]] = None,
        in_filters: Optional[dict[str, Iterable[Any]]] = None,
        order_by: Optional[str] = None,
        desc: bool = False,
        columns: str = "*",
    ) -> Optional[dict[str, Any]]:
        rows = self.select_rows(
            table,
            filters=filters,
            in_filters=in_filters,
            order_by=order_by,
            desc=desc,
            limit=1,
            columns=columns,
        )
        return rows[0] if rows else None

    def update_rows(self, table: str, data: dict[str, Any], *, filters: dict[str, Any]) -> int:
        if not filters:
            raise ValueError("update_rows requires explicit filters.")
        uid = self._require_user_id()
        tbl = _safe_ident(table)
        sb = self._get_supabase_backend()
        if sb is not None:
            return sb.update_rows(tbl, data, filters=filters)

        clean_data = {k: v for k, v in data.items() if k != "user_id"}
        if not clean_data:
            return 0
        set_parts = [f"{_safe_ident(k)} = ?" for k in clean_data.keys()]
        params: list[Any] = list(clean_data.values())
        clauses = ["user_id = ?"]
        params.append(uid)
        for k, v in filters.items():
            col = _safe_ident(k)
            if v is None:
                clauses.append(f"{col} IS NULL")
            else:
                clauses.append(f"{col} = ?")
                params.append(v)
        with self.connect() as conn:
            cursor = conn.execute(
                f"UPDATE {tbl} SET {', '.join(set_parts)} WHERE {' AND '.join(clauses)}",
                tuple(params),
            )
            return int(cursor.rowcount or 0)

    def delete_rows(self, table: str, *, filters: dict[str, Any]) -> int:
        if not filters:
            raise ValueError("delete_rows requires explicit filters.")
        uid = self._require_user_id()
        tbl = _safe_ident(table)
        sb = self._get_supabase_backend()
        if sb is not None:
            return sb.delete_rows(tbl, filters=filters)

        clauses = ["user_id = ?"]
        params: list[Any] = [uid]
        for k, v in filters.items():
            col = _safe_ident(k)
            if v is None:
                clauses.append(f"{col} IS NULL")
            else:
                clauses.append(f"{col} = ?")
                params.append(v)
        with self.connect() as conn:
            cursor = conn.execute(f"DELETE FROM {tbl} WHERE {' AND '.join(clauses)}", tuple(params))
            return int(cursor.rowcount or 0)

    def count_rows(
        self,
        table: str,
        *,
        filters: Optional[dict[str, Any]] = None,
        in_filters: Optional[dict[str, Iterable[Any]]] = None,
    ) -> int:
        uid = self._require_user_id()
        tbl = _safe_ident(table)
        sb = self._get_supabase_backend()
        if sb is not None:
            return sb.count_rows(tbl, filters=filters, in_filters=in_filters)

        clauses = ["user_id = ?"]
        params: list[Any] = [uid]
        if filters:
            for k, v in filters.items():
                col = _safe_ident(k)
                if v is None:
                    clauses.append(f"{col} IS NULL")
                else:
                    clauses.append(f"{col} = ?")
                    params.append(v)
        if in_filters:
            for k, vals in in_filters.items():
                col = _safe_ident(k)
                val_list = list(vals)
                if not val_list:
                    return 0
                ph = ", ".join("?" for _ in val_list)
                clauses.append(f"{col} IN ({ph})")
                params.extend(val_list)
        row = self.fetch_one(f"SELECT COUNT(*) AS cnt FROM {tbl} WHERE {' AND '.join(clauses)}", params)
        return int(row["cnt"]) if row else 0

    # ── Storage Passthrough (Private per-user bucket when Supabase is active) ──

    def upload_user_blob(
        self,
        relative_key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> Optional[str]:
        sb = self._get_supabase_backend()
        if sb is None:
            return None
        return sb.upload_storage_bytes(relative_key, data, content_type=content_type)

    def download_user_blob(self, relative_key: str) -> Optional[bytes]:
        sb = self._get_supabase_backend()
        if sb is None:
            return None
        return sb.download_storage_bytes(relative_key)

    def delete_user_blob(self, relative_key: str) -> None:
        sb = self._get_supabase_backend()
        if sb is not None:
            sb.delete_storage_object(relative_key)

    # ── Scoped Settings & Telemetry ──

    def get_setting(self, key: str, default: Optional[str] = None) -> Optional[str]:
        if not self.user_id:
            return default
        row = self.select_one("user_settings", filters={"key": key}, columns="value")
        return row["value"] if row else default

    def get_settings_many(self, keys: Iterable[str]) -> dict[str, Optional[str]]:
        """Fetch multiple user_settings keys in a single scoped DB query."""
        key_list = [str(k) for k in keys if str(k)]
        result: dict[str, Optional[str]] = {k: None for k in key_list}
        if not key_list or not self.user_id:
            return result
        rows = self.select_rows(
            "user_settings",
            in_filters={"key": key_list},
            columns="key,value",
        )
        for row in rows:
            k = str(row.get("key") or "")
            if k in result:
                result[k] = row.get("value")
        return result

    def set_setting(self, key: str, value: str) -> None:
        now = utc_now_iso()
        self.upsert_row(
            "user_settings",
            {"key": key, "value": value, "updated_at": now},
            conflict_cols=["user_id", "key"],
            pk_col="key",
        )

    def log_api_usage(
        self,
        feature: str,
        model: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        success: bool = True,
        error_message: Optional[str] = None,
        latency_ms: int = 0,
    ) -> int:
        if not self.user_id:
            return 0
        return int(
            self.insert_row(
                "api_usage_logs",
                {
                    "feature": feature,
                    "model": model,
                    "prompt_tokens": int(prompt_tokens or 0),
                    "completion_tokens": int(completion_tokens or 0),
                    "total_tokens": int(total_tokens or (prompt_tokens + completion_tokens)),
                    "success": 1 if success else 0,
                    "error_message": (error_message or "")[:500] if error_message else None,
                    "latency_ms": int(latency_ms or 0),
                    "created_at": utc_now_iso(),
                },
            )
            or 0
        )

    def get_api_usage_summary(self) -> dict[str, Any]:
        if not self.user_id:
            return {
                "total_calls": 0,
                "successful_calls": 0,
                "failed_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_inr": 0.0,
                "cost_scope": "sarvam-105b chat tokens only",
                "avg_latency_ms": 0.0,
                "by_feature": [],
            }

        rows = self.select_rows("api_usage_logs", order_by="created_at", desc=True, limit=2000)
        total_calls = len(rows)
        successful_calls = sum(1 for r in rows if int(r.get("success") or 0) == 1)
        failed_calls = total_calls - successful_calls
        prompt_tokens = sum(int(r.get("prompt_tokens") or 0) for r in rows)
        completion_tokens = sum(int(r.get("completion_tokens") or 0) for r in rows)
        total_tokens = sum(int(r.get("total_tokens") or 0) for r in rows)

        latencies = [int(r.get("latency_ms") or 0) for r in rows if int(r.get("success") or 0) == 1]
        avg_latency = round(sum(latencies) / len(latencies), 1) if latencies else 0.0

        chat_prompt = sum(
            int(r.get("prompt_tokens") or 0)
            for r in rows
            if str(r.get("model") or "").startswith("sarvam-105b")
        )
        chat_completion = sum(
            int(r.get("completion_tokens") or 0)
            for r in rows
            if str(r.get("model") or "").startswith("sarvam-105b")
        )
        estimated_cost_inr = round(
            (chat_prompt / 1_000_000.0) * 10.0 + (chat_completion / 1_000_000.0) * 25.0,
            4,
        )

        feat_map: dict[str, dict[str, Any]] = {}
        for r in rows:
            feat = str(r.get("feature") or "unknown")
            bucket = feat_map.setdefault(feat, {"feature": feat, "calls": 0, "tokens": 0})
            bucket["calls"] += 1
            bucket["tokens"] += int(r.get("total_tokens") or 0)
        by_feature = sorted(feat_map.values(), key=lambda x: (-x["calls"], x["feature"]))

        return {
            "total_calls": total_calls,
            "successful_calls": successful_calls,
            "failed_calls": failed_calls,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "estimated_cost_inr": estimated_cost_inr,
            "cost_scope": "sarvam-105b chat tokens only",
            "avg_latency_ms": avg_latency,
            "by_feature": by_feature,
        }


def get_db(*, user_id: Optional[str] = None, access_token: Optional[str] = None) -> Database:
    """Return a user-scoped Database instance (never shares another user's identity or token)."""
    if user_id:
        return Database(user_id=user_id, access_token=access_token)
    uid, tok = get_active_auth_identity()
    return Database(user_id=uid, access_token=tok)

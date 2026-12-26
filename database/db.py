"""SQLite database abstraction for DoneSprint.

Designed so the storage layer can later be swapped to Postgres/Supabase
without modifying UI components or business services.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Iterable, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "donesprint.db"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Lightweight SQLite wrapper with WAL mode and schema initialization."""

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        env_path = os.getenv("DONESPRINT_DB_PATH")
        if db_path is not None:
            self.db_path = Path(db_path)
        elif env_path:
            p = Path(env_path)
            self.db_path = p if p.is_absolute() else BASE_DIR / p
        else:
            self.db_path = DEFAULT_DB_PATH

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.executescript(schema_sql)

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

    def get_setting(self, key: str, default: Optional[str] = None) -> Optional[str]:
        row = self.fetch_one("SELECT value FROM user_settings WHERE key = ?", (key,))
        return row["value"] if row else default

    def set_setting(self, key: str, value: str) -> None:
        now = utc_now_iso()
        self.execute(
            """
            INSERT INTO user_settings (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (key, value, now),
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
        return self.execute(
            """
            INSERT INTO api_usage_logs
                (feature, model, prompt_tokens, completion_tokens, total_tokens,
                 success, error_message, latency_ms, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                feature,
                model,
                int(prompt_tokens or 0),
                int(completion_tokens or 0),
                int(total_tokens or (prompt_tokens + completion_tokens)),
                1 if success else 0,
                (error_message or "")[:500] if error_message else None,
                int(latency_ms or 0),
                utc_now_iso(),
            ),
        )

    def get_api_usage_summary(self) -> dict[str, Any]:
        totals = self.fetch_one(
            """
            SELECT
                COUNT(*) AS total_calls,
                COALESCE(SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END), 0) AS successful_calls,
                COALESCE(SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END), 0) AS failed_calls,
                COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                COALESCE(SUM(total_tokens), 0) AS total_tokens,
                COALESCE(AVG(CASE WHEN success = 1 THEN latency_ms END), 0) AS avg_latency_ms
            FROM api_usage_logs
            """
        ) or {}
        by_feature = self.fetch_all(
            """
            SELECT feature, COUNT(*) AS calls, COALESCE(SUM(total_tokens), 0) AS tokens
            FROM api_usage_logs
            GROUP BY feature
            ORDER BY calls DESC
            """
        )
        chat_totals = self.fetch_one(
            """
            SELECT
                COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                COALESCE(SUM(completion_tokens), 0) AS completion_tokens
            FROM api_usage_logs
            WHERE model LIKE 'sarvam-105b%'
            """
        ) or {}
        chat_prompt = int(chat_totals.get("prompt_tokens", 0))
        chat_completion = int(chat_totals.get("completion_tokens", 0))
        prompt_tokens = int(totals.get("prompt_tokens", 0))
        completion_tokens = int(totals.get("completion_tokens", 0))
        # Published Sarvam 105B introductory rates apply ONLY to 105B chat tokens (not STT/TTS/Translate/Vision/Embeddings/Prism)
        estimated_cost_inr = round(
            (chat_prompt / 1_000_000.0) * 10.0 + (chat_completion / 1_000_000.0) * 25.0,
            4,
        )
        return {
            "total_calls": int(totals.get("total_calls", 0)),
            "successful_calls": int(totals.get("successful_calls", 0)),
            "failed_calls": int(totals.get("failed_calls", 0)),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": int(totals.get("total_tokens", 0)),
            "estimated_cost_inr": estimated_cost_inr,
            "cost_scope": "sarvam-105b chat tokens only",
            "avg_latency_ms": round(float(totals.get("avg_latency_ms", 0.0)), 1),
            "by_feature": by_feature,
        }


_singleton_db: Optional[Database] = None


def get_db() -> Database:
    """Return process-wide Database instance."""
    global _singleton_db
    if _singleton_db is None:
        _singleton_db = Database()
    return _singleton_db

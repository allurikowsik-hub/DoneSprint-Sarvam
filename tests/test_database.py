"""Unit tests for SQLite Database layer (database/db.py)."""

from __future__ import annotations

from database.db import Database


def test_schema_tables_initialized(tmp_path):
    db = Database(db_path=tmp_path / "core.db")
    tables = {
        row["name"]
        for row in db.fetch_all("SELECT name FROM sqlite_master WHERE type='table'")
    }
    expected = {
        "task_analyses",
        "sprints",
        "sprint_steps",
        "coach_messages",
        "generated_actions",
        "api_usage_logs",
        "user_settings",
    }
    assert expected.issubset(tables)


def test_settings_upsert_and_persistence_across_reopen(tmp_path):
    db_file = tmp_path / "settings.db"
    db1 = Database(db_path=db_file)
    db1.set_setting("sarvam_model", "sarvam-105b")
    db1.set_setting("default_sprint_minutes", "20")
    db1.set_setting("default_sprint_minutes", "15")  # overwrite

    db2 = Database(db_path=db_file)
    assert db2.get_setting("sarvam_model") == "sarvam-105b"
    assert db2.get_setting("default_sprint_minutes") == "15"
    assert db2.get_setting("missing_key", "fallback") == "fallback"


def test_api_usage_logging_and_summary(tmp_path):
    db = Database(db_path=tmp_path / "usage.db")
    db.log_api_usage(
        feature="task_analysis",
        model="sarvam-105b-conversations",
        prompt_tokens=120,
        completion_tokens=180,
        total_tokens=300,
        success=True,
        latency_ms=420,
    )
    db.log_api_usage(
        feature="accountability_coach",
        model="sarvam-105b-conversations",
        success=False,
        error_message="timeout",
        latency_ms=1000,
    )
    summary = db.get_api_usage_summary()
    assert summary["total_calls"] == 2
    assert summary["successful_calls"] == 1
    assert summary["failed_calls"] == 1
    assert summary["total_tokens"] == 300
    assert len(summary["by_feature"]) == 2

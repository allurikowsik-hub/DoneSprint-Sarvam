"""Milestone 25 regressions: stale-module recovery and current-date handling."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

from streamlit.testing.v1 import AppTest

from database.db import Database, reset_db_caches_for_tests
from services.action_engine import ActionEngineService
from services.clock import local_now, upcoming_slot

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_app_recovers_from_stale_cached_module(tmp_path, monkeypatch):
    monkeypatch.setenv("DONESPRINT_ALLOW_LOCAL_DEV", "true")
    monkeypatch.setenv("DONESPRINT_DB_PATH", str(tmp_path / "stale.db"))
    reset_db_caches_for_tests()
    saved = {
        name: module
        for name, module in sys.modules.items()
        if name.split(".")[0] in ("app", "services", "database")
    }
    import services.workflow_manager as manager

    monkeypatch.delattr(manager, "workflow_request_scope")
    try:
        at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=20).run()
        assert not at.exception
    finally:
        # Put the original modules back so later tests share one set of classes.
        sys.modules.update(saved)


def test_upcoming_slot_is_never_in_the_past():
    now = datetime(2026, 12, 27, 22, 15)
    assert upcoming_slot("2020-01-01", "09:00", 1, now=now) == ("2026-12-27", "22:30")
    assert upcoming_slot("2026-12-27", "09:00", 3, now=now) == ("2026-12-28", "09:00")
    assert upcoming_slot("2026-12-28", "09:00", 1, now=now) == ("2026-12-28", "09:00")
    assert upcoming_slot("bad", "23:00", 1, now=now) == ("2026-12-27", "23:00")
    assert upcoming_slot("", "09:00", 1, now=datetime(2026, 12, 27, 23, 50)) == ("2026-12-28", "09:00")


def test_schedule_draft_gets_current_date_and_replaces_past_start(tmp_path):
    seen: dict = {}

    class _AI:
        def chat_json(self, messages, schema, **kwargs):
            seen["user"] = messages[-1]["content"]
            return schema.model_validate(
                {
                    "title": "Schedule",
                    "explanation": "Blocks",
                    "suggested_filename": "s.md",
                    "content_markdown": "# Schedule\n\nBlock 1 09:00",
                }
            )

    engine = ActionEngineService(ai_client=_AI(), db=Database(db_path=tmp_path / "d.db"), output_dir=tmp_path)
    proposal = engine.propose_action(
        "create_schedule_plan",
        {"goal_title": "Interview prep", "tasks_to_schedule": "Practise SQL", "start_date": "2020-01-01"},
    )
    assert proposal.input_payload["start_date"] >= local_now().date().isoformat()
    assert "CURRENT LOCAL DATE AND TIME" in seen["user"]
    assert "2020-01-01" not in seen["user"]

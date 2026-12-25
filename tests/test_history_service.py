"""Unit tests for HistoryService (Feature 6) and InsightsService (Feature 7)."""

from __future__ import annotations

from database.db import Database
from services.history_service import HistoryService
from services.insights_service import InsightsService


def test_sprint_lifecycle_persists_across_restart(tmp_path):
    db_file = tmp_path / "hist.db"
    h1 = HistoryService(db=Database(db_path=db_file))

    sid = h1.create_sprint(
        task_name="Study DBMS chapters",
        sprint_objective="Summarize normalization",
        steps=["Read 1NF-3NF", "Draw example table", "Write 3 quiz Qs"],
        detected_blocker="Overwhelming task",
        planned_duration_sec=900,
    )
    h1.update_step_status(sid, 1, True)
    h1.update_step_status(sid, 2, True)
    h1.add_coach_message(sid, "user", "Finished 1NF-3NF!", time_remaining_sec=420)
    h1.finalize_sprint(
        sprint_id=sid,
        actual_duration_sec=840,
        outcome="Completed the planned action",
        reflection="Summary table made it clear.",
    )

    h2 = HistoryService(db=Database(db_path=db_file))
    detail = h2.get_sprint_detail(sid)
    assert detail is not None
    assert detail["status"] == "completed"
    assert detail["completed_steps"] == 2
    assert detail["total_steps"] == 3
    assert len(detail["messages"]) == 1

    stats = h2.get_statistics()
    assert stats["total_sprints"] == 1
    assert stats["completed_sprints"] == 1
    assert stats["completion_rate"] == 100.0
    assert stats["total_focus_min"] == 14.0

    # Delete removes sprint and updates stats cleanly
    assert h2.delete_sprint(sid) is True
    assert h2.get_statistics()["total_sprints"] == 0


def test_history_filters_and_insights_threshold(tmp_path):
    db = Database(db_path=tmp_path / "ins.db")
    h = HistoryService(db=db)
    ins = InsightsService(db=db)

    sid = h.create_sprint(
        task_name="Build portfolio hero",
        sprint_objective="Draft headline",
        steps=["Pick layout", "Write copy", "Pick colors"],
        detected_blocker="Fear of failure",
    )
    h.finalize_sprint(sprint_id=sid, actual_duration_sec=600, outcome="Made partial progress")

    assert ins.compute_local_metrics()["has_sufficient_data"] is False

    for task, blocker, outcome in [
        ("Build portfolio hero", "Fear of failure", "Completed the planned action"),
        ("Prepare SQL queries", "Lack of clarity", "Got stuck"),
    ]:
        s_id = h.create_sprint(
            task_name=task,
            sprint_objective="Practice",
            steps=["A", "B", "C"],
            detected_blocker=blocker,
        )
        h.finalize_sprint(sprint_id=s_id, actual_duration_sec=720, outcome=outcome)

    filtered = h.list_sprints(status_filter="completed", blocker_filter="Fear of failure")
    assert len(filtered) == 1

    local = ins.compute_local_metrics()
    assert local["has_sufficient_data"] is True
    assert local["stats"]["total_sprints"] == 3
    assert local["blocker_breakdown"][0]["blocker"] == "Fear of failure"
    assert local["stats"]["completed_sprints"] == 1
    assert local["stats"]["partial_sprints"] == 1
    assert local["stats"]["interrupted_sprints"] == 1

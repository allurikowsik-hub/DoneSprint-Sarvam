"""Unit tests for TaskAnalyzerService (Feature 1)."""

from __future__ import annotations

import pytest

from database.db import Database
from services.task_analyzer import TaskAnalyzerService


class _StubTaskAI:
    def chat_json(self, messages, schema, **kwargs):
        return schema.model_validate(
            {
                "task_summary": "Complete a college DBMS mini-project",
                "complexity": "high",
                "detected_blocker": "Overwhelming task",
                "blocker_explanation": "Multiple moving parts make the starting point unclear.",
                "confidence_level": 0.86,
                "confidence_label": "high",
                "recommended_intervention": "Split into schema, CRUD, and UI milestones.",
                "missing_information": ["Submission deadline", "Required ER diagram format"],
                "action_steps": [
                    "List core database entities",
                    "Draft SQL table schema",
                    "Build minimal Python CRUD script",
                    "Write README overview",
                ],
                "first_action": "Write the 3 main table names in a blank note.",
                "estimated_time": "3 hours across 6 sprints",
                "success_criteria": "Schema runs cleanly and README summarizes the project.",
                "suggested_action_tool": "create_project_readme",
            }
        )


def test_analyze_task_rejects_short_input(tmp_path):
    db = Database(db_path=tmp_path / "ta.db")
    svc = TaskAnalyzerService(ai_client=_StubTaskAI(), db=db)
    with pytest.raises(ValueError):
        svc.analyze_task("hi")


def test_analyze_task_persists_and_loads_recent(tmp_path):
    db = Database(db_path=tmp_path / "ta.db")
    svc = TaskAnalyzerService(ai_client=_StubTaskAI(), db=db)

    result, analysis_id = svc.analyze_task(
        "I have to complete my college DBMS project",
        extra_context="Due next Monday",
        save_to_db=True,
    )
    assert analysis_id is not None and analysis_id > 0
    assert result.detected_blocker == "Overwhelming task"
    assert result.suggested_action_tool == "create_project_readme"
    assert len(result.missing_information) == 2

    recent = svc.get_recent_analyses(limit=5)
    assert len(recent) == 1
    assert recent[0]["raw_task"] == "I have to complete my college DBMS project"
    assert len(recent[0]["action_steps"]) == 4

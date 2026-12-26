"""Unit tests for the controlled AI Action Execution Engine."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from database.db import Database
from services.action_engine import (
    ActionEngineError,
    ActionEngineService,
    recommend_action_for_task,
    sanitize_filename,
)


class _StubAI:
    def __init__(self, payload: dict):
        self.payload = payload

    def chat_json(self, messages, schema, **kwargs):
        return schema.model_validate(self.payload)


def test_rejects_unknown_or_unsafe_action(tmp_path):
    db = Database(db_path=tmp_path / "a.db")
    engine = ActionEngineService(db=db, output_dir=tmp_path / "gen")
    with pytest.raises(ActionEngineError):
        engine.propose_action("execute_shell_command", {"cmd": "rm -rf /"})
    with pytest.raises(ActionEngineError):
        engine.get_tool("arbitrary_eval")


def test_filename_sanitization_prevents_traversal():
    assert sanitize_filename("../../etc/passwd") == "passwd.md"
    assert sanitize_filename("My Study Plan!! (v1)") == "My_Study_Plan_v1.md"
    assert sanitize_filename("") == "donesprint_output.md"


def test_all_three_actions_require_approval_and_save_safely(tmp_path):
    db = Database(db_path=tmp_path / "a.db")
    gen_dir = tmp_path / "gen"
    ai = _StubAI(
        {
            "title": "Python Interview Prep Sheet",
            "explanation": "10 targeted Python questions with strong answer cues.",
            "suggested_filename": "../evil_dir/python_interview.md",
            "content_markdown": "# Python Interview Prep\n\n1. Explain generators vs lists.",
        }
    )
    engine = ActionEngineService(ai_client=ai, db=db, output_dir=gen_dir)

    # 1. Interview questions
    p1 = engine.propose_action(
        "generate_interview_questions",
        {"role_or_topic": "Python Backend", "experience_level": "Intermediate", "question_count": 5},
    )
    assert p1.approved is False
    assert p1.filename == "python_interview.md"
    assert not (gen_dir / "python_interview.md").exists()  # NOT saved before approval!

    # Unapproved save must fail
    with pytest.raises(ActionEngineError):
        engine.approve_and_save(p1, user_approved=False)

    # Approved save succeeds inside user-scoped generated/ directory
    saved = engine.approve_and_save(p1, user_approved=True)
    assert saved.approved is True
    assert saved.saved_path is not None
    saved_file = Path(saved.saved_path)
    assert saved_file.is_file()
    assert gen_dir.resolve() in saved_file.parents

    # Duplicate filename auto-suffixes instead of silently overwriting
    saved2 = engine.approve_and_save(p1, user_approved=True)
    assert saved2.filename == "python_interview_2.md"

    # 2. README
    p2 = engine.propose_action(
        "create_project_readme",
        {
            "project_name": "DoneSprint",
            "description": "AI execution partner that fights procrastination.",
            "tech_stack": "Python, Streamlit, SQLite",
        },
    )
    assert p2.action_type == "create_project_readme"

    # 3. Study plan
    p3 = engine.propose_action(
        "create_study_plan",
        {
            "subject_or_goal": "DBMS Exam",
            "topics": "SQL, Normalization, Indexing, Transactions",
            "timeframe_days": 5,
            "daily_minutes": 60,
        },
    )
    assert p3.action_type == "create_study_plan"

    # 4. Document action guide (resumes, assignments, reports)
    p4 = engine.propose_action(
        "create_action_guide",
        {
            "document_title": "Software Engineer Resume",
            "task_goal": "Refine resume into coherent career narrative",
            "document_type": "Resume / CV",
        },
    )
    assert p4.action_type == "create_action_guide"

    # Delete removes DB row & file
    assert engine.delete_saved_action(saved.record_id) is True
    assert not saved_file.exists()


def test_recommend_action_heuristic():
    assert recommend_action_for_task("Prepare for Python interview") == "generate_interview_questions"
    assert recommend_action_for_task("Refine my resume into a career narrative") == "create_action_guide"
    assert recommend_action_for_task("Complete my situational learning assignment") == "create_action_guide"
    assert recommend_action_for_task("Build README for my college project") == "create_project_readme"
    assert recommend_action_for_task("Study 3 chapters for exam") == "create_study_plan"
    assert recommend_action_for_task("Clean my desk") == "none"

"""Unit tests for the central ToolRegistry and structural output verifiers (Milestone 5)."""

from __future__ import annotations

import pytest

from services.tool_registry import ToolRegistryError, get_tool_registry


def test_default_registry_contains_all_ten_tools():
    reg = get_tool_registry()
    names = {t.name for t in reg.list_tools()}
    assert names == {
        "generate_interview_questions",
        "create_project_readme",
        "create_study_plan",
        "create_action_guide",
        "create_document",
        "build_interview_package",
        "create_schedule_plan",
        "audit_project_workspace",
        "organize_workspace_files",
        "execute_checklist",
    }
    for t in reg.list_tools():
        assert t.side_effect is True
        assert t.requires_approval is True
        assert t.preview_fn is not None
        assert t.execute_fn is not None
        assert t.verifier is not None


def test_registry_rejects_unknown_or_unsafe_tools():
    reg = get_tool_registry()
    with pytest.raises(ToolRegistryError):
        reg.get("run_shell_command")
    with pytest.raises(ToolRegistryError):
        reg.validate_args("eval_python", {"code": "print(1)"})


def test_registry_validates_pydantic_args():
    reg = get_tool_registry()
    clean = reg.validate_args(
        "generate_interview_questions",
        {"role_or_topic": "Python Dev", "question_count": 5},
    )
    assert clean["experience_level"] == "Intermediate"
    assert clean["question_count"] == 5

    guide_clean = reg.validate_args(
        "create_action_guide",
        {"document_title": "Backend Resume", "task_goal": "Refine resume into coherent career narrative"},
    )
    assert guide_clean["document_type"] == "General Document"

    pkg_clean = reg.validate_args(
        "build_interview_package",
        {"target_role": "Backend Engineer", "hours_until_interview": 16},
    )
    assert pkg_clean["experience_level"] == "Intermediate"

    sched_clean = reg.validate_args(
        "create_schedule_plan",
        {"goal_title": "Exam Prep", "tasks_to_schedule": "Review SQL\nPractice Joins"},
    )
    assert sched_clean["export_ics"] is True

    audit_clean = reg.validate_args(
        "audit_project_workspace",
        {"workspace_dir": "/tmp/sample_proj"},
    )
    assert audit_clean["max_files"] == 120

    with pytest.raises(ToolRegistryError):
        reg.validate_args("generate_interview_questions", {"role_or_topic": "x", "question_count": 999})
    with pytest.raises(ToolRegistryError):
        reg.validate_args("organize_workspace_files", {"workspace_dir": ""})


def test_describe_for_llm_includes_tools_and_schemas():
    text = get_tool_registry().describe_for_llm()
    for name in (
        "generate_interview_questions",
        "create_project_readme",
        "create_study_plan",
        "create_action_guide",
        "create_document",
        "build_interview_package",
        "create_schedule_plan",
        "audit_project_workspace",
        "organize_workspace_files",
        "execute_checklist",
    ):
        assert name in text
    assert "requires user approval: True" in text


def test_verifiers_pass_and_catch_incomplete_or_leaked_outputs(tmp_path):
    reg = get_tool_registry()

    # 1. Interview questions: valid
    iq_file = tmp_path / "iq.md"
    iq_good = (
        "# Python Interview Questions\n\n"
        "## 1. What is a generator in Python?\n"
        "**Strong answer covers:** Lazy evaluation with `yield` and lower memory use.\n\n"
        "## 2. How do decorators work?\n"
        "**Strong answer covers:** Higher-order functions wrapping another callable.\n\n"
        "## 3. What is the difference between a list and a tuple?\n"
        "**Strong answer covers:** Mutability, memory footprint, and hashability.\n"
    )
    iq_file.write_text(iq_good, encoding="utf-8")
    assert reg.verify_output("generate_interview_questions", iq_file, iq_good).verified is True

    # Interview questions: leaked secret fails!
    iq_bad = iq_good + "\nSARVAM_API_KEY=real_secret_value_123456\n"
    assert reg.verify_output("generate_interview_questions", iq_file, iq_bad).verified is False

    # 2. README: valid vs missing setup
    rm_file = tmp_path / "README.md"
    rm_good = (
        "# DoneSprint\n\n"
        "## Features\n- Task analysis\n- Focus sprint\n\n"
        "## Quick Start / Installation\nRun `pip install -r requirements.txt` and `streamlit run app.py`.\n"
    )
    rm_file.write_text(rm_good, encoding="utf-8")
    assert reg.verify_output("create_project_readme", rm_file, rm_good).verified is True

    rm_bad = "# Hello\n\nJust a short placeholder paragraph with no real sections at all here.\n"
    assert reg.verify_output("create_project_readme", rm_file, rm_bad).verified is False

    # 3. Study plan: valid vs missing schedule
    sp_file = tmp_path / "study.md"
    sp_good = (
        "# 5-Day Python Study Plan\n\n"
        "| Day | Topic | Task | Checkpoint |\n"
        "| --- | --- | --- | --- |\n"
        "| Day 1 | Decorators | Write 2 wrappers | Active recall quiz |\n"
        "| Day 2 | Generators | Refactor loop | 15-minute sprint |\n"
    )
    sp_file.write_text(sp_good, encoding="utf-8")
    assert reg.verify_output("create_study_plan", sp_file, sp_good).verified is True

    sp_bad = "# Notes\n\nSome random paragraphs talking about Python concepts with no structured days or checkpoints.\n"
    assert reg.verify_output("create_study_plan", sp_file, sp_bad).verified is False

    # 4. Document action guide: valid vs misaligned/unstructured
    ag_file = tmp_path / "resume_guide.md"
    ag_good = (
        "# Backend Resume Refinement Guide\n\n"
        "## Executive Summary\nLead with measurable backend impact and Python/SQL systems.\n\n"
        "## Section-by-Section Rewrites\n"
        "- Built REST APIs handling [X] requests/day using FastAPI and PostgreSQL.\n"
        "- Reduced query latency by [Y]% via composite indexing.\n\n"
        "## First 15-Minute Starter Drill\n"
        "Rewrite your top 2 project bullets with action verbs and verified outcomes.\n"
    )
    ag_file.write_text(ag_good, encoding="utf-8")
    assert reg.verify_output(
        "create_action_guide",
        ag_file,
        ag_good,
        {"document_title": "Backend Resume", "task_goal": "Refine resume narrative"},
    ).verified is True

    ag_bad = "# Draft\n\nA generic unrelated paragraph without structure or matching content whatsoever here today.\n"
    assert reg.verify_output(
        "create_action_guide",
        ag_file,
        ag_bad,
        {"document_title": "Backend Resume", "task_goal": "Refine resume narrative"},
    ).verified is False

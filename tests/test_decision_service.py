"""Unit tests for Milestone 15 Sarvam Prism Decisions API service (mocked)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from database.db import Database
from services.decision_service import DecisionService, DecisionValidationError
from services.sarvam_client import SarvamClientService, SarvamServiceError


def _make_service(tmp_path: Path, response=None, side_effect=None):
    db = Database(tmp_path / "test.db")
    sdk = MagicMock()
    if side_effect is not None:
        sdk.decisions.create.side_effect = side_effect
    else:
        sdk.decisions.create.return_value = response
    ai = SarvamClientService(api_key="test-key", db=db, sdk_client=sdk)
    svc = DecisionService(ai_client=ai, db=db)
    return svc, sdk, db


def test_evaluate_task_uses_top_probability_and_never_bypasses_approval(tmp_path: Path):
    resp = SimpleNamespace(
        answers={
            "task_category": SimpleNamespace(
                type="choice", choice="interview_prep", confidence=0.80,
                probabilities={"interview_prep": 0.96, "coding_project": 0.04},
            ),
            "recommended_tool": SimpleNamespace(
                type="choice", choice="generate_interview_questions", confidence=0.88,
                probabilities={"generate_interview_questions": 0.95, "none": 0.05},
            ),
            "input_modality": SimpleNamespace(
                type="choice", choice="normal_text", confidence=0.90,
                probabilities={"normal_text": 0.94, "document_extraction": 0.06},
            ),
            "ambiguity": SimpleNamespace(
                type="score", score=0.4, confidence=0.8,
                legend={"0": "very_clear", "1": "clear", "2": "moderate", "3": "ambiguous", "4": "very_ambiguous"},
            ),
            "risk": SimpleNamespace(
                type="score", score=0.2, confidence=0.9,
                legend={"0": "low", "1": "moderate", "2": "elevated", "3": "high"},
            ),
            "needs_clarification": SimpleNamespace(type="noul", noul=0.12),
        },
        usage=SimpleNamespace(input_tokens=210, output_tokens=0),
    )
    svc, sdk, db = _make_service(tmp_path, response=resp)
    res = svc.evaluate_task("Generate 5 intermediate Python backend interview questions.")
    assert res.model == "sarvam-prism"
    assert res.recommended_tool == "generate_interview_questions"
    assert res.recommended_tool_prob == 0.95
    assert res.high_confidence_route is True
    assert res.needs_clarification is False
    # Hard safety invariant: even at 95% probability, approval is NEVER bypassed!
    assert res.requires_user_approval is True
    assert sdk.decisions.create.call_args.kwargs["model"] == "sarvam-prism"

    logs = svc.list_recent_decisions()
    assert len(logs) == 1
    assert logs[0]["decision_type"] == "task_routing"
    assert logs[0]["status"] == "success"
    assert logs[0]["input_tokens"] == 210
    assert db.get_api_usage_summary()["total_calls"] == 1


def test_evaluate_plan_quality_never_allows_auto_execute(tmp_path: Path):
    resp = SimpleNamespace(
        answers={
            "plan_quality": SimpleNamespace(
                type="score", score=3.8, confidence=0.9,
                legend={"0": "poor", "1": "weak", "2": "acceptable", "3": "good", "4": "excellent"},
            ),
            "scope_realistic": SimpleNamespace(type="noul", noul=0.99),
            "risk": SimpleNamespace(
                type="score", score=0.1, confidence=0.9,
                legend={"0": "low", "1": "moderate", "2": "elevated", "3": "high"},
            ),
            "needs_human_review": SimpleNamespace(type="noul", noul=0.05),
        },
        usage=SimpleNamespace(input_tokens=180, output_tokens=0),
    )
    svc, _, _ = _make_service(tmp_path, response=resp)
    res = svc.evaluate_plan_quality(
        {
            "goal": "Prepare README and interview questions",
            "summary": "2-step plan",
            "steps": [{"step_id": "s1", "title": "README", "tool_name": "create_project_readme", "arguments": {}}],
        }
    )
    assert res.plan_quality_label == "excellent"
    assert res.scope_realistic is True
    assert res.can_auto_execute is False  # Hard safety invariant!
    assert svc.list_recent_decisions()[0]["decision_type"] == "plan_quality"


def test_classify_outcome_and_error_logging(tmp_path: Path):
    resp = SimpleNamespace(
        answers={
            "outcome_class": SimpleNamespace(
                type="choice", choice="partial_progress", confidence=0.72,
                probabilities={"partial_progress": 0.84, "blocked": 0.16},
            ),
            "follow_up_needed": SimpleNamespace(type="noul", noul=0.78),
        },
        usage=SimpleNamespace(input_tokens=95, output_tokens=0),
    )
    svc, _, _ = _make_service(tmp_path, response=resp)
    out = svc.classify_execution_outcome(
        task_summary="Write FastAPI README",
        outcome_note="Finished setup section, stuck on deployment notes",
        completed_steps=2,
        total_steps=4,
    )
    assert out.outcome_class == "partial_progress"
    assert out.follow_up_needed is True

    with pytest.raises(DecisionValidationError):
        svc.evaluate_task(" ")

    err = Exception("Rate limit")
    err.status_code = 429  # type: ignore[attr-defined]
    svc_err, _, _ = _make_service(tmp_path / "err", side_effect=err)
    with pytest.raises(SarvamServiceError, match="429"):
        svc_err.evaluate_task("Finish college assignment")
    failed = svc_err.list_recent_decisions()
    assert failed[0]["status"] == "failed"
    assert failed[0]["needs_human_review"] == 1

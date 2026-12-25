"""Unit tests for ProcrastinationDetectorService (Feature 2)."""

from __future__ import annotations

import pytest

from services.models import ALLOWED_BLOCKERS
from services.procrastination_detector import (
    ProcrastinationDetectorService,
    get_blocker_meta,
)


class _StubDetectorAI:
    def __init__(self, blocker_value: str):
        self.blocker_value = blocker_value

    def chat_json(self, messages, schema, **kwargs):
        return schema.model_validate(
            {
                "task_summary": "Write resume summary",
                "detected_blocker": self.blocker_value,
                "blocker_explanation": "Rewriting the first sentence repeatedly signals perfectionism friction.",
                "confidence_level": 0.79,
                "confidence_label": "high",
                "recommended_intervention": "Draft an intentionally rough 2-sentence version in 3 minutes.",
                "action_steps": [
                    "List 3 core skills",
                    "Write 2 ugly draft sentences",
                    "Trim fluff once",
                ],
                "first_action": "Write 3 bullet points of past work right now.",
                "estimated_time": "15 minutes",
                "success_criteria": "One saved 2-sentence resume summary draft.",
            }
        )


def test_supported_categories_exact_eight():
    cats = ProcrastinationDetectorService.supported_categories()
    assert len(cats) == 8
    assert cats == ALLOWED_BLOCKERS


def test_detect_blocker_normalizes_and_returns_metadata():
    svc = ProcrastinationDetectorService(ai_client=_StubDetectorAI("perfectionism"))
    report = svc.detect_blocker("Write my resume summary", feeling_note="I keep restarting")
    assert report.detected_blocker == "Fear of failure"
    meta = get_blocker_meta(report.detected_blocker)
    assert "color" in meta and "short_tactic" in meta


def test_detect_blocker_rejects_empty_input():
    svc = ProcrastinationDetectorService(ai_client=_StubDetectorAI("Lack of clarity"))
    with pytest.raises(ValueError):
        svc.detect_blocker("  ")

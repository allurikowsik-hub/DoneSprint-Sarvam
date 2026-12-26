"""Unit tests for Milestone 12 Mayura & Sarvam Translate service (mocked)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from database.db import Database
from services.sarvam_client import SarvamClientService, SarvamServiceError
from services.translation_service import (
    ALL_TRANSLATION_LANGUAGES,
    MAYURA_LANGUAGES,
    MAYURA_MAX_CHARS,
    SARVAM_TRANSLATE_MAX_CHARS,
    TranslationService,
    TranslationValidationError,
    get_preferred_translation_settings,
    select_translation_model,
    split_text_for_translation,
)


def _make_service(tmp_path: Path, translate_side_effect=None, translate_return=None, id_return=None):
    db = Database(tmp_path / "test.db")
    sdk = MagicMock()
    if translate_side_effect is not None:
        sdk.text.translate.side_effect = translate_side_effect
    elif translate_return is not None:
        sdk.text.translate.return_value = translate_return
    else:
        sdk.text.translate.return_value = SimpleNamespace(
            translated_text="అనువదించిన పాఠ్యం",
            source_language_code="en-IN",
            request_id="req-tr-001",
        )
    sdk.text.identify_language.return_value = id_return or SimpleNamespace(
        language_code="en-IN", script_code="Latn"
    )
    ai = SarvamClientService(api_key="test-key", db=db, sdk_client=sdk)
    svc = TranslationService(ai_client=ai, db=db)
    return svc, sdk, db


def test_language_coverage_and_model_routing():
    assert len(MAYURA_LANGUAGES) == 11
    assert len(ALL_TRANSLATION_LANGUAGES) == 23

    # Within Mayura 11 -> honors mayura:v1 + code-mixed mode
    m, mode, routed = select_translation_model(
        source_language="en-IN", target_language="te-IN", preferred_model="mayura:v1", mode="code-mixed"
    )
    assert (m, mode, routed) == ("mayura:v1", "code-mixed", False)

    # Extended language (Sanskrit) -> auto-routes to sarvam-translate:v1 formal
    m2, mode2, routed2 = select_translation_model(
        source_language="en-IN", target_language="sa-IN", preferred_model="mayura:v1", mode="modern-colloquial"
    )
    assert (m2, mode2, routed2) == ("sarvam-translate:v1", "formal", True)


def test_sentence_chunking_respects_model_limits():
    long_mayura = "Prepare one small Python topic today. " * 40
    chunks = split_text_for_translation(long_mayura, MAYURA_MAX_CHARS)
    assert len(chunks) >= 2
    assert all(len(c) <= MAYURA_MAX_CHARS for c in chunks)

    long_formal = "Complete your college report cleanly before Friday. " * 60
    f_chunks = split_text_for_translation(long_formal, SARVAM_TRANSLATE_MAX_CHARS)
    assert len(f_chunks) >= 2
    assert all(len(c) <= SARVAM_TRANSLATE_MAX_CHARS for c in f_chunks)


def test_translate_validation_and_passthrough(tmp_path: Path):
    svc, sdk, _ = _make_service(tmp_path)
    with pytest.raises(TranslationValidationError):
        svc.translate("   ", target_language="te-IN")
    with pytest.raises(TranslationValidationError):
        svc.translate("Hello", target_language="xx-YY")
    with pytest.raises(TranslationValidationError):
        svc.translate("Hello", target_language="te-IN", numerals_format="weird")

    same = svc.translate("Hello", source_language="en-IN", target_language="en-IN")
    assert same.model == "passthrough"
    assert same.translated_text == "Hello"
    sdk.text.translate.assert_not_called()


def test_auto_detect_with_sarvam_translate_and_logging(tmp_path: Path):
    svc, sdk, db = _make_service(tmp_path)
    res = svc.translate(
        "Finish the README by 26 Dec 2026 in 15 min.",
        source_language="auto",
        target_language="ur-IN",
        model="mayura:v1",
        mode="code-mixed",
        feature_context="task_input",
    )
    # Auto-routed to sarvam-translate:v1 and called identify_language first
    assert res.model == "sarvam-translate:v1"
    assert res.mode == "formal"
    assert res.auto_routed_model is True
    assert res.numerals_format == "international"
    assert sdk.text.identify_language.call_count == 1
    assert sdk.text.translate.call_args.kwargs["model"] == "sarvam-translate:v1"
    assert sdk.text.translate.call_args.kwargs["source_language_code"] == "en-IN"
    assert "mode" not in sdk.text.translate.call_args.kwargs

    rows = svc.list_recent_translations()
    assert len(rows) == 1
    assert rows[0]["status"] == "success"
    assert rows[0]["target_language"] == "ur-IN"
    assert rows[0]["feature_context"] == "task_input"
    assert db.get_api_usage_summary()["by_feature"][0]["feature"] == "translation"


def test_translate_agent_plan_never_mutates_tool_names_or_arguments(tmp_path: Path):
    def fake_translate(**kwargs):
        text = kwargs["input"]
        return SimpleNamespace(
            translated_text=" ||| ".join(f"[TE]{part.strip()}" for part in text.split("|||")),
            source_language_code="en-IN",
            request_id="req-plan-tr",
        )

    svc, _, _ = _make_service(tmp_path, translate_side_effect=fake_translate)
    original_plan = {
        "plan_id": "plan-123",
        "goal": "Prepare Python interview",
        "summary": "Generates questions and study plan",
        "steps": [
            {
                "step_id": "step_1",
                "title": "Generate Questions",
                "tool_name": "generate_interview_questions",
                "depends_on": [],
                "rationale": "Builds practice set",
                "arguments": {"role_or_topic": "Python Backend", "difficulty": "intermediate", "question_count": 5},
            }
        ],
    }
    tr, meta = svc.translate_agent_plan(original_plan, target_language="te-IN")
    assert meta.model == "mayura:v1"
    assert tr["goal"].startswith("[TE]")
    assert tr["steps"]["step_1"]["title"].startswith("[TE]")
    # Original structured execution object MUST remain completely untouched
    assert original_plan["steps"][0]["tool_name"] == "generate_interview_questions"
    assert original_plan["steps"][0]["step_id"] == "step_1"
    assert original_plan["steps"][0]["arguments"]["role_or_topic"] == "Python Backend"


def test_error_preserves_original_and_logs_failure(tmp_path: Path):
    err = Exception("Rate limited")
    err.status_code = 429  # type: ignore[attr-defined]
    svc, _, _ = _make_service(tmp_path, translate_side_effect=err)
    with pytest.raises(SarvamServiceError, match="429"):
        svc.translate("Finish unit tests", target_language="hi-IN")
    rows = svc.list_recent_translations()
    assert len(rows) == 1
    assert rows[0]["status"] == "failed"
    assert rows[0]["original_text"] == "Finish unit tests"


def test_preferred_translation_settings(tmp_path: Path):
    db = Database(tmp_path / "prefs.db")
    assert get_preferred_translation_settings(db)["preferred_language"] == "en-IN"
    db.set_setting("preferred_language", "te-IN")
    db.set_setting("translation_model", "mayura:v1")
    db.set_setting("translation_mode", "modern-colloquial")
    assert get_preferred_translation_settings(db) == {
        "preferred_language": "te-IN",
        "translation_model": "mayura:v1",
        "translation_mode": "modern-colloquial",
    }

"""Unit tests for Milestone 14 EmbeddingGemma 2 Semantic Memory service (mocked)."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from database.db import Database, utc_now_iso
from services.embedding_service import (
    DOCUMENT_PREFIX,
    EXPECTED_DIMENSIONS,
    QUERY_PREFIX,
    EmbeddingService,
    EmbeddingValidationError,
    apply_document_prefix,
    apply_query_prefix,
    cosine_similarity,
)
from services.history_service import HistoryService
from services.sarvam_client import SarvamClientService


def _unit_vec(axis: int, dims: int = EXPECTED_DIMENSIONS) -> list[float]:
    v = [0.0] * dims
    v[axis] = 1.0
    return v


def _blend_vec(weights: dict[int, float], dims: int = EXPECTED_DIMENSIONS) -> list[float]:
    v = [0.0] * dims
    for k, w in weights.items():
        v[k] = float(w)
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def _make_service(tmp_path: Path, post_fn=None):
    db = Database(tmp_path / "test.db")
    ai = MagicMock(spec=SarvamClientService)
    ai.resolve_model_id.return_value = "embeddinggemma-2"
    ai.translate_error.side_effect = lambda exc: f"Friendly: {exc}"
    if post_fn is not None:
        ai.post_token_factory_json.side_effect = post_fn
    svc = EmbeddingService(ai_client=ai, db=db)
    return svc, ai, db


def test_mandatory_prefixes_and_cosine_math():
    assert apply_document_prefix("Sprint notes") == f"{DOCUMENT_PREFIX}Sprint notes"
    assert apply_query_prefix("interview nerves") == f"{QUERY_PREFIX}interview nerves"
    # Idempotent prefixing
    assert apply_document_prefix(f"{DOCUMENT_PREFIX}abc").count(DOCUMENT_PREFIX) == 1

    assert cosine_similarity(_unit_vec(0), _unit_vec(0)) == pytest.approx(1.0)
    assert cosine_similarity(_unit_vec(0), _unit_vec(1)) == pytest.approx(0.0)
    assert cosine_similarity([], []) == 0.0


def test_embed_texts_enforces_prefix_no_dimensions_param_and_768_dim(tmp_path: Path):
    captured = {}

    def fake_post(path, payload, timeout=None):
        captured["path"] = path
        captured["payload"] = payload
        return {
            "data": [{"index": 0, "embedding": _unit_vec(0)}],
            "usage": {"prompt_tokens": 12, "total_tokens": 12},
        }

    svc, ai, _ = _make_service(tmp_path, post_fn=fake_post)
    vecs = svc.embed_texts(["Complete Python README"], is_query=False)
    assert len(vecs) == 1 and len(vecs[0]) == EXPECTED_DIMENSIONS
    assert captured["path"] == "/v2/embeddings"
    assert "dimensions" not in captured["payload"]
    assert captured["payload"]["model"] == "embeddinggemma-2"
    assert captured["payload"]["input"][0].startswith(DOCUMENT_PREFIX)
    ai.record_usage.assert_called_once()

    # Reject wrong dimensionality
    svc_bad, _, _ = _make_service(
        tmp_path / "bad",
        post_fn=lambda p, pl, timeout=None: {"data": [{"index": 0, "embedding": [0.1, 0.2]}]},
    )
    with pytest.raises(EmbeddingValidationError, match="768"):
        svc_bad.embed_texts(["hello"], is_query=True)


def test_reindex_deduplication_and_semantic_search(tmp_path: Path):
    def fake_post(path, payload, timeout=None):
        items = []
        for idx, text in enumerate(payload["input"]):
            low = text.lower()
            if "interview" in low:
                vec = _blend_vec({0: 0.95, 1: 0.2})
            elif "database" in low or "sql" in low:
                vec = _blend_vec({2: 0.95, 3: 0.2})
            else:
                vec = _blend_vec({4: 1.0})
            items.append({"index": idx, "embedding": vec})
        return {"data": items, "usage": {"prompt_tokens": 40, "total_tokens": 40}}

    svc, ai, db = _make_service(tmp_path, post_fn=fake_post)

    # Seed historical records across all 3 types
    now = utc_now_iso()
    db.insert_row(
        "task_analyses",
        {
            "raw_task": "Prepare Python interview decorators",
            "extra_context": "",
            "task_summary": "Interview prep",
            "complexity": "medium",
            "detected_blocker": "Overwhelming task",
            "blocker_explanation": "Too broad",
            "confidence_level": 0.85,
            "confidence_label": "high",
            "recommended_intervention": "Pick 1 topic",
            "missing_information_json": "[]",
            "action_steps_json": "[]",
            "first_action": "Write 1 decorator example",
            "estimated_time": "20m",
            "success_criteria": "Done",
            "suggested_action_tool": "none",
            "created_at": now,
        },
    )
    db.insert_row(
        "sprints",
        {
            "task_name": "Database SQL assignment",
            "sprint_objective": "Write SQL joins",
            "distraction_rule": "No phone",
            "success_criteria": "3 queries",
            "detected_blocker": "Lack of clarity",
            "planned_duration_sec": 900,
            "actual_duration_sec": 600,
            "start_time": now,
            "completed_steps": 3,
            "total_steps": 3,
            "outcome": "completed",
            "reflection": "Worked great",
            "status": "completed",
            "source": "ai",
        },
    )

    first_run = svc.reindex_all_history()
    assert first_run["indexed"] == 2
    assert first_run["skipped"] == 0
    assert first_run["total_memories"] == 2

    # Second reindex skips unchanged records (0 extra embedding API calls!)
    calls_before = ai.post_token_factory_json.call_count
    second_run = svc.reindex_all_history()
    assert second_run["indexed"] == 0
    assert second_run["skipped"] == 2
    assert ai.post_token_factory_json.call_count == calls_before

    # Semantic search ranks interview record first and enforces query prefix
    matches = svc.search_similar("interview nerves", top_k=2, min_score=0.2)
    assert len(matches) >= 1
    assert matches[0].source_type == "task_analysis"
    assert matches[0].similarity > 0.9
    last_sent = ai.post_token_factory_json.call_args.args[1]["input"][0]
    assert last_sent.startswith(QUERY_PREFIX)


def test_history_service_combines_deterministic_and_falls_back_gracefully(tmp_path: Path):
    db = Database(tmp_path / "hist.db")
    hist = HistoryService(db=db)
    # Seed 1 sprint
    sid = hist.create_sprint(
        task_name="Python interview prep",
        sprint_objective="Practice 3 questions",
        distraction_rule="Silent phone",
        success_criteria="3 done",
        steps=["Read q1", "Read q2"],
        detected_blocker="Fear of failure",
    )
    hist.finalize_sprint(
        sprint_id=sid,
        actual_duration_sec=480,
        outcome="Completed the planned action",
        reflection="Felt calmer",
        completed_steps=2,
        total_steps=2,
    )

    # Empty semantic_memories table -> 0 embedding calls, still returns deterministic memory!
    ctx = hist.format_context_for_prompt("python interview", limit=3, use_semantic=True)
    assert "Python interview prep" in ctx
    assert "Fear of failure" in ctx

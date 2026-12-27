"""Unit tests for SarvamClientService error handling, JSON extraction, and validation."""

from __future__ import annotations

from types import SimpleNamespace
import pytest

from database.db import Database
from services.models import TaskAnalysisResult
from services.sarvam_client import (
    SarvamClientService,
    SarvamConfigError,
    SarvamResponseError,
    extract_json_object,
)


def _mock_response(content: str, prompt_tokens: int = 40, completion_tokens: int = 60):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


class _FakeChat:
    def __init__(self, reply: str | Exception):
        self._reply = reply

    def completions_v2(self, **kwargs):
        if isinstance(self._reply, Exception):
            raise self._reply
        return _mock_response(self._reply)


class _FakeSDK:
    def __init__(self, reply: str | Exception):
        self.chat = _FakeChat(reply)


def test_extract_json_with_markdown_fence():
    raw = 'Here is the analysis:\n```json\n{"task_summary": "Study Python", "ok": true}\n```'
    parsed = extract_json_object(raw)
    assert parsed["task_summary"] == "Study Python"


def test_extract_json_empty_and_invalid():
    with pytest.raises(SarvamResponseError):
        extract_json_object("")
    with pytest.raises(SarvamResponseError):
        extract_json_object("no json here at all")
    with pytest.raises(SarvamResponseError):
        extract_json_object("{bad json: }")


def test_missing_api_key_raises_config_error(tmp_path):
    db = Database(db_path=tmp_path / "t.db")
    svc = SarvamClientService(api_key="", db=db)
    assert svc.is_configured() is False
    with pytest.raises(SarvamConfigError):
        svc.chat_text([{"role": "user", "content": "hi"}])


def test_chat_json_validates_and_logs_usage(tmp_path):
    db = Database(db_path=tmp_path / "t.db")
    valid_json = """
    {
        "task_summary": "Prepare for a Python backend interview",
        "complexity": "high",
        "detected_blocker": "overwhelm",
        "blocker_explanation": "Interview prep feels huge without a narrowed topic list.",
        "confidence_level": 82,
        "confidence_label": "high",
        "recommended_intervention": "Slice prep into one 15-minute topic block.",
        "missing_information": ["Target seniority level"],
        "action_steps": ["Pick top 3 weak topics", "Write 5 Q&A bullets", "Practice out loud"],
        "first_action": "Write down the 3 Python topics you fear most in a blank note.",
        "estimated_time": "2 hours across 4 sprints",
        "success_criteria": "10 interview questions answered out loud without notes.",
        "suggested_action_tool": "generate_interview_questions"
    }
    """
    svc = SarvamClientService(api_key="test-key", db=db, sdk_client=_FakeSDK(valid_json))
    result = svc.chat_json(
        [{"role": "user", "content": "Python interview"}],
        schema=TaskAnalysisResult,
        feature="task_analysis",
    )
    assert result.detected_blocker == "Overwhelming task"
    assert result.confidence_level == pytest.approx(0.82)
    assert result.suggested_action_tool == "generate_interview_questions"

    usage = db.get_api_usage_summary()
    assert usage["total_calls"] == 1
    assert usage["successful_calls"] == 1
    assert usage["total_tokens"] == 100


def test_chat_json_rejects_schema_invalid_output(tmp_path):
    db = Database(db_path=tmp_path / "t.db")
    svc = SarvamClientService(api_key="test-key", db=db, sdk_client=_FakeSDK('{"task_summary": "hi"}'))
    with pytest.raises(SarvamResponseError):
        svc.chat_json([{"role": "user", "content": "x"}], schema=TaskAnalysisResult)
    usage = db.get_api_usage_summary()
    assert usage["failed_calls"] == 1


def test_api_error_translation_does_not_crash(tmp_path):
    db = Database(db_path=tmp_path / "t.db")

    class FakeAuthErr(Exception):
        status_code = 401

    svc = SarvamClientService(api_key="bad", db=db, sdk_client=_FakeSDK(FakeAuthErr("secret-key-leak")))
    with pytest.raises(Exception) as exc_info:
        svc.chat_text([{"role": "user", "content": "hello"}])
    assert "401" in str(exc_info.value)
    assert "secret-key-leak" not in str(exc_info.value)


def test_extract_json_handles_think_tags_nested_fences_and_raw_newlines():
    # 1. <think> block + outer fence + inner fenced code block inside content_markdown
    raw_nested = (
        "<think>Planning the resume guide carefully...</think>\n"
        "```json\n"
        '{"title": "Guide", "explanation": "ok", "suggested_filename": "guide.md", '
        '"content_markdown": "# Guide\\n```python\\nprint(1)\\n```\\nDone"}\n'
        "```"
    )
    parsed = extract_json_object(raw_nested)
    assert parsed["title"] == "Guide"
    assert "```python" in parsed["content_markdown"]

    # 2. Valid outer JSON containing an inner ```json block (must NOT hijack outer JSON)
    raw_inner_json = (
        '{"title": "API", "explanation": "ok", "suggested_filename": "api.md", '
        '"content_markdown": "Example:\\n```json\\n{\\"inner\\": true}\\n```\\nEnd"}'
    )
    parsed_inner = extract_json_object(raw_inner_json)
    assert parsed_inner["title"] == "API"
    assert parsed_inner["suggested_filename"] == "api.md"

    # 3. Literal unescaped newline inside JSON string value (handled via strict=False)
    raw_newline = '{"title": "Resume Guide",\n"content_markdown": "# Line 1\nLine 2"}'
    parsed_nl = extract_json_object(raw_newline)
    assert parsed_nl["title"] == "Resume Guide"
    assert "Line 2" in parsed_nl["content_markdown"]


def test_chat_json_surfaces_length_truncation_honestly(tmp_path):
    class _TruncatedChat:
        def completions_v2(self, **kwargs):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="length",
                        message=SimpleNamespace(content='{"task_summary": "cut off'),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=20, completion_tokens=1600, total_tokens=1620),
            )

    class _TruncatedSDK:
        def __init__(self):
            self.chat = _TruncatedChat()

    db = Database(db_path=tmp_path / "t.db")
    svc = SarvamClientService(api_key="test-key", db=db, sdk_client=_TruncatedSDK())
    with pytest.raises(SarvamResponseError) as exc_info:
        svc.chat_json([{"role": "user", "content": "x"}], schema=TaskAnalysisResult)
    assert "cut off" in str(exc_info.value).lower()
    assert "token limit" in str(exc_info.value).lower()


def test_post_token_factory_json_extracts_error_body(tmp_path, monkeypatch):
    import httpx

    db = Database(db_path=tmp_path / "t.db")
    svc = SarvamClientService(api_key="test-key", db=db)

    def fake_post(url, headers=None, json=None, timeout=None):
        req = httpx.Request("POST", url)
        return httpx.Response(
            400,
            json={"code": "INVALID_INPUT", "message": "Embedding input exceeds model context window"},
            request=req,
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    with pytest.raises(Exception) as exc_info:
        svc.post_token_factory_json("/v2/embeddings", {"model": "embeddinggemma-2", "input": ["x"]})
    assert exc_info.value.status_code == 400
    assert "INVALID_INPUT" in exc_info.value.body
    assert "context window" in exc_info.value.body



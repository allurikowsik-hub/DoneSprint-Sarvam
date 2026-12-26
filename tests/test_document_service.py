"""Unit tests for Milestone 13 Sarvam Vision Document AI service (mocked)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from database.db import Database
from services.document_service import (
    DocumentService,
    DocumentValidationError,
    build_task_prompt_from_extraction,
    sanitize_upload_filename,
    validate_document_bytes,
)
from services.sarvam_client import SarvamClientService, SarvamServiceError

FAKE_PDF = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF"
FAKE_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRFAKEPNGDATA"
FAKE_JPG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00FAKEJPEG"


def _make_service(tmp_path: Path):
    db = Database(tmp_path / "test.db")
    sdk = MagicMock()
    ai = SarvamClientService(api_key="test-key", db=db, sdk_client=sdk)
    svc = DocumentService(ai_client=ai, db=db, uploads_dir=tmp_path / "uploads")
    return svc, sdk, db


def test_filename_sanitization_and_document_validation():
    assert sanitize_upload_filename("../../etc/assignment 1.pdf") == "assignment_1.pdf"

    name, mime = validate_document_bytes(FAKE_PDF, "homework.pdf", "application/pdf")
    assert (name, mime) == ("homework.pdf", "application/pdf")

    name2, mime2 = validate_document_bytes(FAKE_PNG, "notes.png", "image/png")
    assert (name2, mime2) == ("notes.png", "image/png")

    name3, mime3 = validate_document_bytes(FAKE_JPG, "scan.jpeg", "image/jpeg")
    assert (name3, mime3) == ("scan.jpeg", "image/jpeg")

    with pytest.raises(DocumentValidationError, match="Unsupported file format"):
        validate_document_bytes(b"hello world 12345678", "script.exe")

    with pytest.raises(DocumentValidationError, match="does not match"):
        validate_document_bytes(b"NOT_A_REAL_PDF_HEADER_12345", "fake.pdf", "application/pdf")

    with pytest.raises(DocumentValidationError, match="empty"):
        validate_document_bytes(b"", "empty.pdf")


def test_parse_lifecycle_poll_zip_fallback_and_confirmation(tmp_path: Path):
    svc, sdk, db = _make_service(tmp_path)
    sdk.doc_ai.parse.return_value = SimpleNamespace(job_id="job-parse-1", status="pending")
    sdk.doc_ai.get_status.side_effect = [
        SimpleNamespace(job_id="job-parse-1", status="processing", progress=50, phase="ocr", error=None),
        SimpleNamespace(job_id="job-parse-1", status="completed", progress=100, phase="done", error=None),
    ]
    sdk.doc_ai.get_results.return_value = SimpleNamespace(documents=[])

    # Build a fake ZIP containing Markdown output
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("page_1.md", "# Assignment 1\nBuild a FastAPI CRUD API by Friday.")
    zip_bytes = zbuf.getvalue()
    sdk.doc_ai.get_download_url.return_value = SimpleNamespace(url="https://example.com/out.zip", headers={})

    job = svc.submit_parse_job(FAKE_PDF, "assignment.pdf", language_code="en-IN", output_format="md")
    assert job.job_id == "job-parse-1"
    assert job.is_terminal is False

    term = svc.poll_until_terminal(job.job_id, max_wait_sec=5, poll_interval_sec=0.1)
    assert term.status == "completed"
    assert term.is_terminal is True

    mock_resp = MagicMock()
    mock_resp.read.return_value = zip_bytes
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False
    with patch("urllib.request.urlopen", return_value=mock_resp):
        ext = svc.fetch_and_save_result(job.job_id, output_format="md")

    assert "FastAPI CRUD API" in ext.extracted_text
    assert ext.page_count == 1
    assert ext.confirmed_by_user is False
    assert "doc:assignment.pdf" in ext.source_reference

    # Never confirmed until explicitly confirmed
    svc.mark_extraction_confirmed(ext.extraction_id, linked_analysis_id=42)
    rows = svc.list_recent_extractions()
    assert rows[0]["confirmed_by_user"] == 1
    assert rows[0]["linked_analysis_id"] == 42
    assert db.get_api_usage_summary()["total_calls"] == 2


def test_extract_lifecycle_partial_and_prompt_builder(tmp_path: Path):
    svc, sdk, _ = _make_service(tmp_path)
    sdk.doc_ai.extract.return_value = SimpleNamespace(job_id="job-ext-1", status="pending")
    sdk.doc_ai.get_status.return_value = SimpleNamespace(
        job_id="job-ext-1", status="partially_completed", progress=80, phase="done", error="Page 2 blurry"
    )
    extracted_payload = {
        "title": "DBMS Lab Assignment",
        "summary": "Normalize 3 tables and write 5 SQL queries.",
        "deadline": "30 Dec 2026",
        "requirements": ["3NF schema diagram", "5 SQL join queries"],
        "deliverables": ["PDF report", "SQL file"],
    }
    sdk.doc_ai.get_results.return_value = SimpleNamespace(
        result=extracted_payload, documents=[{"id": "d1"}]
    )

    job = svc.submit_extract_job(FAKE_PNG, "dbms_lab.png", language_code="en-IN", mode="basic")
    st_obj = svc.check_job_status(job.job_id)
    assert st_obj.status == "partially_completed"
    ext = svc.fetch_and_save_result(job.job_id)
    assert ext.is_partial is True
    assert ext.structured_data["title"] == "DBMS Lab Assignment"

    prompt = build_task_prompt_from_extraction(ext)
    assert "DBMS Lab Assignment" in prompt
    assert "30 Dec 2026" in prompt
    assert "3NF schema diagram" in prompt


def test_timeout_and_failed_job_handling(tmp_path: Path):
    svc, sdk, _ = _make_service(tmp_path)
    sdk.doc_ai.parse.return_value = SimpleNamespace(job_id="job-fail-1", status="pending")
    sdk.doc_ai.get_status.return_value = SimpleNamespace(
        job_id="job-fail-1", status="failed", progress=0, phase="ocr", error="Corrupted page"
    )

    job = svc.submit_parse_job(FAKE_PDF, "bad.pdf")
    term = svc.poll_until_terminal(job.job_id, max_wait_sec=2, poll_interval_sec=0.1)
    assert term.status == "failed"
    with pytest.raises(SarvamServiceError, match="not ready"):
        svc.fetch_and_save_result(job.job_id)

    # Confirm raw file exists in controlled uploads dir and is NOT stored as blob in SQLite
    uploads = svc.list_recent_uploads()
    assert Path(uploads[0]["safe_stored_path"]).is_file()
    assert json.dumps(uploads[0]).find("%PDF-") == -1


def test_model_normalization_and_error_diagnostics(tmp_path: Path):
    db = Database(tmp_path / "norm.db")
    ai = SarvamClientService(api_key="test-key", db=db, sdk_client=MagicMock())
    svc = DocumentService(ai_client=ai, db=db, model="sarvam-vision", uploads_dir=tmp_path / "uploads")
    assert svc.get_model() == "sarvam-vision-v1"

    err_403 = Exception("Forbidden")
    err_403.status_code = 403  # type: ignore[attr-defined]
    err_403.body = {"error": {"code": "invalid_api_key_error", "message": "Rejected key sk_secret12345", "request_id": "req-403"}}  # type: ignore[attr-defined]
    msg_403 = SarvamClientService._translate_exception(err_403)
    assert "HTTP 403" in msg_403
    assert "invalid_api_key_error" in msg_403
    assert "req-403" in msg_403
    assert "sk_secret12345" not in msg_403
    assert "[REDACTED]" in msg_403
    assert "Streamlit Cloud Secrets" in msg_403

    err_402 = Exception("Payment Required")
    err_402.status_code = 402  # type: ignore[attr-defined]
    err_402.body = {"code": "insufficient_quota_error", "message": "No credits available"}  # type: ignore[attr-defined]
    msg_402 = SarvamClientService._translate_exception(err_402)
    assert "HTTP 402" in msg_402
    assert "credits exhausted" in msg_402.lower()


def test_parse_zip_first_and_blocks_fallback(tmp_path: Path):
    svc, sdk, _ = _make_service(tmp_path)
    sdk.doc_ai.parse.return_value = SimpleNamespace(job_id="job-blocks-1", status="pending")
    sdk.doc_ai.get_status.return_value = SimpleNamespace(job_id="job-blocks-1", status="completed", progress=100, phase="done", error=None)
    # Simulate download-url failing so service falls back to JSON-only get_results(job_id)
    sdk.doc_ai.get_download_url.side_effect = RuntimeError("No presigned url")
    sdk.doc_ai.get_results.return_value = SimpleNamespace(
        documents=[
            {
                "pages": [
                    {"blocks": [{"text": "Situational Learning Assignment"}, {"text": "Submit PDF by Monday."}]}
                ]
            }
        ]
    )

    job = svc.submit_parse_job(FAKE_PDF, "Situational_Learning_Assignment.pdf", output_format="md")
    ext = svc.fetch_and_save_result(job.job_id, output_format="md")
    # CRITICAL regression check: format='md' must NEVER be passed to SDK get_results()
    sdk.doc_ai.get_results.assert_called_once_with(job_id="job-blocks-1")
    assert "Situational Learning Assignment" in ext.extracted_text
    assert "Submit PDF by Monday." in ext.extracted_text
    assert ext.page_count == 1


def test_analyze_document_for_execution_filters_tools_and_normalizes_blocker(tmp_path: Path):
    from services.document_service import DocumentActionBrief, DocumentToolRecommendation

    db = Database(tmp_path / "brief.db")
    ai = MagicMock(spec=SarvamClientService)
    ai.chat_json.return_value = DocumentActionBrief(
        title="Situational Learning Assignment",
        document_type="assignment",
        plain_summary="Analyze two real-world leadership scenarios and submit a structured report with reflections.",
        deadline="30 Dec 2026",
        key_requirements=["Case study 1 analysis", "Case study 2 analysis", "README overview"],
        likely_blocker="feels huge and overwhelming",
        recommended_tools=[
            DocumentToolRecommendation(tool_name="create_study_plan", reason="Breaks the assignment into daily chunks."),
            DocumentToolRecommendation(tool_name="rm_rf_everything", reason="Hallucinated unsafe tool"),
            DocumentToolRecommendation(tool_name="create_project_readme", reason="Drafts the submission overview."),
        ],
        suggested_agent_goal="Create a study plan and submission README for the Situational Learning Assignment.",
        suggested_sprint_task="Outline Case study 1 key points",
        first_action="Create a blank document and paste the 3 section headings.",
        estimated_total_time="2-3 hours",
    )
    svc = DocumentService(ai_client=ai, db=db, uploads_dir=tmp_path / "uploads")
    brief = svc.analyze_document_for_execution(
        {
            "filename": "Situational_Learning_Assignment.pdf",
            "extraction_type": "parse",
            "extracted_text": "# Situational Learning Assignment\nCase study 1...\nCase study 2...",
        }
    )
    assert brief.title == "Situational Learning Assignment"
    tool_names = [t.tool_name for t in brief.recommended_tools]
    assert tool_names == ["create_study_plan", "create_project_readme"]
    assert "rm_rf_everything" not in tool_names
    assert brief.likely_blocker == "Overwhelming task"

    with pytest.raises(DocumentValidationError, match="No extracted document content"):
        svc.analyze_document_for_execution({"filename": "empty.pdf", "extracted_text": ""})




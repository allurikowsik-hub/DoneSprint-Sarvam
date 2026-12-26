"""Milestone 13: Independent Document Intelligence Service using Sarvam Vision.

Uses `client.doc_ai` (`parse`, `extract`, `get_status`, `get_results`,
`get_download_url`) via the shared `SarvamClientService` SDK client.

Key guarantees:
  - Strict validation for PDF, PNG, and JPEG (extension, MIME, magic bytes, 20 MB cap)
  - Controlled local storage references under `data/uploads/` (gitignored; no blobs in SQLite)
  - Asynchronous job lifecycle: submit -> status -> bounded poll -> results/ZIP download
  - Honest handling for `partially_completed`, `failed`, `rejected`, and `timed_out`
  - Never executes consequential actions from unconfirmed extracted content
    (records `confirmed_by_user=0` until the user explicitly approves handoff)
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from database.db import BASE_DIR, Database, get_db, utc_now_iso
from services.auth_service import safe_user_dir_segment
from services.sarvam_client import (
    SarvamClientService,
    SarvamConfigError,
    SarvamServiceError,
    get_sarvam_client,
)

DEFAULT_VISION_MODEL = "sarvam-vision-v1"
MAX_DOCUMENT_BYTES = 20 * 1024 * 1024  # 20 MB safe app cap (API allows 100 MiB)
UPLOADS_DIR = BASE_DIR / "data" / "uploads"

TERMINAL_JOB_STATUSES: set[str] = {
    "completed",
    "partially_completed",
    "failed",
    "rejected",
}

ALLOWED_EXTENSIONS: dict[str, str] = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}

ALLOWED_MIME_TYPES: set[str] = {
    "application/pdf",
    "image/png",
    "image/jpeg",
    "image/jpg",
}

SUPPORTED_DOC_LANGUAGES: dict[str, str] = {
    "en-IN": "English (en-IN)",
    "te-IN": "Telugu (te-IN)",
    "hi-IN": "Hindi (hi-IN)",
    "ta-IN": "Tamil (ta-IN)",
    "kn-IN": "Kannada (kn-IN)",
    "ml-IN": "Malayalam (ml-IN)",
    "mr-IN": "Marathi (mr-IN)",
    "bn-IN": "Bengali (bn-IN)",
    "gu-IN": "Gujarati (gu-IN)",
    "pa-IN": "Punjabi (pa-IN)",
    "od-IN": "Odia (od-IN)",
    "as-IN": "Assamese (as-IN)",
    "ur-IN": "Urdu (ur-IN)",
}

CONTENT_TYPES: list[tuple[str, str]] = [
    ("printed", "Printed document"),
    ("mixed", "Mixed (printed + handwritten)"),
    ("handwritten", "Handwritten notes / form"),
]

# Safe default extraction schema tailored for turning everyday documents into tasks.
DEFAULT_TASK_EXTRACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {
            "type": "string",
            "description": "Short title of the document, assignment, project, or resume.",
        },
        "summary": {
            "type": "string",
            "description": "Concise 1-3 sentence summary of what the document asks for or describes.",
        },
        "deadline": {
            "type": "string",
            "description": "Any submission date, due date, exam date, or timeline mentioned (empty if none).",
        },
        "requirements": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Concrete requirements, questions, tasks, or action items found in the document.",
        },
        "deliverables": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Expected outputs, files, sections, or submission formats.",
        },
    },
}


class DocumentValidationError(SarvamServiceError):
    """Raised when an uploaded document fails format, MIME, magic-byte, or size validation."""


class DocumentJobStatus(BaseModel):
    """Snapshot of a Sarvam Vision Document AI asynchronous job."""

    upload_id: int
    job_id: str
    operation: Literal["parse", "extract"]
    filename: str
    status: str
    progress: Optional[float] = None
    phase: Optional[str] = None
    error_message: Optional[str] = None
    is_terminal: bool = False


class DocumentExtractionResult(BaseModel):
    """Validated Parse or Extract result tied to its source upload reference."""

    extraction_id: int
    upload_id: int
    job_id: str
    filename: str
    extraction_type: Literal["parse", "extract"]
    output_format: str
    status: str
    extracted_text: str = ""
    structured_data: dict[str, Any] = Field(default_factory=dict)
    page_count: int = 0
    latency_ms: int = 0
    source_reference: str
    confirmed_by_user: bool = False
    is_partial: bool = False


class DocumentToolRecommendation(BaseModel):
    """A DoneSprint tool (or focus_sprint) recommended from a parsed document."""

    tool_name: str
    reason: str


class DocumentActionBrief(BaseModel):
    """Structured AI understanding of an uploaded document with tool & plan recommendations."""

    title: str = Field(..., min_length=2, max_length=180)
    document_type: str = Field(default="assignment", max_length=60)
    plain_summary: str = Field(..., min_length=10, max_length=800)
    deadline: str = Field(default="", max_length=120)
    key_requirements: list[str] = Field(default_factory=list, max_length=8)
    likely_blocker: str = Field(default="Overwhelming task", max_length=80)
    recommended_tools: list[DocumentToolRecommendation] = Field(default_factory=list, max_length=4)
    suggested_agent_goal: str = Field(..., min_length=10, max_length=500)
    suggested_sprint_task: str = Field(..., min_length=5, max_length=240)
    first_action: str = Field(..., min_length=5, max_length=280)
    estimated_total_time: str = Field(default="1-2 hours", max_length=80)


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sanitize_upload_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from uploaded filenames."""
    base = Path(filename or "document.pdf").name
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(base).stem).strip("._-") or "document"
    ext = Path(base).suffix.lower()
    return f"{stem[:80]}{ext}"


def _matches_magic_bytes(data: bytes, ext: str) -> bool:
    if ext == ".pdf":
        return data[:5] == b"%PDF-"
    if ext == ".png":
        return data[:8] == b"\x89PNG\r\n\x1a\n"
    if ext in {".jpg", ".jpeg"}:
        return data[:3] == b"\xff\xd8\xff"
    return False


def validate_document_bytes(
    file_bytes: bytes,
    filename: str,
    mime_type: Optional[str] = None,
) -> tuple[str, str]:
    """Validate uploaded PDF/PNG/JPEG bytes, extension, MIME type, size, and signature."""
    if not file_bytes or len(file_bytes) < 16:
        raise DocumentValidationError("Uploaded document is empty or unreadable.")

    if len(file_bytes) > MAX_DOCUMENT_BYTES:
        mb = len(file_bytes) / (1024 * 1024)
        raise DocumentValidationError(
            f"File size is {mb:.1f} MB, which exceeds the 20 MB upload limit. Upload a smaller PDF/image."
        )

    safe_name = sanitize_upload_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DocumentValidationError(
            f"Unsupported file format '{ext or 'unknown'}'. Upload PDF, PNG, or JPEG."
        )

    normalized_mime = (mime_type or "").split(";")[0].strip().lower()
    if normalized_mime and normalized_mime not in ALLOWED_MIME_TYPES:
        raise DocumentValidationError(
            f"Unsupported MIME type '{normalized_mime}'. Allowed: PDF, PNG, JPEG."
        )
    resolved_mime = ALLOWED_EXTENSIONS[ext]

    if not _matches_magic_bytes(file_bytes, ext):
        raise DocumentValidationError(
            f"File content does not match a valid {ext.upper().lstrip('.')} document header."
        )

    return safe_name, resolved_mime


def build_task_prompt_from_extraction(result: DocumentExtractionResult | dict[str, Any]) -> str:
    """Convert reviewed document extraction output into an editable DoneSprint task prompt."""
    data = result.model_dump() if hasattr(result, "model_dump") else dict(result)
    filename = str(data.get("filename") or "document").strip()
    structured = data.get("structured_data") or {}
    if isinstance(structured, str):
        try:
            structured = json.loads(structured)
        except json.JSONDecodeError:
            structured = {}

    if structured and any(structured.get(k) for k in ("title", "summary", "requirements", "deliverables")):
        parts: list[str] = []
        title = str(structured.get("title") or "").strip()
        summary = str(structured.get("summary") or "").strip()
        deadline = str(structured.get("deadline") or "").strip()
        reqs = [str(r).strip() for r in (structured.get("requirements") or []) if str(r).strip()]
        delivs = [str(d).strip() for d in (structured.get("deliverables") or []) if str(d).strip()]

        parts.append(f"Complete the work from '{title or filename}'.")
        if deadline:
            parts.append(f"Deadline: {deadline}.")
        if summary:
            parts.append(summary)
        if reqs:
            parts.append("Key requirements: " + "; ".join(reqs[:6]) + ".")
        if delivs:
            parts.append("Deliverables: " + "; ".join(delivs[:4]) + ".")
        return " ".join(parts)

    raw = str(data.get("extracted_text") or "").strip()
    snippet = re.sub(r"\s+", " ", raw)[:700]
    if snippet:
        return f"Help me complete the tasks described in '{filename}': {snippet}"
    return f"Help me plan and complete '{filename}'."


def _extract_text_from_zip(zip_bytes: bytes) -> tuple[str, int]:
    """Read Markdown/HTML/JSON/TXT files from a Sarvam Vision Parse output ZIP."""
    texts: list[str] = []
    page_count = 0
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = sorted(zf.namelist())
        md_files = [n for n in names if n.lower().endswith(".md")]
        html_files = [n for n in names if n.lower().endswith((".html", ".htm"))]
        json_files = [n for n in names if n.lower().endswith(".json") and not n.lower().endswith("manifest.json")]
        chosen = md_files or html_files or json_files
        for name in chosen:
            try:
                content = zf.read(name).decode("utf-8", errors="replace").strip()
            except Exception:
                continue
            if content:
                texts.append(content)
                page_count += 1
    return "\n\n---\n\n".join(texts).strip(), page_count


def _extract_text_from_digitise_response(resp: Any) -> tuple[str, dict[str, Any], int]:
    """Best-effort parser for `DocAiGetResultsResponse_Digitise` payloads."""
    if hasattr(resp, "model_dump"):
        raw_dump = resp.model_dump()
    elif isinstance(resp, dict):
        raw_dump = resp
    else:
        raw_dump = {"documents": getattr(resp, "documents", None) or []}
    docs = raw_dump.get("documents") or []
    texts: list[str] = []
    page_count = 0
    for doc in docs:
        if not isinstance(doc, dict):
            continue
        for key in ("markdown", "md", "text", "content", "html"):
            val = doc.get(key)
            if isinstance(val, str) and val.strip():
                texts.append(val.strip())
                break
        pages = doc.get("pages") or []
        if isinstance(pages, list) and pages:
            page_count += len(pages)
            if not texts:
                for p in pages:
                    if isinstance(p, dict):
                        page_txt = ""
                        for pkey in ("markdown", "md", "text", "content", "html"):
                            pv = p.get(pkey)
                            if isinstance(pv, str) and pv.strip():
                                page_txt = pv.strip()
                                break
                        if not page_txt:
                            blocks = p.get("blocks") or []
                            if isinstance(blocks, list) and blocks:
                                block_lines = [
                                    str(b.get("text") or b.get("content") or "").strip()
                                    for b in blocks
                                    if isinstance(b, dict) and str(b.get("text") or b.get("content") or "").strip()
                                ]
                                page_txt = "\n\n".join(block_lines).strip()
                        if page_txt:
                            texts.append(page_txt)
        else:
            page_count += 1
    return "\n\n---\n\n".join(texts).strip(), raw_dump, page_count


class DocumentService:
    """Dedicated Sarvam Vision Document AI service with async job lifecycle & persistence."""

    def __init__(
        self,
        ai_client: Optional[SarvamClientService] = None,
        db: Optional[Database] = None,
        model: Optional[str] = None,
        uploads_dir: Optional[Path] = None,
    ) -> None:
        self._ai = ai_client
        self._db = db
        self._explicit_model = model
        self._uploads_dir = Path(uploads_dir) if uploads_dir is not None else UPLOADS_DIR

    @property
    def ai(self) -> SarvamClientService:
        return self._ai if self._ai is not None else get_sarvam_client()

    @property
    def db(self) -> Database:
        return self._db if self._db is not None else get_db()

    def get_model(self) -> str:
        raw = (
            self._explicit_model.strip()
            if self._explicit_model
            else self.ai.resolve_model_id("SARVAM_VISION_MODEL", DEFAULT_VISION_MODEL, setting_key="sarvam_vision_model")
        )
        # Sarvam /doc-ai/v1/job/parse rejects 'sarvam-vision' with 400 MODEL_INVALID; default is 'sarvam-vision-v1'.
        if not raw or raw == "sarvam-vision":
            return DEFAULT_VISION_MODEL
        return raw

    def _user_uploads_dir(self) -> Path:
        uid = self.db.user_id
        if not uid:
            raise PermissionError("Authentication required to store or access uploaded documents.")
        user_dir = (self._uploads_dir / safe_user_dir_segment(uid)).resolve()
        user_dir.mkdir(parents=True, exist_ok=True)
        return user_dir

    def _store_upload_file(self, file_bytes: bytes, safe_name: str, file_hash: str) -> Path:
        user_dir = self._user_uploads_dir()
        blob_name = f"{file_hash[:16]}_{safe_name}"
        dest = (user_dir / blob_name).resolve()
        if user_dir not in dest.parents:
            raise DocumentValidationError("Invalid upload path.")
        if not dest.is_file():
            dest.write_bytes(file_bytes)
        self.db.upload_user_blob(f"uploads/{blob_name}", file_bytes)
        return dest

    def _record_upload(
        self,
        *,
        filename: str,
        stored_path: Path,
        mime_type: str,
        file_size_bytes: int,
        sha256_hash: str,
        operation: str,
        language_code: str,
        content_type: str,
        model: str,
        job_id: Optional[str],
        status: str,
        error_message: Optional[str] = None,
    ) -> int:
        now = utc_now_iso()
        return self.db.insert_row(
            "document_uploads",
            {
                "filename": filename,
                "safe_stored_path": str(stored_path),
                "mime_type": mime_type,
                "file_size_bytes": int(file_size_bytes),
                "sha256_hash": sha256_hash,
                "operation": operation,
                "language_code": language_code,
                "content_type": content_type,
                "model": model,
                "job_id": job_id,
                "status": status,
                "progress": None,
                "error_message": (error_message or "")[:500] if error_message else None,
                "created_at": now,
                "updated_at": now,
            },
        )

    def _update_upload_status(
        self,
        upload_id: int,
        *,
        status: str,
        progress: Optional[float] = None,
        error_message: Optional[str] = None,
    ) -> None:
        patch: dict[str, Any] = {
            "status": status,
            "error_message": (error_message or "")[:500] if error_message else None,
            "updated_at": utc_now_iso(),
        }
        if progress is not None:
            patch["progress"] = progress
        self.db.update_rows("document_uploads", patch, filters={"id": int(upload_id)})

    def submit_parse_job(
        self,
        file_bytes: bytes,
        filename: str,
        *,
        mime_type: Optional[str] = None,
        language_code: str = "en-IN",
        output_format: Literal["md", "html", "json"] = "md",
        content_type: Literal["printed", "handwritten", "mixed"] = "printed",
    ) -> DocumentJobStatus:
        """Validate, store reference locally, and submit an async Sarvam Vision Parse job."""
        safe_name, resolved_mime = validate_document_bytes(file_bytes, filename, mime_type)
        lang = (language_code or "en-IN").strip()
        if lang not in SUPPORTED_DOC_LANGUAGES:
            raise DocumentValidationError(f"Unsupported document language '{language_code}'.")
        if output_format not in {"md", "html", "json"}:
            raise DocumentValidationError("output_format must be 'md', 'html', or 'json'.")
        if content_type not in {"printed", "handwritten", "mixed"}:
            raise DocumentValidationError("content_type must be 'printed', 'handwritten', or 'mixed'.")

        file_hash = compute_sha256(file_bytes)
        stored_path = self._store_upload_file(file_bytes, safe_name, file_hash)
        model = self.get_model()

        t0 = time.perf_counter()
        try:
            sdk_client = self.ai.get_doc_ai_sdk_client()
            job = sdk_client.doc_ai.parse(
                file=[(safe_name, io.BytesIO(file_bytes), resolved_mime)],
                language=lang,
                output_format=output_format,
                content_type=content_type,
                model=model,
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            job_id = str(getattr(job, "job_id", "") or "").strip()
            status = str(getattr(job, "status", "pending") or "pending").lower()
            if not job_id:
                raise SarvamServiceError("Sarvam Vision did not return a job_id for Parse.")

            upload_id = self._record_upload(
                filename=safe_name,
                stored_path=stored_path,
                mime_type=resolved_mime,
                file_size_bytes=len(file_bytes),
                sha256_hash=file_hash,
                operation="parse",
                language_code=lang,
                content_type=content_type,
                model=model,
                job_id=job_id,
                status=status,
            )
            self.ai.record_usage(feature="doc_ai_parse_submit", model=model, success=True, latency_ms=latency_ms)
            return DocumentJobStatus(
                upload_id=upload_id,
                job_id=job_id,
                operation="parse",
                filename=safe_name,
                status=status,
                is_terminal=status in TERMINAL_JOB_STATUSES,
            )
        except (SarvamConfigError, DocumentValidationError, SarvamServiceError) as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            self._record_upload(
                filename=safe_name, stored_path=stored_path, mime_type=resolved_mime,
                file_size_bytes=len(file_bytes), sha256_hash=file_hash, operation="parse",
                language_code=lang, content_type=content_type, model=model,
                job_id=None, status="failed", error_message=str(exc),
            )
            self.ai.record_usage(feature="doc_ai_parse_submit", model=model, success=False, error_message=str(exc), latency_ms=latency_ms)
            raise
        except Exception as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            friendly = self.ai.translate_error(exc)
            self._record_upload(
                filename=safe_name, stored_path=stored_path, mime_type=resolved_mime,
                file_size_bytes=len(file_bytes), sha256_hash=file_hash, operation="parse",
                language_code=lang, content_type=content_type, model=model,
                job_id=None, status="failed", error_message=friendly,
            )
            self.ai.record_usage(feature="doc_ai_parse_submit", model=model, success=False, error_message=friendly, latency_ms=latency_ms)
            raise SarvamServiceError(friendly) from exc

    def submit_extract_job(
        self,
        file_bytes: bytes,
        filename: str,
        *,
        mime_type: Optional[str] = None,
        language_code: str = "en-IN",
        schema: Optional[dict[str, Any]] = None,
        instructions: Optional[str] = None,
        mode: Literal["basic", "advanced"] = "basic",
    ) -> DocumentJobStatus:
        """Validate, store reference locally, and submit an async Sarvam Vision Extract job."""
        safe_name, resolved_mime = validate_document_bytes(file_bytes, filename, mime_type)
        lang = (language_code or "en-IN").strip()
        if lang not in SUPPORTED_DOC_LANGUAGES:
            raise DocumentValidationError(f"Unsupported document language '{language_code}'.")
        if mode not in {"basic", "advanced"}:
            raise DocumentValidationError("Extract mode must be 'basic' or 'advanced'.")

        extract_schema = schema if schema is not None else DEFAULT_TASK_EXTRACT_SCHEMA
        file_hash = compute_sha256(file_bytes)
        stored_path = self._store_upload_file(file_bytes, safe_name, file_hash)
        model = self.get_model()

        t0 = time.perf_counter()
        try:
            sdk_client = self.ai.get_doc_ai_sdk_client()
            kwargs: dict[str, Any] = {
                "file": [(safe_name, io.BytesIO(file_bytes), resolved_mime)],
                "schema": json.dumps(extract_schema),
                "language": lang,
                "output_format": "json",
                "mode": mode,
            }
            if instructions and instructions.strip():
                kwargs["instructions"] = instructions.strip()[:1000]

            job = sdk_client.doc_ai.extract(**kwargs)
            latency_ms = int((time.perf_counter() - t0) * 1000)
            job_id = str(getattr(job, "job_id", "") or "").strip()
            status = str(getattr(job, "status", "pending") or "pending").lower()
            if not job_id:
                raise SarvamServiceError("Sarvam Vision did not return a job_id for Extract.")

            upload_id = self._record_upload(
                filename=safe_name,
                stored_path=stored_path,
                mime_type=resolved_mime,
                file_size_bytes=len(file_bytes),
                sha256_hash=file_hash,
                operation="extract",
                language_code=lang,
                content_type="printed",
                model=model,
                job_id=job_id,
                status=status,
            )
            self.ai.record_usage(feature="doc_ai_extract_submit", model=model, success=True, latency_ms=latency_ms)
            return DocumentJobStatus(
                upload_id=upload_id,
                job_id=job_id,
                operation="extract",
                filename=safe_name,
                status=status,
                is_terminal=status in TERMINAL_JOB_STATUSES,
            )
        except (SarvamConfigError, DocumentValidationError, SarvamServiceError) as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            self._record_upload(
                filename=safe_name, stored_path=stored_path, mime_type=resolved_mime,
                file_size_bytes=len(file_bytes), sha256_hash=file_hash, operation="extract",
                language_code=lang, content_type="printed", model=model,
                job_id=None, status="failed", error_message=str(exc),
            )
            self.ai.record_usage(feature="doc_ai_extract_submit", model=model, success=False, error_message=str(exc), latency_ms=latency_ms)
            raise
        except Exception as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            friendly = self.ai.translate_error(exc)
            self._record_upload(
                filename=safe_name, stored_path=stored_path, mime_type=resolved_mime,
                file_size_bytes=len(file_bytes), sha256_hash=file_hash, operation="extract",
                language_code=lang, content_type="printed", model=model,
                job_id=None, status="failed", error_message=friendly,
            )
            self.ai.record_usage(feature="doc_ai_extract_submit", model=model, success=False, error_message=friendly, latency_ms=latency_ms)
            raise SarvamServiceError(friendly) from exc

    def check_job_status(self, job_id: str) -> DocumentJobStatus:
        """Single status poll for an existing Document AI job."""
        row = self.db.select_one(
            "document_uploads",
            filters={"job_id": job_id},
            order_by="id",
            desc=True,
        )
        if not row:
            raise DocumentValidationError(f"Unknown Document AI job_id: {job_id}")
        try:
            sdk_client = self.ai.get_doc_ai_sdk_client()
            st_resp = sdk_client.doc_ai.get_status(job_id=job_id)
            status = str(getattr(st_resp, "status", "processing") or "processing").lower()
            raw_progress = getattr(st_resp, "progress", None)
            progress = float(raw_progress) if isinstance(raw_progress, (int, float)) else None
            phase = str(getattr(st_resp, "phase", "") or "") or None
            raw_err = getattr(st_resp, "error", None)
            err_msg = str(raw_err)[:500] if raw_err else None
            self._update_upload_status(int(row["id"]), status=status, progress=progress, error_message=err_msg)
            return DocumentJobStatus(
                upload_id=int(row["id"]),
                job_id=job_id,
                operation=row["operation"],
                filename=row["filename"],
                status=status,
                progress=progress,
                phase=phase,
                error_message=err_msg,
                is_terminal=status in TERMINAL_JOB_STATUSES,
            )
        except SarvamConfigError:
            raise
        except Exception as exc:
            friendly = self.ai.translate_error(exc)
            raise SarvamServiceError(friendly) from exc

    def poll_until_terminal(
        self,
        job_id: str,
        *,
        max_wait_sec: float = 90.0,
        poll_interval_sec: float = 2.5,
    ) -> DocumentJobStatus:
        """Poll a Document AI job until a terminal status or bounded timeout."""
        deadline = time.monotonic() + max(1.0, float(max_wait_sec))
        last_status: Optional[DocumentJobStatus] = None
        while True:
            last_status = self.check_job_status(job_id)
            if last_status.is_terminal:
                return last_status
            if time.monotonic() >= deadline:
                self._update_upload_status(
                    last_status.upload_id,
                    status="timed_out",
                    error_message=f"Job did not complete within {int(max_wait_sec)}s. Check status later using job_id.",
                )
                return DocumentJobStatus(
                    upload_id=last_status.upload_id,
                    job_id=job_id,
                    operation=last_status.operation,
                    filename=last_status.filename,
                    status="timed_out",
                    progress=last_status.progress,
                    phase=last_status.phase,
                    error_message=f"Timed out after {int(max_wait_sec)}s; you can re-check job '{job_id}' anytime.",
                    is_terminal=True,
                )
            time.sleep(max(0.1, float(poll_interval_sec)))

    def fetch_and_save_result(
        self,
        job_id: str,
        *,
        output_format: str = "md",
        download_zip_fallback: bool = True,
    ) -> DocumentExtractionResult:
        """Fetch Parse or Extract output for a completed/partial job and persist it."""
        row = self.db.select_one(
            "document_uploads",
            filters={"job_id": job_id},
            order_by="id",
            desc=True,
        )
        if not row:
            raise DocumentValidationError(f"Unknown Document AI job_id: {job_id}")

        status = str(row["status"] or "")
        if status not in {"completed", "partially_completed"}:
            status_obj = self.check_job_status(job_id)
            status = status_obj.status
            if status not in {"completed", "partially_completed"}:
                raise SarvamServiceError(
                    f"Document job '{job_id}' is not ready (status: {status})."
                )

        operation = row["operation"]
        t0 = time.perf_counter()
        sdk_client = self.ai.get_doc_ai_sdk_client()
        extracted_text = ""
        structured_data: dict[str, Any] = {}
        page_count = 0

        try:
            if operation == "extract":
                res = sdk_client.doc_ai.get_results(job_id=job_id, format="json")
                if hasattr(res, "model_dump"):
                    raw = res.model_dump()
                elif isinstance(res, dict):
                    raw = res
                else:
                    raw = {
                        "result": getattr(res, "result", None),
                        "documents": getattr(res, "documents", None),
                    }
                payload = raw.get("result")
                if isinstance(payload, dict):
                    structured_data = payload
                elif isinstance(payload, str):
                    try:
                        parsed_payload = json.loads(payload)
                        structured_data = parsed_payload if isinstance(parsed_payload, dict) else {"raw": payload}
                    except json.JSONDecodeError:
                        structured_data = {"raw": payload}
                docs = raw.get("documents") or []
                page_count = len(docs) if isinstance(docs, list) and docs else 1
                extracted_text = json.dumps(structured_data, indent=2, ensure_ascii=False)
                out_fmt = "json"
            else:
                out_fmt = output_format if output_format in {"md", "html", "json"} else "md"
                raw_dump: dict[str, Any] = {}
                # sarvamai Python SDK get_results() only decodes JSON; passing format='md'|'html'
                # returns a binary ZIP that triggers UnicodeDecodeError. Fetch the ZIP via
                # get_download_url() first, and fall back to JSON-only get_results(job_id).
                if download_zip_fallback:
                    try:
                        dl = sdk_client.doc_ai.get_download_url(job_id=job_id)
                        dl_url = str(getattr(dl, "url", "") or "").strip()
                        dl_headers = dict(getattr(dl, "headers", None) or {})
                        if dl_url:
                            req = urllib.request.Request(dl_url, headers=dl_headers)
                            with urllib.request.urlopen(req, timeout=30.0) as resp_bin:
                                zip_bytes = resp_bin.read()
                            extracted_text, zip_pages = _extract_text_from_zip(zip_bytes)
                            page_count = max(page_count, zip_pages)
                    except Exception:
                        extracted_text = ""

                if not extracted_text:
                    res = sdk_client.doc_ai.get_results(job_id=job_id)
                    extracted_text, raw_dump, json_pages = _extract_text_from_digitise_response(res)
                    page_count = max(page_count, json_pages)
                structured_data = {"raw_document_count": len(raw_dump.get("documents") or [])} if raw_dump else {}

            latency_ms = int((time.perf_counter() - t0) * 1000)
            source_ref = f"doc:{row['filename']} (job:{job_id})"
            extraction_id = self.db.insert_row(
                "document_extractions",
                {
                    "upload_id": int(row["id"]),
                    "job_id": job_id,
                    "extraction_type": operation,
                    "output_format": out_fmt,
                    "extracted_text": extracted_text,
                    "structured_json": json.dumps(structured_data, ensure_ascii=False),
                    "page_count": int(page_count),
                    "status": status,
                    "latency_ms": latency_ms,
                    "source_reference": source_ref,
                    "confirmed_by_user": 0,
                    "linked_analysis_id": None,
                    "linked_plan_id": None,
                    "created_at": utc_now_iso(),
                },
            )
            self.ai.record_usage(
                feature=f"doc_ai_{operation}_fetch",
                model=str(row.get("model") or self.get_model()),
                success=True,
                latency_ms=latency_ms,
            )
            return DocumentExtractionResult(
                extraction_id=extraction_id,
                upload_id=int(row["id"]),
                job_id=job_id,
                filename=row["filename"],
                extraction_type=operation,
                output_format=out_fmt,
                status=status,
                extracted_text=extracted_text,
                structured_data=structured_data,
                page_count=int(page_count),
                latency_ms=latency_ms,
                source_reference=source_ref,
                confirmed_by_user=False,
                is_partial=(status == "partially_completed"),
            )
        except (SarvamConfigError, DocumentValidationError, SarvamServiceError):
            raise
        except Exception as exc:
            friendly = self.ai.translate_error(exc)
            raise SarvamServiceError(friendly) from exc

    def analyze_document_for_execution(
        self,
        extraction: DocumentExtractionResult | dict[str, Any],
    ) -> DocumentActionBrief:
        """Understand extracted document text via Sarvam-105B and recommend tools & next actions.

        Purely advisory: never executes tools or marks the extraction confirmed.
        """
        from services.models import ALLOWED_BLOCKERS, normalize_blocker

        data = extraction.model_dump() if hasattr(extraction, "model_dump") else dict(extraction)
        filename = str(data.get("filename") or "document").strip()
        raw_text = str(data.get("extracted_text") or "").strip()
        structured = data.get("structured_data") or {}
        if isinstance(structured, str):
            try:
                structured = json.loads(structured)
            except json.JSONDecodeError:
                structured = {}

        if not raw_text and not structured:
            raise DocumentValidationError("No extracted document content to analyze yet.")

        content_for_llm = raw_text[:4500]
        if structured and data.get("extraction_type") == "extract":
            content_for_llm = json.dumps(structured, indent=2, ensure_ascii=False)[:4500]

        allowed_tool_ids = {
            "generate_interview_questions",
            "create_project_readme",
            "create_study_plan",
            "create_action_guide",
            "create_document",
            "build_interview_package",
            "create_schedule_plan",
            "audit_project_workspace",
            "execute_checklist",
            "focus_sprint",
        }

        system_msg = (
            "You are DoneSprint's document-to-execution analyst. "
            "Read the uploaded document and turn it into a clear, actionable brief. "
            "Return ONLY valid JSON matching the exact schema requested. "
            "Never execute code or fabricate deadlines/facts that are not in the document.\n\n"
            "Available DoneSprint tools to recommend (pick ONLY from these IDs):\n"
            "- build_interview_package: Complete interview prep bundle (tech + HR Q&A, schedule, drill).\n"
            "- create_schedule_plan: Time-blocked schedule with downloadable .ics calendar file.\n"
            "- create_document: Ready-to-download structured notes, checklist, summary, or action plan.\n"
            "- create_action_guide: Draft a refinement guide, career narrative outline, assignment breakdown, or rewrite checklist for resumes, assignments, reports, essays, or general documents.\n"
            "- generate_interview_questions: Practice viva, exam, or technical interview questions.\n"
            "- create_project_readme: Draft a structured project README / submission overview.\n"
            "- create_study_plan: Build a step-by-step study/revision/completion schedule.\n"
            "- audit_project_workspace: Audit an authorized project workspace directory for missing docs/README completeness.\n"
            "- execute_checklist: Create and track dependency-aware checklist items with evidence.\n"
            "- focus_sprint: Start a realistic 15-minute focused work session on the first slice.\n\n"
            f"Allowed likely_blocker values: {', '.join(ALLOWED_BLOCKERS)}.\n"
            "JSON keys required: title, document_type, plain_summary, deadline, "
            "key_requirements (list of 2-6 strings), likely_blocker, "
            "recommended_tools (list of {tool_name, reason} using ONLY allowed tool IDs), "
            "suggested_agent_goal (1 crisp sentence for a multi-step tool plan), "
            "suggested_sprint_task (1 realistic 15-min starting slice), "
            "first_action (1 tiny step under 3 minutes), estimated_total_time."
        )
        user_msg = f"FILENAME: {filename}\n\nEXTRACTED CONTENT:\n{content_for_llm}"

        brief = self.ai.chat_json(
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            schema=DocumentActionBrief,
            feature="doc_ai_understand",
            temperature=0.25,
            max_tokens=900,
        )
        # Filter strictly to real allowlisted tool IDs and normalize blocker
        clean_tools = [t for t in brief.recommended_tools if t.tool_name in allowed_tool_ids]
        if not clean_tools:
            clean_tools = [
                DocumentToolRecommendation(
                    tool_name="focus_sprint",
                    reason="Break the first requirement into a realistic 15-minute execution sprint.",
                )
            ]
        return brief.model_copy(
            update={
                "recommended_tools": clean_tools,
                "likely_blocker": normalize_blocker(brief.likely_blocker),
            }
        )

    def mark_extraction_confirmed(
        self,
        extraction_id: int,
        *,
        linked_analysis_id: Optional[int] = None,
        linked_plan_id: Optional[str] = None,
    ) -> None:
        """Record explicit user confirmation before extracted doc content becomes a task/plan."""
        patch: dict[str, Any] = {"confirmed_by_user": 1}
        if linked_analysis_id is not None:
            patch["linked_analysis_id"] = int(linked_analysis_id)
        if linked_plan_id is not None:
            patch["linked_plan_id"] = linked_plan_id
        self.db.update_rows(
            "document_extractions",
            patch,
            filters={"id": int(extraction_id)},
        )

    def list_recent_extractions(self, limit: int = 10) -> list[dict[str, Any]]:
        extractions = self.db.select_rows(
            "document_extractions",
            order_by="created_at",
            desc=True,
            limit=int(limit),
        )
        if not extractions:
            return []
        upload_ids = sorted({int(e["upload_id"]) for e in extractions if e.get("upload_id") is not None})
        uploads_by_id: dict[int, dict[str, Any]] = {}
        if upload_ids:
            for u in self.db.select_rows(
                "document_uploads",
                in_filters={"id": upload_ids},
                columns="id,filename,operation,language_code,file_size_bytes",
            ):
                uploads_by_id[int(u["id"])] = u
        merged: list[dict[str, Any]] = []
        for e in extractions:
            row = dict(e)
            up = uploads_by_id.get(int(e["upload_id"])) if e.get("upload_id") is not None else None
            row["filename"] = up.get("filename") if up else None
            row["operation"] = up.get("operation") if up else None
            row["language_code"] = up.get("language_code") if up else None
            row["file_size_bytes"] = up.get("file_size_bytes") if up else None
            merged.append(row)
        return merged

    def list_recent_uploads(self, limit: int = 10) -> list[dict[str, Any]]:
        return self.db.select_rows(
            "document_uploads",
            order_by="created_at",
            desc=True,
            limit=int(limit),
        )

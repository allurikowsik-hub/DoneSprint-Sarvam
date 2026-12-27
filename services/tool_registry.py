"""Central controlled Tool Registry for DoneSprint's Multi-Step Agent (Milestone 5).

Reuses the existing Action Engine tool schemas from `services/action_engine.py`
instead of duplicating definitions. Every tool exposes:
  - strict Pydantic argument schema
  - explicit side_effect / requires_approval flags
  - concrete structural output verification (beyond just file-exists)
  - zero shell execution or dynamic code execution
"""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Type

from pydantic import BaseModel, Field, ValidationError

from services.action_engine import ACTION_REGISTRY, ActionEngineError, ActionToolSpec, sanitize_filename
from services.sarvam_client import SarvamServiceError
from services.models import (
    ActionProposal,
    ChecklistExecutorInput,
    ChecklistItem,
    ExecutionActionRecord,
    FileOrganizerInput,
    ProjectAuditInput,
    TaskOutcomeContract,
)
from database.db import utc_now_iso

SECRET_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"sk-[a-zA-Z0-9]{20,}"),
    re.compile(r"SARVAM_API_KEY\s*=\s*(?!your_|<|\$)[a-zA-Z0-9_\-]{12,}", re.IGNORECASE),
    re.compile(r"api[_-]?subscription[_-]?key\s*[:=]\s*['\"]?[a-zA-Z0-9_\-]{12,}", re.IGNORECASE),
]


class ToolRegistryError(Exception):
    """Raised when an unknown/unsafe tool is requested or arguments fail validation."""


class VerificationCheck(BaseModel):
    """Single deterministic verification assertion on a tool's output."""

    name: str
    passed: bool
    detail: str


class VerificationResult(BaseModel):
    """Structured verification report proving whether a tool output actually succeeded."""

    verified: bool
    checks: list[VerificationCheck] = Field(default_factory=list)
    summary: str


class ToolExecutionOutput(BaseModel):
    """Unified structured result returned by ToolRegistry.preview_tool and execute_tool."""

    tool_name: str
    title: str
    summary: str
    filename: str
    content_markdown: str
    saved_path: Optional[str] = None
    companion_files: list[str] = Field(default_factory=list)
    record_id: Optional[int] = None
    input_payload: dict[str, Any] = Field(default_factory=dict)
    structured_data: dict[str, Any] = Field(default_factory=dict)
    verification: Optional[VerificationResult] = None
    execution_record: Optional[ExecutionActionRecord] = None
    is_preview: bool = False


VerifierFn = Callable[[Path, str, dict[str, Any]], VerificationResult]


UNSAFE_COMMAND_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\brm\s+-rf\s+/(?:\s|$|\*)", re.IGNORECASE),
    re.compile(r"curl\s+[^|\n]+\|\s*(?:ba)?sh\b", re.IGNORECASE),
    re.compile(r"\bsubprocess\.(?:Popen|run|call)\s*\(.*shell\s*=\s*True", re.IGNORECASE),
]

PLACEHOLDER_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\[INSERT\s+[A-Z0-9_\s]{3,}\]", re.IGNORECASE),
    re.compile(r"\bTBD\b"),
    re.compile(r"\bTODO:\s*\w+"),
]


def _extract_keywords(text: str) -> list[str]:
    stop = {"the", "and", "for", "with", "app", "project", "prep", "interview", "study", "plan"}
    words = re.findall(r"[a-zA-Z0-9]{3,}", (text or "").lower())
    seen: list[str] = []
    for w in words:
        if w not in stop and w not in seen:
            seen.append(w)
    return seen[:5]


def _check_base_file(
    file_path: Path,
    content: str,
    min_chars: int = 80,
) -> list[VerificationCheck]:
    """Shared deterministic safety and integrity checks for generated Markdown files."""
    exists = file_path.is_file()
    size_ok = exists and file_path.stat().st_size > 0 and len(content.strip()) >= min_chars
    has_heading = bool(re.search(r"^#{1,3}\s+\S+", content, flags=re.MULTILINE))
    no_secret_leak = not any(p.search(content) for p in SECRET_PATTERNS)
    fence_count = len(re.findall(r"^\s*```", content, flags=re.MULTILINE))
    balanced_fences = (fence_count % 2) == 0
    no_placeholders = not any(p.search(content) for p in PLACEHOLDER_PATTERNS)

    return [
        VerificationCheck(
            name="file_exists",
            passed=exists,
            detail=f"File present at {file_path.name}" if exists else f"Missing file: {file_path.name}",
        ),
        VerificationCheck(
            name="non_empty_content",
            passed=size_ok,
            detail=f"{len(content.strip())} chars written" if size_ok else f"Content too short (< {min_chars} chars)",
        ),
        VerificationCheck(
            name="markdown_structure",
            passed=has_heading,
            detail="Contains Markdown headings" if has_heading else "Missing Markdown heading structure",
        ),
        VerificationCheck(
            name="balanced_code_fences",
            passed=balanced_fences,
            detail="All Markdown code blocks are closed" if balanced_fences else f"Unbalanced code fences ({fence_count} markers)",
        ),
        VerificationCheck(
            name="no_placeholder_stubs",
            passed=no_placeholders,
            detail="No unfinished placeholder markers found" if no_placeholders else "Contains unfinished TODO/TBD/[INSERT ...] placeholders",
        ),
        VerificationCheck(
            name="no_secret_leak",
            passed=no_secret_leak,
            detail="No hardcoded API key patterns detected" if no_secret_leak else "Potential secret pattern detected",
        ),
    ]


def verify_interview_questions(file_path: Path, content: str, args: dict[str, Any]) -> VerificationResult:
    """Verify generated interview prep sheet contains real questions, answer hints, and topic alignment."""
    checks = _check_base_file(file_path, content, min_chars=120)

    question_lines = re.findall(
        r"(?:^\s*(?:\d+[.)]|\d+\.\d+[.)]?|[-*])\s+.*\?|\*\*Q\d+|\bQuestion\s+\d+)",
        content,
        flags=re.MULTILINE | re.IGNORECASE,
    )
    question_marks = content.count("?")
    requested = int(args.get("question_count") or 3)
    min_expected = max(2, min(3, requested))
    detected_q = max(len(question_lines), question_marks)
    has_questions = detected_q >= min_expected
    checks.append(
        VerificationCheck(
            name="contains_questions",
            passed=has_questions,
            detail=f"Detected {detected_q} question markers (min {min_expected})"
            if has_questions
            else f"Too few interview questions found ({detected_q}/{min_expected})",
        )
    )

    has_guidance = bool(
        re.search(r"(answer|covers|hint|key point|strong|approach|explain|drill)", content, flags=re.IGNORECASE)
    )
    checks.append(
        VerificationCheck(
            name="contains_answer_guidance",
            passed=has_guidance,
            detail="Includes answer hints or practice guidance" if has_guidance else "Missing answer guidance/hints",
        )
    )

    topic_kws = _extract_keywords(str(args.get("role_or_topic") or ""))
    if topic_kws:
        low = content.lower()
        matched = [kw for kw in topic_kws if kw in low]
        checks.append(
            VerificationCheck(
                name="topic_alignment",
                passed=len(matched) >= 1,
                detail=f"Matches requested topic ({', '.join(matched)})"
                if matched
                else f"Missing requested topic terms ({', '.join(topic_kws)})",
            )
        )

    verified = all(c.passed for c in checks)
    passed_count = sum(1 for c in checks if c.passed)
    return VerificationResult(
        verified=verified,
        checks=checks,
        summary=f"{passed_count}/{len(checks)} verification checks passed"
        + (" — interview sheet verified." if verified else " — output incomplete."),
    )


def verify_project_readme(file_path: Path, content: str, args: dict[str, Any]) -> VerificationResult:
    """Verify generated README.md contains core docs sections and no unsafe shell snippets."""
    checks = _check_base_file(file_path, content, min_chars=120)

    has_setup = bool(
        re.search(r"(install|setup|getting started|quick start|run|usage|pip )", content, flags=re.IGNORECASE)
    )
    checks.append(
        VerificationCheck(
            name="contains_setup_or_usage",
            passed=has_setup,
            detail="Includes setup/usage instructions" if has_setup else "Missing setup or usage section",
        )
    )

    has_features = bool(
        re.search(r"(feature|overview|architecture|tech stack|structure|roadmap)", content, flags=re.IGNORECASE)
    )
    checks.append(
        VerificationCheck(
            name="contains_project_overview",
            passed=has_features,
            detail="Includes overview/features/stack section" if has_features else "Missing overview or features section",
        )
    )

    no_unsafe = not any(p.search(content) for p in UNSAFE_COMMAND_PATTERNS)
    checks.append(
        VerificationCheck(
            name="no_unsafe_commands",
            passed=no_unsafe,
            detail="No unsafe shell commands detected" if no_unsafe else "Detected unsafe shell command pattern",
        )
    )

    name_kws = _extract_keywords(str(args.get("project_name") or ""))
    if name_kws:
        low = content.lower()
        matched = [kw for kw in name_kws if kw in low]
        checks.append(
            VerificationCheck(
                name="project_name_present",
                passed=len(matched) >= 1,
                detail=f"References project name ({', '.join(matched)})"
                if matched
                else f"Missing project name reference ({', '.join(name_kws)})",
            )
        )

    verified = all(c.passed for c in checks)
    passed_count = sum(1 for c in checks if c.passed)
    return VerificationResult(
        verified=verified,
        checks=checks,
        summary=f"{passed_count}/{len(checks)} verification checks passed"
        + (" — README verified." if verified else " — output incomplete."),
    )


def verify_study_plan(file_path: Path, content: str, args: dict[str, Any]) -> VerificationResult:
    """Verify generated study plan contains structured progression, checkpoints, and subject alignment."""
    checks = _check_base_file(file_path, content, min_chars=120)

    has_schedule = bool(
        re.search(r"(day\s*\d+|week\s*\d+|session\s*\d+|\|\s*day\s*\|)", content, flags=re.IGNORECASE)
    )
    checks.append(
        VerificationCheck(
            name="contains_schedule",
            passed=has_schedule,
            detail="Includes structured day/session schedule" if has_schedule else "Missing structured day/session schedule",
        )
    )

    has_actionable = bool(
        re.search(r"(checkpoint|recall|sprint|task|practice|review|quiz|exercise)", content, flags=re.IGNORECASE)
    )
    checks.append(
        VerificationCheck(
            name="contains_checkpoints",
            passed=has_actionable,
            detail="Includes active-recall or sprint checkpoints" if has_actionable else "Missing checkpoints or starter sprint",
        )
    )

    subj_kws = _extract_keywords(str(args.get("subject_or_goal") or ""))
    if subj_kws:
        low = content.lower()
        matched = [kw for kw in subj_kws if kw in low]
        checks.append(
            VerificationCheck(
                name="subject_alignment",
                passed=len(matched) >= 1,
                detail=f"Matches requested subject ({', '.join(matched)})"
                if matched
                else f"Missing subject terms ({', '.join(subj_kws)})",
            )
        )

    verified = all(c.passed for c in checks)
    passed_count = sum(1 for c in checks if c.passed)
    return VerificationResult(
        verified=verified,
        checks=checks,
        summary=f"{passed_count}/{len(checks)} verification checks passed"
        + (" — study plan verified." if verified else " — output incomplete."),
    )


def verify_document_action_guide(file_path: Path, content: str, args: dict[str, Any]) -> VerificationResult:
    """Verify generated resume/assignment/document action guide is concrete, structured, and aligned."""
    checks = _check_base_file(file_path, content, min_chars=120)

    has_actionable = bool(
        re.search(r"(^\s*[-*]\s+|^\s*\d+[.)]\s+|checklist|rewrite|outline|action|step|sprint)", content, flags=re.MULTILINE | re.IGNORECASE)
    )
    checks.append(
        VerificationCheck(
            name="contains_actionable_items",
            passed=has_actionable,
            detail="Includes concrete bullets, rewrites, or action checklist" if has_actionable else "Missing actionable checklist or concrete rewrite sections",
        )
    )

    title_kws = _extract_keywords(str(args.get("document_title") or args.get("task_goal") or ""))
    if title_kws:
        low = content.lower()
        matched = [kw for kw in title_kws if kw in low]
        checks.append(
            VerificationCheck(
                name="document_alignment",
                passed=len(matched) >= 1,
                detail=f"Matches document/goal terms ({', '.join(matched)})"
                if matched
                else f"Missing document/goal terms ({', '.join(title_kws)})",
            )
        )

    verified = all(c.passed for c in checks)
    passed_count = sum(1 for c in checks if c.passed)
    return VerificationResult(
        verified=verified,
        checks=checks,
        summary=f"{passed_count}/{len(checks)} verification checks passed"
        + (" — action guide verified." if verified else " — output incomplete."),
    )


def verify_document_creator(file_path: Path, content: str, args: dict[str, Any]) -> VerificationResult:
    """Verify general structured document deliverable exists, has real sections/bullets, and matches title."""
    checks = _check_base_file(file_path, content, min_chars=100)
    has_structure = bool(re.search(r"(^\s*[-*]\s+|^\s*\d+[.)]\s+|\|.*\|)", content, flags=re.MULTILINE))
    checks.append(
        VerificationCheck(
            name="structured_content",
            passed=has_structure,
            detail="Contains structured bullets, numbered items, or tables" if has_structure else "Missing structured lists/tables",
        )
    )
    kws = _extract_keywords(str(args.get("title") or args.get("objective") or ""))
    if kws:
        low = content.lower()
        matched = [kw for kw in kws if kw in low]
        checks.append(
            VerificationCheck(
                name="title_alignment",
                passed=len(matched) >= 1,
                detail=f"Matches document terms ({', '.join(matched)})" if matched else f"Missing title terms ({', '.join(kws)})",
            )
        )
    verified = all(c.passed for c in checks)
    passed_count = sum(1 for c in checks if c.passed)
    return VerificationResult(
        verified=verified,
        checks=checks,
        summary=f"{passed_count}/{len(checks)} verification checks passed"
        + (" — document verified." if verified else " — output incomplete."),
    )


def verify_interview_package(file_path: Path, content: str, args: dict[str, Any]) -> VerificationResult:
    """Strict multi-section verifier for the flagship Interview Preparation Package."""
    checks = _check_base_file(file_path, content, min_chars=240)
    low = content.lower()

    has_tech = bool(re.search(r"(technical|coding|system|sql|python|architecture|concept)", low))
    has_hr = bool(re.search(r"(\bhr\b|behavioral|star\b|conflict|strength|weakness|tell me about)", low))
    has_sched = bool(re.search(r"(schedule|timeline|hour|time[\s-]box|block|\|\s*time)", low))
    has_guidance = bool(re.search(r"(answer|guidance|covers|hint|strong|drill|practice)", low))
    q_count = content.count("?")
    min_q = max(3, min(4, int(args.get("question_count") or 6)))

    checks.extend(
        [
            VerificationCheck(name="has_technical_section", passed=has_tech, detail="Includes technical interview content" if has_tech else "Missing technical interview section"),
            VerificationCheck(name="has_hr_behavioral_section", passed=has_hr, detail="Includes HR/behavioral interview content" if has_hr else "Missing HR/behavioral section"),
            VerificationCheck(name="has_prep_schedule", passed=has_sched, detail="Includes time-boxed preparation schedule" if has_sched else "Missing preparation schedule"),
            VerificationCheck(name="has_answer_guidance", passed=has_guidance, detail="Includes answer guidance/practice drill" if has_guidance else "Missing answer guidance"),
            VerificationCheck(name="contains_questions", passed=q_count >= min_q, detail=f"Detected {q_count} question(s) (min {min_q})" if q_count >= min_q else f"Too few questions ({q_count}/{min_q})"),
        ]
    )

    role_kws = _extract_keywords(str(args.get("target_role") or ""))
    if role_kws:
        matched = [kw for kw in role_kws if kw in low]
        checks.append(
            VerificationCheck(
                name="role_alignment",
                passed=len(matched) >= 1,
                detail=f"Aligned to target role ({', '.join(matched)})" if matched else f"Missing role keywords ({', '.join(role_kws)})",
            )
        )

    verified = all(c.passed for c in checks)
    passed_count = sum(1 for c in checks if c.passed)
    return VerificationResult(
        verified=verified,
        checks=checks,
        summary=f"{passed_count}/{len(checks)} verification checks passed"
        + (" — interview package verified." if verified else " — package incomplete."),
    )


def verify_schedule_plan(file_path: Path, content: str, args: dict[str, Any]) -> VerificationResult:
    """Verify time-blocked schedule Markdown AND its exported RFC-5545 .ics file (when requested)."""
    checks = _check_base_file(file_path, content, min_chars=120)
    has_times = bool(re.search(r"(\d{1,2}:\d{2}|day\s*\d+|block\s*\d+|time\s*slot)", content, flags=re.IGNORECASE))
    checks.append(
        VerificationCheck(
            name="contains_time_blocks",
            passed=has_times,
            detail="Includes concrete time blocks or day slots" if has_times else "Missing time blocks or day slots",
        )
    )

    if args.get("export_ics", True):
        ics_path = file_path.with_suffix(".ics")
        ics_ok = False
        ics_detail = f"Missing companion calendar file: {ics_path.name}"
        if ics_path.is_file():
            txt = ics_path.read_text(encoding="utf-8", errors="replace")
            ev_count = txt.count("BEGIN:VEVENT")
            ics_ok = "BEGIN:VCALENDAR" in txt and "END:VCALENDAR" in txt and ev_count >= 1 and "DTSTART:" in txt
            ics_detail = f"Exported valid .ics ({ev_count} event(s))" if ics_ok else "Invalid .ics structure"
        checks.append(VerificationCheck(name="ics_calendar_verified", passed=ics_ok, detail=ics_detail))

    verified = all(c.passed for c in checks)
    passed_count = sum(1 for c in checks if c.passed)
    return VerificationResult(
        verified=verified,
        checks=checks,
        summary=f"{passed_count}/{len(checks)} verification checks passed"
        + (" — schedule & calendar verified." if verified else " — output incomplete."),
    )


def verify_project_audit(file_path: Path, content: str, args: dict[str, Any]) -> VerificationResult:
    """Verify generated project audit report exists and includes real workspace & README checks."""
    checks = _check_base_file(file_path, content, min_chars=120)
    low = content.lower()
    has_ws = "authorized workspace" in low and "scanned files" in low
    has_readme = "readme completeness" in low
    has_deliv = "core deliverables status" in low
    checks.extend(
        [
            VerificationCheck(name="audit_workspace_recorded", passed=has_ws, detail="Workspace path & scanned file count present" if has_ws else "Missing workspace scan details"),
            VerificationCheck(name="audit_readme_checked", passed=has_readme, detail="README completeness evaluation included" if has_readme else "Missing README completeness evaluation"),
            VerificationCheck(name="audit_deliverables_checked", passed=has_deliv, detail="Core deliverables checklist included" if has_deliv else "Missing core deliverables breakdown"),
        ]
    )
    verified = all(c.passed for c in checks)
    passed_count = sum(1 for c in checks if c.passed)
    return VerificationResult(
        verified=verified,
        checks=checks,
        summary=f"{passed_count}/{len(checks)} verification checks passed"
        + (" — project audit verified." if verified else " — audit incomplete."),
    )


def verify_file_organization(file_path: Path, content: str, args: dict[str, Any]) -> VerificationResult:
    """Verify file organizer execution report exists, had no move failures, and destinations exist."""
    checks = _check_base_file(file_path, content, min_chars=100)
    low = content.lower()
    has_evidence = "verified move evidence" in low and ("pass " in low or "no_moves_needed" in low)
    no_failures = not bool(re.search(r"^\s*-\s*FAIL\b", content, flags=re.MULTILINE))
    checks.append(VerificationCheck(name="organization_evidence_logged", passed=has_evidence, detail="Move verification evidence recorded" if has_evidence else "Missing move evidence"))
    checks.append(VerificationCheck(name="no_move_failures", passed=no_failures, detail="Zero failed or skipped overwrite moves" if no_failures else "One or more file moves reported FAIL"))

    dest_paths = [str(p) for p in (args.get("_verified_dest_paths") or []) if str(p).strip()]
    if dest_paths:
        missing = [Path(p).name for p in dest_paths if not Path(p).is_file()]
        all_present = len(missing) == 0
        checks.append(
            VerificationCheck(
                name="destination_files_present",
                passed=all_present,
                detail=f"Confirmed {len(dest_paths)} moved file(s) at final destination"
                if all_present
                else f"Missing destination file(s): {', '.join(missing[:5])}",
            )
        )

    verified = all(c.passed for c in checks)
    passed_count = sum(1 for c in checks if c.passed)
    return VerificationResult(
        verified=verified,
        checks=checks,
        summary=f"{passed_count}/{len(checks)} verification checks passed"
        + (" — file organization verified." if verified else " — file organization incomplete."),
    )


def verify_checklist_execution(file_path: Path, content: str, args: dict[str, Any]) -> VerificationResult:
    """Verify checklist execution report exists, computes progress, and distinguishes user vs verified."""
    checks = _check_base_file(file_path, content, min_chars=120)
    low = content.lower()
    has_progress = "overall progress" in low and "%" in low
    has_distinction = "independently verified" in low and "user-confirmed" in low
    checks.extend(
        [
            VerificationCheck(name="checklist_progress_computed", passed=has_progress, detail="Progress ratio and percentage calculated" if has_progress else "Missing progress percentage calculation"),
            VerificationCheck(name="completion_distinction_clear", passed=has_distinction, detail="Distinguishes user-confirmed vs independently verified completion" if has_distinction else "Missing distinction between user-confirmed and independently verified completion"),
        ]
    )
    verified = all(c.passed for c in checks)
    passed_count = sum(1 for c in checks if c.passed)
    return VerificationResult(
        verified=verified,
        checks=checks,
        summary=f"{passed_count}/{len(checks)} verification checks passed"
        + (" — checklist execution verified." if verified else " — checklist report incomplete."),
    )


VERIFIER_MAP: dict[str, VerifierFn] = {
    "generate_interview_questions": verify_interview_questions,
    "create_project_readme": verify_project_readme,
    "create_study_plan": verify_study_plan,
    "create_action_guide": verify_document_action_guide,
    "create_document": verify_document_creator,
    "build_interview_package": verify_interview_package,
    "create_schedule_plan": verify_schedule_plan,
    "audit_project_workspace": verify_project_audit,
    "organize_workspace_files": verify_file_organization,
    "execute_checklist": verify_checklist_execution,
}


ToolAdapterFn = Callable[[dict[str, Any], dict[str, Any]], ToolExecutionOutput]


@dataclass(frozen=True)
class ToolDefinition:
    """Complete registered tool contract used by the Agent Orchestrator & UI."""

    name: str
    display_name: str
    description: str
    input_schema: Type[BaseModel]
    prompt_instruction: str
    side_effect: bool
    requires_approval: bool
    verifier: VerifierFn
    tool_kind: Literal["deliverable", "workspace"] = "deliverable"
    approval_policy: Literal["always_require_approval", "preview_then_approve"] = "always_require_approval"
    preview_fn: Optional[ToolAdapterFn] = None
    execute_fn: Optional[ToolAdapterFn] = None


def _deliverable_preview_adapter(tool_name: str, args: dict[str, Any], ctx: dict[str, Any]) -> ToolExecutionOutput:
    engine = ctx["action_engine"]
    prop = engine.propose_action(tool_name, args)
    return ToolExecutionOutput(
        tool_name=tool_name,
        title=prop.title,
        summary=prop.explanation,
        filename=prop.filename,
        content_markdown=prop.content_markdown,
        input_payload=dict(prop.input_payload),
        structured_data={"proposal": prop.model_dump()},
        is_preview=True,
    )


def _deliverable_execute_adapter(tool_name: str, args: dict[str, Any], ctx: dict[str, Any]) -> ToolExecutionOutput:
    engine = ctx["action_engine"]
    staged_prop_raw = ctx.get("staged_proposal")
    if staged_prop_raw is not None:
        prop = staged_prop_raw if isinstance(staged_prop_raw, ActionProposal) else ActionProposal.model_validate(staged_prop_raw)
    else:
        prop = engine.propose_action(tool_name, args)
    saved = engine.approve_and_save(
        prop,
        user_approved=True,
        edited_markdown=ctx.get("edited_markdown"),
        custom_filename=ctx.get("custom_filename"),
    )
    return ToolExecutionOutput(
        tool_name=tool_name,
        title=saved.title,
        summary=saved.explanation,
        filename=saved.filename,
        content_markdown=saved.content_markdown,
        saved_path=saved.saved_path,
        companion_files=list(saved.companion_files),
        record_id=saved.record_id,
        input_payload=dict(saved.input_payload),
        structured_data={"proposal": saved.model_dump()},
        is_preview=False,
    )


def _ensure_host_workspace_allowed(ctx: dict[str, Any], _args: dict[str, Any]) -> None:
    """Prevent arbitrary server-local path access in multi-user Supabase Cloud mode."""
    from database.db import get_db

    eng = ctx.get("action_engine")
    db = getattr(eng, "db", None) or get_db()
    if db is not None and getattr(db, "is_supabase_mode", False):
        if os.getenv("DONESPRINT_ALLOW_LOCAL_DEV", "").strip().lower() != "true":
            raise ToolRegistryError(
                "Host filesystem workspace access is disabled in multi-user Cloud mode for tenant isolation. "
                "Upload files via Document AI or run DoneSprint locally for host-directory tools."
            )


def _audit_preview_adapter(_tool_name: str, args: dict[str, Any], ctx: dict[str, Any]) -> ToolExecutionOutput:
    from services.workspace_tools import WorkspaceToolError, validate_authorized_workspace

    _ensure_host_workspace_allowed(ctx, args)
    try:
        ws = validate_authorized_workspace(args["workspace_dir"])
    except WorkspaceToolError as exc:
        raise ToolRegistryError(str(exc)) from exc
    goal = str(args.get("project_goal") or "").strip()
    preview_md = "\n".join(
        [
            f"# Project Audit Preview — {ws.name}",
            "",
            f"- **Authorized Workspace to Inspect:** `{ws}`",
            f"- **Max Files to Scan:** {int(args.get('max_files') or 120)}",
            f"- **Audit Goal:** {goal}" if goal else "- **Audit Scope:** Deliverables, README completeness, tests/manifest, organization issues",
            "",
            "Approving this step authorizes a bounded read-only scan of the directory above (ignoring `.git`, `.venv`, and secret files) and saves the verified Markdown audit report.",
        ]
    )
    fname = sanitize_filename(f"project_audit_{ws.name}.md", fallback_prefix="project_audit")
    return ToolExecutionOutput(
        tool_name="audit_project_workspace",
        title=f"Audit Project Workspace ({ws.name})",
        summary=f"Ready to inspect '{ws}' for missing deliverables, README completeness, and organization issues.",
        filename=fname,
        content_markdown=preview_md,
        input_payload=dict(args),
        is_preview=True,
    )


def _audit_execute_adapter(_tool_name: str, args: dict[str, Any], ctx: dict[str, Any]) -> ToolExecutionOutput:
    from services.workspace_tools import ProjectCompletionAssistant, WorkspaceToolError, format_project_audit_markdown

    _ensure_host_workspace_allowed(ctx, args)
    engine = ctx["action_engine"]
    assistant = ProjectCompletionAssistant()
    try:
        report = assistant.inspect_project(
            args["workspace_dir"],
            max_files=int(args.get("max_files") or 120),
        )
    except WorkspaceToolError as exc:
        raise ToolRegistryError(str(exc)) from exc
    goal = str(args.get("project_goal") or "").strip()
    report_md = ctx.get("edited_markdown") or format_project_audit_markdown(report, project_goal=goal)
    ws_name = Path(report.workspace_dir).name
    fname = ctx.get("custom_filename") or f"project_audit_{ws_name}.md"
    title = f"Project Audit — {ws_name}"
    summary = (
        f"Scanned {report.scanned_files} file(s); README={report.readme_completeness}; "
        f"{len(report.missing_deliverables)} missing deliverable(s); {len(report.organization_issues)} org warning(s)."
    )
    safe_name, saved_path, record_id = engine.save_markdown_artifact(
        action_type="audit_project_workspace",
        title=title,
        explanation=summary,
        filename=fname,
        content_markdown=report_md,
        input_payload=dict(args),
        user_approved=True,
    )
    return ToolExecutionOutput(
        tool_name="audit_project_workspace",
        title=title,
        summary=summary,
        filename=safe_name,
        content_markdown=report_md,
        saved_path=saved_path,
        record_id=record_id,
        input_payload=dict(args),
        structured_data={"audit_report": report.model_dump()},
        is_preview=False,
    )


def _organizer_preview_adapter(_tool_name: str, args: dict[str, Any], ctx: dict[str, Any]) -> ToolExecutionOutput:
    from services.workspace_tools import FileOrganizerService, WorkspaceToolError, format_organization_preview_markdown

    _ensure_host_workspace_allowed(ctx, args)
    org = FileOrganizerService()
    try:
        plan = org.preview_organization(args["workspace_dir"], allowed_root=args.get("allowed_root"))
    except WorkspaceToolError as exc:
        raise ToolRegistryError(str(exc)) from exc
    preview_md = format_organization_preview_markdown(plan)
    ws_name = Path(plan.workspace_dir).name
    fname = sanitize_filename(f"file_organization_{ws_name}.md", fallback_prefix="file_organization")
    payload = dict(args)
    payload["_organization_plan"] = plan.model_dump()
    return ToolExecutionOutput(
        tool_name="organize_workspace_files",
        title=f"Organize Files ({ws_name})",
        summary=f"Preview ready: {len(plan.moves)} planned move(s), {len(plan.skipped_files)} protected file(s) untouched.",
        filename=fname,
        content_markdown=preview_md,
        input_payload=payload,
        structured_data={"organization_plan": plan.model_dump()},
        is_preview=True,
    )


def _organizer_execute_adapter(_tool_name: str, args: dict[str, Any], ctx: dict[str, Any]) -> ToolExecutionOutput:
    from services.workspace_tools import (
        FileOrganizerService,
        OrganizationPlan,
        WorkspaceToolError,
        format_organization_result_markdown,
    )

    _ensure_host_workspace_allowed(ctx, args)
    engine = ctx["action_engine"]
    org = FileOrganizerService()
    staged_plan_raw = args.get("_organization_plan")
    try:
        if staged_plan_raw:
            plan = OrganizationPlan.model_validate(staged_plan_raw)
        else:
            plan = org.preview_organization(args["workspace_dir"], allowed_root=args.get("allowed_root"))

        rec = org.apply_organization(
            plan,
            user_approved=True,
            allowed_root=args.get("allowed_root"),
        )
    except WorkspaceToolError as exc:
        raise ToolRegistryError(str(exc)) from exc
    result_md = format_organization_result_markdown(plan, rec)
    if rec.verification_status != "passed" and rec.error_message:
        raise ToolRegistryError(f"File organization failed verification: {rec.error_message}")

    ws_name = Path(plan.workspace_dir).name
    fname = ctx.get("custom_filename") or f"file_organization_{ws_name}.md"
    title = f"Workspace File Organization — {ws_name}"
    summary = f"Moved {len(plan.moves)} file(s) inside '{ws_name}' safely ({rec.verification_status})."

    clean_input = {k: v for k, v in args.items() if k != "_organization_plan"}
    safe_name, saved_path, record_id = engine.save_markdown_artifact(
        action_type="organize_workspace_files",
        title=title,
        explanation=summary,
        filename=fname,
        content_markdown=result_md,
        input_payload=clean_input,
        user_approved=True,
    )
    verify_args = dict(clean_input)
    verify_args["_verified_dest_paths"] = [mv.destination_path for mv in plan.moves]
    return ToolExecutionOutput(
        tool_name="organize_workspace_files",
        title=title,
        summary=summary,
        filename=safe_name,
        content_markdown=result_md,
        saved_path=saved_path,
        record_id=record_id,
        input_payload=verify_args,
        structured_data={"organization_plan": plan.model_dump(), "execution_record": rec.model_dump()},
        execution_record=rec,
        is_preview=False,
    )


def _checklist_load_or_build(args: dict[str, Any], history: Any) -> tuple[TaskOutcomeContract, str]:
    contract_id = str(args.get("contract_id") or "").strip()
    now = utc_now_iso()
    if contract_id:
        raw = history.get_task_contract(contract_id)
        if raw:
            contract = TaskOutcomeContract.model_validate(raw)
            if args.get("items") and not any(i.actor_type == "user" for i in contract.checklist_items):
                existing_ids = {i.item_id for i in contract.checklist_items}
                added = []
                for idx, txt in enumerate(args["items"], start=1):
                    iid = f"chk_{idx}"
                    while iid in existing_ids:
                        idx += 1
                        iid = f"chk_{idx}"
                    existing_ids.add(iid)
                    added.append(ChecklistItem(item_id=iid, title=str(txt).strip()[:235], actor_type="user", updated_at=now))
                contract = contract.model_copy(update={"checklist_items": list(contract.checklist_items) + added, "updated_at": now})
            return contract, "Loaded active outcome contract checklist."

    raw_items = [str(x).strip() for x in (args.get("items") or []) if str(x).strip()]
    if not raw_items:
        raw_items = [f"Complete first actionable slice for: {args['task_title'][:120]}"]
    chk_items = [
        ChecklistItem(item_id=f"user_{idx}", title=txt[:235], actor_type="user", updated_at=now)
        for idx, txt in enumerate(raw_items, start=1)
    ]
    contract = TaskOutcomeContract(
        contract_id=contract_id or f"ctr_{uuid.uuid4().hex[:8]}",
        task_title=args["task_title"],
        original_instruction=args["task_title"],
        desired_outcome=f"Track and complete verified checklist for {args['task_title']}",
        definition_of_done="Every checklist item is completed with evidence.",
        checklist_items=chk_items,
        execution_status="requires_user_action",
        created_at=now,
        updated_at=now,
    )
    return contract, "Created structured checklist from plan items."


def _checklist_preview_adapter(_tool_name: str, args: dict[str, Any], ctx: dict[str, Any]) -> ToolExecutionOutput:
    from services.workspace_tools import ChecklistExecutorService, format_checklist_report_markdown

    history = ctx["history_service"]
    contract, note = _checklist_load_or_build(args, history)
    progress = ChecklistExecutorService.get_progress(contract)
    preview_md = format_checklist_report_markdown(contract, progress, note=f"PREVIEW — {note}")
    fname = sanitize_filename(f"checklist_{contract.task_title[:40]}.md", fallback_prefix="checklist")
    return ToolExecutionOutput(
        tool_name="execute_checklist",
        title=f"Checklist Preview — {contract.task_title}",
        summary=f"{progress.completed}/{progress.total} items done ({progress.percent}%); awaiting approval to persist & save report.",
        filename=fname,
        content_markdown=preview_md,
        input_payload=dict(args),
        structured_data={"contract_id": contract.contract_id, "progress": progress.model_dump()},
        is_preview=True,
    )


def _checklist_execute_adapter(_tool_name: str, args: dict[str, Any], ctx: dict[str, Any]) -> ToolExecutionOutput:
    from services.workspace_tools import ChecklistExecutorService, WorkspaceToolError, format_checklist_report_markdown

    engine = ctx["action_engine"]
    history = ctx["history_service"]
    executor = ChecklistExecutorService(history_service=history)
    contract, note = _checklist_load_or_build(args, history)

    op = args.get("operation", "create_or_sync")
    if op == "update_item":
        item_id = str(args.get("item_id") or "").strip()
        item_status = args.get("item_status")
        if not item_id or not item_status:
            raise ToolRegistryError("`update_item` requires both `item_id` and `item_status`.")
        if item_status == "completed" and not bool(args.get("user_confirmed")):
            raise ToolRegistryError(
                "Explicit `user_confirmed=True` is required before marking a user checklist item completed."
            )
        try:
            if item_status == "completed":
                contract = executor.mark_complete(contract, item_id, evidence=str(args.get("evidence") or ""), persist=True)
                note = f"User-confirmed `{item_id}` completed."
            elif item_status == "blocked":
                contract = executor.mark_blocked(contract, item_id, reason=str(args.get("evidence") or "Blocked"), persist=True)
                note = f"Marked `{item_id}` blocked."
            elif item_status == "in_progress":
                contract = executor.mark_in_progress(contract, item_id, persist=True)
                note = f"Marked `{item_id}` in progress."
            else:
                contract = executor._update_item(contract, item_id, "pending", evidence=str(args.get("evidence") or ""), persist=True)
                note = f"Reset `{item_id}` to pending."
        except WorkspaceToolError as exc:
            raise ToolRegistryError(str(exc)) from exc
    else:
        history.save_task_contract(contract)

    progress = ChecklistExecutorService.get_progress(contract)
    report_md = ctx.get("edited_markdown") or format_checklist_report_markdown(contract, progress, note=note)
    fname = ctx.get("custom_filename") or f"checklist_{contract.task_title[:40]}.md"
    title = f"Task Checklist — {contract.task_title}"
    summary = f"Checklist progress: {progress.completed}/{progress.total} ({progress.percent}%), {len(progress.blocked_ids)} blocked."
    safe_name, saved_path, record_id = engine.save_markdown_artifact(
        action_type="execute_checklist",
        title=title,
        explanation=summary,
        filename=fname,
        content_markdown=report_md,
        input_payload=dict(args),
        user_approved=True,
    )
    return ToolExecutionOutput(
        tool_name="execute_checklist",
        title=title,
        summary=summary,
        filename=safe_name,
        content_markdown=report_md,
        saved_path=saved_path,
        record_id=record_id,
        input_payload=dict(args),
        structured_data={"contract": contract.model_dump(), "progress": progress.model_dump()},
        is_preview=False,
    )


class ToolRegistry:
    """Central allowlist registry validating tools, schemas, execution, approval, and verification."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        if not tool.name or not re.match(r"^[a-z][a-z0-9_]*$", tool.name):
            raise ToolRegistryError(f"Invalid tool name: '{tool.name}'")
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition:
        key = (name or "").strip()
        tool = self._tools.get(key)
        if tool is None:
            allowed = ", ".join(sorted(self._tools.keys())) or "none"
            raise ToolRegistryError(
                f"Rejected unknown or unregistered tool '{name}'. Allowed tools: {allowed}."
            )
        return tool

    def has_tool(self, name: str) -> bool:
        return (name or "").strip() in self._tools

    def list_tools(self) -> list[ToolDefinition]:
        return list(self._tools.values())

    def validate_args(self, name: str, raw_args: dict[str, Any]) -> dict[str, Any]:
        """Validate arguments strictly against the registered tool's Pydantic schema."""
        tool = self.get(name)
        if not isinstance(raw_args, dict):
            raise ToolRegistryError(f"Tool '{name}' arguments must be a dictionary.")
        try:
            validated = tool.input_schema.model_validate(raw_args)
            return validated.model_dump()
        except ValidationError as exc:
            first = exc.errors()[0] if exc.errors() else {"loc": (), "msg": "invalid input"}
            loc = ".".join(str(x) for x in first.get("loc", ()))
            raise ToolRegistryError(
                f"Invalid arguments for tool '{name}' ({loc}: {first.get('msg')})."
            ) from exc

    def verify_output(
        self,
        name: str,
        file_path: Path,
        content: str,
        args: Optional[dict[str, Any]] = None,
    ) -> VerificationResult:
        """Run the registered tool's real structural verifier."""
        tool = self.get(name)
        return tool.verifier(file_path, content, args or {})

    def _build_runtime_context(
        self,
        *,
        action_engine: Optional[Any] = None,
        history_service: Optional[Any] = None,
        staged_proposal: Optional[Any] = None,
        edited_markdown: Optional[str] = None,
        custom_filename: Optional[str] = None,
    ) -> dict[str, Any]:
        from services.action_engine import ActionEngineService
        from services.history_service import HistoryService

        eng = action_engine if action_engine is not None else ActionEngineService()
        hist = history_service if history_service is not None else HistoryService(db=eng.db)
        return {
            "action_engine": eng,
            "history_service": hist,
            "staged_proposal": staged_proposal,
            "edited_markdown": edited_markdown,
            "custom_filename": custom_filename,
        }

    def preview_tool(
        self,
        name: str,
        raw_args: dict[str, Any],
        *,
        action_engine: Optional[Any] = None,
        history_service: Optional[Any] = None,
    ) -> ToolExecutionOutput:
        """Validate arguments and generate a non-destructive preview before user approval."""
        tool = self.get(name)
        preserve_internal = {k: v for k, v in (raw_args or {}).items() if str(k).startswith("_")}
        clean_args = self.validate_args(name, raw_args)
        clean_args.update(preserve_internal)
        if tool.preview_fn is None:
            raise ToolRegistryError(f"Tool '{name}' does not support preview mode.")
        ctx = self._build_runtime_context(action_engine=action_engine, history_service=history_service)
        return tool.preview_fn(name, clean_args, ctx)

    def execute_tool(
        self,
        name: str,
        raw_args: dict[str, Any],
        *,
        user_approved: bool = False,
        staged_proposal: Optional[Any] = None,
        edited_markdown: Optional[str] = None,
        custom_filename: Optional[str] = None,
        action_engine: Optional[Any] = None,
        history_service: Optional[Any] = None,
    ) -> ToolExecutionOutput:
        """Validate inputs, enforce approval policy, execute tool safely, and verify output."""
        tool = self.get(name)
        if tool.requires_approval and not user_approved:
            raise ToolRegistryError(f"Explicit user approval is required before executing '{name}'.")

        preserve_internal = {k: v for k, v in (raw_args or {}).items() if str(k).startswith("_")}
        clean_args = self.validate_args(name, raw_args)
        clean_args.update(preserve_internal)
        if tool.execute_fn is None:
            raise ToolRegistryError(f"Tool '{name}' has no registered executor.")

        ctx = self._build_runtime_context(
            action_engine=action_engine,
            history_service=history_service,
            staged_proposal=staged_proposal,
            edited_markdown=edited_markdown,
            custom_filename=custom_filename,
        )
        out = tool.execute_fn(name, clean_args, ctx)

        file_path = Path(out.saved_path) if out.saved_path else Path("")
        verification = self.verify_output(name, file_path, out.content_markdown, out.input_payload)
        return out.model_copy(update={"verification": verification})

    def describe_for_llm(self) -> str:
        """Render a compact, accurate catalog of allowed tools and JSON schemas for planning."""
        blocks: list[str] = []
        for tool in self._tools.values():
            schema_dict = tool.input_schema.model_json_schema()
            props = schema_dict.get("properties", {})
            required = schema_dict.get("required", [])
            compact_props = {
                k: {
                    "type": v.get("type", "string"),
                    **({"enum": v["enum"]} if "enum" in v else {}),
                    **({"default": v["default"]} if "default" in v else {}),
                    **({"minimum": v["minimum"]} if "minimum" in v else {}),
                    **({"maximum": v["maximum"]} if "maximum" in v else {}),
                }
                for k, v in props.items()
            }
            blocks.append(
                f"- Tool: {tool.name} ({tool.display_name})\n"
                f"  Description: {tool.description}\n"
                f"  Kind: {tool.tool_kind} · Policy: {tool.approval_policy}\n"
                f"  Side effect: {tool.side_effect} (requires user approval: {tool.requires_approval})\n"
                f"  Required args: {required}\n"
                f"  Args schema: {json.dumps(compact_props)}"
            )
        return "\n".join(blocks)


def _from_action_spec(spec: ActionToolSpec) -> ToolDefinition:
    verifier = VERIFIER_MAP.get(spec.name)
    if verifier is None:
        raise ToolRegistryError(f"No verifier registered for tool '{spec.name}'.")
    return ToolDefinition(
        name=spec.name,
        display_name=spec.display_name,
        description=spec.description,
        input_schema=spec.input_schema,
        prompt_instruction=spec.prompt_instruction,
        side_effect=True,
        requires_approval=True,
        verifier=verifier,
        tool_kind="deliverable",
        approval_policy="preview_then_approve",
        preview_fn=lambda n, a, ctx: _deliverable_preview_adapter(n, a, ctx),
        execute_fn=lambda n, a, ctx: _deliverable_execute_adapter(n, a, ctx),
    )


def build_default_registry() -> ToolRegistry:
    """Build the default DoneSprint ToolRegistry containing all deliverable & workspace tools."""
    registry = ToolRegistry()
    for spec in ACTION_REGISTRY.values():
        registry.register(_from_action_spec(spec))

    # Phase 3: Register functional, safe workspace tools cleanly through the central registry
    registry.register(
        ToolDefinition(
            name="audit_project_workspace",
            display_name="Audit Project Workspace",
            description="Inspects an explicitly authorized project folder for missing deliverables, README completeness, and organization issues, then saves a verified audit report.",
            input_schema=ProjectAuditInput,
            prompt_instruction="Provide an explicit authorized `workspace_dir` path to audit for README completeness and missing deliverables.",
            side_effect=True,
            requires_approval=True,
            verifier=verify_project_audit,
            tool_kind="workspace",
            approval_policy="always_require_approval",
            preview_fn=_audit_preview_adapter,
            execute_fn=_audit_execute_adapter,
        )
    )
    registry.register(
        ToolDefinition(
            name="organize_workspace_files",
            display_name="Organize Workspace Files",
            description="Previews top-level file categorization inside an explicitly authorized directory, requests approval, safely moves non-secret files without overwriting or deleting, and verifies final locations.",
            input_schema=FileOrganizerInput,
            prompt_instruction="Provide an explicit authorized `workspace_dir` path to preview and safely organize top-level files into category folders.",
            side_effect=True,
            requires_approval=True,
            verifier=verify_file_organization,
            tool_kind="workspace",
            approval_policy="preview_then_approve",
            preview_fn=_organizer_preview_adapter,
            execute_fn=_organizer_execute_adapter,
        )
    )
    registry.register(
        ToolDefinition(
            name="execute_checklist",
            display_name="Task Checklist Executor",
            description="Creates or updates dependency-aware task checklist items with user confirmation, evidence notes, blocked detection, progress percentage, and saved verification report.",
            input_schema=ChecklistExecutorInput,
            prompt_instruction="Track checklist steps from an approved plan with progress percentage, blocked item checks, and user confirmation evidence.",
            side_effect=True,
            requires_approval=True,
            verifier=verify_checklist_execution,
            tool_kind="workspace",
            approval_policy="preview_then_approve",
            preview_fn=_checklist_preview_adapter,
            execute_fn=_checklist_execute_adapter,
        )
    )
    return registry


_default_registry: Optional[ToolRegistry] = None


def get_tool_registry() -> ToolRegistry:
    """Return process-wide default ToolRegistry instance."""
    global _default_registry
    if _default_registry is None:
        _default_registry = build_default_registry()
    return _default_registry

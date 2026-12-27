"""User-friendly presentation helpers and technical detail abstraction for DoneSprint.

All ordinary UI labels, status indicators, error messages, and deliverable cards pass
through this module so internal implementation details (Python filenames, database IDs,
tool identifiers, raw model IDs, JSON payloads, HTTP codes, and stack traces) stay out of
ordinary user views while full technical diagnostics remain available in internal logs
and the opt-in Settings developer diagnostics panel.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import streamlit as st

_UI_LOGGER = logging.getLogger("donesprint.ui")

# ---------------------------------------------------------------------------
# Tool & Deliverable Friendly Copy Registry
# ---------------------------------------------------------------------------

_TOOL_PRESENTATIONS: dict[str, dict[str, str]] = {
    "generate_interview_questions": {
        "title": "Practice Interview Questions",
        "button": "Create practice interview questions",
        "description": "Tailored interview questions and clear answer pointers for your target role.",
    },
    "build_interview_package": {
        "title": "Your Interview Preparation Pack",
        "button": "Create my interview preparation pack",
        "description": "Your interview questions, key technical topics, and preparation schedule are ready.",
    },
    "create_interview_preparation_package": {
        "title": "Your Interview Preparation Pack",
        "button": "Create my interview preparation pack",
        "description": "Your interview questions, key technical topics, and preparation schedule are ready.",
    },
    "create_project_readme": {
        "title": "Project Overview Guide",
        "button": "Create my project overview",
        "description": "A clean summary of your project goals, setup steps, and usage details.",
    },
    "create_study_plan": {
        "title": "Personalized Study Plan",
        "button": "Create my study plan",
        "description": "A structured study breakdown with manageable milestones and review blocks.",
    },
    "create_document_deliverable": {
        "title": "Custom Deliverable Document",
        "button": "Create my document",
        "description": "A structured document saved and ready for you to review or download.",
    },
    "document_creator": {
        "title": "Custom Deliverable Document",
        "button": "Create my document",
        "description": "A structured document saved and ready for you to review or download.",
    },
    "create_schedule_plan": {
        "title": "Actionable Time Schedule",
        "button": "Create my schedule",
        "description": "A realistic time-blocked schedule you can review and add to your calendar.",
    },
    "schedule_planner": {
        "title": "Actionable Time Schedule",
        "button": "Create my schedule",
        "description": "A realistic time-blocked schedule you can review and add to your calendar.",
    },
    "audit_project_workspace": {
        "title": "Project Review Report",
        "button": "Review my project",
        "description": "A clear check of what is complete in your project folder and what still needs work.",
    },
    "project_completion_assistant": {
        "title": "Project Review Report",
        "button": "Review my project",
        "description": "A clear check of what is complete in your project folder and what still needs work.",
    },
    "organize_workspace_files": {
        "title": "Workspace Organization Plan",
        "button": "Organize my project files",
        "description": "A safe organization plan for your selected folder with preview before moving files.",
    },
    "file_organizer": {
        "title": "Workspace Organization Plan",
        "button": "Organize my project files",
        "description": "A safe organization plan for your selected folder with preview before moving files.",
    },
    "manage_task_checklist": {
        "title": "Task Progress Checklist",
        "button": "Create my action checklist",
        "description": "An interactive step-by-step checklist to track progress on your plan.",
    },
    "checklist_executor": {
        "title": "Task Progress Checklist",
        "button": "Create my action checklist",
        "description": "An interactive step-by-step checklist to track progress on your plan.",
    },
    "execute_checklist": {
        "title": "Task Progress Checklist",
        "button": "Create my action checklist",
        "description": "An interactive step-by-step checklist to track progress on your plan.",
    },
}


def friendly_tool_title(tool_name: str | None) -> str:
    raw = str(tool_name or "").strip()
    if not raw:
        return "Task Step"
    entry = _TOOL_PRESENTATIONS.get(raw.lower())
    if entry:
        return entry["title"]
    return raw.replace("_", " ").strip().title()


def friendly_tool_button(tool_name: str | None) -> str:
    raw = str(tool_name or "").strip()
    if not raw:
        return "Run this step"
    entry = _TOOL_PRESENTATIONS.get(raw.lower())
    if entry:
        return entry["button"]
    cleaned = raw.replace("_", " ").strip()
    return f"Run {cleaned}"


def friendly_tool_description(tool_name: str | None) -> str:
    raw = str(tool_name or "").strip()
    entry = _TOOL_PRESENTATIONS.get(raw.lower())
    if entry:
        return entry["description"]
    return "Your generated material is ready to review and download."


def friendly_file_type(filename: str | None) -> str:
    suffix = Path(str(filename or "")).suffix.lower()
    mapping = {
        ".md": "Formatted Document",
        ".txt": "Text Document",
        ".ics": "Calendar Schedule",
        ".pdf": "PDF Document",
        ".png": "PNG Image",
        ".jpg": "JPEG Image",
        ".jpeg": "JPEG Image",
        ".csv": "Spreadsheet Table",
    }
    return mapping.get(suffix, "Downloadable File")


def friendly_deliverable_title(filename: str | None, tool_name: str | None = None, fallback: str = "") -> str:
    if tool_name and tool_name.lower() in _TOOL_PRESENTATIONS:
        return _TOOL_PRESENTATIONS[tool_name.lower()]["title"]
    name = Path(str(filename or "")).stem.replace("_", " ").replace("-", " ").strip()
    # Strip trailing random hex hashes if present (e.g., "..._a1b2c3d4")
    name = re.sub(r"\s+[0-9a-f]{6,12}$", "", name, flags=re.IGNORECASE).strip()
    if fallback.strip():
        return fallback.strip()
    if name:
        return name.title()
    return "Your Prepared Document"


# ---------------------------------------------------------------------------
# Status, Blocker & Route Mappings
# ---------------------------------------------------------------------------

_STATUS_MAP: dict[str, tuple[str, str, str]] = {
    "WAITING_FOR_APPROVAL": ("Needs your approval", "#FBBF24", "rgba(251,191,36,0.14)"),
    "AWAITING_APPROVAL": ("Needs your approval", "#FBBF24", "rgba(251,191,36,0.14)"),
    "PENDING_APPROVAL": ("Needs your approval", "#FBBF24", "rgba(251,191,36,0.14)"),
    "EXECUTING": ("Working on it", "#818CF8", "rgba(99,102,241,0.16)"),
    "RUNNING": ("Working on it", "#818CF8", "rgba(99,102,241,0.16)"),
    "IN_PROGRESS": ("Working on it", "#818CF8", "rgba(99,102,241,0.16)"),
    "VERIFYING": ("Checking the result", "#38BDF8", "rgba(56,189,248,0.14)"),
    "PARTIALLY_COMPLETED": ("Partially completed", "#FBBF24", "rgba(251,191,36,0.14)"),
    "PARTIAL": ("Partially completed", "#FBBF24", "rgba(251,191,36,0.14)"),
    "VERIFIED_COMPLETED": ("Successfully completed", "#34D399", "rgba(52,211,153,0.14)"),
    "VERIFIED": ("Successfully completed", "#34D399", "rgba(52,211,153,0.14)"),
    "COMPLETED": ("Successfully completed", "#34D399", "rgba(52,211,153,0.14)"),
    "DONE": ("Successfully completed", "#34D399", "rgba(52,211,153,0.14)"),
    "USER_ACTION_REQUIRED": ("Your attention is needed", "#F59E0B", "rgba(245,158,11,0.14)"),
    "REQUIRES_USER_ACTION": ("Your attention is needed", "#F59E0B", "rgba(245,158,11,0.14)"),
    "MANUAL_REQUIRED": ("Your attention is needed", "#F59E0B", "rgba(245,158,11,0.14)"),
    "FAILED": ("Something went wrong", "#F87171", "rgba(248,113,113,0.14)"),
    "ERROR": ("Something went wrong", "#F87171", "rgba(248,113,113,0.14)"),
    "ANALYZING": ("Understanding your task", "#A78BFA", "rgba(167,139,250,0.14)"),
    "PLANNED": ("Your action plan is ready", "#818CF8", "rgba(99,102,241,0.14)"),
    "READY_FOR_APPROVAL": ("Your action plan is ready", "#FBBF24", "rgba(251,191,36,0.14)"),
    "PROPOSED": ("Needs your approval", "#FBBF24", "rgba(251,191,36,0.14)"),
    "APPROVED": ("Ready to run", "#34D399", "rgba(52,211,153,0.14)"),
    "REJECTED": ("Declined", "#94A3B8", "rgba(148,163,184,0.14)"),
    "CANCELLED": ("Cancelled", "#94A3B8", "rgba(148,163,184,0.14)"),
    "SKIPPED": ("Skipped", "#94A3B8", "rgba(148,163,184,0.14)"),
    "BLOCKED": ("Waiting on an earlier step", "#F59E0B", "rgba(245,158,11,0.14)"),
    "INTERRUPTED": ("Paused early", "#F59E0B", "rgba(245,158,11,0.14)"),
    "PENDING": ("Up next", "#94A3B8", "rgba(148,163,184,0.14)"),
    "DRAFT": ("Getting started", "#818CF8", "rgba(99,102,241,0.14)"),
    "CONFIRMED": ("Confirmed", "#34D399", "rgba(52,211,153,0.14)"),
}


def friendly_status(status: str | None) -> tuple[str, str, str]:
    """Return `(user_label, text_hex, bg_rgba)` for any internal status or enum."""
    raw = str(status or "").strip().upper()
    if raw in _STATUS_MAP:
        return _STATUS_MAP[raw]
    cleaned = raw.replace("_", " ").title() if raw else "Ready"
    return (cleaned, "#94A3B8", "rgba(148,163,184,0.14)")


def friendly_status_label(status: str | None) -> str:
    return friendly_status(status)[0]


def friendly_route_label(capability_level: str | None) -> tuple[str, str, str]:
    raw = str(capability_level or "").strip().upper()
    if raw == "FULLY_EXECUTABLE":
        return ("DoneSprint can handle this end-to-end", "#34D399", "rgba(52,211,153,0.14)")
    if raw == "PARTIALLY_EXECUTABLE":
        return ("DoneSprint prepares the groundwork, then guides you", "#FBBF24", "rgba(251,191,36,0.14)")
    if raw in ("UNAVAILABLE_CAPABILITY", "GUIDED_ONLY", "USER_ONLY"):
        return ("Guided step-by-step support", "#818CF8", "rgba(99,102,241,0.14)")
    return ("Action plan ready", "#818CF8", "rgba(99,102,241,0.14)")


def friendly_argument_label(key: str) -> str:
    mapping = {
        "topic": "Topic or Subject",
        "role": "Target Role",
        "difficulty": "Difficulty Level",
        "count": "Number of Items",
        "project_name": "Project Name",
        "summary": "Overview Summary",
        "tech_stack": "Tools & Technologies",
        "setup_steps": "Setup Steps",
        "usage_examples": "Usage Examples",
        "goal": "Goal",
        "timeframe_days": "Days to Complete",
        "daily_hours": "Hours per Day",
        "current_level": "Current Level",
        "title": "Document Title",
        "doc_type": "Document Type",
        "sections": "Key Sections",
        "context": "Background Details",
        "workspace_path": "Selected Folder",
        "target_directory": "Folder Location",
        "checklist_title": "Checklist Title",
        "items": "Checklist Steps",
        "schedule_title": "Schedule Title",
        "tasks": "Scheduled Tasks",
        "start_date": "Start Date",
    }
    raw = str(key or "").strip()
    return mapping.get(raw, raw.replace("_", " ").strip().title())


# ---------------------------------------------------------------------------
# Developer Diagnostics & Error Sanitization
# ---------------------------------------------------------------------------

def is_developer_mode() -> bool:
    """Return True only when user explicitly toggled Developer Diagnostics in Settings."""
    return bool(st.session_state.get("show_dev_diagnostics", False))


_TECHNICAL_PATTERNS = re.compile(
    r"(Traceback|File \"|services/|database/|app/|/tmp/|/home/|/mount/|"
    r"HTTP\s*[45]\d\d|AuthenticationError|FileNotFoundError|PermissionError|"
    r"SarvamClientError|SupabaseBackendError|ValidationError|JSONDecodeError|"
    r"UnicodeDecodeError|sarvam-[\w:-]+|saaras:[\w:-]+|bulbul:[\w:-]+|"
    r"mayura:[\w:-]+|embeddinggemma-[\w:-]+|\.py\b|\.db\b|sqlite|postgres|contract_id|plan_id|step_id)",
    re.IGNORECASE,
)


def sanitize_error_for_user(
    error: Any,
    *,
    context: str = "request",
) -> str:
    """Log the full exception internally and return a clear, non-technical message."""
    raw = str(error or "").strip()
    if raw:
        _UI_LOGGER.warning("User-facing error intercepted (%s): %s", context, raw)

    lower = raw.lower()
    if not raw:
        return "We couldn't complete that step right now. Please try again."

    if any(tok in lower for tok in ("permission", "not allowed", "access denied", "notauthenticated", "unauthorized", "rls")):
        if "mic" in lower or "audio" in context.lower() or "record" in context.lower():
            return "Microphone access wasn't granted. Please allow microphone permission in your browser and try again."
        return "You don't have permission to access that item, or your session needs a refresh."

    if any(tok in lower for tok in ("api key", "sarvam_api_key", "401", "403", "authenticationerror", "invalid key")):
        return "The AI assistant isn't connected right now. Please check your configuration in Settings and try again."

    if "filenotfound" in lower or "no such file" in lower or "missing generated" in lower:
        return "We couldn't find the generated file. Please try creating it again."

    if "30" in lower and ("second" in lower or "limit" in lower or "audio" in context.lower()):
        return "That recording was too long or couldn't be processed. Please keep voice recordings under 30 seconds and try again."

    if "cannot be modified after the widget" in lower or "streamlitapiexception" in lower:
        return "We couldn't update the input field right now. Please try again."

    if any(tok in lower for tok in ("mic", "audio", "speech", "saaras")) or context == "voice":
        return "We couldn't transcribe that voice recording. Please speak clearly and try again, or type your task instead."

    if any(tok in lower for tok in ("document", "pdf", "vision", "unicodedecode", "parse", "extract")) or context == "document":
        return "We couldn't read that document cleanly. Please try a clear PDF, PNG, or JPEG file, or paste the key details."

    if any(tok in lower for tok in ("timeout", "timed out", "connection", "network", "502", "503", "504")):
        return "The assistant took too long to respond. Please check your connection and try again."

    if any(tok in lower for tok in ("json", "validationerror", "pydantic")):
        return "We had trouble organizing that response cleanly. Please try again."

    if _TECHNICAL_PATTERNS.search(raw):
        return "We couldn't process your request right now. Please try again."

    # Even for simple strings, cap overly verbose text
    if len(raw) > 220:
        return "We couldn't process your request right now. Please try again."
    return raw


def format_readable_extraction_summary(ext_data: dict[str, Any]) -> dict[str, Any]:
    """Return user-friendly summary fields from an extraction record without raw IDs/paths."""
    structured = ext_data.get("structured_data")
    key_fields: list[tuple[str, str]] = []
    if isinstance(structured, dict):
        for k, v in structured.items():
            label = str(k).replace("_", " ").strip().title()
            if isinstance(v, list):
                val = ", ".join(str(x) for x in v[:6] if x is not None)
            elif isinstance(v, dict):
                val = "; ".join(f"{sk.replace('_', ' ')}: {sv}" for sk, sv in list(v.items())[:5])
            else:
                val = str(v or "").strip()
            if val:
                key_fields.append((label, val))

    summary_text = str(ext_data.get("summary") or "").strip()
    extracted_text = str(ext_data.get("extracted_text") or "").strip()
    lines = [ln.strip() for ln in extracted_text.splitlines() if ln.strip()]
    preview_text = "\n".join(lines[:14])
    if len(preview_text) > 1200:
        preview_text = preview_text[:1200].rstrip() + "..."

    return {
        "filename": Path(str(ext_data.get("filename") or "Uploaded Document")).name,
        "summary": summary_text,
        "preview": preview_text,
        "key_fields": key_fields,
    }

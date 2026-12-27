"""Milestone C: Safe, Deterministic Local Execution Tools.

Provides bounded, non-LLM execution tools with explicit approval gates,
path-traversal guards, zero deletion, zero silent overwrites, and real
verification evidence:
  1. ChecklistExecutorService — Dependency-aware task checklist executor.
  2. ProjectCompletionAssistant — Authorized workspace deliverable scanner & doc drafter.
  3. FileOrganizerService — Preview-first, non-destructive workspace file organizer.
  4. build_ics_calendar — RFC-5545 .ics calendar exporter for Schedule Planner.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from services.clock import local_now
from database.db import BASE_DIR, utc_now_iso
from services.history_service import HistoryService
from services.models import (
    ChecklistItem,
    ExecutionActionRecord,
    TaskOutcomeContract,
)


class WorkspaceToolError(Exception):
    """Raised when a workspace tool request violates safety, approval, or dependency rules."""


# ─────────────────────────────────────────────────────────────────────────────
# Shared path containment helpers
# ─────────────────────────────────────────────────────────────────────────────

FORBIDDEN_SYSTEM_ROOTS = {
    Path("/"),
    Path("/etc"),
    Path("/usr"),
    Path("/bin"),
    Path("/sbin"),
    Path("/lib"),
    Path("/lib64"),
    Path("/boot"),
    Path("/dev"),
    Path("/proc"),
    Path("/sys"),
    Path("/root"),
    Path("/var"),
}

IGNORED_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache"}
SECRET_FILE_NAMES = {".env", ".env.local", ".env.production", "secrets.toml", "credentials.json"}

CATEGORY_EXTENSIONS: dict[str, set[str]] = {
    "Documents": {".pdf", ".doc", ".docx", ".txt", ".md", ".rtf", ".odt", ".ppt", ".pptx"},
    "Spreadsheets": {".csv", ".tsv", ".xls", ".xlsx", ".ods"},
    "Images": {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp"},
    "Code": {".py", ".js", ".ts", ".tsx", ".jsx", ".html", ".css", ".json", ".yaml", ".yml", ".sql", ".sh"},
    "Archives": {".zip", ".tar", ".gz", ".rar", ".7z"},
    "Audio_Video": {".mp3", ".wav", ".m4a", ".ogg", ".mp4", ".mov", ".mkv"},
}


INTERNAL_FORBIDDEN_DIRS = {
    (BASE_DIR / "data").resolve(),
    (BASE_DIR / "generated").resolve(),
    (BASE_DIR / ".git").resolve(),
    (BASE_DIR / ".streamlit").resolve(),
    (BASE_DIR / ".venv").resolve(),
}


def validate_authorized_workspace(workspace_dir: str | Path, allowed_root: Optional[str | Path] = None) -> Path:
    """Strictly verify a workspace path exists, is not a system or app-internal dir, and stays inside allowed_root."""
    raw = str(workspace_dir or "").strip()
    if not raw:
        raise WorkspaceToolError("An explicit workspace directory must be provided.")

    target = Path(raw).expanduser().resolve()
    if not target.exists() or not target.is_dir():
        raise WorkspaceToolError(f"Authorized workspace directory does not exist: '{target}'.")

    for sys_root in FORBIDDEN_SYSTEM_ROOTS:
        if target == sys_root or (sys_root != Path("/") and sys_root in target.parents):
            raise WorkspaceToolError(f"Access to system directory '{target}' is forbidden.")

    for protected in INTERNAL_FORBIDDEN_DIRS:
        if target == protected or protected in target.parents:
            raise WorkspaceToolError(f"Access to internal application directory '{target}' is forbidden.")

    app_root = BASE_DIR.resolve()
    if allowed_root is None and (target == app_root or app_root in target.parents):
        raise WorkspaceToolError(
            "Direct access to the DoneSprint application directory is forbidden without an explicit allowed_root."
        )

    if allowed_root is not None:
        root_resolved = Path(allowed_root).expanduser().resolve()
        if target != root_resolved and root_resolved not in target.parents:
            raise WorkspaceToolError(
                f"Workspace '{target}' is outside explicitly authorized root '{root_resolved}'."
            )
    return target


def _is_secret_or_dotfile(path: Path) -> bool:
    name = path.name.lower()
    return name.startswith(".") or name in SECRET_FILE_NAMES or name.endswith((".pem", ".key", ".p12"))


# ─────────────────────────────────────────────────────────────────────────────
# Tool: RFC-5545 .ics Calendar Exporter (used by create_schedule_plan)
# ─────────────────────────────────────────────────────────────────────────────

def _ics_escape(value: str) -> str:
    return (
        (value or "")
        .replace("\\", "\\\\")
        .replace(";", "\\;")
        .replace(",", "\\,")
        .replace("\r\n", "\\n")
        .replace("\n", "\\n")
    )


def build_ics_calendar(
    goal_title: str,
    tasks_to_schedule: str,
    *,
    start_date: str = "",
    daily_start_time: str = "09:00",
    block_minutes: int = 45,
    days: int = 2,
) -> tuple[str, int]:
    """Deterministically generate a valid RFC-5545 .ics calendar string from task lines.

    Returns (ics_content, event_count). Zero external API writes.
    """
    raw_lines = [
        re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", ln).strip()
        for ln in (tasks_to_schedule or "").splitlines()
        if ln.strip()
    ]
    if not raw_lines:
        raw_lines = [f"Focused work block: {goal_title.strip()}"]
    # Also support comma-separated single-line inputs
    if len(raw_lines) == 1 and "," in raw_lines[0]:
        parts = [p.strip() for p in raw_lines[0].split(",") if p.strip()]
        if len(parts) >= 2:
            raw_lines = parts

    # Resolve start date
    try:
        base_date = datetime.strptime(start_date.strip(), "%Y-%m-%d").date() if start_date.strip() else local_now().date()
    except ValueError:
        base_date = local_now().date()

    # Resolve start hour/minute
    m = re.match(r"^(\d{1,2}):(\d{2})$", (daily_start_time or "09:00").strip())
    start_hour = max(0, min(23, int(m.group(1)))) if m else 9
    start_min = max(0, min(59, int(m.group(2)))) if m else 0
    block_min = max(15, min(180, int(block_minutes or 45)))
    total_days = max(1, min(14, int(days or 2)))

    now_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//DoneSprint AI//Schedule Planner//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
    ]

    per_day = max(1, (len(raw_lines) + total_days - 1) // total_days)
    break_min = 10
    event_count = 0

    for idx, task_label in enumerate(raw_lines[:42]):
        day_offset = min(total_days - 1, idx // per_day)
        slot_idx = idx % per_day
        dt_start = datetime(
            base_date.year,
            base_date.month,
            base_date.day,
            start_hour,
            start_min,
        ) + timedelta(days=day_offset, minutes=slot_idx * (block_min + break_min))
        dt_end = dt_start + timedelta(minutes=block_min)

        uid_hash = hashlib.sha256(f"{goal_title}:{idx}:{task_label}:{dt_start.isoformat()}".encode("utf-8")).hexdigest()[:12]
        lines.extend(
            [
                "BEGIN:VEVENT",
                f"UID:donesprint-{uid_hash}@donesprint.local",
                f"DTSTAMP:{now_stamp}",
                f"DTSTART:{dt_start.strftime('%Y%m%dT%H%M%S')}",
                f"DTEND:{dt_end.strftime('%Y%m%dT%H%M%S')}",
                f"SUMMARY:{_ics_escape(task_label[:120])}",
                f"DESCRIPTION:{_ics_escape(f'DoneSprint focus block for: {goal_title}')}",
                "END:VEVENT",
            ]
        )
        event_count += 1

    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n", event_count


def verify_ics_content(ics_path: Path, expected_min_events: int = 1) -> tuple[bool, list[str]]:
    """Verify an exported .ics file exists and contains valid RFC-5545 event blocks."""
    evidence: list[str] = []
    if not ics_path.is_file():
        return False, [f"FAIL ics_exists: missing {ics_path.name}"]
    text = ics_path.read_text(encoding="utf-8", errors="replace")
    has_cal = "BEGIN:VCALENDAR" in text and "END:VCALENDAR" in text
    ev_count = text.count("BEGIN:VEVENT")
    has_fields = all(tok in text for tok in ("SUMMARY:", "DTSTART:", "DTEND:", "END:VEVENT"))
    evidence.append(f"{'PASS' if has_cal else 'FAIL'} ics_wrapper: VCALENDAR markers present={has_cal}")
    evidence.append(f"{'PASS' if ev_count >= expected_min_events else 'FAIL'} ics_events: {ev_count} event(s)")
    evidence.append(f"{'PASS' if has_fields else 'FAIL'} ics_fields: SUMMARY/DTSTART/DTEND present={has_fields}")
    return bool(has_cal and has_fields and ev_count >= expected_min_events), evidence


# ─────────────────────────────────────────────────────────────────────────────
# Tool 4: Interactive Task Checklist Executor
# ─────────────────────────────────────────────────────────────────────────────

class ChecklistProgress(BaseModel):
    completed: int
    total: int
    percent: int
    blocked_ids: list[str] = Field(default_factory=list)
    ready_item_ids: list[str] = Field(default_factory=list)
    unfinished_dependencies: dict[str, list[str]] = Field(default_factory=dict)


class ChecklistExecutorService:
    """Dependency-aware executor for TaskOutcomeContract checklist items."""

    def __init__(self, history_service: Optional[HistoryService] = None) -> None:
        self._history = history_service

    @property
    def history(self) -> HistoryService:
        return self._history if self._history is not None else HistoryService()

    @staticmethod
    def get_progress(contract: TaskOutcomeContract) -> ChecklistProgress:
        items = contract.checklist_items
        total = len(items)
        status_by_id = {i.item_id: i.status for i in items}
        completed = sum(1 for i in items if i.status == "completed")
        blocked_ids = [i.item_id for i in items if i.status == "blocked"]

        unfinished_deps: dict[str, list[str]] = {}
        ready_ids: list[str] = []
        for item in items:
            if item.status in ("completed", "blocked"):
                continue
            pending_deps = [d for d in item.depends_on if status_by_id.get(d) != "completed"]
            if pending_deps:
                unfinished_deps[item.item_id] = pending_deps
            else:
                ready_ids.append(item.item_id)

        pct = int(round((completed / total) * 100)) if total else 0
        return ChecklistProgress(
            completed=completed,
            total=total,
            percent=pct,
            blocked_ids=blocked_ids,
            ready_item_ids=ready_ids,
            unfinished_dependencies=unfinished_deps,
        )

    def _update_item(
        self,
        contract: TaskOutcomeContract,
        item_id: str,
        new_status: Literal["pending", "in_progress", "completed", "blocked"],
        *,
        evidence: str = "",
        persist: bool = True,
    ) -> TaskOutcomeContract:
        status_by_id = {i.item_id: i.status for i in contract.checklist_items}
        target = next((i for i in contract.checklist_items if i.item_id == item_id), None)
        if target is None:
            raise WorkspaceToolError(f"Unknown checklist item '{item_id}'.")
        if target.actor_type == "agent" and new_status == "completed":
            raise WorkspaceToolError(
                f"Agent item '{item_id}' cannot be manually marked complete — run its tool verifier instead."
            )
        if new_status == "completed":
            pending_deps = [d for d in target.depends_on if status_by_id.get(d) != "completed"]
            if pending_deps:
                raise WorkspaceToolError(
                    f"Cannot complete '{item_id}' before finishing dependencies: {', '.join(pending_deps)}."
                )

        from services.agent_orchestrator import _summarize_contract_outcome, compute_contract_status

        now = utc_now_iso()
        updated_items = [
            i.model_copy(
                update={
                    "status": new_status,
                    "evidence": (evidence or i.evidence).strip()[:600],
                    "updated_at": now,
                }
            )
            if i.item_id == item_id
            else i
            for i in contract.checklist_items
        ]
        new_contract_status = compute_contract_status(
            contract.execution_records,
            updated_items,
            has_plan=(contract.linked_plan_id is not None),
        )
        updated = contract.model_copy(
            update={
                "checklist_items": updated_items,
                "execution_status": new_contract_status,
                "final_outcome": _summarize_contract_outcome(
                    new_contract_status, contract.execution_records, updated_items
                ),
                "updated_at": now,
            }
        )
        if persist:
            self.history.save_task_contract(updated)
        return updated

    def mark_complete(
        self,
        contract: TaskOutcomeContract,
        item_id: str,
        evidence: str = "",
        *,
        persist: bool = True,
    ) -> TaskOutcomeContract:
        return self._update_item(contract, item_id, "completed", evidence=evidence, persist=persist)

    def mark_blocked(
        self,
        contract: TaskOutcomeContract,
        item_id: str,
        reason: str,
        *,
        persist: bool = True,
    ) -> TaskOutcomeContract:
        return self._update_item(contract, item_id, "blocked", evidence=reason, persist=persist)

    def mark_in_progress(
        self,
        contract: TaskOutcomeContract,
        item_id: str,
        *,
        persist: bool = True,
    ) -> TaskOutcomeContract:
        return self._update_item(contract, item_id, "in_progress", persist=persist)


# ─────────────────────────────────────────────────────────────────────────────
# Tool 5: Project Completion Assistant (Bounded Read-Only Audit + Safe Preview Write)
# ─────────────────────────────────────────────────────────────────────────────

EXPECTED_PROJECT_DELIVERABLES: list[tuple[str, str]] = [
    ("README.md", "Project overview, setup instructions, and usage documentation"),
    (".gitignore", "Prevents committing secrets, virtual environments, and build junk"),
    (".env.example", "Safe template listing required environment variables (no secrets)"),
]


class ProjectAuditReport(BaseModel):
    workspace_dir: str
    scanned_files: int
    present_deliverables: list[str] = Field(default_factory=list)
    missing_deliverables: list[dict[str, str]] = Field(default_factory=list)
    has_tests_dir: bool = False
    has_dependency_manifest: bool = False
    readme_completeness: str = "missing"
    readme_issues: list[str] = Field(default_factory=list)
    organization_issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ProjectFileDraft(BaseModel):
    workspace_dir: str
    relative_path: str
    exists_already: bool
    proposed_content: str
    diff_summary: str


class ProjectCompletionAssistant:
    """Inspects an explicitly authorized project folder and safely drafts missing deliverables."""

    def inspect_project(
        self,
        workspace_dir: str | Path,
        *,
        allowed_root: Optional[str | Path] = None,
        max_files: int = 120,
    ) -> ProjectAuditReport:
        ws = validate_authorized_workspace(workspace_dir, allowed_root=allowed_root)
        collected: list[Path] = []
        sensitive_detected: list[str] = []
        for path in sorted(ws.rglob("*")):
            if len(collected) >= max_files:
                break
            rel_parts = set(path.relative_to(ws).parts)
            if rel_parts & IGNORED_DIRS:
                continue
            if path.is_file():
                if path.name.lower() in SECRET_FILE_NAMES or path.name.lower().endswith((".pem", ".key", ".p12")):
                    sensitive_detected.append(str(path.relative_to(ws)))
                    continue
                collected.append(path)

        rel_names_lower = {p.name.lower(): str(p.relative_to(ws)) for p in collected}
        top_dirs_lower = {p.name.lower() for p in ws.iterdir() if p.is_dir() and p.name not in IGNORED_DIRS}

        present: list[str] = []
        missing: list[dict[str, str]] = []
        for fname, purpose in EXPECTED_PROJECT_DELIVERABLES:
            if fname.lower() in rel_names_lower or (ws / fname).is_file():
                present.append(fname)
            else:
                missing.append({"deliverable": fname, "reason": purpose})

        # README completeness analysis (read-only)
        readme_issues: list[str] = []
        readme_status = "missing"
        readme_path = ws / "README.md"
        if not readme_path.is_file() and "readme.md" in rel_names_lower:
            readme_path = ws / rel_names_lower["readme.md"]
        if readme_path.is_file():
            try:
                rm_txt = readme_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                rm_txt = ""
            stripped = rm_txt.strip()
            has_heading = bool(re.search(r"^#{1,3}\s+\S+", stripped, flags=re.MULTILINE))
            has_setup = bool(re.search(r"(install|setup|quick start|getting started|requirements)", stripped, flags=re.IGNORECASE))
            has_usage = bool(re.search(r"(usage|run|example|how to|command)", stripped, flags=re.IGNORECASE))
            if not has_heading:
                readme_issues.append("README lacks Markdown section headings.")
            if not has_setup:
                readme_issues.append("README lacks installation or environment setup instructions.")
            if not has_usage:
                readme_issues.append("README lacks usage/run instructions.")
            if len(stripped) < 120:
                readme_issues.append(f"README is very brief ({len(stripped)} chars).")
                readme_status = "minimal"
            elif readme_issues:
                readme_status = "adequate"
            else:
                readme_status = "detailed"
        else:
            readme_issues.append("README.md is missing.")

        has_tests = bool(top_dirs_lower & {"tests", "test", "__tests__"})
        has_manifest = any(
            m in rel_names_lower for m in ("requirements.txt", "pyproject.toml", "package.json", "cargo.toml", "go.mod")
        )
        warnings: list[str] = []
        if not has_tests:
            warnings.append("No tests/ directory detected — automated verification recommended.")
        if not has_manifest:
            warnings.append("No dependency manifest (requirements.txt / pyproject.toml / package.json) detected.")

        # Organization issues check
        org_issues: list[str] = []
        loose_root_files = [
            p for p in ws.iterdir()
            if p.is_file() and not _is_secret_or_dotfile(p)
            and p.name.lower() not in {"readme.md", "license", "requirements.txt", "pyproject.toml", "package.json", ".gitignore", ".env.example"}
        ]
        if len(loose_root_files) > 10:
            org_issues.append(f"High root-level clutter: {len(loose_root_files)} loose non-config files in workspace root.")
        temp_files = [str(p.relative_to(ws)) for p in collected if p.suffix.lower() in {".tmp", ".bak", ".swp"} or p.name.startswith("~")]
        if temp_files:
            org_issues.append(f"Temporary/backup files found: {', '.join(temp_files[:5])}.")
        if sensitive_detected and ".gitignore" not in present:
            org_issues.append(f"Sensitive file(s) present ({', '.join(sensitive_detected[:3])}) without a .gitignore file.")
        if readme_issues:
            warnings.extend(readme_issues)
        warnings.extend(org_issues)

        return ProjectAuditReport(
            workspace_dir=str(ws),
            scanned_files=len(collected),
            present_deliverables=present,
            missing_deliverables=missing,
            has_tests_dir=has_tests,
            has_dependency_manifest=has_manifest,
            readme_completeness=readme_status,
            readme_issues=readme_issues,
            organization_issues=org_issues,
            warnings=warnings,
        )

    def preview_file_write(
        self,
        workspace_dir: str | Path,
        relative_path: str,
        proposed_content: str,
        *,
        allowed_root: Optional[str | Path] = None,
    ) -> ProjectFileDraft:
        ws = validate_authorized_workspace(workspace_dir, allowed_root=allowed_root)
        rel = Path(relative_path)
        if rel.is_absolute() or ".." in rel.parts or not rel.name:
            raise WorkspaceToolError(f"Unsafe relative target path rejected: '{relative_path}'.")
        if rel.name.lower() in SECRET_FILE_NAMES:
            raise WorkspaceToolError(f"Refusing to write sensitive file '{rel.name}'.")

        target = (ws / rel).resolve()
        if ws not in target.parents:
            raise WorkspaceToolError("Target file escapes authorized workspace.")

        exists = target.is_file()
        diff_summary = (
            f"Would UPDATE existing '{rel}' ({target.stat().st_size} bytes -> {len(proposed_content)} chars)."
            if exists
            else f"Would CREATE new '{rel}' ({len(proposed_content)} chars)."
        )
        return ProjectFileDraft(
            workspace_dir=str(ws),
            relative_path=str(rel),
            exists_already=exists,
            proposed_content=proposed_content,
            diff_summary=diff_summary,
        )

    def apply_file_write(
        self,
        draft: ProjectFileDraft,
        *,
        user_approved: bool,
        allow_overwrite: bool = False,
        allowed_root: Optional[str | Path] = None,
    ) -> ExecutionActionRecord:
        started_at = utc_now_iso()
        if not user_approved:
            raise WorkspaceToolError("Explicit user approval is required before writing to a project workspace.")

        ws = validate_authorized_workspace(draft.workspace_dir, allowed_root=allowed_root)
        rel = Path(draft.relative_path)
        if rel.is_absolute() or ".." in rel.parts:
            raise WorkspaceToolError("Unsafe target path rejected.")

        target = (ws / rel).resolve()
        if ws not in target.parents:
            raise WorkspaceToolError("Target file escapes authorized workspace.")
        if target.exists() and not allow_overwrite:
            raise WorkspaceToolError(
                f"Refusing to silently overwrite existing file '{rel}'. Explicit overwrite approval required."
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        content = (draft.proposed_content or "").strip() + "\n"
        target.write_text(content, encoding="utf-8")

        exists_now = target.is_file()
        size_ok = exists_now and target.stat().st_size > 0
        evidence = [
            f"{'PASS' if exists_now else 'FAIL'} file_exists: {target}",
            f"{'PASS' if size_ok else 'FAIL'} non_empty: {target.stat().st_size if exists_now else 0} bytes",
        ]
        ok = exists_now and size_ok
        return ExecutionActionRecord(
            action_id=f"proj_{uuid.uuid4().hex[:6]}",
            tool_name="project_completion_assistant",
            actor_type="agent",
            status="verified_completed" if ok else "failed",
            started_at=started_at,
            completed_at=utc_now_iso(),
            output_reference=str(target),
            verification_status="passed" if ok else "failed",
            verification_evidence=evidence,
            error_message=None if ok else "File verification failed after write.",
        )


# ─────────────────────────────────────────────────────────────────────────────
# Tool 6: Safe Workspace File Organizer (Preview-First, Zero Delete, No Overwrite)
# ─────────────────────────────────────────────────────────────────────────────

class PlannedMove(BaseModel):
    source_name: str
    source_path: str
    category: str
    destination_path: str


class OrganizationPlan(BaseModel):
    plan_id: str
    workspace_dir: str
    moves: list[PlannedMove] = Field(default_factory=list)
    skipped_files: list[str] = Field(default_factory=list)


def _classify_extension(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    for category, exts in CATEGORY_EXTENSIONS.items():
        if ext in exts:
            return category
    return "Other"


class FileOrganizerService:
    """Organizes top-level files inside an explicitly authorized workspace without deleting or overwriting."""

    def preview_organization(
        self,
        workspace_dir: str | Path,
        *,
        allowed_root: Optional[str | Path] = None,
    ) -> OrganizationPlan:
        ws = validate_authorized_workspace(workspace_dir, allowed_root=allowed_root)
        moves: list[PlannedMove] = []
        skipped: list[str] = []

        reserved_dests: set[Path] = set()
        for entry in sorted(ws.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_file() or entry.is_symlink():
                continue
            if _is_secret_or_dotfile(entry):
                skipped.append(f"{entry.name} (protected dotfile/secret)")
                continue

            category = _classify_extension(entry.name)
            cat_dir = ws / category
            dest = cat_dir / entry.name
            counter = 2
            while dest.exists() or dest in reserved_dests:
                dest = cat_dir / f"{entry.stem}_{counter}{entry.suffix}"
                counter += 1
            reserved_dests.add(dest)

            moves.append(
                PlannedMove(
                    source_name=entry.name,
                    source_path=str(entry.resolve()),
                    category=category,
                    destination_path=str(dest),
                )
            )

        return OrganizationPlan(
            plan_id=f"org_{uuid.uuid4().hex[:8]}",
            workspace_dir=str(ws),
            moves=moves,
            skipped_files=skipped,
        )

    def apply_organization(
        self,
        plan: OrganizationPlan,
        *,
        user_approved: bool,
        allowed_root: Optional[str | Path] = None,
    ) -> ExecutionActionRecord:
        started_at = utc_now_iso()
        if not user_approved:
            raise WorkspaceToolError("Explicit user approval is required before moving files.")

        ws = validate_authorized_workspace(plan.workspace_dir, allowed_root=allowed_root)
        moved_ok = 0
        errors: list[str] = []
        evidence: list[str] = []

        for mv in plan.moves:
            src = Path(mv.source_path).resolve()
            dest = Path(mv.destination_path).resolve()
            if ws not in src.parents or ws not in dest.parents:
                errors.append(f"Rejected out-of-workspace move: {mv.source_name}")
                continue
            if not src.is_file() or src.is_symlink():
                errors.append(f"Missing or symlink source skipped: {mv.source_name}")
                continue
            if dest.exists():
                errors.append(f"Skipped overwrite collision: {dest.name}")
                continue

            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest))
            if dest.is_file() and not src.exists():
                moved_ok += 1
                evidence.append(f"PASS moved {mv.source_name} -> {mv.category}/{dest.name}")
            else:
                errors.append(f"Verification failed for {mv.source_name} -> {dest}")

        total = len(plan.moves)
        if total == 0:
            status: Literal["verified_completed", "partially_completed", "failed"] = "verified_completed"
            v_status: Literal["passed", "failed", "unverifiable"] = "passed"
            evidence.append("PASS no_moves_needed: workspace top-level already clean")
        elif moved_ok == total and not errors:
            status = "verified_completed"
            v_status = "passed"
        elif moved_ok > 0:
            status = "partially_completed"
            v_status = "failed"
        else:
            status = "failed"
            v_status = "failed"

        return ExecutionActionRecord(
            action_id=plan.plan_id,
            tool_name="file_organizer",
            actor_type="agent",
            status=status,
            started_at=started_at,
            completed_at=utc_now_iso(),
            output_reference=str(ws),
            verification_status=v_status,
            verification_evidence=evidence + [f"FAIL {e}" for e in errors],
            error_message="; ".join(errors) if errors else None,
        )


def format_project_audit_markdown(report: ProjectAuditReport, project_goal: str = "") -> str:
    """Format a verified ProjectAuditReport into a concrete, evidence-backed Markdown report."""
    lines = [
        f"# Project Workspace Audit — {Path(report.workspace_dir).name}",
        "",
        f"- **Authorized Workspace:** `{report.workspace_dir}`",
        f"- **Scanned Files:** {report.scanned_files}",
        f"- **README Completeness:** `{report.readme_completeness}`",
        f"- **Tests Directory Detected:** {'Yes' if report.has_tests_dir else 'No'}",
        f"- **Dependency Manifest Detected:** {'Yes' if report.has_dependency_manifest else 'No'}",
    ]
    if project_goal.strip():
        lines.append(f"- **Audit Goal:** {project_goal.strip()}")

    lines.extend(["", "## Core Deliverables Status", ""])
    for item in report.present_deliverables:
        lines.append(f"- [x] `{item}` — Present")
    for miss in report.missing_deliverables:
        lines.append(f"- [ ] `{miss['deliverable']}` — Missing ({miss['reason']})")

    lines.extend(["", "## README & Documentation Review", ""])
    if report.readme_issues:
        for issue in report.readme_issues:
            lines.append(f"- {issue}")
    else:
        lines.append("- README.md includes headings, installation/setup guidance, and usage instructions.")

    lines.extend(["", "## Organization & Quality Warnings", ""])
    if report.organization_issues or report.warnings:
        seen: set[str] = set()
        for w in report.organization_issues + report.warnings:
            if w not in seen:
                seen.add(w)
                lines.append(f"- {w}")
    else:
        lines.append("- No project organization issues detected.")

    return "\n".join(lines).strip()


def format_organization_preview_markdown(plan: OrganizationPlan) -> str:
    """Format a FileOrganizerService preview plan before any files are moved."""
    lines = [
        f"# Workspace Organization Preview — {Path(plan.workspace_dir).name}",
        "",
        f"- **Authorized Workspace:** `{plan.workspace_dir}`",
        f"- **Planned Moves:** {len(plan.moves)} file(s)",
        f"- **Protected / Skipped Files:** {len(plan.skipped_files)}",
        "- **Policy:** Non-destructive moves only (no deletions, no silent overwrites; dotfiles/secrets preserved).",
        "",
    ]
    if plan.moves:
        lines.extend(
            [
                "| File | Category | Proposed Destination |",
                "| --- | --- | --- |",
            ]
        )
        for mv in plan.moves:
            rel_dest = f"{mv.category}/{Path(mv.destination_path).name}"
            lines.append(f"| `{mv.source_name}` | {mv.category} | `{rel_dest}` |")
    else:
        lines.append("Workspace top-level directory is already clean — 0 moves needed.")

    if plan.skipped_files:
        lines.extend(["", "## Skipped Protected Files", ""])
        for sk in plan.skipped_files:
            lines.append(f"- `{sk}`")

    return "\n".join(lines).strip()


def format_organization_result_markdown(
    plan: OrganizationPlan,
    record: ExecutionActionRecord,
) -> str:
    """Format a post-approval FileOrganizerService execution & location verification report."""
    lines = [
        f"# Workspace Organization Execution Report — {Path(plan.workspace_dir).name}",
        "",
        f"- **Authorized Workspace:** `{plan.workspace_dir}`",
        f"- **Plan ID:** `{plan.plan_id}`",
        f"- **Execution Status:** `{record.status}`",
        f"- **Verification Status:** `{record.verification_status}`",
        "",
        "## Verified Move Evidence",
        "",
    ]
    for ev in record.verification_evidence:
        lines.append(f"- {ev}")
    if plan.skipped_files:
        lines.extend(["", "## Protected Files Untouched", ""])
        for sk in plan.skipped_files:
            lines.append(f"- `{sk}`")
    return "\n".join(lines).strip()


def format_checklist_report_markdown(
    contract: TaskOutcomeContract,
    progress: ChecklistProgress,
    note: str = "",
) -> str:
    """Render checklist state cleanly distinguishing independently verified vs user-confirmed completion."""
    agent_items = [i for i in contract.checklist_items if i.actor_type == "agent"]
    user_items = [i for i in contract.checklist_items if i.actor_type == "user"]

    lines = [
        f"# Task Checklist Execution Report — {contract.task_title}",
        "",
        f"- **Contract ID:** `{contract.contract_id}`",
        f"- **Overall Contract Status:** `{contract.execution_status}`",
        f"- **Overall Progress:** {progress.completed}/{progress.total} items completed ({progress.percent}%)",
        f"- **Blocked Items:** {len(progress.blocked_ids)}",
        f"- **Ready Next Items:** {', '.join(progress.ready_item_ids) if progress.ready_item_ids else 'None'}",
    ]
    if note.strip():
        lines.append(f"- **Execution Note:** {note.strip()}")

    lines.extend(["", "## Completion Distinction", ""])
    lines.append(
        "- **Independently Verified Completion (Agent):** Verified by deterministic structural/file checks; "
        "cannot be manually marked complete without tool verification."
    )
    lines.append(
        "- **User-Confirmed Completion (User):** Explicitly confirmed by the user with optional supporting evidence."
    )

    if agent_items:
        lines.extend(
            [
                "",
                "## Agent Actions (Independently Verified)",
                "",
                "| ID | Action | Status | Evidence |",
                "| --- | --- | --- | --- |",
            ]
        )
        for item in agent_items:
            vlabel = "independently verified" if item.status == "completed" else item.status
            lines.append(f"| `{item.item_id}` | {item.title} | {vlabel} | {item.evidence or '—'} |")

    lines.extend(
        [
            "",
            "## User Checklist Items (User-Confirmed with Evidence)",
            "",
            "| ID | Step | Depends On | Status | Evidence |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for item in user_items:
        deps = ", ".join(item.depends_on) if item.depends_on else "None"
        ulabel = "user-confirmed" if item.status == "completed" else item.status
        lines.append(f"| `{item.item_id}` | {item.title} | {deps} | {ulabel} | {item.evidence or '—'} |")

    if progress.unfinished_dependencies:
        lines.extend(["", "## Waiting on Unfinished Dependencies", ""])
        for iid, deps in progress.unfinished_dependencies.items():
            lines.append(f"- `{iid}` waiting on: {', '.join(deps)}")

    return "\n".join(lines).strip()


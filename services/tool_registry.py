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
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Type

from pydantic import BaseModel, Field, ValidationError

from services.action_engine import ACTION_REGISTRY, ActionToolSpec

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


VERIFIER_MAP: dict[str, VerifierFn] = {
    "generate_interview_questions": verify_interview_questions,
    "create_project_readme": verify_project_readme,
    "create_study_plan": verify_study_plan,
    "create_action_guide": verify_document_action_guide,
    "create_document": verify_document_creator,
    "build_interview_package": verify_interview_package,
    "create_schedule_plan": verify_schedule_plan,
}


@dataclass(frozen=True)
class ToolDefinition:
    """Complete registered tool contract used by the Agent Orchestrator."""

    name: str
    display_name: str
    description: str
    input_schema: Type[BaseModel]
    prompt_instruction: str
    side_effect: bool
    requires_approval: bool
    verifier: VerifierFn


class ToolRegistry:
    """Central allowlist registry validating tools, schemas, and output verification."""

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
    )


def build_default_registry() -> ToolRegistry:
    """Build the default DoneSprint ToolRegistry from the canonical Action Engine specs."""
    registry = ToolRegistry()
    for spec in ACTION_REGISTRY.values():
        registry.register(_from_action_spec(spec))
    return registry


_default_registry: Optional[ToolRegistry] = None


def get_tool_registry() -> ToolRegistry:
    """Return process-wide default ToolRegistry instance."""
    global _default_registry
    if _default_registry is None:
        _default_registry = build_default_registry()
    return _default_registry

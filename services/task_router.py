"""Deterministic 3-category general task router for DoneSprint.

Classifies any incoming task into:
- FULLY_EXECUTABLE: registered tools can complete the requested deliverable end-to-end.
- PARTIALLY_EXECUTABLE: DoneSprint can execute part of the work (guides, prep packages,
  schedules, checklists), while the user must perform real-world or domain-specific actions.
- UNAVAILABLE_CAPABILITY: no safe registered tool can complete the request (external
  integrations, missing authorized path, Cloud host-filesystem restrictions, or
  underspecified "I'm stuck" prompts needing clarification first).
"""

from __future__ import annotations

import os
import re
from typing import Literal, Optional

from pydantic import BaseModel, Field

from services.action_engine import recommend_action_for_task

ExecutionCategory = Literal[
    "FULLY_EXECUTABLE",
    "PARTIALLY_EXECUTABLE",
    "UNAVAILABLE_CAPABILITY",
]

_PATH_HINT_RE = re.compile(
    r"(?:^|\s)(?:~?/[^\s\"']+|\.{1,2}/[^\s\"']+|[A-Za-z]:\\[^\s\"']+)"
)

_UNSUPPORTED_EXTERNAL_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b(send|reply|forward)\b.*\b(email|gmail|outlook|mail|slack|teams|whatsapp|sms|message)\b"),
        "Sending messages or emails to external services is not supported in DoneSprint.",
    ),
    (
        re.compile(r"\b(run|execute)\b.*\b(shell|bash|terminal|script|command|curl|sudo|python)\b"),
        "Arbitrary shell command or code execution is explicitly disabled for safety.",
    ),
    (
        re.compile(r"\b(deploy|push)\b.*\b(github|git|vercel|heroku|aws|gcp|docker|production|server)\b"),
        "Remote deployment and Git push operations are not available as automated agent tools.",
    ),
    (
        re.compile(r"\b(book|purchase|buy|order|pay|transfer\s+money|checkout)\b"),
        "Financial transactions, bookings, and purchases require direct user execution.",
    ),
    (
        re.compile(r"\b(sync|write|push|add)\b.*\b(google\s+calendar|apple\s+calendar|outlook\s+calendar|jira|notion|trello)\b"),
        "Direct OAuth writes to external calendar or project-management APIs are not connected.",
    ),
)

_STUCK_VAGUE_RE = re.compile(
    r"\b(stuck|don'?t\s+know\s+where\s+to\s+start|procrastinat\w*|overwhelm\w*|confused|no\s+idea|lost)\b"
)

_CONCRETE_TOPIC_RE = re.compile(
    r"\b(interview|readme|study|exam|chapter|syllabus|assignment|essay|report|resume|cv|"
    r"schedule|timetable|calendar|checklist|notes|document|proposal|cover\s+letter|"
    r"project|portfolio|audit|organize|folder|workspace|python|java|sql|react)\b"
)

_DELIVERABLE_ONLY_TOOLS = {
    "create_project_readme",
    "generate_interview_questions",
    "create_study_plan",
    "create_document",
    "create_schedule_plan",
}

_HYBRID_TASK_HINTS_RE = re.compile(
    r"\b(tomorrow|today|finish\s+my\s+project\b(?!\s+readme)|complete\s+my|prepare\s+me|assignment|"
    r"college\s+project|portfolio\s+website|essay|proposal|sop|cover\s+letter|exam|job)\b"
)


class TaskRouteDecision(BaseModel):
    category: ExecutionCategory
    can_generate_plan: bool
    needs_clarification: bool = False
    clarification_questions: list[str] = Field(default_factory=list)
    suggested_tools: list[str] = Field(default_factory=list)
    agent_can_do: list[str] = Field(default_factory=list)
    user_must_do: list[str] = Field(default_factory=list)
    reason: str
    concrete_next_step: str


class TaskRouter:
    """Deterministic pre-flight task router aligned with the 10-tool registry."""

    def route(
        self,
        goal: str,
        *,
        suggested_tool: Optional[str] = None,
        extra_context: str = "",
        workspace_path: Optional[str] = None,
        is_cloud_mode: bool = False,
    ) -> TaskRouteDecision:
        text = (goal or "").strip()
        context = (extra_context or "").strip()
        combined = f"{text} {context}".strip()
        low = combined.lower()

        if len(text) < 5:
            return TaskRouteDecision(
                category="UNAVAILABLE_CAPABILITY",
                can_generate_plan=False,
                needs_clarification=True,
                clarification_questions=[
                    "What specific task, project, or deadline would you like to finish today?",
                ],
                reason="Task description is too short to determine a concrete outcome.",
                concrete_next_step="Enter a short sentence describing what you are putting off.",
            )

        inferred = recommend_action_for_task(combined)
        tool = (suggested_tool or "").strip()
        if not tool or tool == "none":
            tool = inferred
        elif tool == "none" and inferred != "none":
            tool = inferred

        # 1. Explicit unsupported external actions without a deliverable generator request
        for pattern, msg in _UNSUPPORTED_EXTERNAL_PATTERNS:
            if pattern.search(low) and tool in ("", "none"):
                return TaskRouteDecision(
                    category="UNAVAILABLE_CAPABILITY",
                    can_generate_plan=False,
                    needs_clarification=False,
                    suggested_tools=[],
                    agent_can_do=[],
                    user_must_do=["Perform the external action manually or reframe as a draftable document/schedule."],
                    reason=msg,
                    concrete_next_step=(
                        "Ask DoneSprint to draft a written document, checklist, or `.ics` schedule instead."
                    ),
                )

        # 2. Local workspace tools require local mode and an explicit authorized path
        if tool in ("audit_project_workspace", "organize_workspace_files"):
            allow_local_dev = os.getenv("DONESPRINT_ALLOW_LOCAL_DEV", "").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            if is_cloud_mode and not allow_local_dev:
                return TaskRouteDecision(
                    category="UNAVAILABLE_CAPABILITY",
                    can_generate_plan=False,
                    needs_clarification=False,
                    suggested_tools=[],
                    agent_can_do=[],
                    user_must_do=[
                        "Run DoneSprint locally for host folder operations, or upload a requirement/README file via Document AI."
                    ],
                    reason=(
                        "Host filesystem workspace tools (`audit_project_workspace` and "
                        "`organize_workspace_files`) are disabled in multi-tenant Cloud deployments."
                    ),
                    concrete_next_step=(
                        "Upload a project spec/README via Document AI or ask DoneSprint to generate a `README.md` or action checklist."
                    ),
                )

            explicit_path = (workspace_path or "").strip() or (
                _PATH_HINT_RE.search(text).group(0).strip() if _PATH_HINT_RE.search(text) else ""
            )
            if not explicit_path:
                return TaskRouteDecision(
                    category="UNAVAILABLE_CAPABILITY",
                    can_generate_plan=False,
                    needs_clarification=True,
                    clarification_questions=[
                        "Which exact local directory path are you authorizing DoneSprint to inspect or organize?",
                    ],
                    suggested_tools=[],
                    agent_can_do=[],
                    user_must_do=["Provide an explicit workspace directory path and approve any preview before file moves."],
                    reason=(
                        "Workspace inspection/organization cannot inspect arbitrary folders without an explicit user-authorized path."
                    ),
                    concrete_next_step=(
                        "Specify the folder path (or open the Workspace Tools tab to select an authorized folder) before running the agent."
                    ),
                )

            if tool == "audit_project_workspace":
                return TaskRouteDecision(
                    category="FULLY_EXECUTABLE",
                    can_generate_plan=True,
                    suggested_tools=["audit_project_workspace", "execute_checklist"],
                    agent_can_do=[
                        f"Audit authorized workspace `{explicit_path}` and save a verified Markdown audit report.",
                    ],
                    user_must_do=["Review audit findings and implement code fixes if missing."],
                    reason="Authorized workspace audit is supported end-to-end by `audit_project_workspace`.",
                    concrete_next_step="Generate the plan, approve workspace read access, and review the audit report.",
                )

            return TaskRouteDecision(
                category="PARTIALLY_EXECUTABLE",
                can_generate_plan=True,
                suggested_tools=["organize_workspace_files", "execute_checklist"],
                agent_can_do=[
                    f"Preview safe non-destructive file categorization in `{explicit_path}` and apply approved moves.",
                ],
                user_must_do=["Review the organization preview carefully and confirm the resulting layout."],
                reason="Safe file organization requires preview inspection and explicit user approval.",
                concrete_next_step="Generate the plan, inspect the file-move preview, and approve execution.",
            )

        # 3. Underspecified "I'm stuck" without a concrete task topic or document context
        if tool == "none":
            if _STUCK_VAGUE_RE.search(low) or not _CONCRETE_TOPIC_RE.search(low):
                return TaskRouteDecision(
                    category="UNAVAILABLE_CAPABILITY",
                    can_generate_plan=False,
                    needs_clarification=True,
                    clarification_questions=[
                        "What concrete deliverable, subject, or project are you trying to finish?",
                        "What deadline or blocker is stopping your first 15 minutes of work?",
                    ],
                    suggested_tools=[],
                    agent_can_do=[],
                    user_must_do=["Clarify the concrete task or start a 15-minute Focus Sprint on a single micro-step."],
                    reason=(
                        "No concrete deliverable or registered tool matches this open-ended request yet."
                    ),
                    concrete_next_step=(
                        "Clarify your target deliverable (e.g. 'Prepare for Python interview' or 'Write project README'), "
                        "or jump straight into a 15-minute Focus Sprint."
                    ),
                )
            # Has a recognized concrete topic but no primary heuristic match -> action guide + checklist
            tool = "create_action_guide"

        # 4. Registered deliverable / execution tools -> FULLY vs PARTIALLY executable
        if tool == "build_interview_package":
            return TaskRouteDecision(
                category="PARTIALLY_EXECUTABLE",
                can_generate_plan=True,
                suggested_tools=["build_interview_package", "execute_checklist"],
                agent_can_do=[
                    "Create a complete interview prep package (technical + HR questions, answer guidance, `.ics` schedule) and checklist.",
                ],
                user_must_do=[
                    "Practice responses aloud during a 15-minute Focus Sprint and attend the interview.",
                ],
                reason="DoneSprint can build and verify the complete prep package, while live practice and the interview require you.",
                concrete_next_step="Approve the execution plan to generate your interview package, then start a 15-minute sprint.",
            )

        if tool in ("create_action_guide", "execute_checklist") or _HYBRID_TASK_HINTS_RE.search(low):
            tools = [tool]
            if "execute_checklist" not in tools:
                tools.append("execute_checklist")
            return TaskRouteDecision(
                category="PARTIALLY_EXECUTABLE",
                can_generate_plan=True,
                suggested_tools=tools,
                agent_can_do=[
                    f"Run `{tool}` to produce verified downloadable outputs and trackable checklist steps.",
                ],
                user_must_do=[
                    "Complete the hands-on study, coding, writing, or submission steps that require your personal judgment.",
                ],
                reason="DoneSprint automates the planning, structured deliverables, and progress checklist; you execute the human steps.",
                concrete_next_step="Approve the safe agent steps, download your outputs, and complete the remaining items in Focus Sprint.",
            )

        if tool in _DELIVERABLE_ONLY_TOOLS:
            return TaskRouteDecision(
                category="FULLY_EXECUTABLE",
                can_generate_plan=True,
                suggested_tools=[tool],
                agent_can_do=[
                    f"Generate and verify the complete deliverable using `{tool}`.",
                ],
                user_must_do=[
                    "Download and review the generated artifact for final personal tailoring.",
                ],
                reason=f"Requested deliverable matches registered tool `{tool}` directly.",
                concrete_next_step="Generate the plan, approve file creation, and download the verified artifact.",
            )

        return TaskRouteDecision(
            category="PARTIALLY_EXECUTABLE",
            can_generate_plan=True,
            suggested_tools=[tool],
            agent_can_do=[f"Execute `{tool}` and verify the saved artifact."],
            user_must_do=["Complete any follow-up actions outside the generated deliverable."],
            reason=f"Task routed to registered tool `{tool}`.",
            concrete_next_step="Generate and approve the execution plan.",
        )


__all__ = [
    "ExecutionCategory",
    "TaskRouteDecision",
    "TaskRouter",
]

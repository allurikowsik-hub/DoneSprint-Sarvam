"""Feature 3: Controlled, Extensible AI Action Execution Engine.

Supports seven validated, safe deliverable actions:
  1. generate_interview_questions
  2. create_project_readme
  3. create_study_plan
  4. create_action_guide
  5. create_document
  6. build_interview_package
  7. create_schedule_plan

Safety guarantees:
  - Unknown or unsafe action names are strictly rejected.
  - All inputs are validated via Pydantic schemas before calling AI.
  - Zero shell execution, eval, or dynamic code execution.
  - Explicit user approval is required before writing any file to disk.
  - Filenames are strictly sanitized to prevent path traversal outside generated/.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Type

from pydantic import BaseModel

from database.db import Database, get_db, utc_now_iso
from services.models import (
    ActionProposal,
    ActionProposalLLMOutput,
    DocumentActionGuideInput,
    DocumentCreatorInput,
    InterviewPackageInput,
    InterviewQuestionsInput,
    ProjectReadmeInput,
    SchedulePlanInput,
    StudyPlanInput,
)
from services.sarvam_client import SarvamClientService, get_sarvam_client, load_prompt

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_GENERATED_DIR = BASE_DIR / "generated"


class ActionEngineError(Exception):
    """Raised for invalid/rejected action requests or unsafe operations."""


@dataclass(frozen=True)
class ActionToolSpec:
    """Metadata and schema registration for a controlled action tool."""

    name: str
    display_name: str
    description: str
    input_schema: Type[BaseModel]
    prompt_instruction: str


ACTION_REGISTRY: dict[str, ActionToolSpec] = {
    "generate_interview_questions": ActionToolSpec(
        name="generate_interview_questions",
        display_name="Generate Interview Questions",
        description="Creates a structured mock-interview question set with concise answer hints and a 15-minute practice drill.",
        input_schema=InterviewQuestionsInput,
        prompt_instruction=(
            "Create a Markdown interview prep sheet with:\n"
            "1. Role/topic overview and focus areas.\n"
            "2. Numbered interview questions grouped by Fundamentals, Practical/Applied, and Scenario.\n"
            "3. Short bulleted 'What a strong answer covers' under each question.\n"
            "4. A compact 'First 15-Minute Practice Drill' at the end."
        ),
    ),
    "create_project_readme": ActionToolSpec(
        name="create_project_readme",
        display_name="Create Project README",
        description="Generates a clean, hackathon-ready README.md with overview, features, architecture, setup commands, and roadmap.",
        input_schema=ProjectReadmeInput,
        prompt_instruction=(
            "Create a polished, honest Markdown README.md with:\n"
            "1. Project title and concise value proposition.\n"
            "2. Key features list.\n"
            "3. Tech stack.\n"
            "4. Project structure placeholder.\n"
            "5. Step-by-step setup & run instructions (standard safe commands only).\n"
            "6. Usage guide and Future Improvements.\n"
            "Do NOT include hardcoded secrets or fake metrics."
        ),
    ),
    "create_study_plan": ActionToolSpec(
        name="create_study_plan",
        display_name="Create Personalized Study Plan",
        description="Builds a day-by-day realistic study schedule with active-recall checkpoints and 15-minute starter sprints.",
        input_schema=StudyPlanInput,
        prompt_instruction=(
            "Create a practical, personalized Markdown study plan with:\n"
            "1. Goal summary (timeframe + daily minutes).\n"
            "2. A clean Markdown day-by-day table (Day, Focus Topic, Concrete Task, Checkpoint).\n"
            "3. Active-recall / self-test prompts.\n"
            "4. Today's First 15-Minute Starter Sprint so the user can begin immediately."
        ),
    ),
    "create_action_guide": ActionToolSpec(
        name="create_action_guide",
        display_name="Create Document Action Guide",
        description="Produces a structured, ready-to-use refinement guide, outline, checklist, or rewrite draft for resumes, assignments, reports, essays, or general documents.",
        input_schema=DocumentActionGuideInput,
        prompt_instruction=(
            "Create a concise, concrete, ready-to-use Markdown guide tailored directly to the document_type and task_goal:\n"
            "1. Executive Summary & Target Positioning (what needs to improve and why).\n"
            "2. Section-by-Section Actionable Rewrites / Outline (concrete bullet rewrites, templates, or drafted structure — NOT generic advice).\n"
            "3. Quality & Pitfalls Checklist (observable checks before submitting/sending).\n"
            "4. First 15-Minute Starter Drill so the user can finish the most important edit immediately.\n"
            "Do NOT fabricate credentials, metrics, dates, or experience not provided in the inputs; use clear `[placeholder]` markers where the user must supply a real number."
        ),
    ),
    "create_document": ActionToolSpec(
        name="create_document",
        display_name="Create Structured Document",
        description="Generates a ready-to-download Markdown document such as study notes, a project plan, meeting summary, checklist, or action plan.",
        input_schema=DocumentCreatorInput,
        prompt_instruction=(
            "Create a clean, structured, ready-to-download Markdown document matching `doc_kind` and `objective`:\n"
            "1. Concise Header & Purpose.\n"
            "2. Well-organized body sections using headings, bullets, or tables suited to the doc_kind.\n"
            "3. Concrete Action Items / Checkboxes (`- [ ] ...`).\n"
            "4. Next 15-Minute Immediate Step.\n"
            "Do NOT include secrets, fake citations, or unfinished TODO/TBD stubs."
        ),
    ),
    "build_interview_package": ActionToolSpec(
        name="build_interview_package",
        display_name="Build Interview Prep Package",
        description="Creates an all-in-one verified interview package: Technical & HR questions, answer guidance, time-boxed prep schedule, and a 15-minute starter drill.",
        input_schema=InterviewPackageInput,
        prompt_instruction=(
            "Create an end-to-end Markdown Interview Preparation Package tailored to `target_role` and `hours_until_interview`:\n"
            "1. Target Role Brief & Readiness Definition of Done.\n"
            "2. Time-Boxed Preparation Schedule table fitting strictly inside `hours_until_interview`.\n"
            "3. Technical Questions with concise 'Strong Answer Guidance' bullets.\n"
            "4. HR / Behavioral Questions (STAR prompt + what interviewers listen for).\n"
            "5. First 15-Minute Practice Drill so the user starts speaking answers immediately."
        ),
    ),
    "create_schedule_plan": ActionToolSpec(
        name="create_schedule_plan",
        display_name="Create Schedule Plan (+ .ics)",
        description="Builds a realistic time-blocked schedule document AND exports a downloadable RFC-5545 .ics calendar file (zero external calendar changes).",
        input_schema=SchedulePlanInput,
        prompt_instruction=(
            "Create a realistic, time-boxed Markdown execution schedule matching `tasks_to_schedule`, `days`, and `block_minutes`:\n"
            "1. Schedule Overview (start date, daily start time, focus block length, short breaks).\n"
            "2. Markdown Table: Day | Time Slot | Focus Block | Done Criteria.\n"
            "3. Buffer / Contingency note if a block slips.\n"
            "4. Immediate First Block to start right now."
        ),
    ),
}


def sanitize_filename(raw_name: str, fallback_prefix: str = "donesprint_output") -> str:
    """Strictly sanitize a filename so it can never escape generated/."""
    name = Path(raw_name or "").name  # Strip any directory components
    name = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("._-")
    if not name:
        name = f"{fallback_prefix}.md"
    if not name.lower().endswith(".md"):
        stem = Path(name).stem or fallback_prefix
        name = f"{stem}.md"
    return name[:96]


def recommend_action_for_task(task_text: str) -> str:
    """Lightweight deterministic heuristic to suggest an action tool without burning API credits."""
    low = (task_text or "").lower()
    if any(k in low for k in ("interview tomorrow", "prepare for interview", "interview package", "full interview")):
        return "build_interview_package"
    if any(k in low for k in ("interview", "mock interview", "coding round", "hr question", "resume q")):
        return "generate_interview_questions"
    if any(k in low for k in ("schedule", "timetable", "calendar", "time-block", "time block")):
        return "create_schedule_plan"
    if any(k in low for k in ("resume", "cv", "assignment", "essay", "report", "sop", "cover letter", "proposal")):
        return "create_action_guide"
    if any(k in low for k in ("meeting summary", "study notes", "checklist", "action plan")):
        return "create_document"
    if any(k in low for k in ("readme", "documentation", "github repo", "portfolio", "college project", "app docs")):
        return "create_project_readme"
    if any(k in low for k in ("study", "exam", "chapter", "revise", "syllabus", "learn ", "prepare for")):
        return "create_study_plan"
    return "none"


class ActionEngineService:
    """Generates, reviews, approves, and persists safe local action deliverables."""

    def __init__(
        self,
        ai_client: Optional[SarvamClientService] = None,
        db: Optional[Database] = None,
        output_dir: Optional[str | Path] = None,
    ) -> None:
        self._ai = ai_client
        self._db = db
        self.output_dir = Path(output_dir) if output_dir else DEFAULT_GENERATED_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def ai(self) -> SarvamClientService:
        return self._ai if self._ai is not None else get_sarvam_client()

    @property
    def db(self) -> Database:
        return self._db if self._db is not None else get_db()

    @staticmethod
    def list_tools() -> list[ActionToolSpec]:
        return list(ACTION_REGISTRY.values())

    @staticmethod
    def get_tool(action_type: str) -> ActionToolSpec:
        spec = ACTION_REGISTRY.get((action_type or "").strip())
        if spec is None:
            allowed = ", ".join(ACTION_REGISTRY.keys())
            raise ActionEngineError(
                f"Unsupported or unsafe action '{action_type}'. Allowed actions: {allowed}."
            )
        return spec

    def propose_action(self, action_type: str, raw_inputs: dict[str, Any]) -> ActionProposal:
        """Validate inputs and ask Sarvam to draft a proposal WITHOUT saving to disk."""
        spec = self.get_tool(action_type)
        try:
            validated_inputs = spec.input_schema.model_validate(raw_inputs)
        except Exception as exc:
            raise ActionEngineError(f"Invalid inputs for {spec.display_name}: {exc}") from exc

        system_prompt = load_prompt("system_prompt.txt")
        action_prompt = load_prompt("action_engine.txt")

        payload_pretty = json.dumps(validated_inputs.model_dump(), indent=2)
        user_msg = (
            f"Requested Tool: {spec.name} ({spec.display_name})\n"
            f"Tool Output Requirements:\n{spec.prompt_instruction}\n\n"
            f"Validated Inputs:\n{payload_pretty}"
        )

        llm_out = self.ai.chat_json(
            messages=[
                {"role": "system", "content": f"{system_prompt}\n\n{action_prompt}"},
                {"role": "user", "content": user_msg},
            ],
            schema=ActionProposalLLMOutput,
            feature=f"action_{spec.name}",
            temperature=0.4,
            max_tokens=3000,
        )

        safe_name = sanitize_filename(llm_out.suggested_filename, fallback_prefix=spec.name)
        return ActionProposal(
            proposal_id=str(uuid.uuid4())[:8],
            action_type=spec.name,  # type: ignore[arg-type]
            title=llm_out.title,
            explanation=llm_out.explanation,
            filename=safe_name,
            content_markdown=llm_out.content_markdown,
            input_payload=validated_inputs.model_dump(),
            approved=False,
        )

    def approve_and_save(
        self,
        proposal: ActionProposal,
        *,
        user_approved: bool,
        edited_markdown: Optional[str] = None,
        custom_filename: Optional[str] = None,
    ) -> ActionProposal:
        """Save a reviewed proposal to generated/ and SQLite ONLY after explicit user approval."""
        if not user_approved:
            raise ActionEngineError("Explicit user approval is required before saving an AI-generated action.")

        # Re-verify action type is still in allowlist
        self.get_tool(proposal.action_type)

        final_content = (edited_markdown if edited_markdown is not None else proposal.content_markdown).strip()
        if len(final_content) < 10:
            raise ActionEngineError("Cannot save an empty deliverable.")

        safe_name = sanitize_filename(custom_filename or proposal.filename, fallback_prefix=proposal.action_type)
        target_path = (self.output_dir / safe_name).resolve()
        root_resolved = self.output_dir.resolve()
        if root_resolved not in target_path.parents:
            raise ActionEngineError("Unsafe file path rejected.")

        # Avoid silently overwriting an existing file by appending a short numeric suffix
        if target_path.exists():
            stem = target_path.stem
            suffix = target_path.suffix
            counter = 2
            while (self.output_dir / f"{stem}_{counter}{suffix}").exists():
                counter += 1
            safe_name = f"{stem}_{counter}{suffix}"
            target_path = (self.output_dir / safe_name).resolve()

        target_path.write_text(final_content + "\n", encoding="utf-8")

        companion_files: list[str] = []
        if proposal.action_type == "create_schedule_plan" and proposal.input_payload.get("export_ics", True):
            from services.workspace_tools import build_ics_calendar

            ics_content, _ = build_ics_calendar(
                str(proposal.input_payload.get("goal_title") or proposal.title),
                str(proposal.input_payload.get("tasks_to_schedule") or ""),
                start_date=str(proposal.input_payload.get("start_date") or ""),
                daily_start_time=str(proposal.input_payload.get("daily_start_time") or "09:00"),
                block_minutes=int(proposal.input_payload.get("block_minutes") or 45),
                days=int(proposal.input_payload.get("days") or 2),
            )
            ics_path = target_path.with_suffix(".ics").resolve()
            if root_resolved in ics_path.parents:
                ics_path.write_text(ics_content, encoding="utf-8")
                companion_files.append(str(ics_path))

        record_id = self.db.execute(
            """
            INSERT INTO generated_actions (
                action_type, title, explanation, filename, file_path,
                input_payload_json, content_markdown, approved_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                proposal.action_type,
                proposal.title,
                proposal.explanation,
                safe_name,
                str(target_path),
                json.dumps(proposal.input_payload),
                final_content,
                utc_now_iso(),
            ),
        )

        return proposal.model_copy(
            update={
                "filename": safe_name,
                "content_markdown": final_content,
                "approved": True,
                "saved_path": str(target_path),
                "companion_files": companion_files,
                "record_id": record_id,
            }
        )

    def list_saved_actions(self, limit: int = 30) -> list[dict[str, Any]]:
        rows = self.db.fetch_all(
            "SELECT * FROM generated_actions ORDER BY approved_at DESC LIMIT ?",
            (int(limit),),
        )
        return rows

    def delete_saved_action(self, record_id: int) -> bool:
        row = self.db.fetch_one("SELECT file_path FROM generated_actions WHERE id = ?", (int(record_id),))
        if not row:
            return False
        file_path = Path(row["file_path"]).resolve()
        try:
            if self.output_dir.resolve() in file_path.parents and file_path.is_file():
                file_path.unlink()
        except OSError:
            pass
        self.db.execute("DELETE FROM generated_actions WHERE id = ?", (int(record_id),))
        return True

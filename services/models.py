"""Shared Pydantic models for validation across all DoneSprint AI services."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator

BlockerType = Literal[
    "Lack of clarity",
    "Overwhelming task",
    "Distraction",
    "Fear of failure",
    "Low motivation",
    "Poor time management",
    "Resource gap",
    "Unknown or other",
]

ALLOWED_BLOCKERS: list[str] = [
    "Lack of clarity",
    "Overwhelming task",
    "Distraction",
    "Fear of failure",
    "Low motivation",
    "Poor time management",
    "Resource gap",
    "Unknown or other",
]

ComplexityLevel = Literal["low", "medium", "high"]
ConfidenceLabel = Literal["low", "medium", "high"]
ActionToolName = Literal[
    "generate_interview_questions",
    "create_project_readme",
    "create_study_plan",
    "create_action_guide",
    "none",
]

SPRINT_OUTCOMES: list[str] = [
    "Completed the planned action",
    "Made partial progress",
    "Got stuck",
    "Need more time",
]


def normalize_blocker(value: str) -> str:
    """Normalize slightly varied model blocker strings to one of the 8 canonical categories."""
    raw = (value or "").strip().lower()
    mapping = {
        "lack of clarity": "Lack of clarity",
        "clarity": "Lack of clarity",
        "unclear": "Lack of clarity",
        "overwhelming task": "Overwhelming task",
        "overwhelm": "Overwhelming task",
        "overwhelming": "Overwhelming task",
        "distraction": "Distraction",
        "distracted": "Distraction",
        "fear of failure": "Fear of failure",
        "perfectionism": "Fear of failure",
        "low motivation": "Low motivation",
        "motivation": "Low motivation",
        "poor time management": "Poor time management",
        "time management": "Poor time management",
        "resource gap": "Resource gap",
        "missing resource": "Resource gap",
        "unknown or other": "Unknown or other",
        "unknown": "Unknown or other",
        "other": "Unknown or other",
    }
    if raw in mapping:
        return mapping[raw]
    for k, canonical in mapping.items():
        if k in raw:
            return canonical
    return "Unknown or other"


def derive_confidence_label(score: float) -> str:
    if score >= 0.75:
        return "high"
    if score >= 0.45:
        return "medium"
    return "low"


class TaskAnalysisResult(BaseModel):
    """Combined validated output for Feature 1 (Task Analysis) + Feature 2 (Procrastination Detection)."""

    task_summary: str = Field(..., min_length=3, max_length=500)
    complexity: ComplexityLevel = "medium"
    detected_blocker: BlockerType = "Unknown or other"
    blocker_explanation: str = Field(..., min_length=5, max_length=600)
    confidence_level: float = Field(default=0.7, ge=0.0, le=1.0)
    confidence_label: ConfidenceLabel = "medium"
    recommended_intervention: str = Field(..., min_length=5, max_length=500)
    missing_information: list[str] = Field(default_factory=list, max_length=5)
    action_steps: list[str] = Field(..., min_length=1, max_length=8)
    first_action: str = Field(..., min_length=3, max_length=300)
    estimated_time: str = Field(..., min_length=2, max_length=120)
    success_criteria: str = Field(..., min_length=3, max_length=400)
    suggested_action_tool: ActionToolName = "none"

    @field_validator("detected_blocker", mode="before")
    @classmethod
    def _clean_blocker(cls, v: object) -> str:
        return normalize_blocker(str(v))

    @field_validator("complexity", mode="before")
    @classmethod
    def _clean_complexity(cls, v: object) -> str:
        s = str(v).strip().lower()
        return s if s in ("low", "medium", "high") else "medium"

    @field_validator("confidence_label", mode="before")
    @classmethod
    def _clean_conf_label(cls, v: object) -> str:
        s = str(v).strip().lower()
        return s if s in ("low", "medium", "high") else "medium"

    @field_validator("suggested_action_tool", mode="before")
    @classmethod
    def _clean_tool(cls, v: object) -> str:
        s = str(v).strip().lower()
        allowed = {"generate_interview_questions", "create_project_readme", "create_study_plan", "create_action_guide", "none"}
        return s if s in allowed else "none"

    @field_validator("confidence_level", mode="before")
    @classmethod
    def _clean_conf_level(cls, v: object) -> float:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return 0.65
        if f > 1.0 and f <= 100.0:
            f = f / 100.0
        return max(0.0, min(1.0, round(f, 2)))

    @field_validator("action_steps", "missing_information", mode="before")
    @classmethod
    def _clean_list(cls, v: object) -> list[str]:
        if isinstance(v, list):
            return [str(item).strip() for item in v if str(item).strip()]
        if isinstance(v, str) and v.strip():
            return [v.strip()]
        return []


class ProcrastinationReport(BaseModel):
    """Structured output for standalone Feature 2 (Procrastination Detection Engine)."""

    task_summary: str = Field(..., min_length=3, max_length=500)
    detected_blocker: BlockerType = "Unknown or other"
    blocker_explanation: str = Field(..., min_length=5, max_length=600)
    confidence_level: float = Field(default=0.7, ge=0.0, le=1.0)
    confidence_label: ConfidenceLabel = "medium"
    recommended_intervention: str = Field(..., min_length=5, max_length=500)
    action_steps: list[str] = Field(..., min_length=1, max_length=6)
    first_action: str = Field(..., min_length=3, max_length=300)
    estimated_time: str = Field(..., min_length=2, max_length=120)
    success_criteria: str = Field(..., min_length=3, max_length=400)

    @field_validator("detected_blocker", mode="before")
    @classmethod
    def _clean_blocker(cls, v: object) -> str:
        return normalize_blocker(str(v))

    @field_validator("confidence_level", mode="before")
    @classmethod
    def _clean_conf_level(cls, v: object) -> float:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return 0.65
        if f > 1.0 and f <= 100.0:
            f = f / 100.0
        return max(0.0, min(1.0, round(f, 2)))

    @field_validator("confidence_label", mode="before")
    @classmethod
    def _clean_conf_label(cls, v: object) -> str:
        s = str(v).strip().lower()
        return s if s in ("low", "medium", "high") else "medium"


class InterviewQuestionsInput(BaseModel):
    role_or_topic: str = Field(..., min_length=2, max_length=200)
    experience_level: Literal["Beginner", "Intermediate", "Senior"] = "Intermediate"
    question_count: int = Field(default=10, ge=3, le=20)
    focus_areas: str = Field(default="", max_length=400)


class ProjectReadmeInput(BaseModel):
    project_name: str = Field(..., min_length=2, max_length=150)
    description: str = Field(..., min_length=5, max_length=800)
    tech_stack: str = Field(..., min_length=2, max_length=300)
    key_features: str = Field(default="", max_length=600)
    setup_notes: str = Field(default="", max_length=500)


class StudyPlanInput(BaseModel):
    subject_or_goal: str = Field(..., min_length=2, max_length=200)
    topics: str = Field(..., min_length=3, max_length=800)
    timeframe_days: int = Field(default=7, ge=1, le=90)
    daily_minutes: int = Field(default=45, ge=15, le=360)
    current_level: Literal["Beginner", "Intermediate", "Exam Review"] = "Intermediate"


class DocumentActionGuideInput(BaseModel):
    document_title: str = Field(..., min_length=2, max_length=200)
    task_goal: str = Field(..., min_length=5, max_length=800)
    key_points_or_requirements: str = Field(default="", max_length=1500)
    target_outcome: str = Field(default="", max_length=400)
    document_type: Literal[
        "Resume / CV",
        "Assignment / Report",
        "Project Brief",
        "SOP / Essay",
        "General Document",
    ] = "General Document"


class ActionProposalLLMOutput(BaseModel):
    title: str = Field(..., min_length=3, max_length=200)
    explanation: str = Field(..., min_length=5, max_length=600)
    suggested_filename: str = Field(..., min_length=3, max_length=120)
    content_markdown: str = Field(..., min_length=20)


class ActionProposal(BaseModel):
    proposal_id: str
    action_type: Literal[
        "generate_interview_questions",
        "create_project_readme",
        "create_study_plan",
        "create_action_guide",
    ]
    title: str
    explanation: str
    filename: str
    content_markdown: str
    input_payload: dict
    approved: bool = False
    saved_path: Optional[str] = None
    record_id: Optional[int] = None


class FocusSprintPlan(BaseModel):
    """Validated AI-generated Focus Sprint plan."""

    sprint_objective: str = Field(..., min_length=5, max_length=400)
    steps: list[str] = Field(..., min_length=3, max_length=5)
    distraction_rule: str = Field(..., min_length=5, max_length=300)
    success_criteria: str = Field(..., min_length=5, max_length=350)

    @field_validator("steps", mode="before")
    @classmethod
    def _clean_steps(cls, v: object) -> list[str]:
        if isinstance(v, list):
            items = [str(x).strip() for x in v if str(x).strip()]
            return items[:5]
        return []


class InsightsAIReport(BaseModel):
    """Validated AI-generated productivity insights grounded in real history metrics."""

    executive_summary: str = Field(..., min_length=5, max_length=600)
    patterns_detected: list[str] = Field(default_factory=list, max_length=6)
    actionable_adjustments: list[str] = Field(default_factory=list, max_length=6)
    recommended_next_experiment: str = Field(..., min_length=5, max_length=400)

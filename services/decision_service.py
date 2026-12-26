"""Milestone 15: Typed AI Decision Service using Sarvam Prism (Decisions API).

Uses `client.decisions.create(model="sarvam-prism", state=..., questions=...)`
via the shared `SarvamClientService` SDK client. Prism returns calibrated
probabilities for typed questions (`noul`, `choice`, `score`) with zero text
generation (`output_tokens = 0`).

Safety invariants:
  - Complements (never replaces) `sarvam-105b-conversations` for reasoning/planning
  - Thresholds are checked on top probability (`probabilities[choice]` / `noul`),
    matching Sarvam Prism calibration guidance
  - Confidence scores NEVER bypass explicit user approval (`requires_user_approval`
    is always True and `can_auto_execute` is always False)
  - Every decision (success or failure) is logged in `ai_decision_logs` for auditability
"""

from __future__ import annotations

import json
import time
from typing import Any, Optional

from pydantic import BaseModel, Field

from database.db import Database, get_db, utc_now_iso
from services.sarvam_client import (
    SarvamClientService,
    SarvamConfigError,
    SarvamServiceError,
    get_sarvam_client,
)

DEFAULT_DECISION_MODEL = "sarvam-prism"
ROUTING_PROBABILITY_THRESHOLD = 0.85
CLARIFICATION_PROBABILITY_THRESHOLD = 0.55


class DecisionValidationError(SarvamServiceError):
    """Raised when decision input is empty or Prism returns an unexpected shape."""


class TaskDecisionResult(BaseModel):
    """Structured typed triage decision for an incoming DoneSprint task."""

    model: str
    task_category: str
    task_category_prob: float
    recommended_tool: str
    recommended_tool_prob: float
    input_modality: str
    input_modality_prob: float
    ambiguity_score: float
    ambiguity_label: str
    risk_score: float
    risk_label: str
    needs_clarification_prob: float
    needs_clarification: bool
    high_confidence_route: bool
    requires_user_approval: bool = True  # Hard safety invariant
    input_tokens: int = 0
    latency_ms: int = 0
    log_id: Optional[int] = None


class PlanQualityDecision(BaseModel):
    """Advisory quality, realism, and risk score for an AgentPlan."""

    model: str
    plan_quality_score: float
    plan_quality_label: str
    scope_realistic_prob: float
    scope_realistic: bool
    risk_score: float
    risk_label: str
    needs_human_review_prob: float
    needs_human_review: bool
    can_auto_execute: bool = False  # Hard safety invariant
    input_tokens: int = 0
    latency_ms: int = 0
    log_id: Optional[int] = None


class OutcomeDecision(BaseModel):
    """Typed classification of a sprint or agent execution outcome."""

    model: str
    outcome_class: str
    outcome_prob: float
    follow_up_needed_prob: float
    follow_up_needed: bool
    input_tokens: int = 0
    latency_ms: int = 0
    log_id: Optional[int] = None


def _get_answer_field(ans: Any, field: str, default: Any = None) -> Any:
    if isinstance(ans, dict):
        return ans.get(field, default)
    return getattr(ans, field, default)


def _extract_choice(answers: dict[str, Any], key: str, default: str = "other") -> tuple[str, float]:
    ans = answers.get(key)
    if ans is None:
        return default, 0.0
    choice = str(_get_answer_field(ans, "choice", default) or default)
    probs = _get_answer_field(ans, "probabilities", {}) or {}
    top_prob = float(probs.get(choice, 0.0)) if isinstance(probs, dict) else 0.0
    return choice, round(top_prob, 4)


def _extract_score(answers: dict[str, Any], key: str, fallback_levels: list[str]) -> tuple[float, str]:
    ans = answers.get(key)
    if ans is None:
        return 0.0, fallback_levels[0]
    score = float(_get_answer_field(ans, "score", 0.0) or 0.0)
    legend = _get_answer_field(ans, "legend", {}) or {}
    idx = max(0, min(len(fallback_levels) - 1, int(round(score))))
    label = str(legend.get(str(idx), fallback_levels[idx])) if isinstance(legend, dict) else fallback_levels[idx]
    return round(score, 3), label


def _extract_noul(answers: dict[str, Any], key: str) -> float:
    ans = answers.get(key)
    if ans is None:
        return 0.0
    return round(float(_get_answer_field(ans, "noul", 0.0) or 0.0), 4)


def _normalize_answers(raw_response: Any) -> tuple[dict[str, Any], int]:
    answers = _get_answer_field(raw_response, "answers", {}) or {}
    usage = _get_answer_field(raw_response, "usage", None)
    input_tokens = int(_get_answer_field(usage, "input_tokens", 0) or 0) if usage is not None else 0
    return dict(answers), input_tokens


def _serialize_answers_for_log(answers: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in answers.items():
        if hasattr(v, "model_dump"):
            out[k] = v.model_dump()
        elif isinstance(v, dict):
            out[k] = v
        else:
            out[k] = {"repr": str(v)[:300]}
    return out


AMBIGUITY_LEVELS = ["very_clear", "clear", "moderate", "ambiguous", "very_ambiguous"]
RISK_LEVELS = ["low", "moderate", "elevated", "high"]
QUALITY_LEVELS = ["poor", "weak", "acceptable", "good", "excellent"]


class DecisionService:
    """Dedicated Sarvam Prism Decisions API service with audit logging."""

    def __init__(
        self,
        ai_client: Optional[SarvamClientService] = None,
        db: Optional[Database] = None,
        model: Optional[str] = None,
    ) -> None:
        self._ai = ai_client
        self._db = db
        self._explicit_model = model

    @property
    def ai(self) -> SarvamClientService:
        return self._ai if self._ai is not None else get_sarvam_client()

    @property
    def db(self) -> Database:
        return self._db if self._db is not None else get_db()

    def get_model(self) -> str:
        if self._explicit_model:
            return self._explicit_model.strip()
        return self.ai.resolve_model_id("SARVAM_DECISION_MODEL", DEFAULT_DECISION_MODEL, setting_key="sarvam_decision_model")

    def _call_decisions(
        self,
        *,
        decision_type: str,
        feature_name: str,
        state: Any,
        questions: dict[str, dict[str, Any]],
        input_summary: str,
    ) -> tuple[dict[str, Any], int, int, str]:
        model = self.get_model()
        t0 = time.perf_counter()
        try:
            sdk_client = self.ai.get_sdk_client()
            resp = sdk_client.decisions.create(
                model=model,
                state=state,
                questions=questions,
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            answers, input_tokens = _normalize_answers(resp)
            if not answers:
                raise DecisionValidationError("Sarvam Prism returned no answers.")
            self.ai.record_usage(
                feature=feature_name,
                model=model,
                prompt_tokens=input_tokens,
                completion_tokens=0,
                total_tokens=input_tokens,
                success=True,
                latency_ms=latency_ms,
            )
            return answers, input_tokens, latency_ms, model
        except (SarvamConfigError, DecisionValidationError, SarvamServiceError) as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            self._save_log(
                model=model,
                decision_type=decision_type,
                input_summary=input_summary,
                answers={},
                top_probability=None,
                needs_human_review=True,
                input_tokens=0,
                latency_ms=latency_ms,
                status="failed",
                error_message=str(exc),
            )
            self.ai.record_usage(feature=feature_name, model=model, success=False, error_message=str(exc), latency_ms=latency_ms)
            raise
        except Exception as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            friendly = self.ai.translate_error(exc)
            self._save_log(
                model=model,
                decision_type=decision_type,
                input_summary=input_summary,
                answers={},
                top_probability=None,
                needs_human_review=True,
                input_tokens=0,
                latency_ms=latency_ms,
                status="failed",
                error_message=friendly,
            )
            self.ai.record_usage(feature=feature_name, model=model, success=False, error_message=friendly, latency_ms=latency_ms)
            raise SarvamServiceError(friendly) from exc

    def evaluate_task(
        self,
        task_text: str,
        *,
        extra_context: str = "",
        save_log: bool = True,
    ) -> TaskDecisionResult:
        """Triage a task's category, best tool, modality, ambiguity, risk, and clarification need."""
        clean = (task_text or "").strip()
        if len(clean) < 3:
            raise DecisionValidationError("Provide a short task description for Prism triage.")

        state: dict[str, str] = {"task": clean}
        if extra_context and extra_context.strip():
            state["context"] = extra_context.strip()

        questions: dict[str, dict[str, Any]] = {
            "task_category": {
                "type": "choice",
                "instructions": "Which broad productivity category best fits this task?",
                "criteria": {
                    "interview_prep": "Preparing for a technical, behavioral, or job interview",
                    "coding_project": "Building, documenting, debugging, or shipping software",
                    "study_exam": "Studying chapters, revision, notes, or exam preparation",
                    "writing_docs": "Drafting README, report, essay, assignment, or documentation",
                    "personal_admin": "Everyday chores, planning, emails, or errands",
                    "other": "Does not fit any of the categories above",
                },
            },
            "recommended_tool": {
                "type": "choice",
                "instructions": "Which DoneSprint registered tool (if any) would directly help most?",
                "criteria": {
                    "generate_interview_questions": "Practice interview questions and answers",
                    "build_interview_package": "Complete interview prep bundle (tech + HR Q&A, schedule, drill)",
                    "create_project_readme": "Structured project README.md file",
                    "create_study_plan": "Day-by-day personalized study/revision plan",
                    "create_action_guide": "Refinement guide, outline, checklist, or rewrite draft for resumes, assignments, reports, or essays",
                    "create_document": "Structured downloadable notes, meeting summary, checklist, or action plan",
                    "create_schedule_plan": "Time-blocked schedule with downloadable .ics calendar file",
                    "audit_project_workspace": "Audit an explicit project folder for missing files and README completeness",
                    "organize_workspace_files": "Preview and safely organize files inside an authorized folder",
                    "execute_checklist": "Track task checklist items with progress calculation and user confirmation",
                    "none": "No generator tool directly fits; focus sprint guidance is better",
                },
            },
            "input_modality": {
                "type": "choice",
                "instructions": "Which input handling pipeline is most appropriate for this request?",
                "criteria": {
                    "normal_text": "Plain English typed task ready for analysis",
                    "document_extraction": "User references a PDF, resume, syllabus, scan, or uploaded document",
                    "translation_needed": "Contains non-English or mixed Indian language text needing translation",
                    "voice_transcription": "User explicitly wants to dictate or work with audio/speech",
                },
            },
            "ambiguity": {
                "type": "score",
                "instructions": "How ambiguous or underspecified is this task?",
                "criteria": AMBIGUITY_LEVELS,
            },
            "risk": {
                "type": "score",
                "instructions": "How risky would it be to execute consequential actions on this task without user review?",
                "criteria": RISK_LEVELS,
            },
            "needs_clarification": {
                "type": "noul",
                "instructions": "Does this task require human clarification before starting execution?",
                "criteria": {
                    "true": "Missing key details like topic, deadline, scope, or desired deliverable",
                    "false": "Clear enough to start a concrete first step or tool draft immediately",
                },
            },
        }

        answers, input_tokens, latency_ms, model = self._call_decisions(
            decision_type="task_routing",
            feature_name="decisions_task_routing",
            state=state,
            questions=questions,
            input_summary=clean[:180],
        )

        cat, cat_p = _extract_choice(answers, "task_category", "other")
        tool, tool_p = _extract_choice(answers, "recommended_tool", "none")
        mod, mod_p = _extract_choice(answers, "input_modality", "normal_text")
        amb_s, amb_lbl = _extract_score(answers, "ambiguity", AMBIGUITY_LEVELS)
        risk_s, risk_lbl = _extract_score(answers, "risk", RISK_LEVELS)
        clar_p = _extract_noul(answers, "needs_clarification")
        needs_clar = clar_p >= CLARIFICATION_PROBABILITY_THRESHOLD
        high_conf = tool_p >= ROUTING_PROBABILITY_THRESHOLD and not needs_clar

        log_id: Optional[int] = None
        if save_log:
            log_id = self._save_log(
                model=model,
                decision_type="task_routing",
                input_summary=clean[:180],
                answers=_serialize_answers_for_log(answers),
                top_probability=tool_p,
                needs_human_review=(needs_clar or not high_conf),
                input_tokens=input_tokens,
                latency_ms=latency_ms,
                status="success",
            )

        return TaskDecisionResult(
            model=model,
            task_category=cat,
            task_category_prob=cat_p,
            recommended_tool=tool,
            recommended_tool_prob=tool_p,
            input_modality=mod,
            input_modality_prob=mod_p,
            ambiguity_score=amb_s,
            ambiguity_label=amb_lbl,
            risk_score=risk_s,
            risk_label=risk_lbl,
            needs_clarification_prob=clar_p,
            needs_clarification=needs_clar,
            high_confidence_route=high_conf,
            requires_user_approval=True,  # Never bypassed by confidence
            input_tokens=input_tokens,
            latency_ms=latency_ms,
            log_id=log_id,
        )

    def evaluate_plan_quality(
        self,
        plan_data: dict[str, Any],
        *,
        save_log: bool = True,
    ) -> PlanQualityDecision:
        """Score an AgentPlan for quality, realism, risk, and review urgency."""
        goal = str(plan_data.get("goal") or "").strip()
        if not goal:
            raise DecisionValidationError("Agent plan must contain a goal for quality evaluation.")

        compact_state = {
            "goal": goal,
            "summary": str(plan_data.get("summary") or ""),
            "steps": [
                {
                    "step_id": s.get("step_id"),
                    "title": s.get("title"),
                    "tool_name": s.get("tool_name"),
                    "depends_on": s.get("depends_on", []),
                    "arguments": s.get("arguments", {}),
                }
                for s in (plan_data.get("steps") or [])
            ],
        }

        questions: dict[str, dict[str, Any]] = {
            "plan_quality": {
                "type": "score",
                "instructions": "How well-structured, accurate, and directly useful is this multi-step plan for the user's goal?",
                "criteria": QUALITY_LEVELS,
            },
            "scope_realistic": {
                "type": "noul",
                "instructions": "Is the plan minimal, focused, and realistic without unnecessary steps?",
            },
            "risk": {
                "type": "score",
                "instructions": "How risky are the proposed actions if approved as-is?",
                "criteria": RISK_LEVELS,
            },
            "needs_human_review": {
                "type": "noul",
                "instructions": "Are there assumptions, missing details, or argument choices that a human should scrutinize before approving?",
            },
        }

        answers, input_tokens, latency_ms, model = self._call_decisions(
            decision_type="plan_quality",
            feature_name="decisions_plan_quality",
            state=compact_state,
            questions=questions,
            input_summary=f"Plan: {goal[:160]}",
        )

        q_score, q_lbl = _extract_score(answers, "plan_quality", QUALITY_LEVELS)
        real_p = _extract_noul(answers, "scope_realistic")
        risk_s, risk_lbl = _extract_score(answers, "risk", RISK_LEVELS)
        rev_p = _extract_noul(answers, "needs_human_review")
        needs_rev = rev_p >= CLARIFICATION_PROBABILITY_THRESHOLD or risk_s >= 2.0

        log_id: Optional[int] = None
        if save_log:
            log_id = self._save_log(
                model=model,
                decision_type="plan_quality",
                input_summary=f"Plan: {goal[:160]}",
                answers=_serialize_answers_for_log(answers),
                top_probability=real_p,
                needs_human_review=needs_rev,
                input_tokens=input_tokens,
                latency_ms=latency_ms,
                status="success",
            )

        return PlanQualityDecision(
            model=model,
            plan_quality_score=q_score,
            plan_quality_label=q_lbl,
            scope_realistic_prob=real_p,
            scope_realistic=(real_p >= 0.5),
            risk_score=risk_s,
            risk_label=risk_lbl,
            needs_human_review_prob=rev_p,
            needs_human_review=needs_rev,
            can_auto_execute=False,  # Hard safety invariant
            input_tokens=input_tokens,
            latency_ms=latency_ms,
            log_id=log_id,
        )

    def classify_execution_outcome(
        self,
        *,
        task_summary: str,
        outcome_note: str,
        completed_steps: int,
        total_steps: int,
        save_log: bool = True,
    ) -> OutcomeDecision:
        """Classify a sprint or agent run outcome for structured analytics."""
        state = {
            "task": (task_summary or "").strip(),
            "note": (outcome_note or "").strip(),
            "completed_steps": int(completed_steps),
            "total_steps": int(total_steps),
        }
        questions: dict[str, dict[str, Any]] = {
            "outcome_class": {
                "type": "choice",
                "instructions": "Which outcome classification best describes this execution session?",
                "criteria": {
                    "completed": "Planned action fully completed with verified progress",
                    "partial_progress": "Meaningful progress made, remaining steps left",
                    "blocked": "Stuck on a technical or clarity blocker",
                    "distracted": "Lost focus or got pulled away by distractions",
                    "needs_replan": "Task was too large or mis-scoped and should be split differently",
                },
            },
            "follow_up_needed": {
                "type": "noul",
                "instructions": "Should DoneSprint recommend an immediate follow-up sprint or clarification step?",
            },
        }
        answers, input_tokens, latency_ms, model = self._call_decisions(
            decision_type="outcome_classification",
            feature_name="decisions_outcome",
            state=state,
            questions=questions,
            input_summary=f"{task_summary[:100]} ({completed_steps}/{total_steps})",
        )
        cls_name, cls_p = _extract_choice(answers, "outcome_class", "partial_progress")
        fu_p = _extract_noul(answers, "follow_up_needed")

        log_id: Optional[int] = None
        if save_log:
            log_id = self._save_log(
                model=model,
                decision_type="outcome_classification",
                input_summary=f"{task_summary[:100]} ({completed_steps}/{total_steps})",
                answers=_serialize_answers_for_log(answers),
                top_probability=cls_p,
                needs_human_review=(fu_p >= 0.5),
                input_tokens=input_tokens,
                latency_ms=latency_ms,
                status="success",
            )

        return OutcomeDecision(
            model=model,
            outcome_class=cls_name,
            outcome_prob=cls_p,
            follow_up_needed_prob=fu_p,
            follow_up_needed=(fu_p >= 0.5),
            input_tokens=input_tokens,
            latency_ms=latency_ms,
            log_id=log_id,
        )

    def _save_log(
        self,
        *,
        model: str,
        decision_type: str,
        input_summary: str,
        answers: dict[str, Any],
        top_probability: Optional[float],
        needs_human_review: bool,
        input_tokens: int,
        latency_ms: int,
        status: str,
        error_message: Optional[str] = None,
    ) -> int:
        return int(
            self.db.insert_row(
                "ai_decision_logs",
                {
                    "model": model,
                    "decision_type": decision_type,
                    "input_summary": input_summary[:250],
                    "answers_json": json.dumps(answers, ensure_ascii=False),
                    "top_probability": top_probability,
                    "needs_human_review": 1 if needs_human_review else 0,
                    "input_tokens": int(input_tokens),
                    "latency_ms": int(latency_ms),
                    "status": status,
                    "error_message": (error_message or "")[:500] if error_message else None,
                    "created_at": utc_now_iso(),
                },
            )
            or 0
        )

    def list_recent_decisions(self, limit: int = 12) -> list[dict[str, Any]]:
        return self.db.select_rows(
            "ai_decision_logs",
            order_by="created_at",
            desc=True,
            limit=int(limit),
        )

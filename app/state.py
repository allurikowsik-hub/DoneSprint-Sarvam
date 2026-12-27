"""Centralized Streamlit session state management for DoneSprint."""

from __future__ import annotations

import os
from typing import Any, Optional

import streamlit as st

from database.db import get_db
from services.auth_service import AuthSession

NAV_PAGES: list[str] = [
    "Overview",
    "Task Analysis",
    "AI Action Center",
    "Focus Sprint",
    "Sprint History",
    "Productivity Insights",
    "Settings",
]

USER_SCOPED_STATE_KEYS: tuple[str, ...] = (
    "task_input_draft",
    "task_context_draft",
    "last_analysis",
    "last_blocker_report",
    "last_voice_result",
    "last_voice_audio_hash",
    "voice_transcript_draft",
    "voice_mode",
    "voice_language",
    "tts_audio_clips",
    "tts_preview_clip",
    "translation_cache",
    "task_input_translation",
    "active_doc_job",
    "last_doc_extraction",
    "last_doc_brief",
    "doc_task_prompt_draft",
    "doc_source_reference",
    "last_prism_triage",
    "last_prism_plan_score",
    "action_prefill_tool",
    "action_prefill_topic",
    "pending_proposal",
    "last_approved_action",
    "agent_plan",
    "active_contract_id",
    "active_contract",
    "staged_step_preview",
    "ov_task_input_draft",
    "active_sprint",
    "sprint_prefill_task",
    "sprint_prefill_blocker",
    "sprint_prefill_hint",
    "sprint_prefill_analysis_id",
    "draft_sprint_plan",
    "last_sprint_summary",
    "cached_ai_insights",
    "default_sprint_minutes",
)

_DYNAMIC_WIDGET_PREFIXES: tuple[str, ...] = (
    "ag_",
    "ov_",
    "ac_",
    "sp_",
    "sb_",
    "ta_",
    "bd_",
    "his_",
    "hist_",
    "sem_",
    "fs_",
    "agent_",
    "tr_",
    "tts_",
    "pkg_",
    "prism_",
    "coach_chip_",
    "ins_",
    "set_",
    "voice_",
    "doc_",
)


def _read_default_sprint_minutes() -> int:
    fallback = int(os.getenv("DEFAULT_SPRINT_MINUTES", "15") or 15)
    db = get_db()
    if db.user_id:
        try:
            saved = db.get_setting("default_sprint_minutes")
            if saved is not None:
                fallback = int(saved)
        except (PermissionError, ValueError, TypeError):
            pass
    return max(5, min(60, fallback))


def reset_user_session_state(*, preserve_auth: bool = True) -> None:
    """Wipe all user-owned state and dynamic widget keys on sign-out or account switch."""
    for key in USER_SCOPED_STATE_KEYS:
        st.session_state.pop(key, None)
    for k in list(st.session_state.keys()):
        if isinstance(k, str) and k.startswith(_DYNAMIC_WIDGET_PREFIXES):
            st.session_state.pop(k, None)
        elif not preserve_auth and isinstance(k, str) and k.startswith(("auth_in_", "auth_up_", "auth_rst_")):
            st.session_state.pop(k, None)
    st.session_state["current_page"] = "Overview"
    st.session_state["pending_nav_page"] = None
    st.session_state["sidebar_nav_radio"] = "Overview"
    if not preserve_auth:
        st.session_state["auth_session"] = None
        st.session_state["auth_user_id"] = None


def set_authenticated_session(session: AuthSession) -> None:
    """Activate an authenticated user session and clear previous account data if user changed."""
    prev_uid = st.session_state.get("auth_user_id")
    if prev_uid != session.user_id:
        reset_user_session_state(preserve_auth=False)
    st.session_state["auth_session"] = session.model_dump()
    st.session_state["auth_user_id"] = session.user_id
    st.session_state["auth_notice"] = ""
    init_session_state()


def sign_out_session() -> None:
    """Clear active auth session and all cached user workspace state."""
    reset_user_session_state(preserve_auth=False)


def init_session_state() -> None:
    """Initialize all persistent session_state keys once without clobbering active state."""
    default_minutes = _read_default_sprint_minutes()

    defaults: dict[str, Any] = {
        "auth_session": None,
        "auth_user_id": None,
        "auth_notice": "",
        "current_page": "Overview",
        "pending_nav_page": None,
        # Feature 1 & 2 state
        "task_input_draft": "",
        "task_context_draft": "",
        "last_analysis": None,          # dict with TaskAnalysisResult fields + raw_task + id
        "last_blocker_report": None,    # ProcrastinationReport dict
        # Milestone 10: Saaras v4 voice input state
        "last_voice_result": None,      # SpeechTranscriptionResult dict
        "last_voice_audio_hash": None,  # SHA-256 hash to prevent duplicate STT calls
        "voice_transcript_draft": "",   # Editable transcript text before submitting
        "voice_mode": "codemix",
        "voice_language": "unknown",
        # Milestone 11: Bulbul v4 Flash TTS state
        "tts_audio_clips": {},          # slot_key -> synthesized audio clip metadata + bytes
        "tts_preview_clip": None,       # latest Settings voice preview clip
        # Milestone 12: Mayura & Sarvam Translate state
        "translation_cache": {},        # cache_sig -> translated display payload (never mutates originals)
        "task_input_translation": None, # latest task-draft translation helper result
        # Milestone 13: Sarvam Vision Document AI state
        "active_doc_job": None,         # DocumentJobStatus dict currently being tracked
        "last_doc_extraction": None,    # DocumentExtractionResult dict awaiting user review
        "last_doc_brief": None,         # DocumentActionBrief dict derived by Sarvam-105B
        "doc_task_prompt_draft": "",    # Editable task prompt derived from reviewed extraction
        "doc_source_reference": "",     # Preserved source doc reference attached to tasks/plans
        # Milestone 15: Sarvam Prism advisory decision state
        "last_prism_triage": None,      # TaskDecisionResult dict (advisory only)
        "last_prism_plan_score": None,  # PlanQualityDecision dict (advisory only)
        # Feature 3 state
        "action_prefill_tool": "generate_interview_questions",
        "action_prefill_topic": "",
        "pending_proposal": None,       # ActionProposal dict awaiting user review/approval
        "last_approved_action": None,   # ActionProposal dict just saved
        # Milestone 5: Multi-step agent orchestration state
        "agent_plan": None,             # AgentPlan dict awaiting approval / executing / verified
        # Milestone B/E: Unified Task Outcome Contract & Execution Workspace state
        "active_contract_id": None,
        "active_contract": None,        # TaskOutcomeContract dict
        "staged_step_preview": None,    # {"plan_id", "step_id", "proposal": ActionProposal dict}
        "ov_task_input_draft": "",
        # Feature 4 & 5 live sprint state
        "active_sprint": None,          # dict storing sprint metadata, timer epochs, steps, chat
        "sprint_prefill_task": "",
        "sprint_prefill_blocker": "Unknown or other",
        "sprint_prefill_hint": "",
        "sprint_prefill_analysis_id": None,
        "draft_sprint_plan": None,      # FocusSprintPlan dict ready to start
        "last_sprint_summary": None,    # summary banner after reflection saved
        # Feature 7 state
        "cached_ai_insights": None,
        # Settings
        "default_sprint_minutes": max(5, min(60, default_minutes)),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def navigate_to(page: str) -> None:
    """Safely switch active page across Streamlit reruns (applied before sidebar widget mounts)."""
    if page in NAV_PAGES:
        st.session_state["pending_nav_page"] = page


def apply_pending_navigation() -> None:
    """Apply queued navigation target before radio widget instantiation."""
    pending: Optional[str] = st.session_state.get("pending_nav_page")
    if pending and pending in NAV_PAGES:
        st.session_state["current_page"] = pending
        st.session_state["sidebar_nav_radio"] = pending
        st.session_state["pending_nav_page"] = None

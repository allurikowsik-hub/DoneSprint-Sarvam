"""Centralized Streamlit session state management for DoneSprint."""

from __future__ import annotations

import os
from typing import Any, Optional

import streamlit as st

from database.db import get_db

NAV_PAGES: list[str] = [
    "Overview",
    "Task Analysis",
    "AI Action Center",
    "Focus Sprint",
    "Sprint History",
    "Productivity Insights",
    "Settings",
]


def init_session_state() -> None:
    """Initialize all persistent session_state keys once without clobbering active state."""
    db = get_db()
    default_minutes = int(db.get_setting("default_sprint_minutes") or os.getenv("DEFAULT_SPRINT_MINUTES", "15") or 15)

    defaults: dict[str, Any] = {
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

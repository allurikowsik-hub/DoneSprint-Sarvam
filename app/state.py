"""Centralized Streamlit session state & workflow navigation enforcement for DoneSprint."""

from __future__ import annotations

import os
from typing import Any, Optional

import streamlit as st

from database.db import get_db
from services.auth_service import AuthSession
from services.workflow_manager import (
    NavigationDecision,
    STAGE_BY_KEY,
    WorkflowManager,
)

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
    "action_center_subtab",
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
    "workflow_block_notice",
    "workflow_redirect_stage",
    "workflow_hydrated_user",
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
    "wf_",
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
    from services.workflow_manager import invalidate_workflow_request_cache

    invalidate_workflow_request_cache(plans_only=False)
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


def sync_session_from_workflow_task(task: Any) -> None:
    """Hydrate Streamlit session_state cleanly from a reconciled WorkflowTaskState."""
    if task is None:
        return
    st.session_state["task_input_draft"] = task.task_text or ""
    st.session_state["ov_task_input_draft"] = task.task_text or ""
    st.session_state["task_context_draft"] = task.task_context or ""
    st.session_state["doc_source_reference"] = task.source_reference or ""

    if task.analysis_summary:
        an_payload = dict(task.analysis_summary)
        an_payload["raw_task"] = task.task_text
        an_payload["analysis_id"] = task.analysis_id
        st.session_state["last_analysis"] = an_payload
    else:
        st.session_state["last_analysis"] = None

    from services.history_service import HistoryService
    from services.workflow_manager import get_cached_plan_detail

    if task.plan_id and task.plan_exists:
        plan_dict = get_cached_plan_detail(get_db(), task.plan_id)
        st.session_state["agent_plan"] = plan_dict
    else:
        st.session_state["agent_plan"] = None

    if task.linked_contract_id:
        ctr = HistoryService().get_task_contract(task.linked_contract_id)
        st.session_state["active_contract_id"] = task.linked_contract_id if ctr else None
        st.session_state["active_contract"] = ctr
    else:
        st.session_state["active_contract_id"] = None
        st.session_state["active_contract"] = None

    meta = STAGE_BY_KEY.get(task.current_stage)
    if meta and meta.get("subtab"):
        st.session_state["action_center_subtab"] = meta["subtab"]


def hydrate_workflow_on_start() -> None:
    """Restore the active user's persisted workflow state after a browser refresh/rerun."""
    uid = st.session_state.get("auth_user_id")
    if not uid:
        return
    if st.session_state.get("workflow_hydrated_user") == uid:
        return
    st.session_state["workflow_hydrated_user"] = uid

    try:
        wf = WorkflowManager()
        active = wf.get_active_task(reconcile=True)
    except Exception:
        active = None
    if active is None:
        return

    # Only overwrite empty session fields (e.g. fresh browser refresh)
    if not st.session_state.get("task_input_draft") and not st.session_state.get("last_analysis"):
        sync_session_from_workflow_task(active)
        meta = STAGE_BY_KEY.get(active.current_stage)
        if meta and st.session_state.get("current_page", "Overview") == "Overview":
            st.session_state["current_page"] = meta["page"]
            st.session_state["sidebar_nav_radio"] = meta["page"]
            if meta.get("subtab"):
                st.session_state["action_center_subtab"] = meta["subtab"]


def init_session_state() -> None:
    """Initialize all persistent session_state keys once without clobbering active state."""
    defaults: dict[str, Any] = {
        "auth_session": None,
        "auth_user_id": None,
        "auth_notice": "",
        "current_page": "Overview",
        "pending_nav_page": None,
        "workflow_block_notice": "",
        "workflow_redirect_stage": None,
        "workflow_hydrated_user": None,
        "action_center_subtab": "plan",
        # Feature 1 & 2 state
        "task_input_draft": "",
        "task_context_draft": "",
        "last_analysis": None,
        "last_blocker_report": None,
        # Milestone 10: Saaras v4 voice input state
        "last_voice_result": None,
        "last_voice_audio_hash": None,
        "voice_transcript_draft": "",
        "voice_mode": "codemix",
        "voice_language": "unknown",
        # Milestone 11: Bulbul v4 Flash TTS state
        "tts_audio_clips": {},
        "tts_preview_clip": None,
        # Milestone 12: Mayura & Sarvam Translate state
        "translation_cache": {},
        "task_input_translation": None,
        # Milestone 13: Sarvam Vision Document AI state
        "active_doc_job": None,
        "last_doc_extraction": None,
        "last_doc_brief": None,
        "doc_task_prompt_draft": "",
        "doc_source_reference": "",
        # Milestone 15: Sarvam Prism advisory decision state
        "last_prism_triage": None,
        "last_prism_plan_score": None,
        # Feature 3 state
        "action_prefill_tool": "generate_interview_questions",
        "action_prefill_topic": "",
        "pending_proposal": None,
        "last_approved_action": None,
        # Milestone 5: Multi-step agent orchestration state
        "agent_plan": None,
        # Milestone B/E: Unified Task Outcome Contract & Execution Workspace state
        "active_contract_id": None,
        "active_contract": None,
        "staged_step_preview": None,
        "ov_task_input_draft": "",
        # Feature 4 & 5 live sprint state
        "active_sprint": None,
        "sprint_prefill_task": "",
        "sprint_prefill_blocker": "Unknown or other",
        "sprint_prefill_hint": "",
        "sprint_prefill_analysis_id": None,
        "draft_sprint_plan": None,
        "last_sprint_summary": None,
        # Feature 7 state
        "cached_ai_insights": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if "default_sprint_minutes" not in st.session_state:
        st.session_state["default_sprint_minutes"] = (
            _read_default_sprint_minutes()
            if st.session_state.get("auth_user_id")
            else max(5, min(60, int(os.getenv("DEFAULT_SPRINT_MINUTES", "15") or 15)))
        )
    hydrate_workflow_on_start()


def navigate_to(target: str, *, subtab: Optional[str] = None) -> NavigationDecision:
    """Validate target against central WorkflowManager before queuing navigation."""
    decision = WorkflowManager().validate_navigation(target)
    if decision.allowed:
        st.session_state["pending_nav_page"] = decision.redirect_page
        chosen_subtab = subtab or decision.redirect_subtab
        if chosen_subtab:
            st.session_state["action_center_subtab"] = chosen_subtab
        st.session_state["workflow_block_notice"] = ""
        st.session_state["workflow_redirect_stage"] = None
    else:
        st.session_state["pending_nav_page"] = decision.redirect_page
        if decision.redirect_subtab:
            st.session_state["action_center_subtab"] = decision.redirect_subtab
        st.session_state["workflow_block_notice"] = decision.reason
        st.session_state["workflow_redirect_stage"] = decision.redirect_stage
    return decision


def apply_pending_navigation() -> NavigationDecision:
    """Apply and re-validate pending or current page before rendering any view."""
    pending: Optional[str] = st.session_state.get("pending_nav_page")
    target = pending if pending else st.session_state.get("current_page", "Overview")
    decision = WorkflowManager().validate_navigation(target)

    resolved_page = decision.redirect_page if decision.redirect_page in NAV_PAGES else "Overview"
    st.session_state["current_page"] = resolved_page
    st.session_state["sidebar_nav_radio"] = resolved_page
    st.session_state["pending_nav_page"] = None

    if not decision.allowed:
        st.session_state["workflow_block_notice"] = decision.reason
        st.session_state["workflow_redirect_stage"] = decision.redirect_stage
        if decision.redirect_subtab:
            st.session_state["action_center_subtab"] = decision.redirect_subtab
    elif pending and decision.redirect_subtab:
        st.session_state["action_center_subtab"] = decision.redirect_subtab

    return decision


def enforce_page_access(page_or_stage: str) -> bool:
    """Enforce prerequisites directly inside every page renderer so direct calls cannot bypass stages."""
    decision = WorkflowManager().validate_navigation(page_or_stage)
    if decision.allowed:
        return True

    st.session_state["workflow_block_notice"] = decision.reason
    st.session_state["workflow_redirect_stage"] = decision.redirect_stage
    req_meta = STAGE_BY_KEY.get(decision.redirect_stage, {})
    req_label = req_meta.get("label", decision.redirect_page)

    st.warning(f"🔒 **This stage is locked.** {decision.reason}")
    if st.button(f"Go to {req_label} →", type="primary", key=f"wf_gate_go_{page_or_stage}"):
        navigate_to(decision.redirect_stage)
        st.rerun()
    return False

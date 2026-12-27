"""Milestone E: 5-Question Execution Workspace & Reusable Artifact Download Controls.

Transforms the landing Overview page from a static KPI redirector into a true
AI execution workspace answering:
  1. What am I trying to finish?
  2. Why am I stuck?
  3. What is DoneSprint doing?
  4. What needs my approval?
  5. What has actually been completed?
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Callable, Optional

import streamlit as st

from app.composer_ui import render_task_composer
from app.presenters import (
    friendly_deliverable_title,
    friendly_file_type,
    friendly_route_label,
    friendly_status,
    friendly_status_label,
    friendly_tool_description,
    friendly_tool_title,
    is_developer_mode,
    sanitize_error_for_user,
)
from app.state import navigate_to, sync_session_from_workflow_task
from services.agent_orchestrator import (
    AgentOrchestratorService,
    AgentPlan,
    OrchestrationError,
)
from services.decision_service import DecisionValidationError
from services.document_service import DocumentService
from services.history_service import HistoryService
from services.models import ActionProposal, TaskOutcomeContract
from services.procrastination_detector import get_blocker_meta
from services.sarvam_client import SarvamServiceError
from services.task_analyzer import TaskAnalyzerService
from services.workflow_manager import WorkflowManager, WorkflowValidationError
from services.workspace_tools import ChecklistExecutorService, WorkspaceToolError

WORKSPACE_EXAMPLES: list[str] = [
    "I have an interview tomorrow, but I haven't started preparing.",
    "Refine my resume into a coherent career narrative.",
    "Create a time-blocked schedule for my college project deadline.",
    "Build a README and action checklist for my portfolio app.",
]


def _contract_badge_html(status: str) -> str:
    label, color, bg = friendly_status(status)
    return (
        f'<span class="ds-badge" style="color:{color};background:{bg};border-color:{color}55;">'
        f"{html.escape(label)}</span>"
    )


def render_artifact_downloads(
    saved_path: Optional[str],
    *,
    filename: Optional[str] = None,
    key_prefix: str = "art",
    show_preview: bool = False,
    display_title: Optional[str] = None,
    description: Optional[str] = None,
    tool_name: Optional[str] = None,
) -> None:
    """Render user-scoped friendly deliverable card and download controls."""
    if not saved_path and not filename:
        return

    from database.supabase_backend import SupabaseBackendError
    from services.action_engine import ActionEngineService

    engine = ActionEngineService()
    try:
        md_loaded = engine.read_user_artifact_bytes(filename=filename, saved_path=saved_path)
    except PermissionError:
        st.warning("Sign in to download your prepared files.")
        return
    except SupabaseBackendError as exc:
        st.caption(f"⚠️ {sanitize_error_for_user(exc, context='download')}")
        return

    if md_loaded is None:
        st.caption("⚠️ We couldn't find the generated file right now. Please try creating it again.")
        return

    md_bytes, dl_name = md_loaded
    md_text = md_bytes.decode("utf-8", errors="replace")

    ics_bytes: Optional[bytes] = None
    ics_name = Path(dl_name).with_suffix(".ics").name
    should_check_ics = Path(dl_name).suffix.lower() != ".ics" and (
        tool_name == "create_schedule_plan"
        or (not tool_name and "schedule" in dl_name.lower())
    )
    if should_check_ics:
        try:
            ics_loaded = engine.read_user_artifact_bytes(filename=ics_name)
            if ics_loaded is not None:
                ics_bytes, ics_name = ics_loaded
        except (PermissionError, SupabaseBackendError, OSError):
            ics_bytes = None

    title_text = display_title or friendly_deliverable_title(dl_name, tool_name=tool_name)
    desc_text = description or friendly_tool_description(tool_name)
    file_type_label = friendly_file_type(dl_name)

    st.markdown(
        f"""
        <div class="ds-deliverable-card">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
                <div class="ds-deliverable-title">{html.escape(title_text)}</div>
                <span class="ds-badge" style="color:#34D399;background:rgba(52,211,153,0.14);border-color:rgba(52,211,153,0.4);">
                    Ready · {html.escape(file_type_label)}
                </span>
            </div>
            <div class="ds-deliverable-desc">{html.escape(desc_text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if show_preview:
        if st.toggle("Read document", value=False, key=f"{key_prefix}_pv_tog"):
            st.markdown(md_text)

    if ics_bytes is not None:
        c1, c2 = st.columns(2)
        c1.download_button(
            "⬇ Download document",
            data=md_bytes,
            file_name=dl_name,
            mime="text/markdown",
            use_container_width=True,
            key=f"{key_prefix}_dl_md",
        )
        c2.download_button(
            "⬇ Download calendar schedule",
            data=ics_bytes,
            file_name=ics_name,
            mime="text/calendar",
            use_container_width=True,
            key=f"{key_prefix}_dl_ics",
        )
    else:
        mime = "text/calendar" if Path(dl_name).suffix.lower() == ".ics" else "text/markdown"
        st.download_button(
            "⬇ Download document",
            data=md_bytes,
            file_name=dl_name,
            mime=mime,
            use_container_width=True,
            key=f"{key_prefix}_dl_md",
        )


def _load_or_sync_active_contract(history: HistoryService) -> Optional[TaskOutcomeContract]:
    raw = st.session_state.get("active_contract")
    if isinstance(raw, dict):
        try:
            return TaskOutcomeContract.model_validate(raw)
        except Exception:
            pass
    cid = st.session_state.get("active_contract_id")
    if cid:
        loaded = history.get_task_contract(cid)
        if loaded:
            st.session_state["active_contract"] = loaded
            return TaskOutcomeContract.model_validate(loaded)
    return None


def _load_linked_plan(contract: TaskOutcomeContract, history: HistoryService) -> Optional[AgentPlan]:
    if not contract.linked_plan_id:
        return None
    session_plan = st.session_state.get("agent_plan")
    if isinstance(session_plan, dict) and session_plan.get("plan_id") == contract.linked_plan_id:
        try:
            return AgentPlan.model_validate(session_plan)
        except Exception:
            pass
    from services.workflow_manager import get_cached_plan_detail

    detail = get_cached_plan_detail(history.db, contract.linked_plan_id)
    if not detail:
        return None
    try:
        return AgentPlan.model_validate(
            {
                "plan_id": detail["plan_id"],
                "goal": detail["goal"],
                "summary": detail["summary"],
                "steps": detail["steps"],
                "execution_order": detail["execution_order"],
                "status": detail["status"],
                "created_at": detail["created_at"],
            }
        )
    except Exception:
        return None


def _render_workflow_stepper(
    wf: WorkflowManager,
    *,
    active_task: Any = None,
    stage_infos: Any = None,
) -> None:
    """Display sequential workflow stage badges cleanly across the workspace top."""
    if stage_infos is None or active_task is None:
        loaded_task, loaded_infos = wf.get_snapshot(reconcile=stage_infos is None)
        if active_task is None:
            active_task = loaded_task
        if stage_infos is None:
            stage_infos = loaded_infos
    infos = stage_infos
    chips: list[str] = []
    for info in infos:
        if info.status == "completed":
            color, bg, icon = ("#10B981", "rgba(16,185,129,0.14)", "✓")
        elif info.status == "current":
            color, bg, icon = ("#A5B4FC", "rgba(99,102,241,0.22)", "●")
        elif info.status == "available":
            color, bg, icon = ("#38BDF8", "rgba(56,189,248,0.14)", "○")
        else:
            color, bg, icon = ("#64748B", "rgba(100,116,139,0.10)", "🔒")
        chips.append(
            f'<span class="ds-badge" style="color:{color};background:{bg};border-color:{color}55;font-size:0.74rem;">'
            f"{icon} {html.escape(info.label)}</span>"
        )
    st.markdown(
        f'<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;">{"".join(chips)}</div>',
        unsafe_allow_html=True,
    )
    if active_task and active_task.stale_notice:
        st.info(active_task.stale_notice)


def render_execution_workspace(
    *,
    kpi_card_fn: Callable[..., None],
    missing_key_banner_fn: Callable[[], None],
    voice_panel_fn: Callable[[], None],
    document_panel_fn: Callable[[], None],
    listen_control_fn: Callable[..., None],
    status_badge_fn: Callable[[str], str],
    format_timestamp_fn: Callable[[Optional[str]], str],
) -> None:
    """Render Stage 1 (Task Intake) & the sequential 5-Question Execution Workspace."""
    history = HistoryService()
    orchestrator = AgentOrchestratorService(history_service=history)
    checklist_exec = ChecklistExecutorService(history_service=history)
    wf = WorkflowManager(db=history.db)
    active_task, stage_infos = wf.get_snapshot(reconcile=True)

    st.markdown(
        """
        <div class="ds-hero">
            <span class="ds-hero-kicker">Stage 1 · Task Intake &amp; Guided Execution</span>
            <h1 class="ds-hero-title">What's the one thing you've been postponing?</h1>
            <p class="ds-hero-sub">
                Follow each stage in order: Submit your task → Review &amp; confirm Task Analysis →
                Build a plan → Approve actions → Execute &amp; verify → Start Focus Sprint.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_workflow_stepper(wf, active_task=active_task, stage_infos=stage_infos)
    missing_key_banner_fn()

    # Resume incomplete/saved workflow tasks or start a fresh task cleanly
    saved_wf_tasks = wf.list_tasks(include_completed=True)
    if saved_wf_tasks:
        w_opts = [t.task_id for t in saved_wf_tasks]
        w_labels = {
            t.task_id: (
                f"{'✓ DONE' if t.workflow_completed else 'IN PROGRESS'} · "
                f"{t.task_text[:52]} ({t.current_stage.replace('_', ' ')})"
            )
            for t in saved_wf_tasks
        }
        cur_w_idx = w_opts.index(active_task.task_id) if (active_task and active_task.task_id in w_opts) else 0
        wc1, wc2, wc3 = st.columns([3.0, 0.9, 1.0])
        picked_wf = wc1.selectbox(
            "Saved tasks",
            options=w_opts,
            index=cur_w_idx,
            format_func=lambda tid: w_labels[tid],
            key="wf_resume_picker",
            label_visibility="collapsed",
        )
        if wc2.button("Resume Task", key="wf_resume_btn", use_container_width=True):
            try:
                resumed = wf.resume_task(picked_wf)
                sync_session_from_workflow_task(resumed)
                navigate_to(resumed.current_stage)
                st.rerun()
            except WorkflowValidationError as exc:
                st.error(sanitize_error_for_user(exc, context="resuming task"))
        if wc3.button("＋ New Task", key="wf_new_task_btn", use_container_width=True):
            wf.start_new_task()
            for k in (
                "ov_task_input_draft",
                "ov_pending_task_text",
                "ov_workspace_task_input",
                "task_input_draft",
                "task_context_draft",
                "doc_source_reference",
                "last_analysis",
                "agent_plan",
                "active_contract_id",
                "active_contract",
                "staged_step_preview",
                "pending_proposal",
                "last_approved_action",
                "last_doc_extraction",
                "ov_attachment",
                "ov_doc_hash",
            ):
                st.session_state[k] = "" if k.endswith(("draft", "reference", "task_input")) else None
            st.session_state["ov_recording"] = False
            st.session_state["ov_voice_error"] = ""
            st.session_state["ov_voice_notice"] = ""
            st.session_state["ov_doc_error"] = ""
            st.rerun()

    # ── Top Intake Composer (Text + Direct Mic + Direct File Attachment + Examples) ──
    sprint_nav = wf.validate_navigation("focus_sprint")

    def _render_quick_sprint_btn() -> None:
        if st.button(
            "⏱ 15m Sprint" if sprint_nav.allowed else "🔒 15m Sprint",
            disabled=not sprint_nav.allowed,
            help=None if sprint_nav.allowed else sprint_nav.reason,
            use_container_width=True,
            key="ov_quick_sprint_btn",
        ):
            navigate_to("focus_sprint")
            st.rerun()

    composer_res = render_task_composer(
        key_prefix="ov",
        text_key="ov_workspace_task_input",
        submit_key="ov_run_contract_btn",
        submit_label="Analyze Task →",
        placeholder="e.g., I have an interview tomorrow, but I haven't started preparing.",
        examples=WORKSPACE_EXAMPLES,
        right_action_fn=_render_quick_sprint_btn,
    )

    if composer_res and composer_res.get("submitted"):
        cleaned = str(composer_res["task_text"]).strip()
        src_ref = str(composer_res.get("source_reference") or "")
        intake_src = str(composer_res.get("intake_source") or "text")
        with st.spinner("Understanding your task and what might be blocking progress…"):
            try:
                wf_task = wf.submit_task(
                    cleaned,
                    extra_context=st.session_state.get("task_context_draft", ""),
                    intake_source=intake_src,  # type: ignore[arg-type]
                    source_reference=src_ref,
                )
                analysis, analysis_id = TaskAnalyzerService().analyze_task(cleaned, save_to_db=True)
                an_payload = analysis.model_dump()
                an_payload["raw_task"] = cleaned
                an_payload["analysis_id"] = analysis_id
                st.session_state["last_analysis"] = an_payload
                st.session_state["agent_plan"] = None
                st.session_state["staged_step_preview"] = None

                ext = st.session_state.get("last_doc_extraction")
                if isinstance(ext, dict) and ext.get("extraction_id") and src_ref:
                    try:
                        DocumentService().mark_extraction_confirmed(
                            int(ext["extraction_id"]),
                            linked_analysis_id=analysis_id,
                        )
                    except Exception:
                        pass

                contract = orchestrator.build_outcome_contract(
                    task_title=analysis.task_summary[:120],
                    original_instruction=cleaned,
                    analysis=analysis,
                    plan=None,  # Never create or attach a plan prior to Task Analysis confirmation!
                    linked_analysis_id=analysis_id,
                    source_reference=src_ref,
                )
                wf_task = wf.record_analysis(analysis, analysis_id=analysis_id, raw_task=cleaned)
                store = wf.load_store()
                if wf_task.task_id in store.tasks:
                    store.tasks[wf_task.task_id] = store.tasks[wf_task.task_id].model_copy(
                        update={"linked_contract_id": contract.contract_id}
                    )
                    wf.save_store(store)

                st.session_state["active_contract_id"] = contract.contract_id
                st.session_state["active_contract"] = contract.model_dump()
                navigate_to("task_analysis")
                st.rerun()
            except (ValueError, WorkflowValidationError, OrchestrationError, SarvamServiceError) as exc:
                st.error(sanitize_error_for_user(exc, context="task analysis"))

    # ── Task Plan Switcher (resume any persisted Task Outcome) ──
    saved_contracts = history.list_task_contracts(limit=10)
    contract = _load_or_sync_active_contract(history)

    if saved_contracts and contract is not None:
        opts = [c["contract_id"] for c in saved_contracts]
        labels = {
            c["contract_id"]: (
                f"{c['task_title'][:54]} · "
                f"{friendly_status_label(c['execution_status'])} "
                f"({c.get('completed_items', 0)}/{c.get('total_items', 0)})"
            )
            for c in saved_contracts
        }
        cur_idx = opts.index(contract.contract_id) if (contract and contract.contract_id in opts) else 0
        rc1, rc2 = st.columns([3.4, 0.8])
        picked_id = rc1.selectbox(
            "Saved tasks",
            options=opts,
            index=cur_idx,
            format_func=lambda k: labels[k],
            key="ov_contract_picker",
            label_visibility="collapsed",
        )
        if rc2.button("Open", key="ov_load_contract_btn", use_container_width=True):
            loaded = history.get_task_contract(picked_id)
            if loaded:
                st.session_state["active_contract_id"] = picked_id
                st.session_state["active_contract"] = loaded
                st.session_state["staged_step_preview"] = None
                st.rerun()

    # ── The 5-Question Execution Workspace ──
    if contract:
        plan = _load_linked_plan(contract, history)
        meta = get_blocker_meta(contract.blocker_category)
        badge_html = _contract_badge_html(contract.execution_status)
        last_an = st.session_state.get("last_analysis") or {}
        blocker_reason = (
            last_an.get("blocker_explanation", "")
            if last_an.get("analysis_id") == contract.linked_analysis_id
            else ""
        )
        intervention = (
            last_an.get("recommended_intervention", meta["short_tactic"])
            if last_an.get("analysis_id") == contract.linked_analysis_id
            else meta["short_tactic"]
        )

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

        # Q1 & Q2: What am I trying to finish? + Why am I stuck?
        q1_col, q2_col = st.columns([1.2, 1.0], gap="large")
        with q1_col:
            missing_html = ""
            if contract.missing_information:
                mi_items = "".join(f"<li>{html.escape(m)}</li>" for m in contract.missing_information)
                missing_html = (
                    f"<div class='ds-muted' style='margin-top:8px;font-size:0.80rem;'>"
                    f"<strong>Clarification helpful:</strong><ul style='margin:3px 0 0 18px;'>{mi_items}</ul></div>"
                )
            st.markdown(
                f"""
                <div class="ds-card" style="border-color:rgba(99,102,241,0.40);">
                    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
                        <div class="ds-kpi-label" style="color:#A5B4FC;">1 · What am I trying to finish?</div>
                        {badge_html}
                    </div>
                    <div style="font-size:1.05rem;font-weight:700;color:#F8FAFC;margin:6px 0 4px;">
                        {html.escape(contract.task_title)}
                    </div>
                    <div class="ds-card-body" style="font-size:0.86rem;">
                        <strong>Desired outcome:</strong> {html.escape(contract.desired_outcome)}<br/>
                        <strong>Definition of done:</strong> {html.escape(contract.definition_of_done)}
                    </div>
                    {missing_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
        with q2_col:
            st.markdown(
                f"""
                <div class="ds-card" style="border-color:{meta['color']}55;">
                    <div class="ds-kpi-label" style="color:{meta['color']};">2 · Why am I stuck?</div>
                    <div style="margin:6px 0;">
                        <span class="ds-badge" style="color:{meta['color']};border-color:{meta['color']}55;">
                            {html.escape(contract.blocker_category)}
                        </span>
                    </div>
                    <div class="ds-card-body" style="font-size:0.85rem;">
                        {html.escape(blocker_reason or meta['short_tactic'])}<br/>
                        <strong>Intervention:</strong> {html.escape(intervention)}
                    </div>
                    <div class="ds-first-action" style="margin:8px 0 0 0;">
                        <div class="ds-first-action-label">Smallest First Action (&lt; 3 min)</div>
                        <div class="ds-first-action-text" style="font-size:0.90rem;">
                            {html.escape(contract.first_action or 'Open the first step below and start for 2 minutes.')}
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            listen_control_fn(
                f"ov_next_{contract.contract_id}",
                "🔊 Listen to Next Action",
                f"Task: {contract.task_title}. Likely blocker: {contract.blocker_category}. "
                f"Next action: {contract.first_action or intervention}",
                filename_stem=f"donesprint-next-{contract.contract_id}",
            )

        # Q3 & Q4: What is DoneSprint doing? + What needs my approval?
        st.markdown(
            '<div class="ds-card-title" style="margin-top:10px;">3 &amp; 4 · Execution Plan &amp; Approvals</div>',
            unsafe_allow_html=True,
        )
        ac_gate = wf.validate_navigation("action_center", task=active_task)
        exec_gate = wf.validate_navigation("execution", task=active_task)
        sprint_gate = wf.validate_navigation("focus_sprint", task=active_task)
        route_info = orchestrator.evaluate_task_route(
            contract.original_instruction,
            suggested_tool=(st.session_state.get("last_analysis") or {}).get("suggested_action_tool"),
            extra_context=contract.source_reference or "",
        )
        if not ac_gate.allowed:
            st.warning(f"🔒 {ac_gate.reason}")
            if st.button("Review & Confirm Task Analysis (Stage 2) →", type="primary", key="ov_go_stage2_btn"):
                navigate_to("task_analysis")
                st.rerun()
        elif plan is None:
            r_label, _r_fg, _r_bg = friendly_route_label(route_info.category)
            if route_info.category == "UNAVAILABLE_CAPABILITY":
                st.warning(f"**{r_label}** — {route_info.reason}")
                if route_info.clarification_questions:
                    for q in route_info.clarification_questions:
                        st.markdown(f"- **Quick question:** {q}")
                st.info(f"**Suggested first step:** {route_info.concrete_next_step}")
            else:
                st.info(
                    f"**{r_label}** — {route_info.reason} "
                    "Build your action plan below or continue to the AI Action Center."
                )
            np1, np2 = st.columns(2)
            if route_info.can_generate_plan:
                if np1.button("Build My Action Plan", type="primary", use_container_width=True, key="ov_gen_plan_now"):
                    with st.spinner("Putting together your step-by-step action plan…"):
                        try:
                            new_plan = orchestrator.create_plan(
                                goal=contract.original_instruction,
                                extra_context=contract.source_reference or "",
                            )
                            contract = orchestrator.sync_contract_with_plan(contract, new_plan)
                            wf.attach_plan(new_plan, contract_id=contract.contract_id)
                            st.session_state["agent_plan"] = new_plan.model_dump()
                            st.session_state["active_contract"] = contract.model_dump()
                            st.rerun()
                        except (OrchestrationError, SarvamServiceError) as exc:
                            st.error(sanitize_error_for_user(exc, context="planning"))
            else:
                np1.button(
                    "Action Plan Unavailable (Clarify Task First)",
                    disabled=True,
                    use_container_width=True,
                    key="ov_gen_plan_disabled",
                )
            if np2.button(
                "Start 15-Min Focus Sprint →" if sprint_gate.allowed else "🔒 Start Focus Sprint (Finish Execution First)",
                disabled=not sprint_gate.allowed,
                help=None if sprint_gate.allowed else sprint_gate.reason,
                use_container_width=True,
                key="ov_contract_to_sprint",
            ):
                st.session_state["sprint_prefill_task"] = contract.original_instruction
                st.session_state["sprint_prefill_blocker"] = contract.blocker_category
                st.session_state["sprint_prefill_hint"] = contract.first_action
                navigate_to("focus_sprint")
                st.rerun()
        else:
            r_label, _r_fg, _r_bg = friendly_route_label(route_info.category)
            st.caption(f"{r_label} — {route_info.reason}")
            step_title_by_id = {s.step_id: s.title for s in plan.steps}
            for idx, step in enumerate(plan.steps, 1):
                deps_friendly = ", ".join(step_title_by_id.get(d, "earlier step") for d in step.depends_on)
                tool_friendly = friendly_tool_title(step.tool_name)
                approval_txt = "Requires your approval" if step.requires_approval else "Runs automatically"
                dep_html = f" · After: {html.escape(deps_friendly)}" if deps_friendly else ""
                st.markdown(
                    f"""
                    <div class="ds-card" style="padding:12px 15px;margin-bottom:6px;">
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
                            <div style="font-weight:700;color:#F1F5F9;font-size:0.92rem;">
                                Step {idx} · {html.escape(step.title)}
                            </div>
                            <div>{status_badge_fn(step.status)}</div>
                        </div>
                        <div class="ds-muted" style="font-size:0.79rem;margin-top:4px;">
                            {html.escape(tool_friendly)} · {approval_txt}{dep_html}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if step.status == "proposed":
                    pc1, pc2, pc3 = st.columns([1.2, 1.0, 1.0])
                    if pc1.button(f"Preview Draft · Step {idx}", key=f"ov_prev_{step.step_id}", use_container_width=True):
                        with st.spinner("Drafting a preview for you to review…"):
                            try:
                                prop = orchestrator.stage_step_preview(plan, step.step_id)
                                st.session_state["staged_step_preview"] = {
                                    "plan_id": plan.plan_id,
                                    "step_id": step.step_id,
                                    "proposal": prop.model_dump(),
                                }
                                st.rerun()
                            except (OrchestrationError, SarvamServiceError) as exc:
                                st.error(sanitize_error_for_user(exc, context="preview"))
                    if pc2.button("Approve", key=f"ov_app_{step.step_id}", use_container_width=True):
                        plan = orchestrator.approve_step(plan, step.step_id)
                        contract = orchestrator.sync_contract_with_plan(contract, plan)
                        wf.sync_plan_state(plan, contract_id=contract.contract_id)
                        st.session_state["agent_plan"] = plan.model_dump()
                        st.session_state["active_contract"] = contract.model_dump()
                        st.rerun()
                    if pc3.button("Decline", key=f"ov_rej_{step.step_id}", use_container_width=True):
                        plan = orchestrator.reject_step(plan, step.step_id)
                        contract = orchestrator.sync_contract_with_plan(contract, plan)
                        wf.sync_plan_state(plan, contract_id=contract.contract_id)
                        st.session_state["agent_plan"] = plan.model_dump()
                        st.session_state["active_contract"] = contract.model_dump()
                        st.rerun()
                elif step.status in ("failed", "skipped"):
                    if st.button(f"↻ Try Step {idx} Again", key=f"ov_ret_{step.step_id}"):
                        plan = orchestrator.retry_step(plan, step.step_id)
                        contract = orchestrator.sync_contract_with_plan(contract, plan)
                        wf.sync_plan_state(plan, contract_id=contract.contract_id)
                        st.session_state["agent_plan"] = plan.model_dump()
                        st.session_state["active_contract"] = contract.model_dump()
                        st.rerun()

            # Content-level staged preview approval gate!
            staged = st.session_state.get("staged_step_preview")
            if isinstance(staged, dict) and staged.get("plan_id") == plan.plan_id:
                s_prop = ActionProposal.model_validate(staged["proposal"])
                s_sid = staged["step_id"]
                s_title = friendly_deliverable_title(s_prop.filename, tool_name=s_prop.tool_name)
                st.markdown(
                    f"""
                    <div class="ds-card" style="border-color:rgba(245,158,11,0.50);">
                        <div class="ds-kpi-label" style="color:#FCD34D;">
                            Review Draft Before Saving · {html.escape(s_title)}
                        </div>
                        <div class="ds-muted" style="font-size:0.83rem;margin-top:4px;">{html.escape(s_prop.explanation)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                edited_md = st.text_area(
                    "Review or edit your document before saving",
                    value=s_prop.content_markdown,
                    height=240,
                    key=f"ov_stage_md_{s_sid}",
                )
                chk_ok = st.checkbox(
                    "I approve saving this document to my workspace.",
                    key=f"ov_stage_chk_{s_sid}",
                )
                sb1, sb2 = st.columns([1.4, 1.0])
                if sb1.button(
                    "Approve & Save Document",
                    type="primary",
                    disabled=not chk_ok,
                    use_container_width=True,
                    key=f"ov_stage_save_{s_sid}",
                ):
                    try:
                        plan = orchestrator.approve_staged_output(
                            plan,
                            s_sid,
                            s_prop,
                            user_approved=True,
                            edited_markdown=edited_md,
                        )
                        contract = orchestrator.sync_contract_with_plan(contract, plan)
                        wf.sync_plan_state(plan, contract_id=contract.contract_id)
                        st.session_state["agent_plan"] = plan.model_dump()
                        st.session_state["active_contract"] = contract.model_dump()
                        st.session_state["staged_step_preview"] = None
                        st.rerun()
                    except OrchestrationError as exc:
                        st.error(sanitize_error_for_user(exc, context="saving"))
                if sb2.button("Discard Draft", use_container_width=True, key=f"ov_stage_disc_{s_sid}"):
                    st.session_state["staged_step_preview"] = None
                    st.rerun()

            has_proposed = any(s.status == "proposed" for s in plan.steps)
            has_approved = any(s.status == "approved" for s in plan.steps)
            eb1, eb2, eb3 = st.columns(3)
            if has_proposed and eb1.button("Approve All Steps", use_container_width=True, key="ov_app_all"):
                plan = orchestrator.approve_all_proposed(plan)
                contract = orchestrator.sync_contract_with_plan(contract, plan)
                wf.sync_plan_state(plan, contract_id=contract.contract_id)
                st.session_state["agent_plan"] = plan.model_dump()
                st.session_state["active_contract"] = contract.model_dump()
                st.rerun()
            if has_approved and eb2.button(
                "▶ Run Approved Steps" if exec_gate.allowed else "🔒 Decide All Approvals First",
                type="primary",
                disabled=not exec_gate.allowed,
                help=None if exec_gate.allowed else exec_gate.reason,
                use_container_width=True,
                key="ov_exec_plan",
            ):
                with st.spinner("Working on your approved steps and checking the results…"):
                    plan = orchestrator.execute_approved_steps(plan)
                    contract = orchestrator.sync_contract_with_plan(contract, plan)
                    wf.sync_plan_state(plan, contract_id=contract.contract_id)
                    st.session_state["agent_plan"] = plan.model_dump()
                    st.session_state["active_contract"] = contract.model_dump()
                st.rerun()
            if (has_proposed or has_approved) and eb3.button("Cancel Remaining", use_container_width=True, key="ov_cancel_plan"):
                plan = orchestrator.cancel_plan(plan)
                contract = orchestrator.sync_contract_with_plan(contract, plan)
                wf.sync_plan_state(plan, contract_id=contract.contract_id)
                st.session_state["agent_plan"] = plan.model_dump()
                st.session_state["active_contract"] = contract.model_dump()
                st.rerun()

        # Q5: What has actually been completed? (Artifacts + Verification + User Checklist Executor)
        st.markdown(
            '<div class="ds-card-title" style="margin-top:14px;">5 · What has actually been completed?</div>',
            unsafe_allow_html=True,
        )
        c_left, c_right = st.columns([1.05, 1.0], gap="large")

        with c_left:
            st.markdown(
                f"<div class='ds-muted' style='margin-bottom:8px;'>{html.escape(contract.final_outcome)}</div>",
                unsafe_allow_html=True,
            )
            if contract.generated_artifacts:
                st.markdown("**Ready to Download**")
                for idx, art in enumerate(contract.generated_artifacts):
                    render_artifact_downloads(
                        art.get("path"),
                        filename=art.get("filename"),
                        key_prefix=f"ov_art_{contract.contract_id}_{idx}",
                        show_preview=True,
                        display_title=friendly_deliverable_title(
                            art.get("filename"),
                            tool_name=art.get("tool_name"),
                            fallback=str(art.get("title") or ""),
                        ),
                        description=friendly_tool_description(art.get("tool_name")),
                        tool_name=art.get("tool_name"),
                    )
            else:
                st.caption("No prepared files yet. Approve and run a step above to generate your materials.")

            if contract.verification_checks:
                passed_n = sum(1 for c in contract.verification_checks if c.get("passed"))
                total_n = len(contract.verification_checks)
                if passed_n == total_n:
                    st.success(f"All {total_n} quality checks passed.")
                else:
                    st.warning(f"{passed_n} of {total_n} quality checks passed — please review incomplete items.")
                if is_developer_mode() and st.toggle(
                    f"Technical check details ({passed_n}/{total_n})",
                    key="ov_ver_tog",
                ):
                    for chk in contract.verification_checks:
                        mark = "✅" if chk.get("passed") else "❌"
                        st.caption(f"{mark} `{chk.get('action_id')}` · `{chk.get('name')}` — {chk.get('detail')}")

            adv = contract.advisory_outcome_classification
            if adv:
                out_lbl = friendly_status_label(str(adv.get("outcome_class") or ""))
                follow_txt = "Follow-up suggested" if adv.get("follow_up_needed") else "Looks complete"
                st.caption(f"Completion check: {out_lbl} · {follow_txt}")
            elif st.button("Check Completion Readiness", key=f"ov_prism_out_{contract.contract_id}"):
                with st.spinner("Reviewing completion progress…"):
                    try:
                        contract = orchestrator.classify_contract_outcome(contract)
                        st.session_state["active_contract"] = contract.model_dump()
                        st.rerun()
                    except (DecisionValidationError, SarvamServiceError) as exc:
                        st.error(sanitize_error_for_user(exc, context="completion check"))

        with c_right:
            prog = checklist_exec.get_progress(contract)
            st.markdown(f"**Action Checklist ({prog.completed}/{prog.total} done · {prog.percent}%)**")
            st.progress(prog.percent / 100.0)
            user_items = [i for i in contract.checklist_items if i.actor_type == "user"]
            if not user_items:
                st.caption("No manual steps needed for this task right now.")
            else:
                title_by_item = {i.item_id: i.title for i in contract.checklist_items}
                for uitem in user_items:
                    deps_wait = [title_by_item.get(d, "an earlier step") for d in prog.unfinished_dependencies.get(uitem.item_id, [])]
                    icon = "✅" if uitem.status == "completed" else ("⛔" if uitem.status == "blocked" else "◻️")
                    st.markdown(f"{icon} **{uitem.title}**" + (f" *(waiting on {', '.join(deps_wait)})*" if deps_wait else ""))
                    if uitem.evidence:
                        st.caption(f"Note: {uitem.evidence}")
                    if uitem.status != "completed":
                        ev_txt = st.text_input(
                            "Progress note",
                            value=uitem.evidence,
                            placeholder="Add a quick note on what you completed or what blocked you",
                            key=f"ov_ev_{contract.contract_id}_{uitem.item_id}",
                            label_visibility="collapsed",
                        )
                        ub1, ub2 = st.columns(2)
                        if ub1.button("Mark Done", key=f"ov_udone_{contract.contract_id}_{uitem.item_id}", use_container_width=True):
                            try:
                                contract = checklist_exec.mark_complete(contract, uitem.item_id, evidence=ev_txt)
                                st.session_state["active_contract"] = contract.model_dump()
                                st.rerun()
                            except WorkspaceToolError as exc:
                                st.error(sanitize_error_for_user(exc, context="checklist"))
                        if ub2.button("Mark Blocked", key=f"ov_ublk_{contract.contract_id}_{uitem.item_id}", use_container_width=True):
                            try:
                                contract = checklist_exec.mark_blocked(
                                    contract, uitem.item_id, reason=ev_txt or "Blocked — needs clarification"
                                )
                                st.session_state["active_contract"] = contract.model_dump()
                                st.rerun()
                            except WorkspaceToolError as exc:
                                st.error(sanitize_error_for_user(exc, context="checklist"))

    # ── Compact Real Progress Footer (Sprints + Quick Navigation) ──
    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
    stats = history.get_statistics()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        focus_display = f"{stats['total_focus_min']:.0f} min" if stats["total_focus_min"] >= 1 else f"{stats['total_focus_sec']} sec"
        kpi_card_fn("Total Focus Time", focus_display, f"Avg {stats['avg_focus_min']:.1f} min / sprint", "#A5B4FC")
    with c2:
        kpi_card_fn("Completed Sprints", str(stats["completed_sprints"]), f"{stats['partial_sprints']} partial · {stats['interrupted_sprints']} paused early", "#6EE7B7")
    with c3:
        kpi_card_fn("Completion Rate", f"{stats['completion_rate']:.0f}%", f"{stats['completed_steps']}/{stats['total_steps']} steps finished", "#F8FAFC")
    with c4:
        kpi_card_fn("Saved Tasks", str(len(saved_contracts)), "Tracked in workspace", "#FCD34D")

    ac_foot_gate = wf.validate_navigation("action_center", task=active_task)
    sp_foot_gate = wf.validate_navigation("focus_sprint", task=active_task)
    hs_foot_gate = wf.validate_navigation("history", task=active_task)
    nav1, nav2, nav3, nav4 = st.columns(4)
    if nav1.button(
        "6. Focus Sprint →" if sp_foot_gate.allowed else "🔒 6. Focus Sprint",
        disabled=not sp_foot_gate.allowed,
        help=None if sp_foot_gate.allowed else sp_foot_gate.reason,
        use_container_width=True,
        key="ov_foot_sprint",
    ):
        navigate_to("focus_sprint")
        st.rerun()
    if nav2.button(
        "3. AI Action Center →" if ac_foot_gate.allowed else "🔒 3. AI Action Center",
        disabled=not ac_foot_gate.allowed,
        help=None if ac_foot_gate.allowed else ac_foot_gate.reason,
        use_container_width=True,
        key="ov_foot_actions",
    ):
        navigate_to("action_center")
        st.rerun()
    if nav3.button(
        "7. History →" if hs_foot_gate.allowed else "🔒 7. History",
        disabled=not hs_foot_gate.allowed,
        help=None if hs_foot_gate.allowed else hs_foot_gate.reason,
        use_container_width=True,
        key="ov_foot_history",
    ):
        navigate_to("history")
        st.rerun()
    if nav4.button("Productivity Insights →", use_container_width=True, key="ov_foot_insights"):
        navigate_to("Productivity Insights")
        st.rerun()

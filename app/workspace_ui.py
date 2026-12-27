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

CONTRACT_STATUS_STYLE: dict[str, tuple[str, str, str]] = {
    "planned": ("PLANNED", "#94A3B8", "rgba(148,163,184,0.14)"),
    "ready_for_approval": ("READY FOR APPROVAL", "#FCD34D", "rgba(245,158,11,0.16)"),
    "approved": ("APPROVED", "#A5B4FC", "rgba(99,102,241,0.18)"),
    "executing": ("EXECUTING", "#38BDF8", "rgba(56,189,248,0.16)"),
    "partially_completed": ("PARTIALLY COMPLETED", "#FBBF24", "rgba(245,158,11,0.16)"),
    "verified_completed": ("VERIFIED COMPLETED", "#6EE7B7", "rgba(16,185,129,0.18)"),
    "failed": ("FAILED", "#FDA4AF", "rgba(244,63,94,0.16)"),
    "requires_user_action": ("REQUIRES YOUR ACTION", "#C4B5FD", "rgba(139,92,246,0.18)"),
}

WORKSPACE_EXAMPLES: list[str] = [
    "I have an interview tomorrow, but I haven't started preparing.",
    "Refine my resume into a coherent career narrative.",
    "Create a time-blocked schedule for my college project deadline.",
    "Build a README and action checklist for my portfolio app.",
]


def _contract_badge_html(status: str) -> str:
    label, color, bg = CONTRACT_STATUS_STYLE.get(status, (status.upper(), "#94A3B8", "rgba(148,163,184,0.14)"))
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
) -> None:
    """Render user-scoped file preview and download buttons with Supabase Storage fallback."""
    if not saved_path and not filename:
        return

    from database.supabase_backend import SupabaseBackendError
    from services.action_engine import ActionEngineService

    engine = ActionEngineService()
    try:
        md_loaded = engine.read_user_artifact_bytes(filename=filename, saved_path=saved_path)
    except PermissionError:
        st.warning("Sign in to download generated deliverables.")
        return
    except SupabaseBackendError as exc:
        fallback_label = filename or (Path(saved_path).name if saved_path else "deliverable.md")
        st.caption(f"⚠️ Could not fetch `{fallback_label}` from storage: {exc}")
        return

    if md_loaded is None:
        fallback_label = filename or (Path(saved_path).name if saved_path else "deliverable.md")
        st.caption(f"⚠️ Deliverable unavailable or belongs to another account: `{fallback_label}`")
        return

    md_bytes, dl_name = md_loaded
    md_text = md_bytes.decode("utf-8", errors="replace")

    ics_bytes: Optional[bytes] = None
    ics_name = Path(dl_name).with_suffix(".ics").name
    if Path(dl_name).suffix.lower() != ".ics":
        try:
            ics_loaded = engine.read_user_artifact_bytes(filename=ics_name)
            if ics_loaded is not None:
                ics_bytes, ics_name = ics_loaded
        except (PermissionError, SupabaseBackendError, OSError):
            ics_bytes = None

    if show_preview:
        if st.toggle(f"Preview `{dl_name}`", value=False, key=f"{key_prefix}_pv_tog"):
            st.markdown(md_text)

    if ics_bytes is not None:
        c1, c2 = st.columns(2)
        c1.download_button(
            f"⬇ Download {dl_name}",
            data=md_bytes,
            file_name=dl_name,
            mime="text/markdown",
            use_container_width=True,
            key=f"{key_prefix}_dl_md",
        )
        c2.download_button(
            f"📅 Download {ics_name}",
            data=ics_bytes,
            file_name=ics_name,
            mime="text/calendar",
            use_container_width=True,
            key=f"{key_prefix}_dl_ics",
        )
    else:
        st.download_button(
            f"⬇ Download {dl_name}",
            data=md_bytes,
            file_name=dl_name,
            mime="text/markdown",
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
    detail = history.get_agent_plan_detail(contract.linked_plan_id)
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


def _render_workflow_stepper(wf: WorkflowManager) -> None:
    """Display sequential workflow stage badges cleanly across the workspace top."""
    infos = wf.get_stage_statuses()
    active_task = wf.get_active_task(reconcile=False)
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

    _render_workflow_stepper(wf)
    missing_key_banner_fn()

    # Resume incomplete/saved workflow tasks or start a fresh task cleanly
    saved_wf_tasks = wf.list_tasks(include_completed=True)
    active_task = wf.get_active_task(reconcile=True)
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
                st.error(str(exc))
        if wc3.button("＋ New Task", key="wf_new_task_btn", use_container_width=True):
            wf.start_new_task()
            for k in (
                "ov_task_input_draft",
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
            ):
                st.session_state[k] = "" if k.endswith(("draft", "reference")) else None
            st.rerun()

    # Source doc indicator with explicit clear button (fixes stale banner issue)
    if st.session_state.get("doc_source_reference"):
        sc1, sc2 = st.columns([4, 1])
        sc1.info(f"Attached document: `{st.session_state['doc_source_reference']}`")
        if sc2.button("Clear doc", key="ov_clear_doc_ref", use_container_width=True):
            st.session_state["doc_source_reference"] = ""
            st.rerun()

    # ── Top Intake Panel (Text + Example Chips + Voice/Doc toggles) ──
    default_task = st.session_state.get("ov_task_input_draft") or st.session_state.get("task_input_draft", "")
    task_input = st.text_area(
        "Describe the unfinished task",
        value=default_task,
        placeholder="e.g., I have an interview tomorrow, but I haven't started preparing.",
        height=76,
        key="ov_workspace_task_input",
        label_visibility="collapsed",
    )

    ex_cols = st.columns(len(WORKSPACE_EXAMPLES))
    for idx, ex in enumerate(WORKSPACE_EXAMPLES):
        short_lbl = ex if len(ex) <= 34 else ex[:33] + "…"
        if ex_cols[idx].button(short_lbl, key=f"ov_ex_{idx}", use_container_width=True, help=ex):
            st.session_state["ov_task_input_draft"] = ex
            st.session_state["task_input_draft"] = ex
            st.rerun()

    sprint_nav = wf.validate_navigation("focus_sprint")
    in_c1, in_c2, in_c3, in_c4 = st.columns([1.6, 0.95, 0.95, 1.0])
    run_workspace = in_c1.button(
        "Submit Task & Continue to Analysis →",
        type="primary",
        use_container_width=True,
        key="ov_run_contract_btn",
    )
    show_voice = in_c2.toggle("🎙 Voice", value=False, key="ov_show_voice_tog")
    show_doc = in_c3.toggle("📄 Document", value=False, key="ov_show_doc_tog")
    quick_sprint = in_c4.button(
        "⏱ 15m Sprint" if sprint_nav.allowed else "🔒 15m Sprint",
        disabled=not sprint_nav.allowed,
        help=None if sprint_nav.allowed else sprint_nav.reason,
        use_container_width=True,
        key="ov_quick_sprint_btn",
    )

    if show_voice:
        voice_panel_fn()
    if show_doc:
        document_panel_fn()

    if quick_sprint:
        navigate_to("focus_sprint")
        st.rerun()

    if run_workspace:
        cleaned = task_input.strip()
        if len(cleaned) < 5:
            st.warning("Please submit your task first (at least a few words).")
        else:
            st.session_state["ov_task_input_draft"] = cleaned
            st.session_state["task_input_draft"] = cleaned
            src_ref = st.session_state.get("doc_source_reference", "")
            intake_src = "document" if src_ref else ("example" if cleaned in WORKSPACE_EXAMPLES else "text")
            with st.spinner("Saving task & analyzing blocker (confirmation required next)…"):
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
                    # Persist contract link inside task state cleanly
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
                    st.error(str(exc))

    # ── Contract Switcher (resume any persisted Task Outcome Contract) ──
    saved_contracts = history.list_task_contracts(limit=10)
    contract = _load_or_sync_active_contract(history)

    if saved_contracts and contract is not None:
        opts = [c["contract_id"] for c in saved_contracts]
        labels = {
            c["contract_id"]: (
                f"{c['contract_id']} · {c['task_title'][:48]} · "
                f"{c['execution_status'].replace('_', ' ').upper()} "
                f"({c.get('completed_items', 0)}/{c.get('total_items', 0)})"
            )
            for c in saved_contracts
        }
        cur_idx = opts.index(contract.contract_id) if (contract and contract.contract_id in opts) else 0
        rc1, rc2 = st.columns([3.4, 0.8])
        picked_id = rc1.selectbox(
            "Active execution contract",
            options=opts,
            index=cur_idx,
            format_func=lambda k: labels[k],
            key="ov_contract_picker",
            label_visibility="collapsed",
        )
        if rc2.button("Load", key="ov_load_contract_btn", use_container_width=True):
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
        ac_gate = wf.validate_navigation("action_center")
        exec_gate = wf.validate_navigation("execution")
        sprint_gate = wf.validate_navigation("focus_sprint")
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
            if route_info.category == "UNAVAILABLE_CAPABILITY":
                st.warning(f"**Route: {route_info.category}** — {route_info.reason}")
                if route_info.clarification_questions:
                    for q in route_info.clarification_questions:
                        st.markdown(f"- **Clarify:** {q}")
                st.info(f"**Concrete next step:** {route_info.concrete_next_step}")
            else:
                st.info(
                    f"**Route: {route_info.category}** — {route_info.reason} "
                    "Generate your execution plan below or open AI Action Center."
                )
            np1, np2 = st.columns(2)
            if route_info.can_generate_plan:
                if np1.button("Generate Multi-Step Agent Plan", type="primary", use_container_width=True, key="ov_gen_plan_now"):
                    with st.spinner("Matching registered tools & building execution plan…"):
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
                            st.error(str(exc))
            else:
                np1.button(
                    "Agent Plan Unavailable (Clarify Task First)",
                    disabled=True,
                    use_container_width=True,
                    key="ov_gen_plan_disabled",
                )
            if np2.button(
                "Launch 15-Min Focus Sprint →" if sprint_gate.allowed else "🔒 Launch Focus Sprint (Finish Execution First)",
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
            st.caption(
                f"Execution route: {route_info.category} — {route_info.reason}"
            )
            for step in plan.steps:
                deps_txt = ", ".join(step.depends_on) if step.depends_on else "None"
                st.markdown(
                    f"""
                    <div class="ds-card" style="padding:12px 15px;margin-bottom:6px;">
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
                            <div style="font-weight:700;color:#F1F5F9;font-size:0.92rem;">
                                {html.escape(step.step_id)} · {html.escape(step.title)}
                            </div>
                            <div>{status_badge_fn(step.status)}</div>
                        </div>
                        <div class="ds-muted" style="font-size:0.79rem;margin-top:4px;">
                            Actor: <strong>agent</strong> · Tool: <code>{html.escape(step.tool_name)}</code> ·
                            Depends on: <code>{html.escape(deps_txt)}</code> ·
                            Approval: <strong>{'required' if step.requires_approval else 'none'}</strong>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if step.status == "proposed":
                    pc1, pc2, pc3 = st.columns([1.2, 1.0, 1.0])
                    if pc1.button(f"Draft Preview ({step.step_id})", key=f"ov_prev_{step.step_id}", use_container_width=True):
                        with st.spinner("Drafting exact output for review (not saved yet)…"):
                            try:
                                prop = orchestrator.stage_step_preview(plan, step.step_id)
                                st.session_state["staged_step_preview"] = {
                                    "plan_id": plan.plan_id,
                                    "step_id": step.step_id,
                                    "proposal": prop.model_dump(),
                                }
                                st.rerun()
                            except (OrchestrationError, SarvamServiceError) as exc:
                                st.error(str(exc))
                    if pc2.button(f"Approve {step.step_id}", key=f"ov_app_{step.step_id}", use_container_width=True):
                        plan = orchestrator.approve_step(plan, step.step_id)
                        contract = orchestrator.sync_contract_with_plan(contract, plan)
                        wf.sync_plan_state(plan, contract_id=contract.contract_id)
                        st.session_state["agent_plan"] = plan.model_dump()
                        st.session_state["active_contract"] = contract.model_dump()
                        st.rerun()
                    if pc3.button(f"Reject {step.step_id}", key=f"ov_rej_{step.step_id}", use_container_width=True):
                        plan = orchestrator.reject_step(plan, step.step_id)
                        contract = orchestrator.sync_contract_with_plan(contract, plan)
                        wf.sync_plan_state(plan, contract_id=contract.contract_id)
                        st.session_state["agent_plan"] = plan.model_dump()
                        st.session_state["active_contract"] = contract.model_dump()
                        st.rerun()
                elif step.status in ("failed", "skipped"):
                    if st.button(f"↻ Retry {step.step_id}", key=f"ov_ret_{step.step_id}"):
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
                st.markdown(
                    f"""
                    <div class="ds-card" style="border-color:rgba(245,158,11,0.50);">
                        <div class="ds-kpi-label" style="color:#FCD34D;">
                            Content Review Required Before Saving · {html.escape(s_sid)} → {html.escape(s_prop.filename)}
                        </div>
                        <div class="ds-muted" style="font-size:0.83rem;margin-top:4px;">{html.escape(s_prop.explanation)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                edited_md = st.text_area(
                    "Review or edit deliverable before saving",
                    value=s_prop.content_markdown,
                    height=240,
                    key=f"ov_stage_md_{s_sid}",
                )
                chk_ok = st.checkbox(
                    "I approve saving and verifying this deliverable locally.",
                    key=f"ov_stage_chk_{s_sid}",
                )
                sb1, sb2 = st.columns([1.4, 1.0])
                if sb1.button(
                    "Approve & Save Output",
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
                        st.error(str(exc))
                if sb2.button("Discard Preview", use_container_width=True, key=f"ov_stage_disc_{s_sid}"):
                    st.session_state["staged_step_preview"] = None
                    st.rerun()

            has_proposed = any(s.status == "proposed" for s in plan.steps)
            has_approved = any(s.status == "approved" for s in plan.steps)
            eb1, eb2, eb3 = st.columns(3)
            if has_proposed and eb1.button("Approve All Proposed", use_container_width=True, key="ov_app_all"):
                plan = orchestrator.approve_all_proposed(plan)
                contract = orchestrator.sync_contract_with_plan(contract, plan)
                wf.sync_plan_state(plan, contract_id=contract.contract_id)
                st.session_state["agent_plan"] = plan.model_dump()
                st.session_state["active_contract"] = contract.model_dump()
                st.rerun()
            if has_approved and eb2.button(
                "▶ Execute & Verify Approved" if exec_gate.allowed else "🔒 Decide All Approvals First",
                type="primary",
                disabled=not exec_gate.allowed,
                help=None if exec_gate.allowed else exec_gate.reason,
                use_container_width=True,
                key="ov_exec_plan",
            ):
                with st.spinner("Executing approved steps and running real verifiers…"):
                    plan = orchestrator.execute_approved_steps(plan)
                    contract = orchestrator.sync_contract_with_plan(contract, plan)
                    wf.sync_plan_state(plan, contract_id=contract.contract_id)
                    st.session_state["agent_plan"] = plan.model_dump()
                    st.session_state["active_contract"] = contract.model_dump()
                st.rerun()
            if (has_proposed or has_approved) and eb3.button("Cancel Pending", use_container_width=True, key="ov_cancel_plan"):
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
                st.markdown("**Verified Deliverables (ready to download)**")
                for idx, art in enumerate(contract.generated_artifacts):
                    st.caption(f"✅ `{art.get('filename')}` — {art.get('title')} ({art.get('tool_name')})")
                    render_artifact_downloads(
                        art.get("path"),
                        filename=art.get("filename"),
                        key_prefix=f"ov_art_{contract.contract_id}_{idx}",
                        show_preview=True,
                    )
            else:
                st.caption("No verified files generated yet. Approve and run a step above to produce real artifacts.")

            if contract.verification_checks:
                passed_n = sum(1 for c in contract.verification_checks if c.get("passed"))
                total_n = len(contract.verification_checks)
                if st.toggle(f"Inspect verification evidence ({passed_n}/{total_n} checks passed)", key="ov_ver_tog"):
                    for chk in contract.verification_checks:
                        mark = "✅" if chk.get("passed") else "❌"
                        st.caption(f"{mark} `{chk.get('action_id')}` · `{chk.get('name')}` — {chk.get('detail')}")

            adv = contract.advisory_outcome_classification
            if adv:
                st.caption(
                    f"⚡ Prism advisory: `{adv.get('outcome_class')}` "
                    f"({int(round(float(adv.get('outcome_prob') or 0)*100))}%) · "
                    f"Follow-up recommended: {'Yes' if adv.get('follow_up_needed') else 'No'} (advisory only)"
                )
            elif st.button("⚡ Run Advisory Outcome Check (Prism)", key=f"ov_prism_out_{contract.contract_id}"):
                with st.spinner("Running advisory outcome classification…"):
                    try:
                        contract = orchestrator.classify_contract_outcome(contract)
                        st.session_state["active_contract"] = contract.model_dump()
                        st.rerun()
                    except (DecisionValidationError, SarvamServiceError) as exc:
                        st.error(str(exc))

        with c_right:
            prog = checklist_exec.get_progress(contract)
            st.markdown(f"**Action Checklist ({prog.completed}/{prog.total} done · {prog.percent}%)**")
            st.progress(prog.percent / 100.0)
            user_items = [i for i in contract.checklist_items if i.actor_type == "user"]
            if not user_items:
                st.caption("No user-only steps required for this contract.")
            else:
                for uitem in user_items:
                    deps_wait = prog.unfinished_dependencies.get(uitem.item_id, [])
                    icon = "✅" if uitem.status == "completed" else ("⛔" if uitem.status == "blocked" else "◻️")
                    st.markdown(f"{icon} **{uitem.title}**" + (f" *(waiting on {', '.join(deps_wait)})*" if deps_wait else ""))
                    if uitem.evidence:
                        st.caption(f"Evidence: {uitem.evidence}")
                    if uitem.status != "completed":
                        ev_txt = st.text_input(
                            "Evidence / note",
                            value=uitem.evidence,
                            placeholder="What proves this step is done or what blocked it?",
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
                                st.error(str(exc))
                        if ub2.button("Mark Blocked", key=f"ov_ublk_{contract.contract_id}_{uitem.item_id}", use_container_width=True):
                            try:
                                contract = checklist_exec.mark_blocked(
                                    contract, uitem.item_id, reason=ev_txt or "Blocked — needs clarification"
                                )
                                st.session_state["active_contract"] = contract.model_dump()
                                st.rerun()
                            except WorkspaceToolError as exc:
                                st.error(str(exc))

    # ── Compact Real Progress Footer (Sprints + Quick Navigation) ──
    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
    stats = history.get_statistics()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        focus_display = f"{stats['total_focus_min']:.0f} min" if stats["total_focus_min"] >= 1 else f"{stats['total_focus_sec']} sec"
        kpi_card_fn("Total Focus Time", focus_display, f"Avg {stats['avg_focus_min']:.1f} min / sprint", "#A5B4FC")
    with c2:
        kpi_card_fn("Completed Sprints", str(stats["completed_sprints"]), f"{stats['partial_sprints']} partial · {stats['interrupted_sprints']} interrupted", "#6EE7B7")
    with c3:
        kpi_card_fn("Completion Rate", f"{stats['completion_rate']:.0f}%", f"{stats['completed_steps']}/{stats['total_steps']} steps finished", "#F8FAFC")
    with c4:
        kpi_card_fn("Execution Contracts", str(len(saved_contracts)), "Persisted outcome contracts", "#FCD34D")

    ac_foot_gate = wf.validate_navigation("action_center")
    sp_foot_gate = wf.validate_navigation("focus_sprint")
    hs_foot_gate = wf.validate_navigation("history")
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

"""Milestone 24: Comprehensive Performance, Caching, Pooling & Safety Tests."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from database.db import Database, close_sqlite_connections, get_db, reset_db_caches_for_tests
from database.supabase_backend import (
    SupabasePostgRESTBackend,
    close_shared_http_client,
    get_shared_http_client,
)
from services.agent_orchestrator import AgentOrchestratorService, AgentPlan, AgentStep
from services.auth_service import (
    AuthSession,
    clear_active_auth_context,
    set_active_auth_context,
)
from services.history_service import HistoryService
from services.insights_service import InsightsService
from services.sarvam_client import SarvamClientService
from services.tool_registry import VerificationCheck, VerificationResult, get_tool_registry
from services.translation_service import get_preferred_translation_settings
from services.voice_service import get_preferred_voice_settings
from services.workflow_manager import (
    WorkflowManager,
    get_cached_plan_detail,
    workflow_request_scope,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _setup_local_env(tmp_path: Path, monkeypatch, *, user_id: str = "perf_user_a") -> tuple[Path, AuthSession]:
    db_file = tmp_path / "perf.db"
    gen_dir = tmp_path / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DONESPRINT_DB_PATH", str(db_file))
    monkeypatch.setenv("DONESPRINT_GENERATED_DIR", str(gen_dir))
    monkeypatch.setenv("DONESPRINT_ALLOW_LOCAL_DEV", "true")
    monkeypatch.setenv("SARVAM_API_KEY", "test-key-not-real")
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_PUBLISHABLE_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    reset_db_caches_for_tests()
    set_active_auth_context(user_id, None)
    sess = AuthSession(user_id=user_id, email=f"{user_id}@example.com", provider="local_dev")
    return db_file, sess


def _seed_unlocked_task(db: Database, gen_dir: Path, user_id: str) -> str:
    hist = HistoryService(db=db)
    wf = WorkflowManager(db=db)
    user_gen = gen_dir / user_id
    user_gen.mkdir(parents=True, exist_ok=True)
    md_path = user_gen / "prep.md"
    md_path.write_text("# Python Prep\n\n## Topics\n- AsyncIO\n- SQL\n", encoding="utf-8")

    plan = AgentPlan(
        plan_id=f"plan_{user_id}",
        goal="Prepare for Python interview and review SQL",
        summary="Verified 1-step plan.",
        execution_order=["step_1"],
        status="completed",
        created_at="2026-12-27T00:00:00+00:00",
        steps=[
            AgentStep(
                step_id="step_1",
                title="Create interview prep doc",
                tool_name="generate_interview_questions",
                rationale="Structured practice.",
                arguments={"role_or_topic": "Python backend", "experience_level": "mid", "question_count": 5},
                depends_on=[],
                requires_approval=True,
                status="verified",
                filename="prep.md",
                saved_path=str(md_path),
                output_title="Python Prep",
                output_summary="Done",
                verification=VerificationResult(
                    verified=True,
                    summary="Verified file exists.",
                    checks=[VerificationCheck(name="exists", passed=True, detail="OK")],
                ),
            )
        ],
    )
    hist.save_agent_plan(plan)
    wf.submit_task(plan.goal, intake_source="text")
    wf.record_analysis(
        {
            "task_summary": "Python prep summary.",
            "detected_blocker": "Overwhelming task",
            "blocker_explanation": "Lots of topics.",
            "confidence": "High",
            "complexity": "Medium",
            "missing_information": [],
            "recommended_intervention": "Start with 5 questions.",
            "action_steps": ["Write questions"],
            "first_action": "Open prep.md",
            "estimated_time": "30 min",
            "success_criteria": "Prep doc saved.",
        },
        raw_task=plan.goal,
    )
    wf.confirm_analysis()
    wf.attach_plan(plan)
    return plan.plan_id


# 1. Schema init runs once per DB path (and re-inits if file replaced)
def test_schema_init_runs_once_per_db_path(tmp_path: Path, monkeypatch):
    db_file, _ = _setup_local_env(tmp_path, monkeypatch)
    init_calls = 0
    orig_init = Database.init_schema

    def spy_init(self):
        nonlocal init_calls
        init_calls += 1
        return orig_init(self)

    with patch.object(Database, "init_schema", spy_init):
        for _ in range(10):
            d = get_db()
            d.get_setting("missing")
    assert init_calls == 1

    # Replacing the DB file triggers fresh schema init automatically
    close_sqlite_connections()
    db_file.unlink()
    with patch.object(Database, "init_schema", spy_init):
        d2 = get_db()
        d2.set_setting("k", "v")
    assert init_calls == 2


# 2. Warm page navigation does NOT re-run schema init
def test_schema_init_does_not_repeat_during_page_navigation(tmp_path: Path, monkeypatch):
    _, sess = _setup_local_env(tmp_path, monkeypatch)
    db = get_db()
    _seed_unlocked_task(db, tmp_path / "generated", sess.user_id)

    init_calls = 0
    orig_init = Database.init_schema

    def spy_init(self):
        nonlocal init_calls
        init_calls += 1
        return orig_init(self)

    with patch.object(Database, "init_schema", spy_init):
        for page in ("Overview", "Task Analysis", "AI Action Center", "Focus Sprint", "Sprint History", "Productivity Insights", "Settings"):
            at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=20)
            at.session_state["auth_session"] = sess.model_dump()
            at.session_state["auth_user_id"] = sess.user_id
            at.session_state["workflow_hydrated_user"] = sess.user_id
            at.session_state["current_page"] = page
            at.run()
            assert not at.exception, f"{page} raised {at.exception}"
    assert init_calls == 0


# 3. Supabase mode skips SQLite init completely & reuses pooled httpx.Client with NO shared auth headers
def test_supabase_skips_sqlite_init_and_pools_http_safely(tmp_path: Path, monkeypatch):
    unused_db = tmp_path / "nested" / "must_not_exist.db"
    monkeypatch.setenv("DONESPRINT_DB_PATH", str(unused_db))
    monkeypatch.setenv("SUPABASE_URL", "https://example-proj.supabase.co")
    monkeypatch.setenv("SUPABASE_PUBLISHABLE_KEY", "sb_publishable_test")
    close_shared_http_client()
    set_active_auth_context("sb_user_1", "jwt-token-user-1")

    seen_auth_headers: list[str] = []
    client_ids: set[int] = set()
    init_calls = 0
    orig_init = Database.init_schema
    orig_req = httpx.Client.request

    def spy_init(self):
        nonlocal init_calls
        init_calls += 1
        return orig_init(self)

    def spy_req(self, method, url, **kwargs):
        client_ids.add(id(self))
        hdrs = kwargs.get("headers") or {}
        seen_auth_headers.append(hdrs.get("Authorization", ""))
        return httpx.Response(200, json=[], request=httpx.Request(method, str(url)))

    try:
        with patch.object(Database, "init_schema", spy_init), patch.object(httpx.Client, "request", spy_req):
            for _ in range(5):
                db = get_db()
                db.select_rows("sprints", limit=5)
            set_active_auth_context("sb_user_2", "jwt-token-user-2")
            for _ in range(5):
                db = get_db()
                db.select_rows("sprints", limit=5)

        shared = get_shared_http_client()
        assert "authorization" not in {k.lower() for k in shared.headers.keys()}
        assert "apikey" not in {k.lower() for k in shared.headers.keys()}
        assert init_calls == 0
        assert not unused_db.exists()
        assert len(client_ids) == 1
        assert seen_auth_headers[:5] == ["Bearer jwt-token-user-1"] * 5
        assert seen_auth_headers[5:] == ["Bearer jwt-token-user-2"] * 5
    finally:
        clear_active_auth_context()
        close_shared_http_client()


# 4. No duplicate workflow store / plan detail reads during one rerun scope
def test_no_duplicate_workflow_reads_during_one_rerun(tmp_path: Path, monkeypatch):
    _, sess = _setup_local_env(tmp_path, monkeypatch)
    db = get_db()
    _seed_unlocked_task(db, tmp_path / "generated", sess.user_id)

    counts: Counter[str] = Counter()
    orig_get_setting = Database.get_setting
    orig_plan_detail = HistoryService.get_agent_plan_detail

    def spy_setting(self, key, default=None):
        counts[f"setting:{key}"] += 1
        return orig_get_setting(self, key, default)

    def spy_plan(self, plan_id):
        counts["plan_detail"] += 1
        return orig_plan_detail(self, plan_id)

    with (
        patch.object(Database, "get_setting", spy_setting),
        patch.object(HistoryService, "get_agent_plan_detail", spy_plan),
    ):
        with workflow_request_scope():
            wf = WorkflowManager()
            task, infos = wf.get_snapshot(reconcile=True)
            assert task is not None and len(infos) == 7
            wf.validate_navigation("action_center")
            wf.validate_navigation("approval")
            wf.validate_navigation("execution")
            wf.validate_navigation("focus_sprint")
            wf.get_stage_statuses()
            get_cached_plan_detail(db, task.plan_id)

    assert counts["setting:workflow_store_v1"] == 1
    assert counts["plan_detail"] == 1


# 5. Cold import skips eager pandas & plotly loading
def test_cold_import_skips_heavy_chart_libraries():
    code = (
        "import sys, json\n"
        f"sys.path.insert(0, r'{REPO_ROOT}')\n"
        "import app.state, app.navigation, app.ui\n"
        "print(json.dumps({'pandas': 'pandas' in sys.modules, 'plotly_express': 'plotly.express' in sys.modules}))\n"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    loaded = json.loads(out.strip().splitlines()[-1])
    assert loaded["pandas"] is False
    assert loaded["plotly_express"] is False


# 6. User-scoped workflow cache strictly isolates User A vs User B
def test_user_scoped_workflow_cache_isolates_users(tmp_path: Path, monkeypatch):
    _setup_local_env(tmp_path, monkeypatch, user_id="user_alpha")
    db_a = get_db(user_id="user_alpha")
    db_b = get_db(user_id="user_beta")
    wf_a = WorkflowManager(db=db_a)
    wf_b = WorkflowManager(db=db_b)
    wf_a.submit_task("Alpha private secret task description")
    wf_b.submit_task("Beta private task description")

    with workflow_request_scope():
        ta = wf_a.get_active_task(reconcile=True)
        tb = wf_b.get_active_task(reconcile=True)
        assert ta is not None and "Alpha" in ta.task_text
        assert tb is not None and "Beta" in tb.task_text
        assert "Alpha" not in tb.task_text


# 7. Cache invalidates immediately after task/plan mutations
def test_cache_invalidation_after_task_plan_mutations(tmp_path: Path, monkeypatch):
    _setup_local_env(tmp_path, monkeypatch)
    db = get_db()
    gen_dir = tmp_path / "generated"
    plan_id = _seed_unlocked_task(db, gen_dir, "perf_user_a")
    wf = WorkflowManager(db=db)
    hist = HistoryService(db=db)

    with workflow_request_scope():
        assert wf.validate_navigation("focus_sprint").allowed is True
        # Mutating plan deletion invalidates cached plan & task immediately
        assert hist.delete_agent_plan(plan_id) is True
        t_after_del = wf.get_active_task(reconcile=True)
        assert t_after_del is not None and t_after_del.plan_exists is False
        assert wf.validate_navigation("focus_sprint").allowed is False

        # Editing task invalidates analysis immediately
        wf.submit_task("Completely new task after edit", force_new=True)
        assert wf.validate_navigation("action_center").allowed is False


# 8. Sign-out and account switching wipe cached session state & request cache
def test_sign_out_and_account_switch_clear_cached_state(tmp_path: Path, monkeypatch):
    import streamlit as st
    from app.state import set_authenticated_session, sign_out_session

    _setup_local_env(tmp_path, monkeypatch, user_id="user_one")
    fake_state: dict = {}
    monkeypatch.setattr(st, "session_state", fake_state)

    sess1 = AuthSession(user_id="user_one", email="one@example.com", provider="local_dev")
    sess2 = AuthSession(user_id="user_two", email="two@example.com", provider="local_dev")

    with workflow_request_scope() as cache:
        set_authenticated_session(sess1)
        fake_state["task_input_draft"] = "User one draft"
        fake_state["cached_ai_insights"] = {"summary": "private"}
        WorkflowManager(db=get_db(user_id="user_one")).load_store()
        assert len(cache.stores) >= 1

        set_active_auth_context("user_two", None)
        set_authenticated_session(sess2)
        assert fake_state.get("task_input_draft") == ""
        assert fake_state.get("cached_ai_insights") is None
        assert fake_state.get("auth_user_id") == "user_two"
        assert len(cache.stores) == 0 or all(k[0] == "user_two" for k in cache.stores)

        sign_out_session()
        assert fake_state.get("auth_user_id") is None
        assert len(cache.stores) == 0


# 9. AI calls do NOT fire during ordinary page loads or reruns
def test_ai_calls_do_not_repeat_on_ordinary_reruns(tmp_path: Path, monkeypatch):
    _, sess = _setup_local_env(tmp_path, monkeypatch)
    _seed_unlocked_task(get_db(), tmp_path / "generated", sess.user_id)

    def fail_ai(*args, **kwargs):
        raise AssertionError("Sarvam AI must never be called on page navigation or rerun!")

    with (
        patch.object(SarvamClientService, "chat_json", fail_ai),
        patch.object(SarvamClientService, "chat_text", fail_ai),
        patch.object(SarvamClientService, "post_token_factory_json", fail_ai),
    ):
        for page in ("Overview", "Task Analysis", "AI Action Center", "Focus Sprint", "Sprint History", "Productivity Insights", "Settings"):
            at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=20)
            at.session_state["auth_session"] = sess.model_dump()
            at.session_state["auth_user_id"] = sess.user_id
            at.session_state["workflow_hydrated_user"] = sess.user_id
            at.session_state["current_page"] = page
            at.run()
            assert not at.exception
            at.run()
            assert not at.exception


# 10. Repeated identical tool+arguments skip duplicate execution cleanly
def test_duplicate_execution_fingerprint_blocks_repeated_action(tmp_path: Path, monkeypatch):
    _setup_local_env(tmp_path, monkeypatch)
    db = get_db()
    hist = HistoryService(db=db)
    md_file = tmp_path / "generated" / "perf_user_a" / "out.md"
    md_file.parent.mkdir(parents=True, exist_ok=True)
    md_file.write_text("# Interview Q&A\n\n## Questions\n1. Explain GIL.\n", encoding="utf-8")

    args = {"role_or_topic": "Python", "experience_level": "mid", "question_count": 5}
    plan = AgentPlan(
        plan_id="dup_plan",
        goal="Prepare Python questions",
        summary="Duplicate guard check",
        execution_order=["s1", "s2"],
        status="awaiting_approval",
        created_at="2026-12-27T00:00:00+00:00",
        steps=[
            AgentStep(
                step_id="s1",
                title="First run",
                tool_name="generate_interview_questions",
                rationale="Primary",
                arguments=args,
                requires_approval=True,
                status="verified",
                filename="out.md",
                saved_path=str(md_file),
                verification=VerificationResult(verified=True, summary="Verified"),
            ),
            AgentStep(
                step_id="s2",
                title="Duplicate run",
                tool_name="generate_interview_questions",
                rationale="Duplicate",
                arguments=args,
                requires_approval=True,
                status="approved",
            ),
        ],
    )
    hist.save_agent_plan(plan)
    orch = AgentOrchestratorService(history_service=hist)
    calls = 0

    def spy_exec(*a, **kw):
        nonlocal calls
        calls += 1
        raise AssertionError("Duplicate step should have been skipped!")

    with patch.object(orch.registry, "execute_tool", spy_exec):
        updated = orch.execute_approved_steps(plan)

    assert calls == 0
    assert updated.steps[1].status == "skipped"


# 11. Milestone 22 sequential workflow gates remain strict
def test_milestone22_workflow_gates_remain_strict(tmp_path: Path, monkeypatch):
    _, sess = _setup_local_env(tmp_path, monkeypatch, user_id="locked_user")
    wf = WorkflowManager()
    assert wf.validate_navigation("task_analysis").allowed is False
    assert wf.validate_navigation("action_center").allowed is False
    assert wf.validate_navigation("approval").allowed is False
    assert wf.validate_navigation("execution").allowed is False
    assert wf.validate_navigation("focus_sprint").allowed is False
    assert wf.validate_navigation("history").allowed is False

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=20)
    at.session_state["auth_session"] = sess.model_dump()
    at.session_state["auth_user_id"] = sess.user_id
    at.session_state["current_page"] = "Focus Sprint"
    at.run()
    assert not at.exception
    assert at.session_state["current_page"] == "Overview"


# 12. Milestone 23 composer stays clean (no dropdowns) under optimizations
def test_milestone23_composer_controls_remain_functional(tmp_path: Path, monkeypatch):
    _, sess = _setup_local_env(tmp_path, monkeypatch)
    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=20)
    at.session_state["auth_session"] = sess.model_dump()
    at.session_state["auth_user_id"] = sess.user_id
    at.session_state["current_page"] = "Overview"
    at.run()
    assert not at.exception
    assert len(at.expander) == 0


# 13. All 10 tools remain registered & get_tool_registry returns singleton
def test_all_ten_tools_remain_registered():
    r1 = get_tool_registry()
    r2 = get_tool_registry()
    assert r1 is r2
    assert len(r1.list_tools()) == 10


# 14. Batched settings, Sprint History (no N+1), and Insights single-pass sprints read
def test_batched_queries_and_no_n_plus_one(tmp_path: Path, monkeypatch):
    _setup_local_env(tmp_path, monkeypatch)
    db = get_db()
    hist = HistoryService(db=db)
    db.set_setting("tts_language", "te-IN")
    db.set_setting("tts_speaker", "meera")
    db.set_setting("preferred_language", "hi-IN")
    for i in range(5):
        sid = hist.create_sprint(
            task_name=f"Sprint {i}",
            sprint_objective="Ship",
            steps=["Step A", "Step B"],
        )
        hist.add_coach_message(sid, "user", f"Msg {i}")
        hist.finalize_sprint(sprint_id=sid, actual_duration_sec=600, outcome="Completed the planned action")

    select_count = 0
    orig_select = Database.select_rows

    def spy_select(self, table, **kwargs):
        nonlocal select_count
        select_count += 1
        return orig_select(self, table, **kwargs)

    with patch.object(Database, "select_rows", spy_select):
        v_prefs = get_preferred_voice_settings(db)
        t_prefs = get_preferred_translation_settings(db)
    assert v_prefs["language_code"] == "te-IN"
    assert t_prefs["preferred_language"] == "hi-IN"
    assert select_count == 2  # 1 query for all 4 voice keys + 1 query for all 3 translation keys

    select_count = 0
    with patch.object(Database, "select_rows", spy_select):
        items = hist.list_sprints_with_details(limit=50)
    assert len(items) == 5
    assert all(len(it["steps"]) == 2 and len(it["messages"]) == 1 for it in items)
    assert select_count == 3  # constant 3 queries regardless of sprint count

    # InsightsService reads `sprints` only ONCE (plus analyses, plans, plan_steps = 4 total)
    sprint_queries = 0

    def spy_sprints(self, table, **kwargs):
        nonlocal sprint_queries
        if table == "sprints":
            sprint_queries += 1
        return orig_select(self, table, **kwargs)

    with patch.object(Database, "select_rows", spy_sprints):
        metrics = InsightsService(db=db).compute_local_metrics()
    assert metrics["stats"]["completed_sprints"] == 5
    assert sprint_queries == 1


# 15. Concurrent user threads stay strictly isolated on SQLite & pooled HTTP client
def test_concurrent_user_sessions_do_not_interfere(tmp_path: Path, monkeypatch):
    _setup_local_env(tmp_path, monkeypatch, user_id="seed")
    db_file = tmp_path / "perf.db"
    errors: list[Exception] = []
    results: dict[str, list[str]] = {}

    def worker(uid: str):
        try:
            d = Database(db_path=db_file, user_id=uid)
            for i in range(5):
                d.set_setting(f"k_{i}", f"{uid}_{i}")
            rows = d.select_rows("user_settings")
            results[uid] = [str(r["value"]) for r in rows]
            close_sqlite_connections()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(f"thread_user_{n}",)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    for n in range(4):
        uid = f"thread_user_{n}"
        assert len(results[uid]) == 5
        assert all(v.startswith(f"{uid}_") for v in results[uid])

    # Concurrent pooled Supabase backend calls keep per-request Authorization headers isolated
    auth_seen: dict[str, set[str]] = {}
    lock = threading.Lock()

    def fake_handler(req: httpx.Request) -> httpx.Response:
        uid = req.url.params.get("user_id", "").replace("eq.", "")
        with lock:
            auth_seen.setdefault(uid, set()).add(req.headers.get("Authorization", ""))
        return httpx.Response(200, json=[], request=req)

    pooled = httpx.Client(transport=httpx.MockTransport(fake_handler))

    def sb_worker(uid: str):
        sb = SupabasePostgRESTBackend(
            supabase_url="https://mock.supabase.co",
            publishable_key="sb_pub",
            user_id=uid,
            access_token=f"tok-{uid}",
            http_client=pooled,
        )
        for _ in range(5):
            sb.select_rows("sprints", limit=1)

    sb_threads = [threading.Thread(target=sb_worker, args=(f"u{n}",)) for n in range(4)]
    for t in sb_threads:
        t.start()
    for t in sb_threads:
        t.join()
    pooled.close()

    for n in range(4):
        uid = f"u{n}"
        assert auth_seen[uid] == {f"Bearer tok-{uid}"}

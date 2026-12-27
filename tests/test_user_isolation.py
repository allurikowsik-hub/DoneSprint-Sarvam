"""Phase 2 Privacy & Multi-User Data Isolation Test Suite."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from database.db import Database
from services.action_engine import ActionEngineService
from services.auth_service import (
    LEGACY_UNASSIGNED_USER,
    AuthSession,
    clear_active_auth_context,
    resolve_supabase_config,
    safe_user_dir_segment,
    set_active_auth_context,
)
from services.document_service import DocumentService
from services.embedding_service import EmbeddingService
from services.history_service import HistoryService
from services.models import ActionProposal, ChecklistItem, TaskOutcomeContract
from services.voice_service import VoiceService


def test_unauthenticated_access_fails_closed(tmp_path: Path):
    """Anonymous / missing user_id / legacy sentinel must fail closed on private operations."""
    db_file = tmp_path / "fail_closed.db"
    # Seed a setting under user A first so we can prove anon sees None
    user_a = Database(db_path=db_file, user_id="user-alpha-111")
    user_a.set_setting("pref", "alpha_secret_value")

    clear_active_auth_context()
    anon_db = Database(db_path=db_file, user_id=None)

    assert anon_db.get_setting("pref") is None  # never exposes another user's settings
    with pytest.raises(PermissionError):
        anon_db.set_setting("pref", "val")
    with pytest.raises(PermissionError):
        anon_db.insert_row(
            "task_analyses",
            {
                "raw_task": "secret",
                "extra_context": "",
                "task_summary": "secret",
                "complexity": "low",
                "detected_blocker": "Lack of clarity",
                "blocker_explanation": "x",
                "confidence_level": 0.9,
                "confidence_label": "high",
                "recommended_intervention": "x",
                "missing_information_json": "[]",
                "action_steps_json": "[]",
                "first_action": "x",
                "estimated_time": "15m",
                "success_criteria": "x",
                "suggested_action_tool": "none",
                "created_at": "2026-01-01T00:00:00+00:00",
            },
        )
    with pytest.raises(PermissionError):
        anon_db.select_rows("task_analyses")

    with pytest.raises(PermissionError):
        HistoryService(db=anon_db).list_sprints()
    with pytest.raises(PermissionError):
        HistoryService(db=anon_db).list_task_contracts()
    with pytest.raises(PermissionError):
        ActionEngineService(db=anon_db, output_dir=tmp_path / "gen").list_saved_actions()
    with pytest.raises(PermissionError):
        VoiceService(db=anon_db, cache_dir=tmp_path / "tts")._cache_path("k1", "wav")
    with pytest.raises(PermissionError):
        DocumentService(db=anon_db, uploads_dir=tmp_path / "up").list_recent_uploads()

    # Legacy sentinel user must also be rejected
    legacy_db = Database(db_path=db_file, user_id=LEGACY_UNASSIGNED_USER)
    with pytest.raises(PermissionError):
        legacy_db.select_rows("sprints")


def test_user_a_tasks_sprints_plans_contracts_invisible_to_user_b(tmp_path: Path):
    """User B cannot read, update, or delete User A's sprints, analyses, contracts, or settings."""
    db_file = tmp_path / "multi_user.db"
    db_a = Database(db_path=db_file, user_id="user-alpha-111")
    db_b = Database(db_path=db_file, user_id="user-beta-222")

    hist_a = HistoryService(db=db_a)
    hist_b = HistoryService(db=db_b)

    db_a.set_setting("default_sprint_minutes", "25")
    analysis_id_a = db_a.insert_row(
        "task_analyses",
        {
            "raw_task": "Confidential Python system design prep",
            "extra_context": "",
            "task_summary": "Alpha private interview prep",
            "complexity": "high",
            "detected_blocker": "Overwhelming task",
            "blocker_explanation": "Too broad",
            "confidence_level": 0.9,
            "confidence_label": "high",
            "recommended_intervention": "Break down",
            "missing_information_json": "[]",
            "action_steps_json": "[]",
            "first_action": "Write 3 bullets",
            "estimated_time": "45m",
            "success_criteria": "3 notes done",
            "suggested_action_tool": "none",
            "created_at": "2026-12-26T00:00:00+00:00",
        },
    )
    sprint_id_a = hist_a.create_sprint(
        task_name="Alpha private sprint",
        sprint_objective="Draft architecture notes",
        steps=["Step A1", "Step A2"],
        analysis_id=analysis_id_a,
    )
    hist_a.update_step_status(sprint_id_a, 1, True)
    hist_a.finalize_sprint(
        sprint_id=sprint_id_a,
        actual_duration_sec=600,
        outcome="Completed the planned action",
        reflection="Private alpha reflection",
    )

    contract_a = TaskOutcomeContract(
        contract_id="ctr_alpha_1",
        task_title="Alpha Contract",
        original_instruction="Private alpha task",
        desired_outcome="Done",
        definition_of_done="Verified",
        checklist_items=[ChecklistItem(item_id="i1", title="Alpha step")],
        created_at="2026-12-26T00:00:00+00:00",
        updated_at="2026-12-26T00:00:00+00:00",
    )
    hist_a.save_task_contract(contract_a)

    # User B queries must return zero records from User A
    assert db_b.get_setting("default_sprint_minutes") is None
    assert db_b.select_rows("task_analyses") == []
    assert hist_b.list_sprints() == []
    assert hist_b.get_sprint_detail(sprint_id_a) is None
    assert hist_b.delete_sprint(sprint_id_a) is False
    assert hist_b.get_statistics()["total_sprints"] == 0
    assert hist_b.list_task_contracts() == []
    assert hist_b.get_task_contract("ctr_alpha_1") is None
    assert hist_b.update_checklist_item_status("ctr_alpha_1", "i1", "completed", "hijack") is False
    assert hist_b.delete_task_contract("ctr_alpha_1") is False

    # Confirm User A's records remain completely intact
    alpha_contract = hist_a.get_task_contract("ctr_alpha_1")
    assert alpha_contract is not None
    assert alpha_contract["checklist_items"][0]["status"] == "pending"
    assert hist_a.get_sprint_detail(sprint_id_a)["status"] == "completed"


def test_generated_files_isolated_and_path_traversal_blocked(tmp_path: Path):
    """User B cannot list, download by record_id/filename/saved_path, traverse, or delete User A files."""
    db_file = tmp_path / "files.db"
    gen_root = tmp_path / "generated"
    db_a = Database(db_path=db_file, user_id="user-alpha-111")
    db_b = Database(db_path=db_file, user_id="user-beta-222")

    engine_a = ActionEngineService(db=db_a, output_dir=gen_root)
    engine_b = ActionEngineService(db=db_b, output_dir=gen_root)

    proposal_a = ActionProposal(
        proposal_id="prop_alpha_1",
        action_type="create_document",
        title="Alpha Confidential Plan",
        explanation="Private deliverables for Alpha",
        filename="alpha_secret_plan.md",
        content_markdown="# Alpha Confidential Plan\n\nSecret execution roadmap for user Alpha.",
        input_payload={"title": "Alpha Confidential Plan"},
    )
    saved_a = engine_a.approve_and_save(proposal_a, user_approved=True)
    assert saved_a.saved_path is not None
    assert safe_user_dir_segment("user-alpha-111") in saved_a.saved_path
    assert Path(saved_a.saved_path).is_file()

    # User B cannot see or read User A's artifact via any vector
    assert engine_b.list_saved_actions() == []
    assert engine_b.read_user_artifact_bytes(record_id=saved_a.record_id) is None
    assert engine_b.read_user_artifact_bytes(saved_path=saved_a.saved_path) is None
    assert engine_b.read_user_artifact_bytes(filename=saved_a.filename) is None
    assert engine_b.read_user_artifact_bytes(
        filename=f"../{safe_user_dir_segment('user-alpha-111')}/{saved_a.filename}"
    ) is None
    assert engine_b.delete_saved_action(int(saved_a.record_id)) is False

    # User A can still access and read its own artifact
    read_back = engine_a.read_user_artifact_bytes(record_id=saved_a.record_id)
    assert read_back is not None
    assert b"Alpha Confidential Plan" in read_back[0]


def test_semantic_memories_documents_and_tts_cache_isolated(tmp_path: Path):
    """Semantic memories, document uploads/extractions, and TTS cache directories are isolated per user."""
    db_file = tmp_path / "multimodal.db"
    db_a = Database(db_path=db_file, user_id="user-alpha-111")
    db_b = Database(db_path=db_file, user_id="user-beta-222")

    # Seed semantic memories directly via EmbeddingService (mocked embed_texts)
    emb_a = EmbeddingService(db=db_a)
    emb_b = EmbeddingService(db=db_b)
    emb_a.embed_texts = lambda texts, is_query=False, feature="embeddings": [[1.0] + [0.0] * 767 for _ in texts]
    emb_b.embed_texts = lambda texts, is_query=False, feature="embeddings": [[1.0] + [0.0] * 767 for _ in texts]

    emb_a.index_record(
        source_type="task_analysis",
        source_id="99",
        title="Alpha Private Memory",
        content_text="Prepare system design slides for Alpha confidential review",
    )
    assert len(emb_a.search_similar("system design review", top_k=3, min_score=0.5)) == 1
    assert emb_b.search_similar("system design review", top_k=3, min_score=0.5) == []

    # Document uploads & extractions
    doc_a = DocumentService(db=db_a, uploads_dir=tmp_path / "uploads")
    doc_b = DocumentService(db=db_b, uploads_dir=tmp_path / "uploads")
    path_a = doc_a._store_upload_file(b"%PDF-1.4\nalpha", "alpha.pdf", "hashalpha1234567890")
    up_id_a = doc_a._record_upload(
        filename="alpha.pdf",
        stored_path=path_a,
        mime_type="application/pdf",
        file_size_bytes=14,
        sha256_hash="hashalpha1234567890",
        operation="parse",
        language_code="en-IN",
        content_type="printed",
        model="sarvam-vision-v1",
        job_id="job-alpha-1",
        status="completed",
    )
    assert up_id_a > 0
    assert safe_user_dir_segment("user-alpha-111") in str(path_a)
    assert doc_b.list_recent_uploads() == []
    with pytest.raises(Exception):
        doc_b.check_job_status("job-alpha-1")

    # Voice TTS cache path scoped per user
    voice_a = VoiceService(db=db_a, cache_dir=tmp_path / "tts")
    voice_b = VoiceService(db=db_b, cache_dir=tmp_path / "tts")
    assert voice_a._cache_path("k1", "wav") != voice_b._cache_path("k1", "wav")


def test_legacy_sqlite_migration_quarantines_existing_rows(tmp_path: Path):
    """Pre-Phase-2 SQLite rows without user_id must migrate to __legacy_unassigned__ and stay hidden."""
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(legacy_db))
    conn.executescript(
        """
        CREATE TABLE task_analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            raw_task TEXT NOT NULL,
            extra_context TEXT NOT NULL DEFAULT '',
            task_summary TEXT NOT NULL,
            complexity TEXT NOT NULL DEFAULT 'medium',
            detected_blocker TEXT NOT NULL,
            blocker_explanation TEXT NOT NULL,
            confidence_level REAL NOT NULL DEFAULT 0.8,
            confidence_label TEXT NOT NULL DEFAULT 'medium',
            recommended_intervention TEXT NOT NULL,
            missing_information_json TEXT NOT NULL DEFAULT '[]',
            action_steps_json TEXT NOT NULL DEFAULT '[]',
            first_action TEXT NOT NULL,
            estimated_time TEXT NOT NULL DEFAULT '15m',
            success_criteria TEXT NOT NULL,
            suggested_action_tool TEXT NOT NULL DEFAULT 'none',
            created_at TEXT NOT NULL
        );
        CREATE TABLE user_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        INSERT INTO task_analyses (
            raw_task, task_summary, detected_blocker, blocker_explanation,
            recommended_intervention, first_action, success_criteria, created_at
        ) VALUES (
            'Legacy task before auth', 'Legacy summary', 'Unknown or other', 'x',
            'x', 'x', 'x', '2026-01-01T00:00:00+00:00'
        );
        INSERT INTO user_settings (key, value, updated_at)
        VALUES ('sarvam_model', 'legacy-model', '2026-01-01T00:00:00+00:00');
        """
    )
    conn.close()

    # Open as a new authenticated user
    db_user = Database(db_path=legacy_db, user_id="new-user-999")
    assert db_user.select_rows("task_analyses") == []
    assert db_user.get_setting("sarvam_model") is None

    # Writing new user's own setting preserves quarantined legacy row without collision
    db_user.set_setting("sarvam_model", "sarvam-105b-conversations")
    assert db_user.get_setting("sarvam_model") == "sarvam-105b-conversations"

    check_conn = sqlite3.connect(str(legacy_db))
    rows = check_conn.execute("SELECT user_id, raw_task FROM task_analyses").fetchall()
    settings_rows = check_conn.execute("SELECT user_id, value FROM user_settings ORDER BY user_id").fetchall()
    check_conn.close()

    assert rows == [(LEGACY_UNASSIGNED_USER, "Legacy task before auth")]
    assert (LEGACY_UNASSIGNED_USER, "legacy-model") in settings_rows
    assert ("new-user-999", "sarvam-105b-conversations") in settings_rows


def test_session_switching_wipes_streamlit_state(monkeypatch):
    """Switching signed-in user or signing out clears all cached user state & dynamic widget keys."""
    import app.state as app_state

    fake_state: dict = {}
    monkeypatch.setattr(app_state, "st", SimpleNamespace(session_state=fake_state))
    set_active_auth_context("user-alpha-111")

    sess_a = AuthSession(user_id="user-alpha-111", email="alpha@example.com", provider="supabase")
    app_state.set_authenticated_session(sess_a)
    fake_state["last_analysis"] = {"raw_task": "Alpha private"}
    fake_state["active_contract"] = {"contract_id": "ctr_a"}
    fake_state["ov_task_input_draft"] = "Secret alpha text"
    fake_state["ag_step_1_toggle"] = True

    # Switching to User B wipes all User A workspace & dynamic widget state
    sess_b = AuthSession(user_id="user-beta-222", email="beta@example.com", provider="supabase")
    set_active_auth_context("user-beta-222")
    app_state.set_authenticated_session(sess_b)

    assert fake_state["auth_user_id"] == "user-beta-222"
    assert fake_state.get("last_analysis") is None
    assert fake_state.get("active_contract") is None
    assert fake_state.get("ov_task_input_draft") == ""
    assert "ag_step_1_toggle" not in fake_state

    # Signing out clears auth_session and user data
    fake_state["last_analysis"] = {"raw_task": "Beta private"}
    app_state.sign_out_session()
    assert fake_state.get("auth_session") is None
    assert fake_state.get("auth_user_id") is None
    assert "last_analysis" not in fake_state


def test_supabase_config_never_reads_service_role_key(monkeypatch, tmp_path: Path):
    """Client config resolution must strictly ignore any service_role key env var."""
    monkeypatch.setattr("services.auth_service.BASE_DIR", tmp_path)
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.delenv("SUPABASE_PUBLISHABLE_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "sb_secret_MUST_NEVER_BE_USED")

    url, key = resolve_supabase_config()
    assert url == "https://example.supabase.co"
    assert key == ""


def test_supabase_storage_missing_object_returns_none():
    """Supabase Storage HTTP 400 'Object not found' and 404 must return None instead of crashing UI."""
    import httpx
    from database.supabase_backend import SupabaseBackendError, SupabasePostgRESTBackend

    def make_client(status_code: int, payload: dict) -> httpx.Client:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(status_code, json=payload, request=request)

        return httpx.Client(transport=httpx.MockTransport(handler))

    # Supabase Storage commonly returns HTTP 400 with statusCode='404' & 'Object not found'
    sb_400 = SupabasePostgRESTBackend(
        supabase_url="https://example.supabase.co",
        publishable_key="sb_publishable_test",
        user_id="user-alpha-111",
        access_token="jwt-token",
        http_client=make_client(400, {"statusCode": "404", "error": "not_found", "message": "Object not found"}),
    )
    assert sb_400.download_storage_bytes("generated/nonexistent.ics") is None

    sb_404 = SupabasePostgRESTBackend(
        supabase_url="https://example.supabase.co",
        publishable_key="sb_publishable_test",
        user_id="user-alpha-111",
        access_token="jwt-token",
        http_client=make_client(404, {"message": "Not found"}),
    )
    assert sb_404.download_storage_bytes("generated/nonexistent.ics") is None

    sb_403 = SupabasePostgRESTBackend(
        supabase_url="https://example.supabase.co",
        publishable_key="sb_publishable_test",
        user_id="user-alpha-111",
        access_token="jwt-token",
        http_client=make_client(403, {"message": "Forbidden"}),
    )
    with pytest.raises(PermissionError):
        sb_403.download_storage_bytes("generated/secret.md")

    sb_500 = SupabasePostgRESTBackend(
        supabase_url="https://example.supabase.co",
        publishable_key="sb_publishable_test",
        user_id="user-alpha-111",
        access_token="jwt-token",
        http_client=make_client(500, {"message": "Internal error"}),
    )
    with pytest.raises(SupabaseBackendError):
        sb_500.download_storage_bytes("generated/broken.md")


def test_reset_user_session_state_clears_dynamic_widget_prefixes(monkeypatch):
    import streamlit as st
    from app.state import reset_user_session_state

    fake_state = {
        "bd_blocker": "test",
        "hist_limit": 20,
        "sem_query": "python",
        "fs_timer_btn": True,
        "agent_step_0": True,
        "tr_target_lang": "te-IN",
        "tts_voice": "anushka",
        "pkg_role": "SDE",
        "prism_last": "ok",
        "coach_chip_1": "Done",
        "auth_in_email": "user@example.com",
    }
    monkeypatch.setattr(st, "session_state", fake_state)
    reset_user_session_state(preserve_auth=False)
    for k in (
        "bd_blocker",
        "hist_limit",
        "sem_query",
        "fs_timer_btn",
        "agent_step_0",
        "tr_target_lang",
        "tts_voice",
        "pkg_role",
        "prism_last",
        "coach_chip_1",
        "auth_in_email",
    ):
        assert k not in fake_state


def test_validate_authorized_workspace_blocks_internal_app_dirs(tmp_path):
    from services.workspace_tools import BASE_DIR, WorkspaceToolError, validate_authorized_workspace

    for forbidden in (BASE_DIR, BASE_DIR / "data", BASE_DIR / "generated", BASE_DIR / ".git"):
        with pytest.raises(WorkspaceToolError):
            validate_authorized_workspace(str(forbidden))

    safe_dir = tmp_path / "ds_safe_test_ws"
    safe_dir.mkdir(parents=True, exist_ok=True)
    resolved = validate_authorized_workspace(str(safe_dir))
    assert resolved == safe_dir.resolve()


def test_tool_registry_blocks_host_workspace_in_cloud_mode(tmp_path, monkeypatch):
    from services.tool_registry import ToolRegistryError, get_tool_registry

    monkeypatch.delenv("DONESPRINT_ALLOW_LOCAL_DEV", raising=False)
    monkeypatch.setattr(Database, "is_supabase_mode", property(lambda self: True))

    ws = tmp_path / "my_ws"
    ws.mkdir()
    reg = get_tool_registry()

    with pytest.raises(ToolRegistryError):
        reg.preview_tool("audit_project_workspace", {"workspace_dir": str(ws)})
    with pytest.raises(ToolRegistryError):
        reg.preview_tool("organize_workspace_files", {"workspace_dir": str(ws)})


def test_read_user_artifact_bytes_storage_fallback_vs_cross_user_denial(tmp_path, monkeypatch):
    from services.sarvam_client import SarvamClientService

    db = Database(db_path=tmp_path / "blob_fallback.db", user_id="user-alpha")
    db.init_schema()

    out_root = tmp_path / "generated_root"
    (out_root / "user-alpha").mkdir(parents=True)
    (out_root / "user-beta").mkdir(parents=True)
    beta_secret = out_root / "user-beta" / "secret.md"
    beta_secret.write_text("top secret", encoding="utf-8")

    monkeypatch.setattr(db, "download_user_blob", lambda key: b"# Cloud Recovered" if key == "generated/plan.md" else None)

    engine = ActionEngineService(
        ai_client=SarvamClientService(api_key="test-key", db=db),
        db=db,
        output_dir=out_root,
    )

    # Cross-container local saved_path (file not in local tmp out_root) safely falls back to user's own Storage blob
    content, dl_name = engine.read_user_artifact_bytes(
        saved_path="/mount/src/container/generated/user-alpha/plan.md",
        filename="plan.md",
    )
    assert content == b"# Cloud Recovered"
    assert dl_name == "plan.md"

    # Cross-user local path inside out_root/user-beta must return None (never read beta_secret)
    assert (
        engine.read_user_artifact_bytes(saved_path=str(beta_secret), filename="secret.md")
        is None
    )



"""Unit tests for Focus Sprint deterministic timer, checklist progress, and coach context."""

from __future__ import annotations

from services.accountability_coach import AccountabilityCoachService, build_sprint_context_block
from services.focus_sprint import (
    FocusSprintService,
    compute_elapsed_seconds,
    compute_remaining_seconds,
    compute_step_progress,
    finish_timer,
    format_mm_ss,
    pause_timer,
    resume_timer,
    start_timer,
)


def test_timer_start_pause_resume_and_finish():
    state = {"planned_duration_sec": 900, "timer_status": "idle"}
    assert compute_remaining_seconds(state, now_ts=1000) == 900
    assert format_mm_ss(900) == "15:00"

    # Start at t=1000
    state = start_timer(state, now_ts=1000)
    assert compute_remaining_seconds(state, now_ts=1120) == 780
    assert compute_elapsed_seconds(state, now_ts=1120) == 120

    # Pause at t=1120 (after 2 min)
    state = pause_timer(state, now_ts=1120)
    assert compute_remaining_seconds(state, now_ts=1500) == 780  # frozen during pause!

    # Resume at t=1500 (380s paused)
    state = resume_timer(state, now_ts=1500)
    assert compute_remaining_seconds(state, now_ts=1560) == 720  # 12:00 remaining after 3 total focused min
    assert compute_elapsed_seconds(state, now_ts=1560) == 180

    # End early
    ended = finish_timer(state, auto_expired=False, now_ts=1560)
    assert ended["awaiting_reflection"] is True
    assert ended["final_elapsed_sec"] == 180
    assert ended["final_remaining_sec"] == 720

    # Auto expire
    expired = finish_timer(state, auto_expired=True, now_ts=3000)
    assert expired["timer_status"] == "completed_timer"
    assert expired["final_remaining_sec"] == 0


def test_step_progress_calculation():
    steps = [
        {"step_text": "A", "is_completed": True},
        {"step_text": "B", "is_completed": False},
        {"step_text": "C", "is_completed": True},
        {"step_text": "D", "is_completed": False},
    ]
    assert compute_step_progress(steps) == (2, 4, 50)


def test_manual_sprint_builder():
    plan = FocusSprintService.build_manual_plan(
        task_name="Write unit tests",
        steps_text=["List edge cases", "Write pytest functions"],
    )
    assert 3 <= len(plan.steps) <= 5
    assert plan.distraction_rule


def test_coach_receives_live_sprint_context():
    captured = {}

    class _MockCoachAI:
        def chat_text(self, messages, **kwargs):
            captured["messages"] = messages
            return "Good progress on step 1. Focus only on step 2 for the next 4 minutes."

    steps = [
        {"step_text": "Create schema.sql", "is_completed": True},
        {"step_text": "Write db.py helper", "is_completed": False},
    ]
    ctx = build_sprint_context_block(
        task_name="Build database layer",
        sprint_objective="Finish SQLite wrapper",
        distraction_rule="No browser tabs",
        steps=steps,
        time_remaining_sec=245,
        detected_blocker="Overwhelming task",
    )
    assert "[DONE] Create schema.sql" in ctx
    assert "[TODO] Write db.py helper" in ctx
    assert "04:05" in ctx

    svc = AccountabilityCoachService(ai_client=_MockCoachAI())
    reply = svc.reply(
        user_message="I finished step 1, what next?",
        task_name="Build database layer",
        sprint_objective="Finish SQLite wrapper",
        distraction_rule="No browser tabs",
        steps=steps,
        time_remaining_sec=245,
        chat_history=[{"role": "user", "content": "I finished step 1, what next?"}],
    )
    assert "step 2" in reply.lower()
    sys_msg = captured["messages"][0]["content"]
    assert "04:05" in sys_msg
    assert "[DONE] Create schema.sql" in sys_msg

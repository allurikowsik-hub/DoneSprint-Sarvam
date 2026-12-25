"""Feature 4: Focus Sprint Generator & Pure-Local Timer Engine.

Timer math is 100% deterministic wall-clock logic — zero AI API calls are ever
made for ticking, pausing, resuming, checking steps, or calculating progress.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from services.models import FocusSprintPlan
from services.sarvam_client import SarvamClientService, get_sarvam_client, load_prompt


def compute_remaining_seconds(sprint_state: dict[str, Any], now_ts: Optional[float] = None) -> int:
    """Compute exact remaining seconds using wall-clock timestamps."""
    now = time.time() if now_ts is None else now_ts
    planned = int(sprint_state.get("planned_duration_sec", 900))
    status = sprint_state.get("timer_status", "idle")
    started_at = sprint_state.get("timer_started_epoch")
    paused_total = float(sprint_state.get("total_paused_sec", 0.0))
    paused_at = sprint_state.get("paused_at_epoch")

    if status == "idle" or started_at is None:
        return planned
    if status in ("ended", "completed_timer"):
        return int(max(0, sprint_state.get("final_remaining_sec", 0)))
    if status == "paused" and paused_at is not None:
        elapsed = max(0.0, float(paused_at) - float(started_at) - paused_total)
        return int(max(0, round(planned - elapsed)))

    # Running
    elapsed = max(0.0, now - float(started_at) - paused_total)
    return int(max(0, round(planned - elapsed)))


def compute_elapsed_seconds(sprint_state: dict[str, Any], now_ts: Optional[float] = None) -> int:
    """Compute active focused seconds elapsed (excluding paused time)."""
    planned = int(sprint_state.get("planned_duration_sec", 900))
    remaining = compute_remaining_seconds(sprint_state, now_ts=now_ts)
    return int(max(0, planned - remaining))


def format_mm_ss(total_seconds: int) -> str:
    secs = max(0, int(total_seconds))
    mins, rem = divmod(secs, 60)
    return f"{mins:02d}:{rem:02d}"


def compute_step_progress(steps: list[dict[str, Any]]) -> tuple[int, int, int]:
    """Return (completed_count, total_count, percent_int)."""
    total = len(steps)
    completed = sum(1 for s in steps if s.get("is_completed"))
    pct = int(round((completed / total) * 100)) if total > 0 else 0
    return completed, total, pct


def start_timer(sprint_state: dict[str, Any], now_ts: Optional[float] = None) -> dict[str, Any]:
    now = time.time() if now_ts is None else now_ts
    updated = dict(sprint_state)
    updated["timer_status"] = "running"
    if updated.get("timer_started_epoch") is None:
        updated["timer_started_epoch"] = now
        updated["total_paused_sec"] = 0.0
    updated["paused_at_epoch"] = None
    return updated


def pause_timer(sprint_state: dict[str, Any], now_ts: Optional[float] = None) -> dict[str, Any]:
    now = time.time() if now_ts is None else now_ts
    updated = dict(sprint_state)
    if updated.get("timer_status") == "running":
        updated["timer_status"] = "paused"
        updated["paused_at_epoch"] = now
    return updated


def resume_timer(sprint_state: dict[str, Any], now_ts: Optional[float] = None) -> dict[str, Any]:
    now = time.time() if now_ts is None else now_ts
    updated = dict(sprint_state)
    if updated.get("timer_status") == "paused" and updated.get("paused_at_epoch") is not None:
        paused_delta = max(0.0, now - float(updated["paused_at_epoch"]))
        updated["total_paused_sec"] = float(updated.get("total_paused_sec", 0.0)) + paused_delta
        updated["paused_at_epoch"] = None
        updated["timer_status"] = "running"
    return updated


def finish_timer(
    sprint_state: dict[str, Any],
    *,
    auto_expired: bool = False,
    now_ts: Optional[float] = None,
) -> dict[str, Any]:
    rem = 0 if auto_expired else compute_remaining_seconds(sprint_state, now_ts=now_ts)
    elapsed = compute_elapsed_seconds(sprint_state, now_ts=now_ts)
    updated = dict(sprint_state)
    updated["timer_status"] = "completed_timer" if auto_expired else "ended"
    updated["final_remaining_sec"] = rem
    updated["final_elapsed_sec"] = elapsed
    updated["awaiting_reflection"] = True
    return updated


class FocusSprintService:
    """Generates realistic 15-minute (or custom duration) Focus Sprint plans."""

    def __init__(self, ai_client: Optional[SarvamClientService] = None) -> None:
        self._ai = ai_client

    @property
    def ai(self) -> SarvamClientService:
        return self._ai if self._ai is not None else get_sarvam_client()

    def generate_sprint_plan(
        self,
        task_name: str,
        duration_minutes: int = 15,
        detected_blocker: str = "Unknown or other",
        analysis_hint: str = "",
    ) -> FocusSprintPlan:
        task = (task_name or "").strip()
        if len(task) < 3:
            raise ValueError("Enter a task name to generate a Focus Sprint plan.")

        duration_minutes = max(5, min(60, int(duration_minutes)))
        system_prompt = load_prompt("system_prompt.txt")
        sprint_prompt = load_prompt("sprint_coach.txt")

        user_msg = (
            f"Task: {task}\n"
            f"Sprint Duration: {duration_minutes} minutes\n"
            f"Detected Blocker: {detected_blocker}\n"
        )
        if analysis_hint and analysis_hint.strip():
            user_msg += f"Suggested direction / context: {analysis_hint.strip()}\n"

        return self.ai.chat_json(
            messages=[
                {"role": "system", "content": f"{system_prompt}\n\n{sprint_prompt}"},
                {"role": "user", "content": user_msg},
            ],
            schema=FocusSprintPlan,
            feature="sprint_plan",
            temperature=0.35,
            max_tokens=600,
        )

    @staticmethod
    def build_manual_plan(
        task_name: str,
        steps_text: list[str],
        objective: str = "",
        distraction_rule: str = "",
        success_criteria: str = "",
    ) -> FocusSprintPlan:
        """Create a sprint plan locally without spending any AI credits."""
        clean_steps = [s.strip() for s in steps_text if s and s.strip()]
        if len(clean_steps) < 3:
            defaults = [
                f"Open workspace and list the exact scope for: {task_name[:60]}",
                "Complete one small concrete draft or core action without editing",
                "Review progress and note the next smallest follow-up step",
            ]
            while len(clean_steps) < 3:
                clean_steps.append(defaults[len(clean_steps)])
        return FocusSprintPlan(
            sprint_objective=objective.strip() or f"Make measurable, visible progress on: {task_name.strip()[:120]}",
            steps=clean_steps[:5],
            distraction_rule=distraction_rule.strip()
            or "Silence phone notifications and keep only the single work window open until the timer hits 00:00.",
            success_criteria=success_criteria.strip()
            or "At least 2 checklist steps finished with concrete output saved.",
        )

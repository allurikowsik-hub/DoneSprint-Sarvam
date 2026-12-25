"""Feature 5: Live-Context Interactive AI Accountability Coach."""

from __future__ import annotations

from typing import Any, Optional

from services.focus_sprint import format_mm_ss
from services.sarvam_client import SarvamClientService, get_sarvam_client, load_prompt

MAX_HISTORY_MESSAGES = 10  # Keep prompt compact to protect API credit budget


def build_sprint_context_block(
    *,
    task_name: str,
    sprint_objective: str,
    distraction_rule: str,
    steps: list[dict[str, Any]],
    time_remaining_sec: int,
    detected_blocker: str = "Unknown or other",
    success_criteria: str = "",
    elapsed_sec: Optional[int] = None,
    planned_sec: Optional[int] = None,
    execution_context: str = "",
) -> str:
    """Format the live sprint snapshot injected into the accountability coach prompt."""
    completed = [s["step_text"] for s in steps if s.get("is_completed")]
    remaining = [s["step_text"] for s in steps if not s.get("is_completed")]

    completed_lines = "\n".join(f"  - [DONE] {txt}" for txt in completed) if completed else "  - None yet"
    remaining_lines = "\n".join(f"  - [TODO] {txt}" for txt in remaining) if remaining else "  - All steps checked off"

    timing_line = f"- Time Remaining: {format_mm_ss(time_remaining_sec)} ({time_remaining_sec} seconds)"
    if elapsed_sec is not None and planned_sec is not None and planned_sec > 0:
        timing_line += f" | Elapsed: {format_mm_ss(elapsed_sec)} / {format_mm_ss(planned_sec)}"

    urgency_note = ""
    if time_remaining_sec <= 300:
        urgency_note = "- Pacing Alert: <= 5 minutes left — shrink scope to ONE clean micro-win.\n"

    history_block = f"\n{execution_context.strip()}\n" if execution_context and execution_context.strip() else ""

    return (
        "LIVE SPRINT CONTEXT:\n"
        f"- Original Task: {task_name}\n"
        f"- Sprint Objective: {sprint_objective}\n"
        f"- Detected Blocker: {detected_blocker}\n"
        f"- Distraction-Control Rule: {distraction_rule}\n"
        f"- Success Criteria: {success_criteria or 'Finish the planned steps with visible progress'}\n"
        f"{timing_line}\n"
        f"{urgency_note}"
        f"- Progress: {len(completed)}/{len(steps)} steps verified checked off\n"
        f"- Completed Steps:\n{completed_lines}\n"
        f"- Remaining Steps (do NOT assume completed):\n{remaining_lines}\n"
        f"{history_block}"
    )


class AccountabilityCoachService:
    """Provides concise, live-context-aware coaching during an active Focus Sprint."""

    def __init__(self, ai_client: Optional[SarvamClientService] = None) -> None:
        self._ai = ai_client

    @property
    def ai(self) -> SarvamClientService:
        return self._ai if self._ai is not None else get_sarvam_client()

    def reply(
        self,
        *,
        user_message: str,
        task_name: str,
        sprint_objective: str,
        distraction_rule: str,
        steps: list[dict[str, Any]],
        time_remaining_sec: int,
        chat_history: list[dict[str, str]],
        detected_blocker: str = "Unknown or other",
        success_criteria: str = "",
        elapsed_sec: Optional[int] = None,
        planned_sec: Optional[int] = None,
        execution_context: str = "",
    ) -> str:
        msg = (user_message or "").strip()
        if not msg:
            raise ValueError("Type a quick update for your coach first.")

        system_prompt = load_prompt("system_prompt.txt")
        coach_prompt = load_prompt("accountability_coach.txt")
        context_block = build_sprint_context_block(
            task_name=task_name,
            sprint_objective=sprint_objective,
            distraction_rule=distraction_rule,
            steps=steps,
            time_remaining_sec=time_remaining_sec,
            detected_blocker=detected_blocker,
            success_criteria=success_criteria,
            elapsed_sec=elapsed_sec,
            planned_sec=planned_sec,
            execution_context=execution_context,
        )

        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": f"{system_prompt}\n\n{coach_prompt}\n\n{context_block}",
            }
        ]

        # Window history efficiently to stay credit-conscious
        recent = [m for m in chat_history if m.get("role") in ("user", "assistant")][-MAX_HISTORY_MESSAGES:]
        for item in recent:
            content = str(item.get("content", "")).strip()
            if content:
                messages.append({"role": item["role"], "content": content})

        # Ensure latest user message is present at the tail
        if not messages or messages[-1].get("role") != "user" or messages[-1].get("content") != msg:
            messages.append({"role": "user", "content": msg})

        return self.ai.chat_text(
            messages=messages,
            feature="accountability_coach",
            temperature=0.45,
            max_tokens=280,
        )

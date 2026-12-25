"""Feature 2: Procrastination Detection Engine & Intervention Playbook."""

from __future__ import annotations

from typing import Optional

from services.models import ALLOWED_BLOCKERS, ProcrastinationReport
from services.sarvam_client import SarvamClientService, get_sarvam_client, load_prompt

BLOCKER_PLAYBOOK: dict[str, dict[str, str]] = {
    "Lack of clarity": {
        "color": "#38BDF8",
        "icon": "Target",
        "short_tactic": "Define one concrete artifact before doing anything else.",
    },
    "Overwhelming task": {
        "color": "#F59E0B",
        "icon": "Layers",
        "short_tactic": "Hide the whole mountain; slice out a single 15-minute brick.",
    },
    "Distraction": {
        "color": "#FB7185",
        "icon": "Shield",
        "short_tactic": "Remove notifications and lock onto one window for 15 minutes.",
    },
    "Fear of failure": {
        "color": "#C084FC",
        "icon": "Sparkles",
        "short_tactic": "Aim for an ugly first draft. Editing is easier than perfection.",
    },
    "Low motivation": {
        "color": "#F97316",
        "icon": "Flame",
        "short_tactic": "Shrink entry cost to 2 minutes of action before deciding to stop.",
    },
    "Poor time management": {
        "color": "#2DD4BF",
        "icon": "Clock",
        "short_tactic": "Time-box a strict 15-minute block instead of open-ended planning.",
    },
    "Resource gap": {
        "color": "#FACC15",
        "icon": "Search",
        "short_tactic": "List the exact missing link, doc, or fact and spend 5 minutes finding it.",
    },
    "Unknown or other": {
        "color": "#94A3B8",
        "icon": "Help",
        "short_tactic": "Run a 2-minute scoping pass to uncover what feels sticky.",
    },
}


def get_blocker_meta(blocker: str) -> dict[str, str]:
    """Return UI styling and short practical tactic for a blocker category."""
    return BLOCKER_PLAYBOOK.get(blocker, BLOCKER_PLAYBOOK["Unknown or other"])


class ProcrastinationDetectorService:
    """Dedicated classifier for identifying procrastination blockers."""

    def __init__(self, ai_client: Optional[SarvamClientService] = None) -> None:
        self._ai = ai_client

    @property
    def ai(self) -> SarvamClientService:
        return self._ai if self._ai is not None else get_sarvam_client()

    @staticmethod
    def supported_categories() -> list[str]:
        return list(ALLOWED_BLOCKERS)

    def detect_blocker(self, task_text: str, feeling_note: str = "") -> ProcrastinationReport:
        """Classify the likely blocker and recommend a practical intervention."""
        cleaned = (task_text or "").strip()
        if len(cleaned) < 4:
            raise ValueError("Enter a task description to detect the likely blocker.")

        system_prompt = load_prompt("system_prompt.txt")
        detect_prompt = load_prompt("procrastination_detection.txt")

        user_msg = f"Task: {cleaned}"
        if feeling_note and feeling_note.strip():
            user_msg += f"\nWhy I'm putting it off / context: {feeling_note.strip()}"

        return self.ai.chat_json(
            messages=[
                {"role": "system", "content": f"{system_prompt}\n\n{detect_prompt}"},
                {"role": "user", "content": user_msg},
            ],
            schema=ProcrastinationReport,
            feature="procrastination_detection",
            temperature=0.25,
            max_tokens=650,
        )

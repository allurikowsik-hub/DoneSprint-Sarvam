"""Feature 1: AI Task Understanding & Combined Analysis Service."""

from __future__ import annotations

import json
from typing import Any, Optional

from database.db import Database, get_db, utc_now_iso
from services.clock import current_time_line
from services.models import TaskAnalysisResult
from services.sarvam_client import SarvamClientService, get_sarvam_client, load_prompt


class TaskAnalyzerService:
    """Analyzes natural-language tasks, detects blockers, and saves analyses."""

    def __init__(
        self,
        ai_client: Optional[SarvamClientService] = None,
        db: Optional[Database] = None,
    ) -> None:
        self._ai = ai_client
        self._db = db

    @property
    def ai(self) -> SarvamClientService:
        return self._ai if self._ai is not None else get_sarvam_client()

    @property
    def db(self) -> Database:
        return self._db if self._db is not None else get_db()

    def analyze_task(
        self,
        raw_task: str,
        extra_context: str = "",
        save_to_db: bool = True,
    ) -> tuple[TaskAnalysisResult, Optional[int]]:
        """Run a single credit-efficient Sarvam call for task analysis + blocker detection."""
        task = (raw_task or "").strip()
        if len(task) < 4:
            raise ValueError("Please describe your task in a few words so DoneSprint can analyze it.")

        system_prompt = load_prompt("system_prompt.txt")
        task_prompt = load_prompt("task_analysis.txt")

        from services.history_service import HistoryService

        memory_block = HistoryService(db=self.db).format_context_for_prompt(task, limit=3, use_semantic=True)

        user_payload = f"{current_time_line()}\nTask: {task}"
        if extra_context and extra_context.strip():
            user_payload += f"\nAdditional context / feeling: {extra_context.strip()}"
        if memory_block:
            user_payload += f"\n\n{memory_block}"

        result = self.ai.chat_json(
            messages=[
                {"role": "system", "content": f"{system_prompt}\n\n{task_prompt}"},
                {"role": "user", "content": user_payload},
            ],
            schema=TaskAnalysisResult,
            feature="task_analysis",
            temperature=0.3,
            max_tokens=850,
        )

        analysis_id: Optional[int] = None
        if save_to_db:
            analysis_id = int(
                self.db.insert_row(
                    "task_analyses",
                    {
                        "raw_task": task,
                        "extra_context": (extra_context or "").strip(),
                        "task_summary": result.task_summary,
                        "complexity": result.complexity,
                        "detected_blocker": result.detected_blocker,
                        "blocker_explanation": result.blocker_explanation,
                        "confidence_level": result.confidence_level,
                        "confidence_label": result.confidence_label,
                        "recommended_intervention": result.recommended_intervention,
                        "missing_information_json": json.dumps(result.missing_information),
                        "action_steps_json": json.dumps(result.action_steps),
                        "first_action": result.first_action,
                        "estimated_time": result.estimated_time,
                        "success_criteria": result.success_criteria,
                        "suggested_action_tool": result.suggested_action_tool,
                        "created_at": utc_now_iso(),
                    },
                )
            )
        return result, analysis_id

    def get_recent_analyses(self, limit: int = 10) -> list[dict[str, Any]]:
        rows = self.db.select_rows(
            "task_analyses",
            order_by="created_at",
            desc=True,
            limit=int(limit),
        )
        for row in rows:
            row["missing_information"] = json.loads(row.get("missing_information_json") or "[]")
            row["action_steps"] = json.loads(row.get("action_steps_json") or "[]")
        return rows

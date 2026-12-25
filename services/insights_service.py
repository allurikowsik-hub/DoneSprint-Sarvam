"""Feature 7: Personalized Productivity Insights Service.

Computes deterministic, data-grounded analytics directly from SQLite records.
Clearly communicates when history is insufficient (< 3 finalized sprints).
Never invents statistics or makes psychological diagnoses.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Optional

from database.db import Database, get_db
from services.history_service import HistoryService
from services.models import InsightsAIReport
from services.sarvam_client import SarvamClientService, get_sarvam_client, load_prompt

MIN_SPRINTS_FOR_INSIGHTS = 3
MIN_SPRINTS_FOR_TIME_BUCKETS = 4


def _hour_to_period(hour: int) -> str:
    if 5 <= hour < 12:
        return "Morning (05–12)"
    if 12 <= hour < 17:
        return "Afternoon (12–17)"
    if 17 <= hour < 21:
        return "Evening (17–21)"
    return "Night (21–05)"


class InsightsService:
    """Builds strictly data-backed productivity patterns + optional AI synthesis."""

    def __init__(
        self,
        db: Optional[Database] = None,
        ai_client: Optional[SarvamClientService] = None,
    ) -> None:
        self._db = db
        self._ai = ai_client

    @property
    def db(self) -> Database:
        return self._db if self._db is not None else get_db()

    @property
    def ai(self) -> SarvamClientService:
        return self._ai if self._ai is not None else get_sarvam_client()

    def compute_local_metrics(self) -> dict[str, Any]:
        """Aggregate real execution patterns from stored sprint history and analyses."""
        history = HistoryService(db=self.db)
        stats = history.get_statistics()
        sprints = self.db.fetch_all(
            """
            SELECT * FROM sprints
            WHERE status IN ('completed', 'partial', 'interrupted')
            ORDER BY start_time ASC
            """
        )
        analyses = self.db.fetch_all("SELECT detected_blocker, raw_task FROM task_analyses")

        blocker_counter: Counter[str] = Counter()
        for s in sprints:
            blocker_counter[s.get("detected_blocker") or "Unknown or other"] += 1
        for a in analyses:
            blocker_counter[a.get("detected_blocker") or "Unknown or other"] += 1

        # Repeated / frequently postponed tasks (tasks with partial/interrupted outcomes >= 2 or appearing >= 2 times)
        task_counts: Counter[str] = Counter()
        postponed_counts: Counter[str] = Counter()
        interruption_outcomes: Counter[str] = Counter()
        period_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "completed": 0})

        for s in sprints:
            tname = (s.get("task_name") or "").strip()
            if tname:
                norm = tname[:60]
                task_counts[norm] += 1
                if s["status"] in ("partial", "interrupted"):
                    postponed_counts[norm] += 1

            if s["status"] in ("partial", "interrupted") and s.get("outcome"):
                interruption_outcomes[str(s["outcome"])] += 1

            try:
                dt = datetime.fromisoformat(str(s["start_time"]).replace("Z", "+00:00"))
                period = _hour_to_period(dt.hour)
                period_stats[period]["total"] += 1
                if s["status"] == "completed":
                    period_stats[period]["completed"] += 1
            except Exception:
                pass

        # Consistency trend (first half vs second half completion rate when >= 4 sprints)
        consistency_trend: Optional[str] = None
        if len(sprints) >= 4:
            mid = len(sprints) // 2
            first_half = sprints[:mid]
            second_half = sprints[mid:]
            r1 = sum(1 for x in first_half if x["status"] == "completed") / len(first_half) * 100
            r2 = sum(1 for x in second_half if x["status"] == "completed") / len(second_half) * 100
            delta = round(r2 - r1, 1)
            if delta > 5:
                consistency_trend = f"Improving (+{delta}% completion rate in recent half vs earlier half)"
            elif delta < -5:
                consistency_trend = f"Dipping ({delta}% completion rate in recent half vs earlier half)"
            else:
                consistency_trend = f"Steady ({round(r2, 1)}% recent vs {round(r1, 1)}% earlier)"

        best_period: Optional[dict[str, Any]] = None
        period_breakdown: list[dict[str, Any]] = []
        if len(sprints) >= MIN_SPRINTS_FOR_TIME_BUCKETS and period_stats:
            for pname, pvals in period_stats.items():
                rate = round((pvals["completed"] / pvals["total"]) * 100.0, 1) if pvals["total"] else 0.0
                period_breakdown.append(
                    {"period": pname, "total": pvals["total"], "completed": pvals["completed"], "rate": rate}
                )
            period_breakdown.sort(key=lambda x: (-x["rate"], -x["total"]))
            best_period = period_breakdown[0]

        has_sufficient_data = stats["total_sprints"] >= MIN_SPRINTS_FOR_INSIGHTS
        return {
            "has_sufficient_data": has_sufficient_data,
            "min_required": MIN_SPRINTS_FOR_INSIGHTS,
            "stats": stats,
            "blocker_breakdown": [{"blocker": k, "count": v} for k, v in blocker_counter.most_common()],
            "repeated_postponed_tasks": [
                {"task": k, "non_completed_count": v}
                for k, v in postponed_counts.most_common(5)
                if v >= 1
            ],
            "interruption_reasons": [
                {"reason": k, "count": v} for k, v in interruption_outcomes.most_common(5)
            ],
            "period_breakdown": period_breakdown,
            "best_period": best_period,
            "consistency_trend": consistency_trend,
            "total_analyses": len(analyses),
        }

    def generate_ai_insights(self, metrics: Optional[dict[str, Any]] = None) -> InsightsAIReport:
        """Ask Sarvam AI to summarize ONLY real aggregated metrics when enough history exists."""
        data = metrics if metrics is not None else self.compute_local_metrics()
        if not data.get("has_sufficient_data"):
            raise ValueError(
                f"Complete at least {MIN_SPRINTS_FOR_INSIGHTS} Focus Sprints before generating AI insights "
                "so recommendations are based on real history rather than guesses."
            )

        compact_payload = {
            "total_finalized_sprints": data["stats"]["total_sprints"],
            "completed_sprints": data["stats"]["completed_sprints"],
            "partial_sprints": data["stats"]["partial_sprints"],
            "interrupted_sprints": data["stats"]["interrupted_sprints"],
            "completion_rate_pct": data["stats"]["completion_rate"],
            "step_completion_rate_pct": data["stats"]["step_completion_rate"],
            "avg_focus_minutes": data["stats"]["avg_focus_min"],
            "total_focus_minutes": data["stats"]["total_focus_min"],
            "common_blockers": data["blocker_breakdown"][:5],
            "interruption_reasons": data["interruption_reasons"][:5],
            "postponed_tasks": data["repeated_postponed_tasks"][:5],
            "best_period_utc": data["best_period"],
            "consistency_trend": data["consistency_trend"],
        }

        system_prompt = load_prompt("system_prompt.txt")
        insights_prompt = load_prompt("productivity_insights.txt")

        return self.ai.chat_json(
            messages=[
                {"role": "system", "content": f"{system_prompt}\n\n{insights_prompt}"},
                {
                    "role": "user",
                    "content": f"Real DoneSprint metrics (JSON):\n{json.dumps(compact_payload, indent=2)}",
                },
            ],
            schema=InsightsAIReport,
            feature="productivity_insights",
            temperature=0.3,
            max_tokens=700,
        )

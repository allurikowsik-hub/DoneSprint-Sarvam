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
ABANDONED_THRESHOLD_HOURS = 2.0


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

    def compute_local_metrics(self, now_dt: Optional[datetime] = None) -> dict[str, Any]:
        """Aggregate real execution patterns from stored sprint history, analyses, and agent plans."""
        from datetime import timezone

        now = now_dt if now_dt is not None else datetime.now(timezone.utc)
        all_sprints = self.db.select_rows("sprints", order_by="start_time", desc=False)
        history = HistoryService(db=self.db)
        stats = history.get_statistics(rows=all_sprints)
        sprints = [s for s in all_sprints if s["status"] in ("completed", "partial", "interrupted")]
        analyses = self.db.select_rows("task_analyses", columns="detected_blocker, raw_task")

        # ── 1. Completed vs. Abandoned / Unfinished tracking ──
        abandoned_count = 0
        active_in_progress = 0
        for s in all_sprints:
            if s["status"] in ("in_progress", "paused"):
                try:
                    dt = datetime.fromisoformat(str(s["start_time"]).replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    age_hours = (now - dt).total_seconds() / 3600.0
                    if age_hours >= ABANDONED_THRESHOLD_HOURS:
                        abandoned_count += 1
                    else:
                        active_in_progress += 1
                except Exception:
                    abandoned_count += 1

        total_attempted = len(sprints) + abandoned_count
        completed_vs_abandoned = {
            "completed": stats["completed_sprints"],
            "partial": stats["partial_sprints"],
            "interrupted": stats["interrupted_sprints"],
            "abandoned_stale": abandoned_count,
            "active_recent": active_in_progress,
            "total_attempted": total_attempted,
            "abandonment_rate": round((abandoned_count / total_attempted) * 100.0, 1) if total_attempted > 0 else 0.0,
            "completed_share_pct": round((stats["completed_sprints"] / total_attempted) * 100.0, 1) if total_attempted > 0 else 0.0,
        }

        # ── 2. Blocker counts, postponed tasks, periods, & time accuracy ──
        blocker_counter: Counter[str] = Counter()
        blocker_outcomes: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "completed": 0, "incomplete": 0})
        source_outcomes: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "completed": 0})
        task_counts: Counter[str] = Counter()
        postponed_counts: Counter[str] = Counter()
        interruption_outcomes: Counter[str] = Counter()
        period_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "completed": 0})

        time_series: list[dict[str, Any]] = []
        planned_mins_all: list[float] = []
        actual_mins_all: list[float] = []
        variances_all: list[float] = []
        utilizations_all: list[float] = []
        early_finish_sprints = 0
        overtime_sprints = 0

        completed_step_rates: list[float] = []
        incomplete_step_rates: list[float] = []

        for s in sprints:
            blocker = s.get("detected_blocker") or "Unknown or other"
            source = (s.get("source") or "ai").lower()
            blocker_counter[blocker] += 1
            blocker_outcomes[blocker]["total"] += 1
            source_outcomes[source]["total"] += 1

            is_done = s["status"] == "completed"
            if is_done:
                blocker_outcomes[blocker]["completed"] += 1
                source_outcomes[source]["completed"] += 1
            else:
                blocker_outcomes[blocker]["incomplete"] += 1

            t_steps = int(s.get("total_steps") or 0)
            c_steps = int(s.get("completed_steps") or 0)
            if t_steps > 0:
                s_rate = (c_steps / t_steps) * 100.0
                if is_done:
                    completed_step_rates.append(s_rate)
                else:
                    incomplete_step_rates.append(s_rate)

            tname = (s.get("task_name") or "").strip()
            if tname:
                norm = tname[:60]
                task_counts[norm] += 1
                if not is_done:
                    postponed_counts[norm] += 1

            if not is_done and s.get("outcome"):
                interruption_outcomes[str(s["outcome"])] += 1

            planned_sec = max(1, int(s.get("planned_duration_sec") or 900))
            actual_sec = max(0, int(s.get("actual_duration_sec") or 0))
            p_min = round(planned_sec / 60.0, 1)
            a_min = round(actual_sec / 60.0, 1)
            diff_min = round(a_min - p_min, 1)
            util_pct = round((actual_sec / planned_sec) * 100.0, 1)

            planned_mins_all.append(p_min)
            actual_mins_all.append(a_min)
            variances_all.append(diff_min)
            utilizations_all.append(util_pct)
            if actual_sec < planned_sec * 0.9:
                early_finish_sprints += 1
            elif actual_sec > planned_sec * 1.05:
                overtime_sprints += 1

            time_series.append(
                {
                    "label": f"#{s['id']} {(tname[:18] + '…') if len(tname) > 18 else (tname or 'Sprint')}",
                    "planned_min": p_min,
                    "actual_min": a_min,
                    "diff_min": diff_min,
                    "utilization_pct": util_pct,
                    "status": s["status"],
                }
            )

            try:
                dt = datetime.fromisoformat(str(s["start_time"]).replace("Z", "+00:00"))
                period = _hour_to_period(dt.hour)
                period_stats[period]["total"] += 1
                if is_done:
                    period_stats[period]["completed"] += 1
            except Exception:
                pass

        for a in analyses:
            blocker_counter[a.get("detected_blocker") or "Unknown or other"] += 1

        time_accuracy = {
            "avg_planned_min": round(sum(planned_mins_all) / len(planned_mins_all), 1) if planned_mins_all else 0.0,
            "avg_actual_min": round(sum(actual_mins_all) / len(actual_mins_all), 1) if actual_mins_all else 0.0,
            "avg_variance_min": round(sum(variances_all) / len(variances_all), 1) if variances_all else 0.0,
            "avg_utilization_pct": round(sum(utilizations_all) / len(utilizations_all), 1) if utilizations_all else 0.0,
            "early_finish_sprints": early_finish_sprints,
            "overtime_sprints": overtime_sprints,
            "time_series": time_series[-12:],
        }

        # ── 3. Patterns in successful task completion ──
        by_blocker = [
            {
                "blocker": b,
                "total": v["total"],
                "completed": v["completed"],
                "incomplete": v["incomplete"],
                "completion_rate": round((v["completed"] / v["total"]) * 100.0, 1) if v["total"] else 0.0,
            }
            for b, v in blocker_outcomes.items()
        ]
        by_blocker.sort(key=lambda x: (-x["completion_rate"], -x["total"]))

        by_source = [
            {
                "source": src.upper(),
                "total": v["total"],
                "completed": v["completed"],
                "completion_rate": round((v["completed"] / v["total"]) * 100.0, 1) if v["total"] else 0.0,
            }
            for src, v in source_outcomes.items()
        ]
        by_source.sort(key=lambda x: (-x["completion_rate"], -x["total"]))

        success_patterns = {
            "by_blocker": by_blocker,
            "by_source": by_source,
            "best_handled_blocker": by_blocker[0]["blocker"] if by_blocker and by_blocker[0]["completed"] > 0 else None,
            "avg_step_rate_completed": round(sum(completed_step_rates) / len(completed_step_rates), 1) if completed_step_rates else None,
            "avg_step_rate_incomplete": round(sum(incomplete_step_rates) / len(incomplete_step_rates), 1) if incomplete_step_rates else None,
        }

        # ── 4. Multi-step agent plan execution summary (Milestone 6 memory) ──
        plans = self.db.select_rows("agent_plans", columns="status")
        plan_steps = self.db.select_rows("agent_plan_steps", columns="status")
        total_plans = len(plans)
        completed_plans = sum(1 for p in plans if p["status"] == "completed")
        partial_plans = sum(1 for p in plans if p["status"] == "partial")
        failed_plans = sum(1 for p in plans if p["status"] == "failed")
        verified_steps = sum(1 for ps in plan_steps if ps["status"] == "verified")
        rejected_steps = sum(1 for ps in plan_steps if ps["status"] == "rejected")
        failed_steps = sum(1 for ps in plan_steps if ps["status"] == "failed")
        agent_plan_summary = {
            "total_plans": total_plans,
            "completed_plans": completed_plans,
            "partial_plans": partial_plans,
            "failed_plans": failed_plans,
            "total_agent_steps": len(plan_steps),
            "verified_steps": verified_steps,
            "rejected_steps": rejected_steps,
            "failed_steps": failed_steps,
            "plan_completion_rate": round((completed_plans / total_plans) * 100.0, 1) if total_plans > 0 else 0.0,
        }

        # ── 5. Consistency trend (first half vs second half when >= 4 sprints) ──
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
            "completed_vs_abandoned": completed_vs_abandoned,
            "time_accuracy": time_accuracy,
            "success_patterns": success_patterns,
            "agent_plan_summary": agent_plan_summary,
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

        ta = data.get("time_accuracy", {})
        cva = data.get("completed_vs_abandoned", {})
        sp = data.get("success_patterns", {})
        ag = data.get("agent_plan_summary", {})

        compact_payload = {
            "completed_vs_abandoned": cva,
            "completion_rate_pct": data["stats"]["completion_rate"],
            "step_completion_rate_pct": data["stats"]["step_completion_rate"],
            "time_accuracy": {
                "avg_planned_min": ta.get("avg_planned_min"),
                "avg_actual_min": ta.get("avg_actual_min"),
                "avg_variance_min": ta.get("avg_variance_min"),
                "avg_utilization_pct": ta.get("avg_utilization_pct"),
                "early_finish_sprints": ta.get("early_finish_sprints"),
                "overtime_sprints": ta.get("overtime_sprints"),
            },
            "common_blockers": data["blocker_breakdown"][:5],
            "success_patterns": {
                "by_blocker": sp.get("by_blocker", [])[:5],
                "by_source": sp.get("by_source", []),
                "avg_step_rate_completed": sp.get("avg_step_rate_completed"),
                "avg_step_rate_incomplete": sp.get("avg_step_rate_incomplete"),
            },
            "agent_plan_summary": ag,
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
            max_tokens=750,
        )

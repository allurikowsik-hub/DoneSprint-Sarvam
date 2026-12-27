"""The user's local date and time, shared by prompts and calendar export."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DEFAULT_TIMEZONE = "Asia/Kolkata"


def local_now() -> datetime:
    """Current time in APP_TIMEZONE (hosting servers normally run in UTC)."""
    name = (os.getenv("APP_TIMEZONE") or DEFAULT_TIMEZONE).strip()
    try:
        zone = ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        zone = timezone(timedelta(hours=5, minutes=30))
    return datetime.now(zone)


def current_time_line() -> str:
    """One prompt line so relative words such as "tomorrow" resolve correctly."""
    now = local_now()
    return f"CURRENT LOCAL DATE AND TIME: {now:%A, %Y-%m-%d %H:%M} ({now.tzname()})"


def upcoming_slot(
    raw_date: str, raw_time: str, days: int = 1, *, now: datetime | None = None
) -> tuple[str, str]:
    """Return a (YYYY-MM-DD, HH:MM) schedule start that is not in the past.

    Past or unreadable dates become today. If today's start time has gone by, a
    one-day plan starts at the next quarter hour; a multi-day plan (or one with no
    quarter hour left today) starts tomorrow at the requested time.
    """
    now = now or local_now()
    today = now.date()
    try:
        day = max(datetime.strptime((raw_date or "").strip(), "%Y-%m-%d").date(), today)
    except ValueError:
        day = today
    try:
        start = datetime.strptime((raw_time or "").strip(), "%H:%M").time()
    except ValueError:
        start = datetime.strptime("09:00", "%H:%M").time()

    if day == today and (start.hour, start.minute) <= (now.hour, now.minute):
        soon = now + timedelta(minutes=15 - now.minute % 15)
        if days <= 1 and soon.date() == today:
            start = soon.time()
        else:
            day = today + timedelta(days=1)
    return day.isoformat(), f"{start:%H:%M}"

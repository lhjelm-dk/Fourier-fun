"""When the Christmas source is offered: 1 December to 6 January, Danish time."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

DANISH_TIME = ZoneInfo("Europe/Copenhagen")


def is_christmas_season(now: datetime | None = None) -> bool:
    """True from 1 December to 6 January (inclusive) on the Danish calendar."""
    now = now.astimezone(DANISH_TIME) if now is not None else datetime.now(DANISH_TIME)
    return now.month == 12 or (now.month == 1 and now.day <= 6)

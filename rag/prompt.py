"""Prompt context for the text-to-SQL engine."""

from __future__ import annotations

from datetime import date, timedelta


TABLE_DESCRIPTION = (
    "Table `hourly_counts` is a VIEW with one row per "
    "(date, hour, direction, vehicle_class) bucket. Columns:\n"
    "- date (TEXT, 'YYYY-MM-DD')\n"
    "- hour (INTEGER 0-23)\n"
    "- direction (TEXT): 'in' or 'out'\n"
    "- vehicle_class (TEXT): car, truck, bus, motorcycle, vehicles\n"
    "- count (INTEGER): number of crossings in that bucket\n"
    "\n"
    "RULES for writing SQL — follow exactly:\n"
    "- Number of crossings/vehicles/cars = SUM(count). NEVER COUNT(*).\n"
    "- 'total', 'totally', 'in total', 'overall', 'altogether', 'all time', "
    "'so far' mean aggregate over EVERY row. Write `SELECT SUM(count) FROM "
    "hourly_counts` with NO WHERE on date, NO GROUP BY, NO LIMIT. Do NOT "
    "filter to today unless the user explicitly says 'today'.\n"
    "- Add a date filter ONLY when the user names a time scope "
    "(today / yesterday / last week / a specific date).\n"
    "- Use GROUP BY only for an explicit breakdown (per day / hour / class).\n"
    "- Use LIMIT only for 'top N', 'busiest', 'peak', or 'highest'. Never put "
    "LIMIT on a plain total.\n"
    "- 'cars' = vehicle_class = 'car'. 'vehicles'/'traffic'/'all vehicles' = "
    "no vehicle_class filter (every class).\n"
    "- 'in'/'entering' = direction='in'; 'out'/'leaving' = direction='out'; "
    "no direction word = both directions (no filter).\n"
)


def context_prefix() -> str:
    today = date.today()
    yesterday = today - timedelta(days=1)
    week_ago = today - timedelta(days=7)
    return (
        f"Today is {today.isoformat()} ({today.strftime('%A')}). "
        f"Yesterday was {yesterday.isoformat()}. "
        f"One week ago was {week_ago.isoformat()}. "
        f"The data spans many days, so a 'total' is much larger than a single "
        f"day. Only restrict to '{today.isoformat()}' when the user explicitly "
        f"says 'today'."
    )

"""Generate synthetic crossing events for ~29 days from the real day-1 stats.

Algorithm:
1. Read real day-1 crossings already in the DB → derive crossings/min,
   vehicle-class mix, direction mix.
2. Project a 24h baseline daily total (real rate × time-of-day discount).
3. For each synthetic day, distribute count across 24 hours using a fixed
   urban-traffic profile (peaks at 08:00, 12:00, 18:00), apply weekday/weekend
   factor, mild growth trend, and Gaussian noise.
4. For each hour, sample N event timestamps scattered in that hour and write
   one row per event into `crossings` with is_synthetic=1.

Usage:
    python -m db.synth --days 29 --start 2026-05-01 --seed 42
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from datetime import date, datetime, time, timedelta
from typing import Iterable

from sqlalchemy import select

from .models import Crossing
from .session import SessionLocal, init_db


# 24h relative weights — urban street with morning/lunch/evening peaks.
# Normalised to sum to 1.0 below so the raw numbers don't need to be exact.
_RAW_PROFILE = [
    1.0, 0.8, 0.6, 0.5, 0.6, 1.2,    # 00-05
    2.5, 5.5, 8.5, 6.5, 5.0, 6.0,    # 06-11
    7.5, 6.0, 4.5, 5.0, 6.5, 8.5,    # 12-17
    9.0, 7.0, 5.5, 4.0, 2.5, 1.5,    # 18-23
]
_TOTAL = sum(_RAW_PROFILE)
HOURLY_PROFILE = [v / _TOTAL for v in _RAW_PROFILE]

WEEKDAY_FACTOR = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.05,
                  5: 1.25, 6: 0.90}  # Mon..Sun


def real_day_stats(session) -> tuple[float, dict[str, float], dict[str, float]]:
    """Compute daily-total estimate + class mix + direction mix from real rows."""
    real_rows = session.execute(
        select(Crossing).where(Crossing.is_synthetic == 0)
    ).scalars().all()
    if not real_rows:
        raise SystemExit("No real crossings in DB — run db.ingest on day-1 first.")

    times = [r.ts for r in real_rows]
    span_s = (max(times) - min(times)).total_seconds() or 1.0
    rate_per_s = len(real_rows) / span_s
    # extrapolate to a full 24h day, discounted by 0.5 because the real window
    # was probably the busier part of the day
    daily_total = rate_per_s * 86400 * 0.5

    cls_counts = Counter(r.vehicle_class for r in real_rows)
    cls_mix = {k: v / len(real_rows) for k, v in cls_counts.items()}
    dir_counts = Counter(r.direction for r in real_rows)
    dir_mix = {k: v / len(real_rows) for k, v in dir_counts.items()}

    return daily_total, cls_mix, dir_mix


def _weighted_choice(rng: random.Random, mix: dict[str, float]) -> str:
    r = rng.random()
    acc = 0.0
    for k, p in mix.items():
        acc += p
        if r <= acc:
            return k
    return next(iter(mix))


def generate(start: date, days: int, seed: int) -> int:
    rng = random.Random(seed)
    init_db()

    with SessionLocal() as session:
        daily_total, cls_mix, dir_mix = real_day_stats(session)
        # quick map from class name -> class_id (use any real row's mapping)
        cls_to_id = {
            r.vehicle_class: r.class_id
            for r in session.execute(select(Crossing)).scalars()
        }

        print(f"Real day-1 daily-total estimate: {daily_total:.0f} crossings/day")
        print(f"Class mix: {cls_mix}")
        print(f"Direction mix: {dir_mix}")

        rows: list[dict] = []
        synth_tracker = 1_000_000  # synthetic IDs start high to never collide
        for d_idx in range(days):
            day = start + timedelta(days=d_idx)
            weekday = day.weekday()
            wd_factor = WEEKDAY_FACTOR[weekday]
            trend = 1.0 + 0.003 * d_idx  # mild ~10% growth over 30 days
            source_day = day.isoformat()

            for hour in range(24):
                base = daily_total * HOURLY_PROFILE[hour] * wd_factor * trend
                count = max(0, int(round(rng.gauss(base, base * 0.10))))
                for _ in range(count):
                    minute = rng.randint(0, 59)
                    second = rng.randint(0, 59)
                    micro = rng.randint(0, 999_999)
                    ts = datetime.combine(day, time(hour, minute, second, micro))
                    cls = _weighted_choice(rng, cls_mix)
                    direction = _weighted_choice(rng, dir_mix)
                    rows.append({
                        "ts": ts,
                        "direction": direction,
                        "vehicle_class": cls,
                        "class_id": cls_to_id.get(cls, 2),
                        "tracker_id": synth_tracker,
                        "frame": -1,
                        "source_day": source_day,
                        "is_synthetic": 1,
                    })
                    synth_tracker += 1

        # bulk insert in chunks
        from sqlalchemy import insert
        BATCH = 2000
        total = 0
        for i in range(0, len(rows), BATCH):
            session.execute(insert(Crossing), rows[i:i + BATCH])
            total += len(rows[i:i + BATCH])
        session.commit()
        print(f"Inserted {total} synthetic events across {days} days "
              f"(start={start}, seed={seed})")
        return total


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=29)
    p.add_argument("--start", type=lambda s: date.fromisoformat(s), required=True,
                   help="YYYY-MM-DD start date for synthetic series")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    generate(args.start, args.days, args.seed)


if __name__ == "__main__":
    main()

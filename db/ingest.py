"""Ingest line-crossing events from a JSONL file into the DB.

Usage:
    python -m db.ingest data/out/day1.events.jsonl --source-day 2026-05-30
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from sqlalchemy import insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from .models import Crossing
from .session import SessionLocal, init_db


def ingest(jsonl_path: Path, source_day: str, is_synthetic: bool = False) -> int:
    init_db()
    rows = []
    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rows.append({
                "ts": datetime.fromisoformat(rec["ts"]),
                "direction": rec["direction"],
                "vehicle_class": rec["vehicle_class"],
                "class_id": int(rec["class_id"]),
                "tracker_id": int(rec["tracker_id"]),
                "frame": int(rec["frame"]),
                "source_day": source_day,
                "is_synthetic": 1 if is_synthetic else 0,
            })

    if not rows:
        print(f"No rows in {jsonl_path}")
        return 0

    stmt = sqlite_insert(Crossing).values(rows).on_conflict_do_nothing(
        index_elements=["source_day", "tracker_id", "frame", "direction"],
    )
    with SessionLocal() as session:
        result = session.execute(stmt)
        session.commit()
        inserted = result.rowcount or 0
    print(f"Ingested {inserted}/{len(rows)} rows from {jsonl_path} (source_day={source_day})")
    return inserted


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--source-day", required=True, help="YYYY-MM-DD")
    p.add_argument("--synthetic", action="store_true")
    args = p.parse_args()
    ingest(args.path, args.source_day, args.synthetic)


if __name__ == "__main__":
    main()

"""SQLite engine + session factory + init_db() helper."""

from __future__ import annotations

import os
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from .models import Base, HOURLY_VIEW_DDL

DB_URL = os.environ.get("DATABASE_URL", "sqlite:///./data/counts.db")

engine = create_engine(DB_URL, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, future=True)


def init_db() -> None:
    db_path = DB_URL.replace("sqlite:///", "")
    if db_path and not db_path.startswith(":"):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text(HOURLY_VIEW_DDL))


if __name__ == "__main__":
    init_db()
    print(f"Initialized DB at {DB_URL}")

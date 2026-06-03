"""SQLAlchemy models for the crossing-event database.

One physical table (`crossings`) plus a SQL view (`hourly_counts`) created in
`db.session.init_db()`. The view is what the RAG layer queries — keeps the
text-to-SQL prompt narrow and stable.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, Index, Integer, String, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Crossing(Base):
    __tablename__ = "crossings"

    id: Mapped[int] = mapped_column(primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    direction: Mapped[str] = mapped_column(String(3), nullable=False)
    vehicle_class: Mapped[str] = mapped_column(String(16), nullable=False)
    class_id: Mapped[int] = mapped_column(Integer, nullable=False)
    tracker_id: Mapped[int] = mapped_column(Integer, nullable=False)
    frame: Mapped[int] = mapped_column(Integer, nullable=False)
    source_day: Mapped[str] = mapped_column(String(10), nullable=False)
    is_synthetic: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    __table_args__ = (
        Index("ix_crossings_ts", "ts"),
        Index("ix_crossings_source_day", "source_day"),
        UniqueConstraint(
            "source_day", "tracker_id", "frame", "direction",
            name="uq_crossings_dedup",
        ),
    )


HOURLY_VIEW_DDL = """
CREATE VIEW IF NOT EXISTS hourly_counts AS
SELECT
    date(ts) AS date,
    CAST(strftime('%H', ts) AS INTEGER) AS hour,
    direction,
    vehicle_class,
    COUNT(*) AS count
FROM crossings
GROUP BY date(ts), strftime('%H', ts), direction, vehicle_class;
"""

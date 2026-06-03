"""FastAPI service: stats endpoints + chat (RAG)."""

from __future__ import annotations

from datetime import date

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import text

from db.session import engine, init_db
from rag import answer

init_db()

app = FastAPI(title="Patong Car Counter", version="0.1.0")


class ChatIn(BaseModel):
    question: str


class ChatOut(BaseModel):
    answer: str | None
    sql: str | None
    error: str | None


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.get("/stats/daily")
def stats_daily(days: int = Query(30, ge=1, le=365)) -> list[dict]:
    """Total crossings per day for the last N days."""
    sql = text("""
        SELECT date, SUM(count) AS total
        FROM hourly_counts
        GROUP BY date
        ORDER BY date DESC
        LIMIT :n
    """)
    with engine.connect() as conn:
        rows = conn.execute(sql, {"n": days}).mappings().all()
    return list(reversed([dict(r) for r in rows]))


@app.get("/stats/hourly")
def stats_hourly(target: date = Query(..., alias="date")) -> list[dict]:
    """Hourly breakdown for a single day."""
    sql = text("""
        SELECT hour, direction, vehicle_class, SUM(count) AS count
        FROM hourly_counts
        WHERE date = :d
        GROUP BY hour, direction, vehicle_class
        ORDER BY hour, direction, vehicle_class
    """)
    with engine.connect() as conn:
        rows = conn.execute(sql, {"d": target.isoformat()}).mappings().all()
    return [dict(r) for r in rows]


@app.get("/stats/peak")
def stats_peak(days: int = Query(7, ge=1, le=90)) -> dict:
    """Peak hour across the last N days (by total crossings)."""
    sql = text("""
        WITH window AS (
            SELECT date FROM (SELECT DISTINCT date FROM hourly_counts ORDER BY date DESC LIMIT :n)
        )
        SELECT hour, SUM(count) AS total
        FROM hourly_counts
        WHERE date IN (SELECT date FROM window)
        GROUP BY hour
        ORDER BY total DESC
        LIMIT 1
    """)
    with engine.connect() as conn:
        row = conn.execute(sql, {"n": days}).mappings().first()
    if row is None:
        raise HTTPException(status_code=404, detail="No data")
    return {"peak_hour": row["hour"], "total_crossings": row["total"], "window_days": days}


@app.post("/chat", response_model=ChatOut)
def chat(body: ChatIn) -> ChatOut:
    return ChatOut(**answer(body.question))

"""Answer natural-language questions about the crossings DB.

Strategy:
  1. Try Gemini (text-to-SQL via LlamaIndex NLSQLTableQueryEngine). This is
     the real RAG — handles arbitrary phrasings.
  2. If Gemini errors (no key, quota exhausted, regional block), fall back to
     rule-based templates that cover the common questions with hand-written
     SQL. Demo never breaks.
"""

from __future__ import annotations

import os
import re
from datetime import date, timedelta
from typing import Any

from dotenv import load_dotenv
from sqlalchemy import text

from db.session import engine as sa_engine
from .prompt import TABLE_DESCRIPTION, context_prefix

load_dotenv()


# ---------- rule-based templates ----------

def _date_scope(q: str) -> tuple[str, str] | None:
    """Parse a date scope from the question. Returns (sql_where, label) or None."""
    today = date.today()
    yesterday = today - timedelta(days=1)
    week_ago = today - timedelta(days=7)
    month_ago = today - timedelta(days=30)

    if "yesterday" in q:
        return f"date = '{yesterday.isoformat()}'", "yesterday"
    if "today" in q:
        return f"date = '{today.isoformat()}'", "today"
    if "last week" in q or "past week" in q:
        return (
            f"date >= '{week_ago.isoformat()}' AND date < '{today.isoformat()}'",
            "last week",
        )
    if "last month" in q or "past month" in q or "last 30 days" in q:
        return (
            f"date >= '{month_ago.isoformat()}' AND date < '{today.isoformat()}'",
            "last month",
        )
    # explicit YYYY-MM-DD
    m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", q)
    if m:
        return f"date = '{m.group(1)}'", m.group(1)
    return None


def _try_templates(question: str) -> dict[str, Any] | None:
    q = question.lower().strip()
    scope = _date_scope(q)

    # peak / busiest hour
    if re.search(r"peak|busiest|most|highest", q) and "hour" in q:
        where = f"WHERE {scope[0]}" if scope else ""
        label = f" {scope[1]}" if scope else ""
        sql = (
            f"SELECT hour, SUM(count) AS total FROM hourly_counts "
            f"{where} GROUP BY hour ORDER BY total DESC LIMIT 1"
        )
        with sa_engine.connect() as conn:
            row = conn.execute(text(sql)).fetchone()
        if row and row[1]:
            return {
                "answer": f"The peak hour{label} is {row[0]:02d}:00 with {row[1]} vehicle crossings.",
                "sql": sql,
                "error": None,
            }
        return {"answer": f"No data found{label}.", "sql": sql, "error": None}

    # busiest day
    if re.search(r"busiest day|which day|most.{0,20}day", q):
        if "day of the week" in q or "weekday" in q:
            sql = (
                "SELECT CASE strftime('%w', date) "
                "WHEN '0' THEN 'Sunday' WHEN '1' THEN 'Monday' WHEN '2' THEN 'Tuesday' "
                "WHEN '3' THEN 'Wednesday' WHEN '4' THEN 'Thursday' WHEN '5' THEN 'Friday' "
                "WHEN '6' THEN 'Saturday' END AS day_name, "
                "AVG(daily_total) AS avg_count "
                "FROM (SELECT date, SUM(count) AS daily_total FROM hourly_counts GROUP BY date) "
                "GROUP BY strftime('%w', date) ORDER BY avg_count DESC LIMIT 1"
            )
            with sa_engine.connect() as conn:
                row = conn.execute(text(sql)).fetchone()
            if row:
                return {
                    "answer": f"{row[0]} is the busiest day of the week, averaging {int(row[1])} vehicle crossings.",
                    "sql": sql,
                    "error": None,
                }
        sql = (
            "SELECT date, SUM(count) AS total FROM hourly_counts "
            "GROUP BY date ORDER BY total DESC LIMIT 1"
        )
        with sa_engine.connect() as conn:
            row = conn.execute(text(sql)).fetchone()
        if row:
            d = date.fromisoformat(row[0])
            return {
                "answer": f"{d.strftime('%A %B %d, %Y')} was the busiest day with {row[1]} vehicle crossings.",
                "sql": sql,
                "error": None,
            }

    # totals: "how many", "total", "count"
    if re.search(r"how many|total|count of", q):
        where = f"WHERE {scope[0]}" if scope else ""
        label = f" {scope[1]}" if scope else " in the database"
        sql = f"SELECT SUM(count) FROM hourly_counts {where}"
        with sa_engine.connect() as conn:
            row = conn.execute(text(sql)).fetchone()
        n = row[0] or 0
        return {
            "answer": f"{n} vehicles crossed{label}.",
            "sql": sql,
            "error": None,
        }

    # hourly pattern
    if "hourly" in q or "by hour" in q or "each hour" in q:
        where = f"WHERE {scope[0]}" if scope else ""
        label = f" {scope[1]}" if scope else ""
        sql = (
            f"SELECT hour, SUM(count) AS total FROM hourly_counts "
            f"{where} GROUP BY hour ORDER BY hour"
        )
        with sa_engine.connect() as conn:
            rows = conn.execute(text(sql)).fetchall()
        if rows:
            top3 = sorted(rows, key=lambda r: -r[1])[:3]
            lines = ", ".join(f"{r[0]:02d}:00 ({r[1]})" for r in top3)
            return {
                "answer": f"Hourly pattern{label}: top 3 hours are {lines}.",
                "sql": sql,
                "error": None,
            }

    return None


# ---------- text-to-SQL LLM (the RAG core) ----------

def _make_llm():
    """Pick the LLM provider. OpenAI if OPENAI_API_KEY is set, else Gemini.

    Both write SQL only (temperature=0). Whichever key you have, the chat works.
    """
    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        from llama_index.llms.openai import OpenAI
        return OpenAI(model="gpt-4o-mini", temperature=0, api_key=openai_key)

    gemini_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if gemini_key:
        from llama_index.llms.google_genai import GoogleGenAI
        return GoogleGenAI(model="gemini-flash-latest", temperature=0, api_key=gemini_key)

    raise RuntimeError("no OPENAI_API_KEY or GOOGLE_API_KEY set")


def _build_llm_engine():
    from llama_index.core import SQLDatabase, Settings
    from llama_index.core.embeddings.mock_embed_model import MockEmbedding
    from llama_index.core.query_engine import NLSQLTableQueryEngine

    Settings.llm = _make_llm()
    Settings.embed_model = MockEmbedding(embed_dim=384)
    sql_db = SQLDatabase(
        sa_engine, include_tables=["hourly_counts"], view_support=True,
    )
    # synthesize_response=False: do NOT let the LLM write the prose answer — it
    # recites numbers from memory and hallucinates (it said "101 total" when the
    # real total was 379,931). We use the LLM ONLY to write the SQL, then run
    # that SQL ourselves and build the answer from the true result rows.
    return NLSQLTableQueryEngine(
        sql_database=sql_db,
        tables=["hourly_counts"],
        context_str_prefix=f"{context_prefix()}\n\n{TABLE_DESCRIPTION}",
        synthesize_response=False,
    )


# ---------- router / filter (classify-then-route pattern) ----------

CAPABILITIES = (
    "I answer questions about vehicle crossings counted on the Patong road. "
    "The data covers car, truck, bus and motorcycle crossings by date and hour. "
    "Try: 'How many cars crossed in total?', 'What was the peak hour yesterday?', "
    "'Which day of the week is busiest?', or 'Compare Friday vs Sunday traffic.'"
)


# Words that signal a real traffic-data question. If any appear, we send the
# message straight to text-to-SQL (category 0) and never waste a routing call.
_DATA_WORDS = (
    "car", "cars", "truck", "bus", "buses", "motorcycle", "motorbike",
    "vehicle", "vehicles", "traffic", "cross", "crossing", "crossed", "count",
    "counts", "total", "how many", "peak", "busiest", "busy", "hour", "hourly",
    "day", "days", "daily", "week", "weekly", "month", "today", "yesterday",
    "in", "out", "average", "compare", "trend", "most", "least", "highest",
    "lowest", "number of",
)
_GREETING_WORDS = (
    "hi", "hii", "hey", "hello", "salom", "yo", "good morning",
    "good evening", "good afternoon", "thanks", "thank you", "rahmat",
    "ok", "okay", "bye", "goodbye",
)
_CAPABILITY_PHRASES = (
    "what can you", "what do you", "who are you", "what are you",
    "help", "how do you work", "what data", "what questions",
    "capabilities", "what can i ask",
)


def _classify(question: str) -> str:
    """Classify locally (no API call) into '0'..'3'.

    Mirrors the LLM-router pattern but uses cheap keyword rules so routing
    never spends part of the scarce Gemini free-tier quota — the LLM budget
    is reserved entirely for generating SQL on real data questions.

    0 = traffic-data question   1 = greeting/small talk
    2 = capability question     3 = off-topic
    """
    q = question.lower().strip()

    # 1) Data words win first — a data question is the whole point of the app.
    if any(w in q for w in _DATA_WORDS):
        return "0"
    # 2) Capability ("what can you do?") before greeting, since both are short.
    if any(p in q for p in _CAPABILITY_PHRASES):
        return "2"
    # 3) Short pure greeting / thanks.
    if q in _GREETING_WORDS or any(q.startswith(g + " ") for g in _GREETING_WORDS):
        return "1"
    # 4) Anything else is off-topic for a traffic database.
    return "3"


def _render_result(rows: list, cols: list[str]) -> str:
    """Build answer text from REAL SQL result rows — no LLM, no hallucination."""
    if not rows:
        return "No matching data found."

    def fmt(v: Any) -> str:
        if isinstance(v, bool):
            return str(v)
        if isinstance(v, int):
            return f"{v:,}"
        if isinstance(v, float):
            return f"{v:,.1f}" if v % 1 else f"{int(v):,}"
        return str(v)

    # Single scalar (e.g. SELECT SUM(count)) — the most common case.
    if len(rows) == 1 and len(cols) == 1:
        v = rows[0][0]
        return "No matching data found." if v is None else fmt(v)

    # Single row, multiple columns -> "col=value" pairs.
    if len(rows) == 1:
        return "; ".join(f"{c}={fmt(v)}" for c, v in zip(cols, rows[0]))

    # Multiple rows -> compact table (cap at 15 so the chat bubble stays short).
    lines = [" | ".join(cols)]
    for r in rows[:15]:
        lines.append(" | ".join(fmt(v) for v in r))
    if len(rows) > 15:
        lines.append(f"... ({len(rows)} rows total, showing first 15)")
    return "\n".join(lines)


def answer(question: str) -> dict[str, Any]:
    # 0. ROUTER: classify the message, then route (your filter pattern).
    #    If the router itself errors, fall through to the SQL path (category 0).
    try:
        category = _classify(question)
    except Exception:
        category = "0"

    if category == "1":
        return {
            "answer": "Hi! I'm the Patong traffic assistant. " + CAPABILITIES,
            "sql": None,
            "error": None,
        }
    if category == "2":
        return {"answer": CAPABILITIES, "sql": None, "error": None}
    if category == "3":
        return {
            "answer": (
                "Sorry, I can only answer questions about the traffic-counting "
                "data — vehicle crossings by date, hour and type."
            ),
            "sql": None,
            "error": None,
        }

    # 1. Category 0 -> real text-to-SQL. Gemini writes the SQL; we execute it
    #    and format the real result so the number shown is always the truth.
    llm_error: str | None = None
    try:
        eng = _build_llm_engine()
        resp = eng.query(question)
        sql = None
        if hasattr(resp, "metadata") and resp.metadata:
            sql = resp.metadata.get("sql_query")
        if not sql:
            raise RuntimeError("Gemini returned no SQL")
        with sa_engine.connect() as conn:
            cursor = conn.execute(text(sql))
            cols = list(cursor.keys())
            rows = cursor.fetchall()
        return {"answer": _render_result(rows, cols), "sql": sql, "error": None}
    except Exception as e:
        llm_error = str(e)

    # 2. Templates as fallback — common questions still work without LLM.
    templated = _try_templates(question)
    if templated:
        templated["answer"] = f"[via template — LLM unavailable] {templated['answer']}"
        return templated

    return {
        "answer": (
            "LLM unavailable and no template matched. I can answer: "
            "peak hour (yesterday / last week / on YYYY-MM-DD), total vehicles "
            "in a time range, busiest day of the week, hourly traffic pattern."
        ),
        "sql": None,
        "error": llm_error,
    }


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What was the peak hour yesterday?"
    print(f"Q: {q}\n")
    result = answer(q)
    print(f"A: {result['answer']}")
    print(f"SQL: {result['sql']}")
    if result["error"]:
        print(f"ERROR: {result['error']}")

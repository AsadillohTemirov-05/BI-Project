"""Streamlit dashboard + chat. Reads from FastAPI at API_URL."""

from __future__ import annotations

import os
from datetime import date, timedelta

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

st.set_page_config(page_title="Patong Car Counter", layout="wide")
st.title("Patong Car Counter")
st.caption(
    "Dashboard shows the same data the chat queries. Use it to verify any chat answer."
)


@st.cache_data(ttl=30)
def get_daily(days: int = 30) -> pd.DataFrame:
    r = requests.get(f"{API_URL}/stats/daily", params={"days": days}, timeout=10)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(ttl=30)
def get_hourly(target_day: date) -> pd.DataFrame:
    r = requests.get(
        f"{API_URL}/stats/hourly",
        params={"date": target_day.isoformat()},
        timeout=10,
    )
    r.raise_for_status()
    return pd.DataFrame(r.json())


tab_dash, tab_video, tab_chat = st.tabs(["Dashboard", "Detection videos", "Chat"])


with tab_dash:
    try:
        daily = get_daily(30)
    except Exception as e:
        st.error(f"Could not reach API at {API_URL}: {e}")
        st.stop()

    if daily.empty:
        st.info("No data yet. Run `python -m db.ingest ...` then `python -m db.synth ...`.")
        st.stop()

    # ---------- KPI ROW ----------
    st.subheader("At a glance — last 30 days")
    total_30 = int(daily["total"].sum())
    avg_per_day = int(daily["total"].mean())
    busiest = daily.loc[daily["total"].idxmax()]
    quietest = daily.loc[daily["total"].idxmin()]

    yesterday = (date.today() - timedelta(days=1))
    yesterday_row = daily[daily["date"].dt.date == yesterday]
    yesterday_total = int(yesterday_row["total"].iloc[0]) if not yesterday_row.empty else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total crossings", f"{total_30:,}")
    c2.metric("Average per day", f"{avg_per_day:,}")
    c3.metric("Yesterday", f"{yesterday_total:,}",
              help=f"{yesterday.isoformat()}")
    c4.metric(
        "Busiest day",
        f"{int(busiest['total']):,}",
        delta=busiest["date"].strftime("%a %b %d"),
        delta_color="off",
    )

    # ---------- DAILY TOTALS ----------
    st.divider()
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Daily totals (last 30 days)")
        chart_df = daily.set_index("date")[["total"]].rename(columns={"total": "crossings"})
        st.bar_chart(chart_df, height=300)
    with right:
        st.subheader("Day-by-day")
        table_df = daily.copy()
        table_df["date"] = table_df["date"].dt.strftime("%a %Y-%m-%d")
        table_df = table_df.rename(columns={"total": "crossings"})
        st.dataframe(
            table_df.sort_values("date", ascending=False),
            hide_index=True,
            height=300,
            width="stretch",
        )

    # ---------- DAY-OF-WEEK PATTERN ----------
    st.divider()
    st.subheader("Average crossings by day of week")
    dow = daily.copy()
    dow["dow"] = dow["date"].dt.dayofweek
    dow_avg = dow.groupby("dow")["total"].mean().reindex(range(7), fill_value=0)
    dow_avg.index = [DAY_NAMES[i] for i in dow_avg.index]
    busiest_dow = dow_avg.idxmax()
    st.caption(
        f"**{busiest_dow}** is the busiest day of the week — averaging "
        f"**{int(dow_avg.max()):,}** crossings."
    )
    st.bar_chart(dow_avg.to_frame("avg crossings"), height=260)

    # ---------- SINGLE-DAY INSPECTOR ----------
    st.divider()
    st.subheader("Inspect a specific day")
    default_day = daily["date"].max().date()
    target_day = st.date_input("Pick a date", value=default_day, key="day_picker")

    try:
        hourly = get_hourly(target_day)
    except Exception as e:
        st.error(f"Hourly fetch failed: {e}")
        hourly = pd.DataFrame()

    if hourly.empty:
        st.info(f"No data for {target_day.isoformat()}.")
    else:
        day_total = int(hourly["count"].sum())
        per_hour = hourly.groupby("hour")["count"].sum()
        peak_hour = int(per_hour.idxmax())
        peak_count = int(per_hour.max())

        per_class = (
            hourly.groupby("vehicle_class")["count"]
            .sum()
            .sort_values(ascending=False)
        )
        per_direction = hourly.groupby("direction")["count"].sum()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total crossings", f"{day_total:,}")
        k2.metric("Peak hour", f"{peak_hour:02d}:00", delta=f"{peak_count:,}",
                  delta_color="off")
        k3.metric("IN  →", f"{int(per_direction.get('in', 0)):,}")
        k4.metric("OUT ←", f"{int(per_direction.get('out', 0)):,}")

        left, right = st.columns([2, 1])
        with left:
            st.markdown("**Hourly breakdown** (stacked by vehicle class)")
            pivot = (
                hourly.groupby(["hour", "vehicle_class"])["count"]
                .sum()
                .unstack(fill_value=0)
                .reindex(range(24), fill_value=0)
            )
            st.bar_chart(pivot, height=320)
        with right:
            st.markdown("**Top 5 hours**")
            top5 = per_hour.sort_values(ascending=False).head(5)
            top5_df = pd.DataFrame({
                "hour": [f"{h:02d}:00" for h in top5.index],
                "crossings": top5.values,
            })
            st.dataframe(top5_df, hide_index=True, width="stretch")

            st.markdown("**By vehicle class**")
            cls_df = pd.DataFrame({
                "class": per_class.index,
                "crossings": per_class.values,
            })
            st.dataframe(cls_df, hide_index=True, width="stretch")

        with st.expander("Raw rows"):
            st.dataframe(hourly, hide_index=True, width="stretch")


with tab_video:
    st.subheader("Watch the counter in action")
    st.caption(
        "Each video is the same 3-min slice of the Patong Phuket live stream, "
        "processed with a different model. Counts (IN / OUT) shown on the line."
    )

    videos = [
        ("Pretrained YOLO11n (COCO car/bus/truck)",
         "data/out/day1_test_counted.mp4",
         "44 crossings • misses motorbikes by design"),
        ("Fine-tuned best.pt (5 classes)",
         "data/out/day1_test_finetuned_counted.mp4",
         "61 crossings • motorbikes counted • +39% vs baseline"),
    ]

    cols = st.columns(len(videos))
    for col, (title, path, note) in zip(cols, videos):
        with col:
            st.markdown(f"**{title}**")
            st.caption(note)
            if os.path.exists(path):
                with open(path, "rb") as f:
                    st.video(f.read())
            else:
                st.info(f"Video not found at `{path}`. Run the counter to generate it.")

    st.divider()
    st.markdown("### Live counter (real-time on the YouTube stream)")
    st.caption(
        "Runs the counter against the live Patong stream. Opens a window showing "
        "detections + line + counter, and writes every crossing straight into the "
        "DB. Refresh the Dashboard tab to see new totals appear."
    )
    st.code(
        '# Live: opens a window, writes to DB, runs for 10 min then stops\n'
        'python -m detector.count_line `\n'
        '  --input "https://www.youtube.com/live/_nvG0c9keWI" `\n'
        '  --weights detector\\weights\\best.pt `\n'
        '  --db --show --max-duration 600',
        language="powershell",
    )

    st.markdown("### Re-process a recorded video")
    st.code(
        "# Same flags work on a file:\n"
        "python -m detector.count_line --input data\\raw\\day1.mp4 "
        "--weights detector\\weights\\best.pt --annotate --db",
        language="powershell",
    )
    st.caption(
        "Outputs land in `data/out/`. Refresh this tab after a run to see new clips."
    )


with tab_chat:
    st.subheader("Ask the data")
    st.caption(
        "Try: 'What was the peak hour yesterday?', "
        "'How many cars crossed last week?', "
        "'Which day of the week is busiest?', "
        "'Compare Friday vs Sunday traffic.'"
    )
    st.caption(
        "The LLM (OpenAI gpt-4o-mini, or Gemini if no OpenAI key) writes SQL "
        "from your question; the app runs it on the SQLite DB and shows the real "
        "result. Open 'Generated SQL' to see the exact query. Answers prefixed "
        "`[via template — LLM unavailable]` mean the LLM was unreachable and a "
        "hand-written SQL template answered instead."
    )

    if "history" not in st.session_state:
        st.session_state.history = []

    for msg in st.session_state.history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("sql"):
                with st.expander("Generated SQL"):
                    st.code(msg["sql"], language="sql")

    if q := st.chat_input("Ask a question about the traffic data..."):
        st.session_state.history.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    r = requests.post(
                        f"{API_URL}/chat",
                        json={"question": q},
                        timeout=60,
                    )
                    r.raise_for_status()
                    payload = r.json()
                except Exception as e:
                    payload = {"answer": None, "sql": None, "error": str(e)}

            if payload.get("error") and not payload.get("answer"):
                st.error(payload["error"])
                st.session_state.history.append(
                    {"role": "assistant", "content": f"Error: {payload['error']}"}
                )
            else:
                st.write(payload["answer"])
                if payload.get("sql"):
                    with st.expander("Generated SQL"):
                        st.code(payload["sql"], language="sql")
                st.session_state.history.append({
                    "role": "assistant",
                    "content": payload["answer"],
                    "sql": payload.get("sql"),
                })

"""Vehicle line-crossing counter.

Run:
    python -m detector.count_line --input data/raw/day1.mp4 --annotate

Counts vehicles crossing a configurable line. Emits per-crossing events to a JSONL
file (one event per line). Phase 4 will wire these events into SQLite directly.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import supervision as sv
from ultralytics import YOLO

COCO_VEHICLE_CLASS_IDS = [2, 5, 7]  # car, bus, truck


def _resolve_source(source: str) -> tuple[str, bool]:
    """Return (cv2-readable source, is_live). For YouTube URLs, resolve via yt-dlp."""
    if source.startswith(("http://", "https://", "rtsp://", "rtmp://")):
        if "youtube.com" in source or "youtu.be" in source:
            ytdlp = Path("env/Scripts/yt-dlp.exe")
            cookies_file = Path("cookies.txt")
            auth_args = ["--cookies", str(cookies_file)] if cookies_file.exists() else ["--cookies-from-browser", "chrome"]
            cmd = [str(ytdlp) if ytdlp.exists() else "yt-dlp",
                   "--no-warnings", "--js-runtimes", "node", *auth_args,
                   "-f", "95/best[height<=720][protocol~=m3u8]/best", "-g", source]
            try:
                m3u8 = subprocess.check_output(cmd, text=True, timeout=30).strip()
                return m3u8, True
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                raise SystemExit(f"yt-dlp failed to resolve {source}: {e}")
        return source, True
    return source, False

DEFAULT_LINE_START = (640, 200)
DEFAULT_LINE_END = (640, 520)


def _pick_classes(model_names: dict[int, str], user_classes: list[int] | None) -> list[int] | None:
    """Decide which class IDs to detect.
    - If user passed --classes, honor it.
    - Else if model looks like COCO (80 classes, has 'car' at id 2), use car/bus/truck.
    - Else (custom fine-tuned model), detect everything the model knows.
    """
    if user_classes:
        return user_classes
    if len(model_names) >= 80 and model_names.get(2) == "car":
        return COCO_VEHICLE_CLASS_IDS
    return None  # ultralytics treats None as "all classes"


def run(
    input_path: str,
    events_path: Path | None,
    annotated_path: Path | None,
    weights: str,
    conf: float,
    line_start: tuple[int, int],
    line_end: tuple[int, int],
    start_time: datetime,
    classes: list[int] | None,
    write_db: bool,
    source_day: str,
    show: bool,
    max_duration_s: int,
) -> None:
    model = YOLO(weights)
    active_classes = _pick_classes(model.names, classes)
    print(f"Model classes: {model.names}")
    print(f"Filtering to class IDs: {active_classes if active_classes is not None else 'all'}")

    resolved_source, is_live = _resolve_source(input_path)
    line_zone = sv.LineZone(
        start=sv.Point(*line_start),
        end=sv.Point(*line_end),
        triggering_anchors=(sv.Position.BOTTOM_CENTER,),
    )
    line_annotator = sv.LineZoneAnnotator(thickness=2, text_thickness=1, text_scale=0.6)
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)

    # Probe dimensions (use original URL/file, not the resolved m3u8 — quick probe)
    probe_src = resolved_source
    cap = cv2.VideoCapture(probe_src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {probe_src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()

    writer = None
    if annotated_path is not None:
        annotated_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(annotated_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

    events_file = None
    if events_path is not None:
        events_path.parent.mkdir(parents=True, exist_ok=True)
        events_file = events_path.open("w", encoding="utf-8")

    # DB session (lazy import so the CLI works even without sqlalchemy at module load)
    db_session = None
    if write_db:
        from db.session import SessionLocal, init_db
        from db.models import Crossing
        from sqlalchemy.dialects.sqlite import insert as sqlite_insert
        init_db()
        db_session = SessionLocal()
        print(f"DB:     writes each crossing as it happens (source_day={source_day})")

    print(f"Input:  {input_path} ({width}x{height} @ {fps:.1f}fps"
          f"{', LIVE' if is_live else f', {total} frames'})")
    print(f"Line:   {line_start} -> {line_end}")
    print(f"Start:  {start_time.isoformat()}")
    if events_file:
        print(f"Events: {events_path}")
    if writer:
        print(f"Video:  {annotated_path}")
    if show:
        print(f"Show:   on-screen window enabled. Press ESC or 'q' to stop.")
    if max_duration_s > 0:
        print(f"Limit:  {max_duration_s}s")
    print()

    track_kwargs = dict(
        source=resolved_source,
        stream=True,
        conf=conf,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False,
    )
    if active_classes is not None:
        track_kwargs["classes"] = active_classes
    results = model.track(**track_kwargs)

    frame_idx = 0
    n_in = n_out = 0
    wall_start = datetime.now()
    try:
        for result in results:
            frame = result.orig_img
            detections = sv.Detections.from_ultralytics(result)

            if detections.tracker_id is None or len(detections) == 0:
                crossed_in = crossed_out = []
            else:
                crossed_in, crossed_out = line_zone.trigger(detections)

            # For live streams, use wall-clock time for each crossing
            if is_live:
                ts = datetime.now()
            else:
                ts = start_time + timedelta(seconds=frame_idx / fps)

            for i, (cin, cout) in enumerate(zip(crossed_in, crossed_out)):
                if not (cin or cout):
                    continue
                direction = "in" if cin else "out"
                cls_id = int(detections.class_id[i])
                tid = int(detections.tracker_id[i])
                event = {
                    "ts": ts.isoformat(),
                    "direction": direction,
                    "tracker_id": tid,
                    "class_id": cls_id,
                    "vehicle_class": model.names[cls_id],
                    "frame": frame_idx,
                }
                if events_file is not None:
                    events_file.write(json.dumps(event) + "\n")
                    events_file.flush()
                if db_session is not None:
                    stmt = sqlite_insert(Crossing).values(
                        ts=ts,
                        direction=direction,
                        vehicle_class=event["vehicle_class"],
                        class_id=cls_id,
                        tracker_id=tid,
                        frame=frame_idx,
                        source_day=source_day,
                        is_synthetic=0,
                    ).on_conflict_do_nothing(
                        index_elements=["source_day", "tracker_id", "frame", "direction"]
                    )
                    db_session.execute(stmt)
                    db_session.commit()
                if direction == "in":
                    n_in += 1
                else:
                    n_out += 1
                print(
                    f"[{ts:%H:%M:%S}] {direction.upper():3s} #{tid} {model.names[cls_id]} "
                    f"(in={line_zone.in_count} out={line_zone.out_count})"
                )

            # Build annotated frame if either writing video or displaying
            annotated = None
            if writer is not None or show:
                labels = [
                    f"#{int(tid)} {model.names[int(cid)]}"
                    for tid, cid in zip(
                        detections.tracker_id if detections.tracker_id is not None else [],
                        detections.class_id,
                    )
                ]
                annotated = box_annotator.annotate(frame.copy(), detections)
                if labels:
                    annotated = label_annotator.annotate(annotated, detections, labels)
                annotated = line_annotator.annotate(annotated, line_zone)

            if writer is not None and annotated is not None:
                writer.write(annotated)

            if show and annotated is not None:
                cv2.imshow("Counter (ESC to stop)", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    print("Stop requested.")
                    break

            frame_idx += 1
            if frame_idx % 500 == 0 and not is_live:
                print(f"  ...frame {frame_idx}/{total}  "
                      f"in={line_zone.in_count} out={line_zone.out_count}")

            if max_duration_s > 0:
                elapsed = (datetime.now() - wall_start).total_seconds()
                if elapsed >= max_duration_s:
                    print(f"Reached {max_duration_s}s limit, stopping.")
                    break
    finally:
        if events_file is not None:
            events_file.close()
        if writer is not None:
            writer.release()
        if db_session is not None:
            db_session.close()
        if show:
            cv2.destroyAllWindows()

    print()
    print(f"Done. Total crossings: IN={line_zone.in_count}  OUT={line_zone.out_count}")
    if events_path:
        print(f"Events written: {events_path}")
    if write_db:
        print(f"Crossings written to DB (source_day={source_day})")


def _parse_point(s: str) -> tuple[int, int]:
    x, y = s.split(",")
    return int(x), int(y)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/raw/day1.mp4",
                   help="Video file path OR live URL (e.g. YouTube live URL)")
    p.add_argument("--events", type=Path, default=None,
                   help="JSONL output. Pass empty string '' to disable. "
                        "Default: data/out/<input-stem>.events.jsonl for files, none for live.")
    p.add_argument("--annotate", action="store_true",
                   help="Also write an annotated mp4")
    p.add_argument("--annotated-out", type=Path, default=None)
    p.add_argument("--weights", default="yolo11n.pt")
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--line-start", type=_parse_point,
                   default=f"{DEFAULT_LINE_START[0]},{DEFAULT_LINE_START[1]}",
                   help="x,y of line start (default 640,200)")
    p.add_argument("--line-end", type=_parse_point,
                   default=f"{DEFAULT_LINE_END[0]},{DEFAULT_LINE_END[1]}",
                   help="x,y of line end (default 640,520)")
    p.add_argument("--start-time", default=None,
                   help="ISO8601 wall-clock time for frame 0 (file mode only)")
    p.add_argument("--classes", type=lambda s: [int(x) for x in s.split(",")] if s else None,
                   default=None,
                   help="Comma-separated class IDs. Auto-detects if omitted.")
    p.add_argument("--db", action="store_true",
                   help="Write each crossing directly to SQLite as it happens.")
    p.add_argument("--source-day", default=None,
                   help="YYYY-MM-DD label for DB rows (default: today).")
    p.add_argument("--show", action="store_true",
                   help="Show an OpenCV window with the annotated stream. ESC/q to stop.")
    p.add_argument("--max-duration", type=int, default=0,
                   help="Stop after N seconds. 0 = run until end of file / ESC.")
    args = p.parse_args()

    is_url = args.input.startswith(("http://", "https://", "rtsp://", "rtmp://"))
    input_str = args.input if is_url else str(args.input)
    stem = "live" if is_url else Path(args.input).stem

    if args.events is None:
        args.events = None if is_url else Path("data/out") / f"{stem}.events.jsonl"
    elif str(args.events) == "":
        args.events = None

    if args.annotate and args.annotated_out is None:
        args.annotated_out = Path("data/out") / f"{stem}_counted.mp4"
    annotated_path = args.annotated_out if args.annotate else None

    if args.start_time:
        start_time = datetime.fromisoformat(args.start_time)
    elif is_url:
        start_time = datetime.now()
    else:
        cap = cv2.VideoCapture(input_str)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        cap.release()
        duration_s = total / fps if fps else 0
        mtime = datetime.fromtimestamp(Path(input_str).stat().st_mtime)
        start_time = mtime - timedelta(seconds=duration_s)

    source_day = args.source_day or datetime.now().date().isoformat()

    run(
        input_path=input_str,
        events_path=args.events,
        annotated_path=annotated_path,
        weights=args.weights,
        conf=args.conf,
        line_start=args.line_start,
        line_end=args.line_end,
        start_time=start_time,
        classes=args.classes,
        write_db=args.db,
        source_day=source_day,
        show=args.show,
        max_duration_s=args.max_duration,
    )


if __name__ == "__main__":
    main()

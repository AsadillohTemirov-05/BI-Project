"""Vehicle line-crossing counter — real-time on a YouTube live stream OR a file.

Just run:
    python run_counter.py

What it does:
- Opens a window showing the (live) video with detection boxes, the counting
  line, tracker IDs, and live IN / OUT totals overlaid.
- Each crossing is written immediately into SQLite (data/counts.db) with
  today's date. Refresh the Streamlit dashboard to see totals grow.
- Press ESC or q in the window to stop.

Live streaming works by piping FFmpeg's decoded BGR frames into Python in
real time — no pre-recording. Tested with YouTube live URLs.
"""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from ultralytics import YOLO

from db.models import Crossing
from db.session import SessionLocal, init_db


# ============================================================
#                     SETTINGS — edit me
# ============================================================

# Source — either a YouTube live URL or a local video file path.
VIDEO_SOURCE = "https://www.youtube.com/live/_nvG0c9keWI?si=HKiIvru4o5pfhDiw"

WEIGHTS    = "detector/weights/best.pt"

# Frame size to decode at. 1280x720 = native for format 95. Lower (e.g.
# 854x480) = faster on slow CPUs at the cost of distant-vehicle accuracy.
FRAME_WIDTH  = 1280
FRAME_HEIGHT = 720

# Counting line — pixel coordinates on a FRAME_WIDTH x FRAME_HEIGHT frame.
# Near-horizontal across the FOREGROUND of the road (close to the camera).
# Slight slope follows the road's perspective.
LINE_START = (180, 200)
LINE_END   = (545, 805) 

CONF       = 0.2     # detection confidence threshold
WINDOW     = "Counter (ESC to stop)"

TRIGGER_ANCHORS = (
    sv.Position.BOTTOM_CENTER,
    sv.Position.CENTER,
)

# ============================================================


def _resolve_m3u8(url: str) -> str:
    """Ask yt-dlp for the current short-lived HLS playlist URL."""
    ytdlp = Path("env/Scripts/yt-dlp.exe")
    ytdlp_bin = str(ytdlp) if ytdlp.exists() else "yt-dlp"
    cookies_file = Path("cookies.txt")
    if cookies_file.exists():
        auth_args = ["--cookies", str(cookies_file)]
    else:
        auth_args = ["--cookies-from-browser", "chrome"]
    return subprocess.check_output(
        [ytdlp_bin, "--no-warnings", "--js-runtimes", "node", *auth_args,
         "-f", "95/best[height<=720][protocol~=m3u8]/best", "-g", url],
        text=True, timeout=30,
    ).strip()


def _spawn_ffmpeg(m3u8: str, frame_size: int) -> subprocess.Popen:
    cmd = [
        "ffmpeg",
        "-loglevel", "error",
        # Auto-reconnect when YouTube resets the TLS session / rotates segments.
        "-reconnect", "1",
        "-reconnect_streamed", "1",
        "-reconnect_on_network_error", "1",
        "-reconnect_delay_max", "5",
        "-rw_timeout", "15000000",          # 15s I/O timeout (microseconds)
        "-fflags", "nobuffer",
        "-flags", "low_delay",
        "-i", m3u8,
        "-vf", f"scale={FRAME_WIDTH}:{FRAME_HEIGHT}",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-an",
        "-",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=frame_size * 4)


def _iter_frames_from_url(url: str):
    """Yield decoded BGR frames from a YouTube live URL via ffmpeg pipe.

    Self-healing: if ffmpeg dies (YouTube rotates the playlist / resets TLS),
    re-resolve the URL with yt-dlp and restart ffmpeg, up to MAX_RETRIES in a
    row. A clean frame read resets the retry counter, so the stream can run for
    hours across many transient drops.
    """
    frame_size = FRAME_WIDTH * FRAME_HEIGHT * 3
    MAX_RETRIES = 8
    retries = 0

    while True:
        print("Resolving stream URL with yt-dlp...")
        try:
            m3u8 = _resolve_m3u8(url)
        except Exception as e:
            retries += 1
            if retries > MAX_RETRIES:
                print(f"Giving up: could not resolve stream ({e}).")
                return
            print(f"Resolve failed ({e}); retry {retries}/{MAX_RETRIES}...")
            continue

        print("Starting ffmpeg pipe (real-time)...\n")
        proc = _spawn_ffmpeg(m3u8, frame_size)
        try:
            while True:
                raw = proc.stdout.read(frame_size)
                if len(raw) < frame_size:
                    break  # ffmpeg died / stream dropped — fall through to restart
                retries = 0   # got a good frame: reset the failure counter
                yield np.frombuffer(raw, np.uint8).reshape(
                    (FRAME_HEIGHT, FRAME_WIDTH, 3)
                )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

        retries += 1
        if retries > MAX_RETRIES:
            print(f"Stream dropped {MAX_RETRIES} times in a row — stopping.")
            return
        print(f"\nStream dropped — reconnecting ({retries}/{MAX_RETRIES})...")


def _iter_frames_from_file(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
                frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
            yield frame
    finally:
        cap.release()


def _make_frame_iterator(source: str):
    if source.startswith(("http://", "https://", "rtsp://", "rtmp://")):
        return _iter_frames_from_url(source), True
    if not Path(source).exists():
        raise SystemExit(f"Video file not found: {source}")
    return _iter_frames_from_file(source), False


def main() -> None:
    if not Path(WEIGHTS).exists():
        raise SystemExit(f"Weights not found: {WEIGHTS}")

    print(f"Loading model: {WEIGHTS}")
    model = YOLO(WEIGHTS)
    print(f"Classes:       {model.names}")

    line_zone = sv.LineZone(
        start=sv.Point(*LINE_START),
        end=sv.Point(*LINE_END),
        triggering_anchors=TRIGGER_ANCHORS,
    )
    line_annotator = sv.LineZoneAnnotator(
        thickness=4, text_thickness=2, text_scale=1.2,
    )
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)

    print("Initializing DB...")
    init_db()
    session = SessionLocal()
    source_day = datetime.now().date().isoformat()

    print(f"Source:   {VIDEO_SOURCE}")
    print(f"Line:     {LINE_START} -> {LINE_END}")
    print(f"DB day:   {source_day}")
    print(f"Press ESC or q in the window to stop.\n")

    frames, is_live = _make_frame_iterator(VIDEO_SOURCE)

    frame_idx = 0
    try:
        for frame in frames:
            result = model.track(
                frame,
                persist=True,
                conf=CONF,
                iou=0.5,
                tracker="detector/bytetrack_tuned.yaml",
                verbose=False,
            )[0]
            detections = sv.Detections.from_ultralytics(result)

            if detections.tracker_id is None or len(detections) == 0:
                crossed_in = crossed_out = []
            else:
                crossed_in, crossed_out = line_zone.trigger(detections)

            for i, (cin, cout) in enumerate(zip(crossed_in, crossed_out)):
                if not (cin or cout):
                    continue
                direction = "in" if cin else "out"
                cls_id = int(detections.class_id[i])
                tid = int(detections.tracker_id[i])
                vehicle_class = model.names[cls_id]
                ts = datetime.now()

                stmt = sqlite_insert(Crossing).values(
                    ts=ts,
                    direction=direction,
                    vehicle_class=vehicle_class,
                    class_id=cls_id,
                    tracker_id=tid,
                    frame=frame_idx,
                    source_day=source_day,
                    is_synthetic=0,
                ).on_conflict_do_nothing(
                    index_elements=["source_day", "tracker_id", "frame", "direction"]
                )
                session.execute(stmt)
                session.commit()

                print(
                    f"[{ts:%H:%M:%S}] {direction.upper():3s} #{tid} {vehicle_class} "
                    f"(in={line_zone.in_count} out={line_zone.out_count})"
                )

            labels = []
            if detections.tracker_id is not None:
                labels = [
                    f"#{int(tid)} {model.names[int(cid)]}"
                    for tid, cid in zip(detections.tracker_id, detections.class_id)
                ]
            annotated = box_annotator.annotate(frame.copy(), detections)
            if labels:
                annotated = label_annotator.annotate(annotated, detections, labels)
            annotated = line_annotator.annotate(annotated, line_zone)

            cv2.imshow(WINDOW, annotated)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                print("\nStopped by user.")
                break

            frame_idx += 1
    finally:
        session.close()
        cv2.destroyAllWindows()
        print(f"\nFinal totals: IN={line_zone.in_count}  OUT={line_zone.out_count}")
        print(f"Wrote crossings to DB (source_day={source_day}).")
        print("Refresh the Streamlit Dashboard tab to see them.")


if __name__ == "__main__":
    main()

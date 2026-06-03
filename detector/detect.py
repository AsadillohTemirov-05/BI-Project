"""Vehicle detection + tracking on a video file.

Run:
    python -m detector.detect --input data/raw/sample.mp4 --output data/out/sample_annotated.mp4

Filters COCO vehicle classes (car, bus, truck). Tracker IDs are stable across
frames thanks to ByteTrack and are required by the Phase 2 line counter.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import supervision as sv
from ultralytics import YOLO

VEHICLE_CLASS_IDS = [2, 5, 7]  # COCO: car, bus, truck


def run(input_path: Path, output_path: Path, weights: str, conf: float) -> None:
    model = YOLO(weights)
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    print(f"Input: {input_path} ({width}x{height} @ {fps:.1f}fps, {total} frames)")
    print(f"Weights: {weights}, conf={conf}")

    results = model.track(
        source=str(input_path),
        stream=True,
        conf=conf,
        persist=True,
        tracker="bytetrack.yaml",
        classes=VEHICLE_CLASS_IDS,
        verbose=False,
    )

    frame_idx = 0
    for result in results:
        frame = result.orig_img
        detections = sv.Detections.from_ultralytics(result)
        if detections.tracker_id is None:
            labels = [model.names[int(cid)] for cid in detections.class_id]
        else:
            labels = [
                f"#{tid} {model.names[int(cid)]}"
                for tid, cid in zip(detections.tracker_id, detections.class_id)
            ]
        annotated = box_annotator.annotate(frame.copy(), detections)
        annotated = label_annotator.annotate(annotated, detections, labels)
        writer.write(annotated)

        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"  frame {frame_idx}/{total}  vehicles: {len(detections)}")

    writer.release()
    print(f"Done. Wrote {frame_idx} frames -> {output_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path("data/raw/sample.mp4"))
    p.add_argument("--output", type=Path, default=Path("data/out/sample_annotated.mp4"))
    p.add_argument("--weights", default="yolo11n.pt")
    p.add_argument("--conf", type=float, default=0.3)
    args = p.parse_args()
    run(args.input, args.output, args.weights, args.conf)


if __name__ == "__main__":
    main()

"""Sample diverse frames from a video for Roboflow labeling.

Usage:
    python notebooks/extract_frames.py
    python notebooks/extract_frames.py --input data/raw/day1.mp4 --n 325
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def extract(input_path: Path, output_dir: Path, n: int) -> int:
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open {input_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    duration = total / fps if fps else 0
    if total < n:
        raise SystemExit(
            f"Video has only {total} frames but {n} were requested."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    stride = total // n
    written = 0
    print(f"Input: {input_path} ({total} frames, {duration:.1f}s @ {fps:.1f}fps)")
    print(f"Sampling every {stride} frames -> {n} images in {output_dir}")

    for i in range(n):
        target = i * stride
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = cap.read()
        if not ok:
            print(f"  warn: failed to read frame {target}")
            continue
        out_path = output_dir / f"frame_{i:04d}.jpg"
        cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        written += 1
        if (i + 1) % 50 == 0:
            print(f"  ...wrote {i + 1}/{n}")

    cap.release()
    print(f"Done. {written} frames written to {output_dir}")
    print("Next step: upload data/frames/ to your Roboflow project, label cars, "
          "export YOLOv11 format, then run the Colab fine-tune notebook.")
    return written


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path("data/raw/day1.mp4"))
    p.add_argument("--output-dir", type=Path, default=Path("data/frames"))
    p.add_argument("--n", type=int, default=325)
    args = p.parse_args()
    extract(args.input, args.output_dir, args.n)


if __name__ == "__main__":
    main()

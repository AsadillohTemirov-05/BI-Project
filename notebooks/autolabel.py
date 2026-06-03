"""Pre-label frames with pretrained YOLO11 so you can upload images + labels
to Roboflow with bounding boxes already drawn. In Roboflow you then just
*fix* the mistakes instead of drawing every box by hand.

Writes one `<name>.txt` per image in YOLO format
    `<class_id> <cx> <cy> <w> <h>`   (all normalised 0-1)
plus a `classes.txt` listing class names in `class_id` order. Roboflow's
YOLO importer matches by class NAME (from classes.txt), so you don't need
to worry about getting the ID order the same as your existing Roboflow
project — names line up automatically.

Usage:
    python notebooks/autolabel.py
    python notebooks/autolabel.py --classes car
    python notebooks/autolabel.py --classes car,motorcycle,bus,truck
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


# COCO vehicle classes we know how to detect with pretrained YOLO11
COCO_VEHICLE_NAMES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# Single-class umbrella names — when the user passes one of these, every COCO
# vehicle (car/motorcycle/bus/truck) is labeled as that one class.
VEHICLE_UMBRELLA_NAMES = {"vehicle", "vehicles", "object", "objects"}


def autolabel(frames_dir: Path, classes_csv: str, weights: str, conf: float) -> None:
    requested = [c.strip().lower() for c in classes_csv.split(",") if c.strip()]

    if len(requested) == 1 and requested[0] in VEHICLE_UMBRELLA_NAMES:
        # Umbrella mode: detect any vehicle, label as the single class
        coco_to_out: dict[int, int] = {coco_id: 0 for coco_id in COCO_VEHICLE_NAMES}
        print(f"Umbrella mode: every detected vehicle will be labeled '{requested[0]}'")
    else:
        unknown = [c for c in requested if c not in COCO_VEHICLE_NAMES.values()]
        if unknown:
            raise SystemExit(
                f"Unknown class name(s): {unknown}. "
                f"Supported per-class: {sorted(COCO_VEHICLE_NAMES.values())}. "
                f"Or pass a single umbrella name: {sorted(VEHICLE_UMBRELLA_NAMES)}."
            )
        coco_to_out = {
            coco_id: requested.index(name)
            for coco_id, name in COCO_VEHICLE_NAMES.items()
            if name in requested
        }

    images = sorted([*frames_dir.glob("*.jpg"), *frames_dir.glob("*.png")])
    if not images:
        raise SystemExit(f"No images found in {frames_dir}")

    print(f"Loading {weights}...")
    model = YOLO(weights)

    classes_path = frames_dir / "classes.txt"
    classes_path.write_text("\n".join(requested) + "\n", encoding="utf-8")
    print(f"Wrote {classes_path}: {requested}")
    print(f"Auto-labeling {len(images)} images (conf>={conf})...")

    n_with_boxes = 0
    n_empty = 0
    n_boxes_total = 0
    for i, img_path in enumerate(images, 1):
        result = model(
            img_path,
            conf=conf,
            classes=list(coco_to_out.keys()),
            verbose=False,
        )[0]
        boxes = result.boxes
        lines: list[str] = []
        if boxes is not None and len(boxes) > 0:
            xywhn = boxes.xywhn.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            for (cx, cy, w, h), cid in zip(xywhn, cls):
                out_cid = coco_to_out.get(int(cid))
                if out_cid is None:
                    continue
                lines.append(f"{out_cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        label_path = img_path.with_suffix(".txt")
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        if lines:
            n_with_boxes += 1
            n_boxes_total += len(lines)
        else:
            n_empty += 1
        if i % 50 == 0:
            print(f"  ...{i}/{len(images)}")

    print()
    print(f"Done. {n_with_boxes} images with boxes, {n_empty} empty, "
          f"{n_boxes_total} boxes total ({n_boxes_total / max(1, n_with_boxes):.1f} avg).")
    print(f"Files in {frames_dir}:")
    print(f"  - {len(images)} .jpg")
    print(f"  - {len(images)} .txt (one per image; empty if no detections)")
    print(f"  - 1 classes.txt with names: {requested}")
    print()
    print("Next step in Roboflow:")
    print(f"  1. Open your project, click Upload.")
    print(f"  2. Drag the entire {frames_dir} folder in (images + .txt + classes.txt).")
    print(f"  3. Roboflow detects the labels and imports the boxes. Verify a few,")
    print(f"     fix wrong boxes, click 'Save and Continue'.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=Path, default=Path("data/frames"))
    p.add_argument("--classes", default="car",
                   help="comma-separated class names matching your Roboflow project "
                        "(e.g. 'car' or 'car,motorcycle,bus,truck')")
    p.add_argument("--weights", default="yolo11n.pt")
    p.add_argument("--conf", type=float, default=0.3,
                   help="detection threshold; lower = more boxes (more cleanup), "
                        "higher = fewer boxes (might miss some)")
    args = p.parse_args()
    autolabel(args.frames, args.classes, args.weights, args.conf)


if __name__ == "__main__":
    main()

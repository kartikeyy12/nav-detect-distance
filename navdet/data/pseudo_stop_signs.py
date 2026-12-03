import argparse
import json
import random
from pathlib import Path

import cv2
from ultralytics import YOLO

OUT_ROOT = Path.home() / "data" / "navdet"
WEIGHTS_PATH = Path.home() / "data" / "weights" / "yolo26n.pt"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
COCO_STOP_SIGN_ID = 11
STOP_SIGN_CLASS_ID = 2
BATCH_SIZE = 16


def roadwork_image_paths(split):
    paths = (OUT_ROOT / "images" / split).iterdir()
    return sorted(p for p in paths if p.suffix.lower() == ".jpg" and not p.name.startswith("coco_"))


def label_path_for(image_path):
    return OUT_ROOT / "labels" / image_path.parent.name / f"{image_path.stem}.txt"


def keep_other_classes(label_path):
    if not label_path.exists():
        return []
    lines = label_path.read_text().splitlines()
    return [line for line in lines if not line.startswith(f"{STOP_SIGN_CLASS_ID} ")]


def predict_stop_signs(model, paths, confidence, imgsz):
    found = {}
    for start in range(0, len(paths), BATCH_SIZE):
        batch = paths[start : start + BATCH_SIZE]
        results = model.predict(
            batch,
            classes=[COCO_STOP_SIGN_ID],
            conf=confidence,
            imgsz=imgsz,
            device=0,
            verbose=False,
        )
        for path, result in zip(batch, results, strict=True):
            if len(result.boxes):
                found[path] = list(
                    zip(result.boxes.xywhn.tolist(), result.boxes.conf.tolist(), strict=True)
                )
    return found


def write_labels(path, detections):
    lines = keep_other_classes(label_path_for(path))
    lines += [
        f"{STOP_SIGN_CLASS_ID} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for (x, y, w, h), _ in detections
    ]
    label_path_for(path).write_text("\n".join(lines))


def write_overlays(found, count, rng):
    overlay_dir = OUT_ROOT / "pseudo_overlays"
    overlay_dir.mkdir(exist_ok=True)
    for old in overlay_dir.iterdir():
        old.unlink()
    for path in rng.sample(sorted(found), min(count, len(found))):
        picture = cv2.imread(str(path))
        height, width = picture.shape[:2]
        for (x, y, w, h), confidence in found[path]:
            x0, y0 = int((x - w / 2) * width), int((y - h / 2) * height)
            x1, y1 = int((x + w / 2) * width), int((y + h / 2) * height)
            cv2.rectangle(picture, (x0, y0), (x1, y1), (0, 0, 255), 4)
            cv2.putText(
                picture, f"stop {confidence:.2f}", (x0, max(y0 - 8, 24)), 0, 1.2, (0, 0, 255), 3
            )
        cv2.imwrite(str(overlay_dir / path.name), cv2.resize(picture, (960, 540)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", type=float, default=0.6)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--overlays", type=int, default=50)
    args = parser.parse_args()

    model = YOLO(str(WEIGHTS_PATH))
    summary, all_found = {"confidence_threshold": args.conf, "imgsz": args.imgsz}, {}
    for split in ("train", "val"):
        paths = roadwork_image_paths(split)
        found = predict_stop_signs(model, paths, args.conf, args.imgsz)
        for path in paths:
            write_labels(path, found.get(path, []))
        summary[split] = {
            "images_checked": len(paths),
            "images_with_stop_sign": len(found),
            "boxes": sum(len(d) for d in found.values()),
        }
        all_found |= found
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "pseudo_stop_sign_counts.json").write_text(json.dumps(summary, indent=2))
    write_overlays(all_found, args.overlays, random.Random(0))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

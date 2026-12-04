import argparse
import csv
from collections import Counter
from pathlib import Path

import yaml

from navdet.data.roadwork import CLASS_NAMES

OUT_ROOT = Path.home() / "data" / "navdet"
EVAL_DIR = OUT_ROOT / "eval"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def image_lists():
    val_dir = OUT_ROOT / "images" / "val"
    paths = sorted(val_dir.iterdir())
    roadwork = [p for p in paths if not p.name.startswith("coco_")]
    clean_names = set((OUT_ROOT / "val_clean.txt").read_text().split())
    return {
        "roadwork_val": roadwork,
        "roadwork_val_clean": [p for p in roadwork if p.name in clean_names],
        "coco_val": [p for p in paths if p.name.startswith("coco_")],
    }


def write_yaml(name, paths):
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    list_path = EVAL_DIR / f"{name}.txt"
    list_path.write_text("\n".join(str(p) for p in paths))
    config = {
        "path": str(OUT_ROOT),
        "train": str(list_path),
        "val": str(list_path),
        "names": dict(enumerate(CLASS_NAMES)),
    }
    yaml_path = EVAL_DIR / f"{name}.yaml"
    yaml_path.write_text(yaml.safe_dump(config, sort_keys=False))
    return yaml_path


def count_boxes(paths):
    counts = Counter()
    for path in paths:
        label_path = path.parent.parent.parent / "labels" / path.parent.name / f"{path.stem}.txt"
        for line in label_path.read_text().splitlines():
            counts[CLASS_NAMES[int(line.split()[0])]] += 1
    return counts


def evaluate(model, name, paths, imgsz, batch, device, half=False):
    options = {"half": True} if half else {}
    result = model.val(
        data=str(write_yaml(name, paths)),
        imgsz=imgsz,
        batch=batch,
        device=device,
        plots=False,
        verbose=False,
        project=str(OUT_ROOT / "val_runs"),
        name=name,
        exist_ok=True,
        **options,
    )
    rows = [
        (CLASS_NAMES[class_id], float(result.box.ap50[i]), float(result.box.ap[i]))
        for i, class_id in enumerate(result.box.ap_class_index)
    ]
    if name.startswith("roadwork"):
        rows = [r for r in rows if r[0] != "stop_sign"]
    if not rows:
        return []
    boxes = count_boxes(paths)
    total_boxes = sum(boxes.get(r[0], 0) for r in rows)
    mean_ap50 = sum(r[1] for r in rows) / len(rows)
    mean_ap = sum(r[2] for r in rows) / len(rows)
    rows.append(("all", mean_ap50, mean_ap))
    return [(name, c, total_boxes if c == "all" else boxes.get(c, 0), a50, a) for c, a50, a in rows]


def parse_device(value):
    return int(value) if value.isdigit() else value


def main():
    from ultralytics import YOLO

    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    model = YOLO(args.weights)
    rows = []
    for set_name, paths in image_lists().items():
        rows += evaluate(model, set_name, paths, args.imgsz, args.batch, parse_device(args.device))
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"detector_{args.name}.csv"
    with open(out_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["set", "class", "boxes", "mAP50", "mAP50-95"])
        for set_name, class_name, boxes, ap50, ap in rows:
            writer.writerow([set_name, class_name, boxes, round(ap50, 4), round(ap, 4)])
    print(out_path.read_text())


if __name__ == "__main__":
    main()

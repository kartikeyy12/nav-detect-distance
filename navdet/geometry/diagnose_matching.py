import argparse
import json
from collections import Counter

from navdet.geometry.evaluate_distance import (
    DATAROOT,
    RESULTS_DIR,
    box_iou,
    load_gt_rows,
    visible_in_day,
)

CONFIDENCES = (0.05, 0.1, 0.25)
IOU_LEVELS = (0.5, 0.3, 0.1)


def gt_box(row):
    return (row["left_px"], row["top_px"], row["right_px"], row["bottom_px"])


def covered(detection, gt):
    left, top = max(detection[0], gt[0]), max(detection[1], gt[1])
    right, bottom = min(detection[2], gt[2]), min(detection[3], gt[3])
    inter = max(right - left, 0) * max(bottom - top, 0)
    area = (detection[2] - detection[0]) * (detection[3] - detection[1])
    return inter / area if area > 0 else 0.0


def diagnose_row(row, detections, names):
    gt = gt_box(row)
    same = [d for d in detections if names[d["class"]] == row["class"]]
    result = {}
    for confidence in CONFIDENCES:
        kept = [d for d in same if d["conf"] >= confidence]
        best = max((box_iou(gt, d["box"]) for d in kept), default=0.0)
        for level in IOU_LEVELS:
            result[f"iou{level}_conf{confidence}"] = best >= level
        result[f"inside_conf{confidence}"] = any(covered(d["box"], gt) >= 0.7 for d in kept)
    anywhere = [(box_iou(gt, d["box"]), d) for d in detections if d["conf"] >= CONFIDENCES[0]]
    best_any = max(anywhere, key=lambda item: item[0], default=(0.0, None))
    result["best_any_iou"] = best_any[0]
    result["best_any_class"] = (
        names[best_any[1]["class"]] if best_any[1] and best_any[0] > 0.3 else "none"
    )
    return result


def class_stats(selected, detections_by_image, names):
    outcomes = [diagnose_row(r, detections_by_image[r["image"]], names) for r in selected]
    total = len(outcomes)
    stats = {"gt_boxes": total}
    for key in outcomes[0]:
        if isinstance(outcomes[0][key], bool):
            stats[key] = round(sum(o[key] for o in outcomes) / total, 3)
    missed = [o for o in outcomes if not o["iou0.5_conf0.25"]]
    stats["what_overlaps_missed_boxes"] = dict(Counter(o["best_any_class"] for o in missed))
    return stats


def summarize(rows, detections_by_image, names):
    report = {}
    for class_name in ("cone", "barrier"):
        selected = [r for r in rows if r["class"] == class_name]
        if not selected:
            continue
        report[class_name] = {"all": class_stats(selected, detections_by_image, names)}
        clear = [r for r in selected if visible_in_day(r)]
        if clear:
            report[class_name]["visible_day"] = class_stats(clear, detections_by_image, names)
    return report


def collect(rows, weights, imgsz=640):
    from ultralytics import YOLO

    model = YOLO(weights)
    detections = {}
    for image in sorted({r["image"] for r in rows}):
        result = model.predict(
            str(DATAROOT / image), conf=CONFIDENCES[0], imgsz=imgsz, device=0, verbose=False
        )[0]
        detections[image] = [
            {"class": int(c), "conf": float(s), "box": tuple(b)}
            for c, s, b in zip(
                result.boxes.cls.tolist(),
                result.boxes.conf.tolist(),
                result.boxes.xyxy.tolist(),
                strict=True,
            )
        ]
    return detections, model.names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights", default=str(RESULTS_DIR.parent / "weights" / "yolo26n_navdet.pt")
    )
    parser.add_argument("--imgsz", type=int, nargs="+", default=[640])
    args = parser.parse_args()
    rows = load_gt_rows().to_dict("records")
    report = {}
    for size in args.imgsz:
        detections, names = collect(rows, args.weights, size)
        report[f"imgsz{size}"] = summarize(rows, detections, names)
    (RESULTS_DIR / "matching_diagnosis.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

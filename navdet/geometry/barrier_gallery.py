import argparse
from pathlib import Path

import cv2
import numpy as np

from navdet.geometry.diagnose_matching import CONFIDENCES, collect, gt_box
from navdet.geometry.evaluate_distance import DATAROOT, RESULTS_DIR, load_gt_rows

TILE = (480, 320)
OUTPUT = RESULTS_DIR.parent / "outputs" / "barrier_gallery.jpg"


def crop_window(box, width_px, height_px, margin=1.5, minimum=240):
    left, top, right, bottom = box
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    half_w = max((right - left) * margin, minimum) / 2
    half_h = max((bottom - top) * margin, minimum * TILE[1] / TILE[0]) / 2
    window = [center_x - half_w, center_y - half_h, center_x + half_w, center_y + half_h]
    return [
        int(max(window[0], 0)),
        int(max(window[1], 0)),
        int(min(window[2], width_px)),
        int(min(window[3], height_px)),
    ]


def draw_tile(row, detections, names):
    image = cv2.imread(str(DATAROOT / row["image"]))
    height_px, width_px = image.shape[:2]
    left, top, right, bottom = (int(v) for v in gt_box(row))
    cv2.rectangle(image, (left, top), (right, bottom), (0, 200, 0), 2)
    for detection in detections:
        if detection["conf"] < CONFIDENCES[0]:
            continue
        x1, y1, x2, y2 = (int(v) for v in detection["box"])
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
        label = f"{names[detection['class']]} {detection['conf']:.2f}"
        cv2.putText(
            image, label, (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1
        )
    x1, y1, x2, y2 = crop_window((left, top, right, bottom), width_px, height_px)
    return cv2.resize(image[y1:y2, x1:x2], TILE)


def pick_rows(rows, count):
    chosen = {}
    for row in rows:
        chosen.setdefault(row["image"], row)
    ordered = sorted(chosen.values(), key=lambda r: r["image"])
    indices = np.linspace(0, len(ordered) - 1, min(count, len(ordered))).astype(int)
    return [ordered[i] for i in indices]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights", default=str(RESULTS_DIR.parent / "weights" / "yolo26n_navdet.pt")
    )
    parser.add_argument("--class-name", default="barrier")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--columns", type=int, default=3)
    args = parser.parse_args()
    rows = [r for r in load_gt_rows().to_dict("records") if r["class"] == args.class_name]
    selected = pick_rows(rows, args.count)
    detections, names = collect(selected, args.weights)
    tiles = [draw_tile(r, detections[r["image"]], names) for r in selected]
    while len(tiles) % args.columns:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack(
        [np.hstack(tiles[i : i + args.columns]) for i in range(0, len(tiles), args.columns)]
    )
    OUTPUT.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(OUTPUT), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(Path(OUTPUT), "green = ground truth, red = detections at conf 0.05 and above")


if __name__ == "__main__":
    main()

import csv
import json
import math
import os
import random
import statistics
from collections import Counter
from pathlib import Path

import cv2
import yaml

CLASS_NAMES = ["cone", "barrier", "stop_sign", "drum", "tubular_marker", "vertical_panel", "fence"]
CLASS_ID_BY_SOURCE_ID = {3: 0, 6: 1, 7: 1, 5: 3, 10: 4, 9: 5, 4: 6}
SOURCE_ROOT = Path.home() / "data" / "roadwork"
IMAGE_DIR = SOURCE_ROOT / "images" / "images"
OUT_ROOT = Path.home() / "data" / "navdet"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def is_complete_jpeg(path):
    return path.read_bytes().rstrip(b"\x00").endswith(b"\xff\xd9")


def to_yolo_line(class_id, box, width, height):
    x0, y0 = max(box[0], 0), max(box[1], 0)
    x1, y1 = min(box[0] + box[2], width), min(box[1] + box[3], height)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    center_x, center_y = (x0 + x1) / 2 / width, (y0 + y1) / 2 / height
    box_w, box_h = (x1 - x0) / width, (y1 - y0) / height
    return f"{class_id} {center_x:.6f} {center_y:.6f} {box_w:.6f} {box_h:.6f}"


def convert_split(split):
    path = SOURCE_ROOT / "annotations" / f"instances_{split}_gps_split.json"
    data = json.loads(path.read_text())
    images = {}
    for image in data["images"]:
        file_path = IMAGE_DIR / image["file_name"]
        if file_path.exists() and is_complete_jpeg(file_path):
            images[image["id"]] = image
    lines = {image_id: [] for image_id in images}
    rows = []
    for ann in data["annotations"]:
        class_id = CLASS_ID_BY_SOURCE_ID.get(ann["category_id"])
        image = images.get(ann["image_id"])
        if class_id is None or image is None:
            continue
        line = to_yolo_line(class_id, ann["bbox"], image["width"], image["height"])
        if line:
            lines[image["id"]].append(line)
            rows.append((split, image["file_name"], CLASS_NAMES[class_id], ann["category_id"]))
    return images, lines, rows


def write_split(split, images, lines):
    image_out = OUT_ROOT / "images" / split
    label_out = OUT_ROOT / "labels" / split
    image_out.mkdir(parents=True, exist_ok=True)
    label_out.mkdir(parents=True, exist_ok=True)
    for image_id, image in images.items():
        name = image["file_name"]
        if not (image_out / name).exists():
            os.link(IMAGE_DIR / name, image_out / name)
        (label_out / f"{Path(name).stem}.txt").write_text("\n".join(lines[image_id]))


def write_counts(rows):
    boxes = Counter((split, name) for split, _, name, _ in rows)
    image_names = {}
    for split, file_name, name, _ in rows:
        image_names.setdefault((split, name), set()).add(file_name)
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "dataset_counts.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "class", "images", "boxes"])
        for key, count in sorted(boxes.items()):
            writer.writerow([*key, len(image_names[key]), count])
            print(*key, len(image_names[key]), "images", count, "boxes")


def write_source_ids(rows):
    with open(OUT_ROOT / "source_ids.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "file_name", "class", "source_category_id"])
        writer.writerows(rows)


def video_id(image):
    return image.get("video_info", {}).get("vid_id")


def gps_by_video(images):
    frames = {}
    for image in images.values():
        if video_id(image) and "gps" in image:
            frames.setdefault(video_id(image), []).append(image["gps"])
    return frames


def haversine_m(point_a, point_b):
    lat_a, lon_a, lat_b, lon_b = map(math.radians, (*point_a, *point_b))
    half_chord = math.sin((lat_b - lat_a) / 2) ** 2
    half_chord += math.cos(lat_a) * math.cos(lat_b) * math.sin((lon_b - lon_a) / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(half_chord))


def check_leak(train_images, val_images):
    train_files = {i["file_name"] for i in train_images.values()}
    val_files = {i["file_name"] for i in val_images.values()}
    train_gps, val_gps = gps_by_video(train_images), gps_by_video(val_images)
    shared = sorted(set(train_gps) & set(val_gps))
    gaps_m = [
        min(haversine_m(t, v) for t in train_gps[video] for v in val_gps[video]) for video in shared
    ]
    clean = sorted(i["file_name"] for i in val_images.values() if video_id(i) not in train_gps)
    report = {
        "shared_file_names": len(train_files & val_files),
        "shared_videos": len(shared),
        "val_images": len(val_images),
        "val_images_clean": len(clean),
        "min_gps_gap_m": round(min(gaps_m), 1) if gaps_m else None,
        "median_gps_gap_m": round(statistics.median(gaps_m), 1) if gaps_m else None,
    }
    (RESULTS_DIR / "leak_check.json").write_text(json.dumps(report, indent=2))
    (OUT_ROOT / "val_clean.txt").write_text("\n".join(clean))
    print(report)
    assert report["shared_file_names"] == 0, "same file in train and val"


def write_overlays(split, images, lines, count=20):
    overlay_dir = OUT_ROOT / "overlays"
    overlay_dir.mkdir(exist_ok=True)
    chosen = random.Random(0).sample(sorted(images), min(count, len(images)))
    for image_id in chosen:
        name = images[image_id]["file_name"]
        picture = cv2.imread(str(OUT_ROOT / "images" / split / name))
        height, width = picture.shape[:2]
        for line in lines[image_id]:
            class_id, cx, cy, w, h = line.split()
            x0, y0 = (
                int((float(cx) - float(w) / 2) * width),
                int((float(cy) - float(h) / 2) * height),
            )
            x1, y1 = (
                int((float(cx) + float(w) / 2) * width),
                int((float(cy) + float(h) / 2) * height),
            )
            cv2.rectangle(picture, (x0, y0), (x1, y1), (0, 255, 0), 3)
            cv2.putText(
                picture, CLASS_NAMES[int(class_id)], (x0, max(y0 - 6, 20)), 0, 1.0, (0, 255, 0), 2
            )
        cv2.imwrite(str(overlay_dir / name), cv2.resize(picture, (960, 540)))


def write_data_yaml():
    config = {
        "path": str(OUT_ROOT),
        "train": "images/train",
        "val": "images/val",
        "names": dict(enumerate(CLASS_NAMES)),
    }
    (OUT_ROOT / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def main():
    all_rows, split_images, split_lines = [], {}, {}
    for split in ("train", "val"):
        images, lines, rows = convert_split(split)
        write_split(split, images, lines)
        split_images[split], split_lines[split] = images, lines
        all_rows += rows
        print(split, len(images), "complete images")
    write_counts(all_rows)
    write_source_ids(all_rows)
    check_leak(split_images["train"], split_images["val"])
    write_overlays("train", split_images["train"], split_lines["train"])
    write_data_yaml()


if __name__ == "__main__":
    main()

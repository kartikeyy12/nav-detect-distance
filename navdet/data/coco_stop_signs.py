import argparse
import json
import random
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE_URL = "http://images.cocodataset.org"
COCO_DIR = Path.home() / "data" / "coco"
OUT_ROOT = Path.home() / "data" / "navdet"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
STOP_SIGN_CLASS_ID = 2


def read_annotations(split):
    with zipfile.ZipFile(COCO_DIR / "annotations_trainval2017.zip") as archive:
        return json.loads(archive.read(f"annotations/instances_{split}2017.json"))


def stop_sign_images(data, count, rng):
    stop_sign_id = next(c["id"] for c in data["categories"] if c["name"] == "stop sign")
    boxes_by_image = {}
    for ann in data["annotations"]:
        if ann["category_id"] == stop_sign_id and not ann["iscrowd"]:
            boxes_by_image.setdefault(ann["image_id"], []).append(ann["bbox"])
    images = {i["id"]: i for i in data["images"] if i["id"] in boxes_by_image}
    chosen = sorted(images)
    if count < len(chosen):
        chosen = rng.sample(chosen, count)
    return [(images[i], boxes_by_image[i]) for i in chosen]


def to_label(box, width, height):
    x, y, w, h = box
    center_x, center_y = (x + w / 2) / width, (y + h / 2) / height
    return f"{STOP_SIGN_CLASS_ID} {center_x:.6f} {center_y:.6f} {w / width:.6f} {h / height:.6f}"


def download(url, target):
    if target.exists():
        return
    for attempt in range(6):
        try:
            response = requests.get(url, timeout=(15, 60))
            response.raise_for_status()
            partial = target.with_suffix(".part")
            partial.write_bytes(response.content)
            partial.rename(target)
            return
        except requests.RequestException as error:
            print("retry", url, type(error).__name__, flush=True)
            time.sleep(5 * 2**attempt)
    print("gave up on", url, flush=True)


def fetch_split(split, count, rng):
    image_dir = OUT_ROOT / "images" / split
    label_dir = OUT_ROOT / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    jobs, box_count = [], 0
    for image, boxes in stop_sign_images(read_annotations(split), count, rng):
        lines = [
            to_label(b, image["width"], image["height"]) for b in boxes if b[2] >= 2 and b[3] >= 2
        ]
        if not lines:
            continue
        stem = f"coco_{image['file_name'][:-4]}"
        (label_dir / f"{stem}.txt").write_text("\n".join(lines))
        box_count += len(lines)
        jobs.append((f"{BASE_URL}/{split}2017/{image['file_name']}", image_dir / f"{stem}.jpg"))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda job: download(*job), jobs))
    return {"split": split, "images": len(jobs), "boxes": box_count}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    counts = [fetch_split("val", 10**9, rng), fetch_split("train", args.train, rng)]
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "coco_stop_sign_counts.json").write_text(json.dumps(counts, indent=2))
    print(counts)


if __name__ == "__main__":
    main()

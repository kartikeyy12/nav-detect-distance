import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from remotezip import RemoteZip

IMAGES_URL = "https://ndownloader.figshare.com/files/47217577"
TARGET_CATEGORY_IDS = {3, 6, 7}


def pick_file_names(annotation_path, count, available_names, rng):
    data = json.loads(Path(annotation_path).read_text())
    name_by_id = {image["id"]: image["file_name"] for image in data["images"]}
    ids_with_target = {
        a["image_id"] for a in data["annotations"] if a["category_id"] in TARGET_CATEGORY_IDS
    }
    names = sorted(n for i in ids_with_target if (n := name_by_id[i]) in available_names)
    return rng.sample(names, min(count, len(names)))


def fetch_chunk(members, out_dir):
    archive = RemoteZip(IMAGES_URL, timeout=(15, 60))
    for member in members:
        expected_bytes = archive.getinfo(member).file_size
        target = out_dir / member
        for attempt in range(8):
            if target.exists() and target.stat().st_size == expected_bytes:
                break
            try:
                archive.extract(member, out_dir)
            except Exception as error:  # noqa: BLE001
                wait_s = min(5 * 2**attempt, 120)
                print(
                    "retry",
                    member,
                    type(error).__name__,
                    str(error)[:80],
                    "wait",
                    wait_s,
                    flush=True,
                )
                time.sleep(wait_s)
        else:
            print("gave up on", member, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=1800)
    parser.add_argument("--val", type=int, default=500)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = Path.home() / "data" / "roadwork"
    out_dir = root / "images"
    rng = random.Random(args.seed)

    with RemoteZip(IMAGES_URL, timeout=(15, 60)) as archive:
        member_by_name = {Path(n).name: n for n in archive.namelist() if n.lower().endswith(".jpg")}
        print(len(member_by_name), "jpg files in images.zip")
        selected = {}
        for split, count in (("train", args.train), ("val", args.val)):
            annotation_path = root / "annotations" / f"instances_{split}_gps_split.json"
            selected[split] = pick_file_names(annotation_path, count, member_by_name, rng)
            (root / f"subset_{split}.txt").write_text("\n".join(selected[split]))
        members = [member_by_name[n] for names in selected.values() for n in names]
        total_gb = sum(archive.getinfo(m).file_size for m in members) / 1e9
    print(len(selected["train"]), "train,", len(selected["val"]), "val,", round(total_gb, 2), "GB")
    if args.dry_run:
        return

    rng.shuffle(members)
    out_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        list(
            pool.map(
                lambda i: fetch_chunk(members[i :: args.workers], out_dir), range(args.workers)
            )
        )
    print("done")


if __name__ == "__main__":
    main()

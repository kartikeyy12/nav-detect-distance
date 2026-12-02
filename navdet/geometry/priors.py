import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from nuscenes.utils.splits import mini_train, mini_val

CLASS_BY_CATEGORY = {"movable_object.trafficcone": "cone", "movable_object.barrier": "barrier"}
RESULTS_PATH = Path(__file__).resolve().parents[2] / "results" / "height_priors.json"


def read_table(table_dir, name):
    return json.loads((table_dir / f"{name}.json").read_text())


def collect_heights(dataroot):
    table_dir = Path(dataroot) / "v1.0-trainval"
    mini_scene_names = set(mini_train) | set(mini_val)
    assert len(mini_scene_names) == 10
    scene_name = {s["token"]: s["name"] for s in read_table(table_dir, "scene")}
    scene_of_sample = {
        s["token"]: scene_name[s["scene_token"]] for s in read_table(table_dir, "sample")
    }
    category_name = {c["token"]: c["name"] for c in read_table(table_dir, "category")}
    class_of_instance = {
        i["token"]: CLASS_BY_CATEGORY.get(category_name[i["category_token"]])
        for i in read_table(table_dir, "instance")
    }
    heights, used_scenes = defaultdict(list), set()
    for ann in read_table(table_dir, "sample_annotation"):
        class_name = class_of_instance[ann["instance_token"]]
        scene = scene_of_sample[ann["sample_token"]]
        if class_name is None or scene in mini_scene_names:
            continue
        heights[class_name].append(ann["size"][2])
        used_scenes.add(scene)
    assert not used_scenes & mini_scene_names
    return heights, len(used_scenes)


def summarize(values):
    values = np.asarray(values)
    median = float(np.median(values))
    std = float(values.std())
    return {
        "count": len(values),
        "median_m": round(median, 3),
        "mean_m": round(float(values.mean()), 3),
        "std_m": round(std, 3),
        "relative_std": round(std / median, 3),
        "p05_m": round(float(np.percentile(values, 5)), 3),
        "p95_m": round(float(np.percentile(values, 95)), 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", default=str(Path.home() / "data" / "nuscenes"))
    args = parser.parse_args()
    heights, scene_count = collect_heights(args.dataroot)
    report = {
        "scenes_used": scene_count,
        "mini_scenes_excluded": 10,
        "classes": {name: summarize(values) for name, values in heights.items()},
    }
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

import csv
from collections import Counter
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import BoxVisibility, view_points

from navdet.geometry.occlusion import occlusion_fraction
from navdet.geometry.priors import CLASS_BY_CATEGORY

DATAROOT = Path.home() / "data" / "nuscenes"
RESULTS_PATH = Path(__file__).resolve().parents[2] / "results" / "nuscenes_mini_gt.csv"
SIDE_FACES = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 3, 4, 7), (1, 2, 5, 6)]
BOTTOM_CORNERS = [2, 3, 6, 7]
MIN_CORNER_DEPTH_M = 0.5
EDGE_MARGIN_PX = 3
GOOD_VISIBILITY = {"v60-80", "v80-100"}
MIN_HEIGHT_PX = 20
OCCLUDER_PREFIXES = ("vehicle.", "human.pedestrian.")


def project_box(box, intrinsic, width_px, height_px):
    corners = box.corners()
    if corners[2].min() < MIN_CORNER_DEPTH_M:
        return None
    pixels = view_points(corners, intrinsic, normalize=True)[:2]
    left, top = pixels.min(axis=1)
    right, bottom = pixels.max(axis=1)
    if right < 0 or left > width_px or bottom < 0 or top > height_px:
        return None
    near_face_depth_m = min(corners[2, list(face)].mean() for face in SIDE_FACES)
    ground_x_m, ground_y_m, ground_z_m = corners[:, BOTTOM_CORNERS].mean(axis=1)
    center_x_m, _, center_depth_m = box.center
    return {
        "left_px": left,
        "top_px": top,
        "right_px": right,
        "bottom_px": bottom,
        "height_px": bottom - top,
        "truncated": bool(left < 0 or top < 0 or right > width_px or bottom > height_px),
        "bottom_truncated": bool(bottom > height_px - EDGE_MARGIN_PX),
        "depth_center_m": center_depth_m,
        "depth_near_face_m": near_face_depth_m,
        "lateral_m": center_x_m,
        "range_center_m": np.hypot(center_x_m, center_depth_m),
        "ground_x_m": ground_x_m,
        "ground_y_m": ground_y_m,
        "ground_z_m": ground_z_m,
    }


def rounded(row):
    return {k: v if isinstance(v, bool) else round(float(v), 3) for k, v in row.items()}


def range_bin(depth_m):
    for low, high in ((0, 10), (10, 20), (20, 30)):
        if depth_m < high:
            return f"{low}-{high}"
    return "30+"


def main():
    nusc = NuScenes(version="v1.0-mini", dataroot=str(DATAROOT), verbose=False)
    scene_name = {s["token"]: s["name"] for s in nusc.scene}
    night_scene = {s["name"] for s in nusc.scene if "night" in s["description"].lower()}
    visibility_level = {v["token"]: v["level"] for v in nusc.visibility}
    rows = []
    for sample in nusc.sample:
        cam_token = sample["data"]["CAM_FRONT"]
        cam = nusc.get("sample_data", cam_token)
        calib = nusc.get("calibrated_sensor", cam["calibrated_sensor_token"])
        image_path, boxes, intrinsic = nusc.get_sample_data(
            cam_token, box_vis_level=BoxVisibility.NONE
        )
        occluders = [
            geometry
            for box in boxes
            if box.name.startswith(OCCLUDER_PREFIXES)
            and (geometry := project_box(box, intrinsic, cam["width"], cam["height"]))
        ]
        for box in boxes:
            class_name = CLASS_BY_CATEGORY.get(box.name)
            geometry = (
                project_box(box, intrinsic, cam["width"], cam["height"]) if class_name else None
            )
            if geometry is None:
                continue
            annotation = nusc.get("sample_annotation", box.token)
            rows.append(
                {
                    "scene": scene_name[sample["scene_token"]],
                    "sample_token": sample["token"],
                    "annotation_token": box.token,
                    "instance_token": annotation["instance_token"],
                    "image": str(Path(image_path).relative_to(DATAROOT)),
                    "class": class_name,
                    "visibility": visibility_level.get(annotation["visibility_token"], ""),
                    "num_lidar_pts": annotation["num_lidar_pts"],
                    "night": scene_name[sample["scene_token"]] in night_scene,
                    "occlusion": round(occlusion_fraction(geometry, occluders), 3),
                    "focal_px": round(calib["camera_intrinsic"][0][0], 3),
                    "cx_px": round(calib["camera_intrinsic"][0][2], 3),
                    "cy_px": round(calib["camera_intrinsic"][1][2], 3),
                    **rounded(geometry),
                }
            )
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    with open(RESULTS_PATH, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    kept = [
        r for r in rows if r["visibility"] in GOOD_VISIBILITY and r["height_px"] >= MIN_HEIGHT_PX
    ]
    print(len(rows), "objects in CAM_FRONT,", len(kept), "after visibility and height filters")
    print("scenes with objects:", len({r["scene"] for r in rows}))
    for class_name in ("cone", "barrier"):
        counts = Counter(range_bin(r["depth_center_m"]) for r in kept if r["class"] == class_name)
        print(class_name, dict(sorted(counts.items())))
    print("bottom truncated:", sum(r["bottom_truncated"] for r in rows))


if __name__ == "__main__":
    main()

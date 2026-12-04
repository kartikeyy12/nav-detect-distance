import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from navdet.geometry.bev import scene_cameras
from navdet.geometry.distance import ground_depth_m, size_depth_m
from navdet.geometry.fusion import fuse_log, ground_variance, size_variance
from navdet.geometry.ground import fit_ground_plane

DATAROOT = Path.home() / "data" / "nuscenes"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
GROUND_PREFIXES = ("vehicle.", "human.pedestrian.", "movable_object.")
BOTTOM_CORNERS = [2, 3, 6, 7]
GOOD_VISIBILITY = ("v60-80", "v80-100")
MIN_HEIGHT_PX = 20
BIN_EDGES_M = [0, 10, 20, 30, 1000]
BIN_LABELS = ["0-10", "10-20", "20-30", "30+"]
THIN_OBJECTS = 10
ESTIMATORS = ["size", "ground_calib", "fused_calib", "ground_fit"]
GT_COLUMNS = ["depth_center_m", "depth_near_face_m"]
CLASS_IDS = {"cone": 0, "barrier": 1}
MATCH_IOU = 0.5
EDGE_PX = 2


def ground_points_by_scene(nusc):
    from nuscenes.utils.geometry_utils import BoxVisibility

    scene_name = {s["token"]: s["name"] for s in nusc.scene}
    points = {}
    for sample in nusc.sample:
        _, boxes, _ = nusc.get_sample_data(
            sample["data"]["CAM_FRONT"], box_vis_level=BoxVisibility.NONE
        )
        for box in boxes:
            if not box.name.startswith(GROUND_PREFIXES):
                continue
            bottom = box.corners()[:, BOTTOM_CORNERS].mean(axis=1)
            if 3 < bottom[2] < 70:
                points.setdefault(scene_name[sample["scene_token"]], []).append(bottom)
    return {scene: np.array(p) for scene, p in points.items() if len(p) >= 30}


def depth_from_bottom(focal_px, height_m, pitch_rad, bottom_px, cy_px):
    try:
        depth_m = ground_depth_m(focal_px, height_m, pitch_rad, bottom_px, cy_px)
    except ValueError:
        return np.nan
    return depth_m if depth_m > 0 else np.nan


def estimate_row(row, camera, fit, priors):
    prior = priors[row["class"]]
    focal_px = row["focal_px"]
    size_m = np.nan
    if not row["truncated"]:
        size_m = size_depth_m(focal_px, prior["median_m"], row["height_px"])
    size_var = size_variance(prior["relative_std"], row["height_px"])
    ground_m, ground_var, fit_m = np.nan, np.nan, np.nan
    if not row["bottom_truncated"]:
        ground_m = depth_from_bottom(
            focal_px, camera.height_m, camera.pitch_rad, row["bottom_px"], row["cy_px"]
        )
        if not np.isnan(ground_m):
            ground_var = ground_variance(ground_m, focal_px, camera.height_m)
        if fit:
            fit_m = depth_from_bottom(
                focal_px, fit["camera_height_m"], fit["pitch_rad"], row["bottom_px"], row["cy_px"]
            )
    return {
        "size": size_m,
        "ground_calib": ground_m,
        "fused_calib": fuse_log(size_m, size_var, ground_m, ground_var),
        "ground_fit": fit_m,
    }


def bootstrap_ci(instances, errors, rng, resamples=1000):
    groups = [g.abs().to_numpy() for _, g in errors.groupby(instances)]
    if len(groups) < 3:
        return np.nan, np.nan
    medians = []
    for _ in range(resamples):
        picks = rng.integers(0, len(groups), len(groups))
        medians.append(np.median(np.concatenate([groups[i] for i in picks])))
    return tuple(np.percentile(medians, [2.5, 97.5]))


def summarize(frame, rng):
    rows = []
    for class_name in ("cone", "barrier"):
        subset = frame[frame["class"] == class_name]
        for gt_column in GT_COLUMNS:
            bins = pd.cut(subset[gt_column], BIN_EDGES_M, right=False, labels=BIN_LABELS)
            for label in BIN_LABELS:
                for estimator in ESTIMATORS:
                    part = subset[(bins == label) & subset[estimator].notna()]
                    if part.empty:
                        continue
                    errors = (part[estimator] - part[gt_column]) / part[gt_column]
                    low, high = bootstrap_ci(part["instance_token"], errors, rng)
                    objects = part["instance_token"].nunique()
                    rows.append(
                        {
                            "class": class_name,
                            "gt": gt_column,
                            "range_m": label,
                            "estimator": estimator,
                            "boxes": len(part),
                            "objects": objects,
                            "thin": objects < THIN_OBJECTS,
                            "median_abs_err_pct": round(100 * errors.abs().median(), 1),
                            "ci95_low_pct": round(100 * low, 1),
                            "ci95_high_pct": round(100 * high, 1),
                            "bias_pct": round(100 * errors.median(), 1),
                        }
                    )
    return pd.DataFrame(rows)


def main_rows(table):
    cone = (table["class"] == "cone") & (table["gt"] == "depth_center_m")
    barrier = (table["class"] == "barrier") & (table["gt"] == "depth_near_face_m")
    return table[cone | barrier]


def load_gt_rows():
    rows = pd.read_csv(RESULTS_DIR / "nuscenes_mini_gt.csv")
    keep = rows["visibility"].isin(GOOD_VISIBILITY) & (rows["height_px"] >= MIN_HEIGHT_PX)
    return rows[keep].reset_index(drop=True)


def box_iou(box_a, box_b):
    left, top = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    right, bottom = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(right - left, 0) * max(bottom - top, 0)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / (area_a + area_b - inter) if inter > 0 else 0.0


def match_boxes(gt_rows, detections, min_iou=MATCH_IOU):
    used, pairs = set(), []
    for index, row in enumerate(gt_rows):
        gt_box = (row["left_px"], row["top_px"], row["right_px"], row["bottom_px"])
        best, best_iou = None, min_iou
        for j, (class_id, box) in enumerate(detections):
            if j in used or class_id != CLASS_IDS[row["class"]]:
                continue
            score = box_iou(gt_box, box)
            if score >= best_iou:
                best, best_iou = j, score
        if best is not None:
            used.add(best)
            pairs.append((index, best))
    return pairs


def detected_geometry(box, width_px, height_px):
    left, top, right, bottom = box
    return {
        "left_px": left,
        "top_px": top,
        "right_px": right,
        "bottom_px": bottom,
        "height_px": bottom - top,
        "truncated": bool(
            left <= EDGE_PX
            or top <= EDGE_PX
            or right >= width_px - EDGE_PX
            or bottom >= height_px - 3
        ),
        "bottom_truncated": bool(bottom >= height_px - 3),
    }


def detected_rows(rows, weights, confidence):
    from ultralytics import YOLO

    model = YOLO(weights)
    matched, totals = [], {"cone": [0, 0], "barrier": [0, 0]}
    for image, group in rows.groupby("image"):
        result = model.predict(
            str(DATAROOT / image), conf=confidence, imgsz=640, device=0, verbose=False
        )[0]
        height_px, width_px = result.orig_shape
        detections = [
            (int(c), tuple(b))
            for c, b in zip(result.boxes.cls.tolist(), result.boxes.xyxy.tolist(), strict=True)
        ]
        gt_rows = group.to_dict("records")
        for row in gt_rows:
            totals[row["class"]][1] += 1
        for gt_index, det_index in match_boxes(gt_rows, detections):
            row = gt_rows[gt_index]
            totals[row["class"]][0] += 1
            matched.append(
                {**row, **detected_geometry(detections[det_index][1], width_px, height_px)}
            )
    summary = {
        name: {"gt_boxes": total, "matched": hit, "recall": round(hit / total, 3)}
        for name, (hit, total) in totals.items()
        if total
    }
    return pd.DataFrame(matched), summary


def geometry_checks(nusc, cameras, fits, rows):
    scenes = {}
    for scene in nusc.scene:
        name = scene["name"]
        camera, fit = cameras[name], fits.get(name)
        scenes[name] = {
            "location": nusc.get("log", scene["log_token"])["location"],
            "mount_height_m": round(camera.height_m, 3),
            "mount_pitch_deg": round(math.degrees(camera.pitch_rad), 2),
            "fit_height_m": round(fit["camera_height_m"], 3) if fit else None,
            "fit_pitch_deg": round(math.degrees(fit["pitch_rad"]), 2) if fit else None,
            "fit_inliers": fit["inliers"] if fit else None,
        }
    differences = [
        fits[name]["pitch_rad"] - cameras[name].pitch_rad for name in fits if name in cameras
    ]
    priors = json.loads((RESULTS_DIR / "height_priors.json").read_text())["classes"]
    clean = rows[~rows["truncated"]].copy()
    clean["annotation_height_m"] = clean["annotation_token"].map(
        lambda token: nusc.get("sample_annotation", token)["size"][2]
    )
    clean["implied_height_m"] = clean["height_px"] * clean["depth_center_m"] / clean["focal_px"]
    heights = {}
    for name in ("cone", "barrier"):
        part = clean[clean["class"] == name]
        heights[name] = {
            "prior_median_m": priors[name]["median_m"],
            "mini_annotation_median_m": round(float(part["annotation_height_m"].median()), 3),
            "mini_implied_from_pixels_median_m": round(float(part["implied_height_m"].median()), 3),
            "boxes": len(part),
            "objects": int(part["instance_token"].nunique()),
        }
    return {
        "scenes": scenes,
        "pitch_fit_minus_mount_rms_deg": round(
            math.degrees(math.sqrt(np.mean(np.square(differences)))), 2
        ),
        "heights": heights,
    }


def run_gt_boxes(nusc, rows, priors):
    cameras = scene_cameras(nusc)
    fits = {s: fit_ground_plane(p) for s, p in ground_points_by_scene(nusc).items()}
    (RESULTS_DIR / "ground_fits_mini.json").write_text(json.dumps(fits, indent=2))
    (RESULTS_DIR / "geometry_checks.json").write_text(
        json.dumps(geometry_checks(nusc, cameras, fits, rows), indent=2)
    )
    return cameras, fits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--boxes", choices=["gt", "detected"], default="gt")
    parser.add_argument(
        "--weights", default=str(RESULTS_DIR.parent / "weights" / "yolo26n_navdet.pt")
    )
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version="v1.0-mini", dataroot=str(DATAROOT), verbose=False)
    priors = json.loads((RESULTS_DIR / "height_priors.json").read_text())["classes"]
    rows = load_gt_rows()
    cameras, fits = run_gt_boxes(nusc, rows, priors)
    suffix = "mini"
    if args.boxes == "detected":
        rows, summary = detected_rows(rows, args.weights, args.conf)
        (RESULTS_DIR / "detected_matching.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        suffix = "detected_mini"
    estimates = pd.DataFrame(
        [
            estimate_row(r, cameras[r["scene"]], fits.get(r["scene"]), priors)
            for r in rows.to_dict("records")
        ]
    )
    table = summarize(pd.concat([rows, estimates], axis=1), np.random.default_rng(0))
    table.to_csv(RESULTS_DIR / f"distance_error_{suffix}.csv", index=False)
    print(main_rows(table).drop(columns="gt").to_string(index=False))


if __name__ == "__main__":
    main()

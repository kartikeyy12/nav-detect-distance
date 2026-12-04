import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from navdet.data.nuscenes_frames import camera_pose, depth_in_camera
from navdet.geometry.bev import save_preview

DATAROOT = Path.home() / "data" / "nuscenes"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
DOCS_DIR = Path(__file__).resolve().parents[2] / "docs"
GOOD_VISIBILITY = ("v60-80", "v80-100")
MIN_HEIGHT_PX = 40
SWEEP_STEP = 3
STATIC_MOVE_M = 0.3
MIN_EXPANSION = 0.02
MIN_HAT = 0.002
MIN_PIXELS = 25


def farneback(gray_a, gray_b):
    return cv2.calcOpticalFlowFarneback(gray_a, gray_b, None, 0.5, 4, 21, 3, 7, 1.5, 0)


def affine_expansion(flow, box_xyxy, margin=0.1):
    left, top, right, bottom = box_xyxy
    pad_x, pad_y = (right - left) * margin, (bottom - top) * margin
    x0, x1 = max(math.ceil(left + pad_x), 0), min(int(right - pad_x), flow.shape[1])
    y0, y1 = max(math.ceil(top + pad_y), 0), min(int(bottom - pad_y), flow.shape[0])
    if (x1 - x0) * (y1 - y0) < MIN_PIXELS:
        return float("nan")
    ys, xs = np.mgrid[y0:y1, x0:x1]
    design = np.column_stack(
        [np.ones(xs.size), xs.ravel() - (left + right) / 2, ys.ravel() - (top + bottom) / 2]
    )
    patch = flow[y0:y1, x0:x1].reshape(-1, 2)
    u_coeffs = np.linalg.lstsq(design, patch[:, 0], rcond=None)[0]
    v_coeffs = np.linalg.lstsq(design, patch[:, 1], rcond=None)[0]
    return float((u_coeffs[1] + v_coeffs[2]) / 2)


def flow_to_bgr(flow):
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((*flow.shape[:2], 3), dtype=np.uint8)
    hsv[..., 0] = (angle * 90 / np.pi).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(magnitude * 12, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def time_to_collision_s(expansion, dt_s):
    if not expansion > MIN_HAT:
        return float("nan")
    return dt_s * (1 / expansion + 1)


def advance(nusc, token, steps):
    for _ in range(steps):
        token = nusc.get("sample_data", token)["next"]
        if not token:
            return None
    return token


def is_static(nusc, annotation):
    if not annotation["next"]:
        return False
    following = nusc.get("sample_annotation", annotation["next"])
    shift = np.array(following["translation"]) - np.array(annotation["translation"])
    return float(np.linalg.norm(shift)) < STATIC_MOVE_M


def evaluate_keyframe(nusc, rows, scene_name):
    sample = nusc.get("sample", rows.iloc[0]["sample_token"])
    token_a = sample["data"]["CAM_FRONT"]
    token_b = advance(nusc, token_a, SWEEP_STEP)
    if token_b is None:
        return [], None
    record_a, record_b = nusc.get("sample_data", token_a), nusc.get("sample_data", token_b)
    path_a, path_b = DATAROOT / record_a["filename"], DATAROOT / record_b["filename"]
    if not (path_a.exists() and path_b.exists()):
        return [], None
    pose_a, pose_b = camera_pose(nusc, token_a), camera_pose(nusc, token_b)
    dt_s = (record_b["timestamp"] - record_a["timestamp"]) / 1e6
    candidates = []
    for row in rows.to_dict("records"):
        annotation = nusc.get("sample_annotation", row["annotation_token"])
        if not is_static(nusc, annotation):
            continue
        depth_a = depth_in_camera(pose_a, annotation["translation"])
        depth_b = depth_in_camera(pose_b, annotation["translation"])
        if depth_b < 0.5 or depth_a / depth_b - 1 <= MIN_EXPANSION:
            continue
        candidates.append((row, depth_a, depth_b))
    if not candidates:
        return [], None
    flow = farneback(
        cv2.imread(str(path_a), cv2.IMREAD_GRAYSCALE), cv2.imread(str(path_b), cv2.IMREAD_GRAYSCALE)
    )
    out = []
    for row, depth_a, depth_b in candidates:
        box = [row[k] for k in ("left_px", "top_px", "right_px", "bottom_px")]
        expansion_gt = depth_a / depth_b - 1
        expansion_hat = affine_expansion(flow, box)
        out.append(
            {
                "scene": scene_name,
                "class": row["class"],
                "instance_token": row["instance_token"],
                "sample_token": row["sample_token"],
                "depth_m": depth_a,
                "s_gt": expansion_gt,
                "s_hat": expansion_hat,
                "ttc_gt_s": time_to_collision_s(expansion_gt, dt_s),
                "ttc_hat_s": time_to_collision_s(expansion_hat, dt_s),
                "box": box,
            }
        )
    return out, flow


def clean(value):
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else value


def summarize_part(part):
    if part.empty:
        return {"boxes": 0, "objects": 0}
    valid = part.dropna(subset=["s_hat"])
    ttc = part.dropna(subset=["ttc_hat_s"])
    result = {
        "boxes": len(part),
        "objects": int(part["instance_token"].nunique()),
        "spearman_s_hat_vs_s_gt": clean(
            round(float(valid["s_hat"].corr(valid["s_gt"], method="spearman")), 3)
        ),
        "median_abs_rel_err_expansion": clean(
            round(float(((valid["s_hat"] - valid["s_gt"]).abs() / valid["s_gt"]).median()), 3)
        ),
        "median_abs_rel_err_ttc": clean(
            round(float(((ttc["ttc_hat_s"] - ttc["ttc_gt_s"]).abs() / ttc["ttc_gt_s"]).median()), 3)
            if len(ttc)
            else None
        ),
        "fraction_s_hat_positive": round(float((valid["s_hat"] > 0).mean()), 3),
    }
    return result


def summarize(table):
    summary = summarize_part(table)
    summary["0-20 m"] = summarize_part(table[table["depth_m"] < 20])
    summary["20+ m"] = summarize_part(table[table["depth_m"] >= 20])
    return summary


def draw_example(path, flow, records):
    canvas = flow_to_bgr(flow)
    for record in records:
        left, top, right, bottom = (int(v) for v in record["box"])
        cv2.rectangle(canvas, (left, top), (right, bottom), (255, 255, 255), 2)
        text = f"{record['s_hat']:.2f}/{record['s_gt']:.2f}"
        cv2.putText(
            canvas,
            text,
            (left, max(top - 6, 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
        )
    save_preview(path, canvas)


def main():
    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version="v1.0-mini", dataroot=str(DATAROOT), verbose=False)
    rows = pd.read_csv(RESULTS_DIR / "nuscenes_mini_gt.csv")
    keep = rows["visibility"].isin(GOOD_VISIBILITY) & (rows["height_px"] >= MIN_HEIGHT_PX)
    rows = rows[keep & ~rows["truncated"].astype(bool)]
    records, best = [], (0, None, None)
    for sample_token, group in rows.groupby("sample_token"):
        found, flow = evaluate_keyframe(nusc, group, group.iloc[0]["scene"])
        records += found
        if len(found) > best[0]:
            best = (len(found), flow, found)
    if not records:
        raise SystemExit("no usable keyframes")
    table = pd.DataFrame(records)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.drop(columns=["box", "sample_token"]).round(4).to_csv(
        RESULTS_DIR / "flow_expansion_mini.csv", index=False
    )
    summary = summarize(table)
    (RESULTS_DIR / "flow_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    draw_example(DOCS_DIR / "flow_example.jpg", best[1], best[2])


if __name__ == "__main__":
    main()

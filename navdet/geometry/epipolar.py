import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from navdet.data.nuscenes_frames import camera_chain, camera_pose, relative_pose
from navdet.geometry.bev import save_preview

DATAROOT = Path.home() / "data" / "nuscenes"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
DOCS_DIR = Path(__file__).resolve().parents[2] / "docs"
PAIR_GAP = 3
PAIRS_PER_SCENE = 12
MIN_BASELINE_M = 1.0
MIN_MATCHES = 20
RATIO = 0.75
RANSAC_THRESHOLD_PX = 1.0
MASK_BOTTOM_FRACTION = 0.15
LINES_DRAWN = 10
METRICS = [
    "baseline_m",
    "inliers",
    "sampson_est_px",
    "sampson_gt_px",
    "rotation_error_deg",
    "direction_error_deg",
]


def skew(vector):
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def fundamental_from_pose(intrinsic, rotation, translation):
    essential = skew(np.asarray(translation).ravel()) @ rotation
    inverse = np.linalg.inv(intrinsic)
    return inverse.T @ essential @ inverse


def sampson_distance(fundamental, points_a, points_b):
    a = np.column_stack([points_a, np.ones(len(points_a))])
    b = np.column_stack([points_b, np.ones(len(points_b))])
    f_a = a @ fundamental.T
    f_b = b @ fundamental
    numerator = np.sum(b * f_a, axis=1) ** 2
    denominator = f_a[:, 0] ** 2 + f_a[:, 1] ** 2 + f_b[:, 0] ** 2 + f_b[:, 1] ** 2
    return np.sqrt(numerator / denominator)


def rotation_error_deg(rotation_a, rotation_b):
    cosine = (np.trace(rotation_a.T @ rotation_b) - 1) / 2
    return math.degrees(math.acos(np.clip(cosine, -1.0, 1.0)))


def direction_error_deg(translation_a, translation_b):
    a, b = np.asarray(translation_a).ravel(), np.asarray(translation_b).ravel()
    cosine = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    return math.degrees(math.acos(np.clip(cosine, -1.0, 1.0)))


def detect(gray):
    mask = np.full(gray.shape, 255, dtype=np.uint8)
    mask[int(gray.shape[0] * (1 - MASK_BOTTOM_FRACTION)) :] = 0
    return cv2.SIFT_create().detectAndCompute(gray, mask)


def match(descriptors_a, descriptors_b):
    pairs = cv2.BFMatcher().knnMatch(descriptors_a, descriptors_b, k=2)
    return [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO * p[1].distance]


def measure_pair(gray_a, gray_b, intrinsic, rotation, translation):
    keypoints_a, descriptors_a = detect(gray_a)
    keypoints_b, descriptors_b = detect(gray_b)
    if descriptors_a is None or descriptors_b is None:
        return None
    matches = match(descriptors_a, descriptors_b)
    if len(matches) < MIN_MATCHES:
        return None
    points_a = np.float32([keypoints_a[m.queryIdx].pt for m in matches])
    points_b = np.float32([keypoints_b[m.trainIdx].pt for m in matches])
    fundamental, mask = cv2.findFundamentalMat(
        points_a, points_b, cv2.FM_RANSAC, RANSAC_THRESHOLD_PX, 0.999
    )
    essential, _ = cv2.findEssentialMat(
        points_a, points_b, intrinsic, cv2.RANSAC, 0.999, RANSAC_THRESHOLD_PX
    )
    if fundamental is None or mask is None or essential is None:
        return None
    fundamental = fundamental[:3]
    inliers = mask.ravel().astype(bool)
    inlier_a, inlier_b = points_a[inliers], points_b[inliers]
    _, rotation_est, translation_est, _ = cv2.recoverPose(
        essential[:3], inlier_a, inlier_b, intrinsic
    )
    truth = fundamental_from_pose(intrinsic, rotation, translation)
    return {
        "matches": len(matches),
        "inliers": int(inliers.sum()),
        "sampson_est_px": float(np.median(sampson_distance(fundamental, inlier_a, inlier_b))),
        "sampson_gt_px": float(np.median(sampson_distance(truth, inlier_a, inlier_b))),
        "rotation_error_deg": rotation_error_deg(rotation_est, rotation),
        "direction_error_deg": direction_error_deg(translation_est, translation),
        "_fundamental": fundamental,
        "_truth": truth,
        "_points_a": inlier_a,
        "_points_b": inlier_b,
    }


def draw_lines(image, lines, color):
    width = image.shape[1]
    for a, b, c in lines:
        if abs(b) < 1e-9:
            continue
        cv2.line(image, (0, int(-c / b)), (width, int(-(c + a * width) / b)), color, 2)


def draw_example(path, image_b, result):
    count = len(result["_points_a"])
    picks = np.linspace(0, count - 1, min(LINES_DRAWN, count)).astype(int)
    points_a = result["_points_a"][picks].reshape(-1, 1, 2)
    canvas = image_b.copy()
    for key, color in (("_truth", (0, 200, 0)), ("_fundamental", (0, 0, 255))):
        lines = cv2.computeCorrespondEpilines(points_a, 1, result[key]).reshape(-1, 3)
        draw_lines(canvas, lines, color)
    for x, y in result["_points_b"][picks]:
        cv2.circle(canvas, (int(x), int(y)), 7, (255, 255, 0), -1)
    save_preview(path, canvas)


def pair_indices(length):
    last = length - PAIR_GAP - 1
    if last < 0:
        return []
    count = min(PAIRS_PER_SCENE, last + 1)
    return sorted(set(np.linspace(0, last, count).astype(int).tolist()))


def run_scene(nusc, scene):
    records = []
    chain = camera_chain(nusc, scene["token"])
    for index in pair_indices(len(chain)):
        token_a, token_b = chain[index], chain[index + PAIR_GAP]
        path_a = DATAROOT / nusc.get("sample_data", token_a)["filename"]
        path_b = DATAROOT / nusc.get("sample_data", token_b)["filename"]
        if not (path_a.exists() and path_b.exists()):
            continue
        pose_a, pose_b = camera_pose(nusc, token_a), camera_pose(nusc, token_b)
        rotation, translation = relative_pose(pose_a, pose_b)
        baseline_m = float(np.linalg.norm(translation))
        if baseline_m < MIN_BASELINE_M:
            continue
        gray_a = cv2.imread(str(path_a), cv2.IMREAD_GRAYSCALE)
        gray_b = cv2.imread(str(path_b), cv2.IMREAD_GRAYSCALE)
        result = measure_pair(gray_a, gray_b, pose_a[2], rotation, translation)
        if result is None:
            continue
        records.append(
            {
                "scene": scene["name"],
                "token_a": token_a,
                "token_b": token_b,
                "baseline_m": baseline_m,
                "path_b": path_b,
                **result,
            }
        )
    return records


def summarize(table):
    summary = {"pairs": len(table)}
    for column in METRICS:
        summary[f"median_{column}"] = round(float(table[column].median()), 3)
    for column in ("rotation_error_deg", "direction_error_deg"):
        summary[f"p90_{column}"] = round(float(table[column].quantile(0.9)), 3)
    return summary


def main():
    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version="v1.0-mini", dataroot=str(DATAROOT), verbose=False)
    records = []
    for scene in nusc.scene:
        records += run_scene(nusc, scene)
    if not records:
        raise SystemExit("no usable frame pairs")
    table = pd.DataFrame(records)
    RESULTS_DIR.mkdir(exist_ok=True)
    keep = [c for c in table.columns if not c.startswith("_") and c != "path_b"]
    table[keep].round(4).to_csv(RESULTS_DIR / "epipolar_mini.csv", index=False)
    summary = summarize(table)
    (RESULTS_DIR / "epipolar_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    median = table["direction_error_deg"].median()
    pick = (table["direction_error_deg"] - median).abs().idxmin()
    image_b = cv2.imread(str(table.loc[pick, "path_b"]))
    draw_example(DOCS_DIR / "epipolar_example.jpg", image_b, records[pick])


if __name__ == "__main__":
    main()

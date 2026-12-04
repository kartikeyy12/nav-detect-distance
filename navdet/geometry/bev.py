import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from navdet.geometry.camera import Camera
from navdet.geometry.distance import ground_depth_m

DATAROOT = Path.home() / "data" / "nuscenes"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
DOCS_DIR = Path(__file__).resolve().parents[2] / "docs"
GOOD_VISIBILITY = ("v60-80", "v80-100")
MIN_HEIGHT_PX = 20
BIN_EDGES_M = [0, 10, 20, 30, 1000]
BIN_LABELS = ["0-10", "10-20", "20-30", "30+"]
THIN_OBJECTS = 10
CLASS_COLORS = {"cone": (0, 140, 255), "barrier": (60, 60, 255)}
PREVIEW_WIDTH_PX = 1000


def ground_homography(camera: Camera) -> np.ndarray:
    sin_p, cos_p = math.sin(camera.pitch_rad), math.cos(camera.pitch_rad)
    plane = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -sin_p, camera.height_m * cos_p],
            [0.0, cos_p, camera.height_m * sin_p],
        ]
    )
    return camera.intrinsic() @ plane


def pixel_to_ground(camera: Camera, u_px: float, v_px: float) -> tuple[float, float]:
    point = np.linalg.inv(ground_homography(camera)) @ np.array([u_px, v_px, 1.0])
    return float(point[0] / point[2]), float(point[1] / point[2])


def ground_position(camera: Camera, u_px: float, depth_m: float) -> tuple[float, float]:
    lateral_m = (u_px - camera.cx_px) * depth_m / camera.focal_px
    forward_m = (depth_m - camera.height_m * math.sin(camera.pitch_rad)) / math.cos(
        camera.pitch_rad
    )
    return lateral_m, forward_m


def bev_size_px(x_range_m, f_range_m, px_per_m):
    width = round((x_range_m[1] - x_range_m[0]) * px_per_m)
    height = round((f_range_m[1] - f_range_m[0]) * px_per_m)
    return width, height


def warp_to_bev(image, camera, x_range_m=(-12, 12), f_range_m=(4, 50), px_per_m=12):
    ground_to_bev = np.array(
        [
            [px_per_m, 0.0, -x_range_m[0] * px_per_m],
            [0.0, -px_per_m, f_range_m[1] * px_per_m],
            [0.0, 0.0, 1.0],
        ]
    )
    matrix = ground_to_bev @ np.linalg.inv(ground_homography(camera))
    return cv2.warpPerspective(image, matrix, bev_size_px(x_range_m, f_range_m, px_per_m))


def render_bev_panel(items, width_px, height_px, x_range_m=(-12, 12), f_range_m=(0, 50)):
    panel = np.full((height_px, width_px, 3), 28, dtype=np.uint8)

    def to_pixel(lateral_m, forward_m):
        x = (lateral_m - x_range_m[0]) / (x_range_m[1] - x_range_m[0]) * width_px
        y = height_px - (forward_m - f_range_m[0]) / (f_range_m[1] - f_range_m[0]) * height_px
        return round(x), round(y)

    first_ring = int(math.ceil(max(f_range_m[0], 1) / 10) * 10)
    for ring_m in range(first_ring, int(f_range_m[1]) + 1, 10):
        _, y = to_pixel(0, ring_m)
        cv2.line(panel, (0, y), (width_px, y), (70, 70, 70), 1)
        cv2.putText(panel, f"{ring_m}m", (4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150,) * 3, 1)
    ego_x, ego_y = to_pixel(0, max(f_range_m[0], 0))
    triangle = np.array([[ego_x, ego_y - 14], [ego_x - 8, ego_y], [ego_x + 8, ego_y]])
    cv2.fillPoly(panel, [triangle], (230, 230, 230))
    for lateral_m, forward_m, text, color in items:
        if not (x_range_m[0] <= lateral_m <= x_range_m[1]):
            continue
        if not (f_range_m[0] <= forward_m <= f_range_m[1]):
            continue
        x, y = to_pixel(lateral_m, forward_m)
        cv2.circle(panel, (x, y), 5, color, -1)
        cv2.putText(panel, text, (x + 8, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return panel


def save_preview(path, image, width_px=PREVIEW_WIDTH_PX):
    scale = width_px / image.shape[1]
    resized = cv2.resize(image, (width_px, round(image.shape[0] * scale)))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), resized, [cv2.IMWRITE_JPEG_QUALITY, 85])


def scene_cameras(nusc):
    cameras = {}
    for scene in nusc.scene:
        sample = nusc.get("sample", scene["first_sample_token"])
        record = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
        calibration = nusc.get("calibrated_sensor", record["calibrated_sensor_token"])
        cameras[scene["name"]] = Camera.from_nuscenes(calibration)
    return cameras


def estimate_positions(rows, cameras):
    out = []
    for row in rows.to_dict("records"):
        camera = cameras[row["scene"]]
        try:
            depth_m = ground_depth_m(
                camera.focal_px, camera.height_m, camera.pitch_rad, row["bottom_px"], camera.cy_px
            )
        except ValueError:
            continue
        if depth_m <= 0:
            continue
        u_px = (row["left_px"] + row["right_px"]) / 2
        lateral_m, forward_m = ground_position(camera, u_px, depth_m)
        out.append(
            {
                **row,
                "est_depth_m": depth_m,
                "est_lateral_m": lateral_m,
                "est_forward_m": forward_m,
            }
        )
    return pd.DataFrame(out)


def summarize(frame):
    rows = []
    frame = frame.assign(
        range_m=pd.cut(frame["ground_z_m"], BIN_EDGES_M, right=False, labels=BIN_LABELS)
    )
    for class_name in ("cone", "barrier"):
        for label in BIN_LABELS:
            part = frame[(frame["class"] == class_name) & (frame["range_m"] == label)]
            if part.empty:
                continue
            objects = part["instance_token"].nunique()
            rows.append(
                {
                    "class": class_name,
                    "range_m": label,
                    "boxes": len(part),
                    "objects": objects,
                    "median_abs_lateral_err_m": round(
                        float(part["lateral_err_m"].abs().median()), 2
                    ),
                    "median_abs_depth_err_m": round(float(part["depth_err_m"].abs().median()), 2),
                    "thin": objects < THIN_OBJECTS,
                }
            )
    return pd.DataFrame(rows)


def draw_example(frame, path):
    scene_rows = frame[frame["scene"] == "scene-0061"]
    if scene_rows.empty:
        return
    sample_token = scene_rows["sample_token"].value_counts().idxmax()
    rows = scene_rows[scene_rows["sample_token"] == sample_token]
    image = cv2.imread(str(DATAROOT / rows.iloc[0]["image"]))
    items = []
    for row in rows.to_dict("records"):
        color = CLASS_COLORS[row["class"]]
        corners = [int(row[k]) for k in ("left_px", "top_px", "right_px", "bottom_px")]
        cv2.rectangle(image, corners[:2], corners[2:], color, 3)
        text = f"{row['class']} {row['est_depth_m']:.0f}m"
        items.append((row["est_lateral_m"], row["est_forward_m"], text, color))
    height_px = image.shape[0]
    x_range_m, f_range_m = (-12, 12), (0, 50)
    width_px = int(height_px * (x_range_m[1] - x_range_m[0]) / (f_range_m[1] - f_range_m[0]))
    panel = render_bev_panel(items, width_px, height_px, x_range_m, f_range_m)
    save_preview(path, np.hstack([image, panel]))


def main():
    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version="v1.0-mini", dataroot=str(DATAROOT), verbose=False)
    cameras = scene_cameras(nusc)
    rows = pd.read_csv(RESULTS_DIR / "nuscenes_mini_gt.csv")
    keep = rows["visibility"].isin(GOOD_VISIBILITY) & (rows["height_px"] >= MIN_HEIGHT_PX)
    rows = rows[keep & ~rows["bottom_truncated"].astype(bool)]
    frame = estimate_positions(rows, cameras)
    frame["lateral_err_m"] = frame["est_lateral_m"] - frame["ground_x_m"]
    frame["depth_err_m"] = frame["est_depth_m"] - frame["ground_z_m"]
    table = summarize(frame)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "bev_error_mini.csv", index=False)
    print(table.to_string(index=False))
    draw_example(frame, DOCS_DIR / "bev_example.jpg")


if __name__ == "__main__":
    main()

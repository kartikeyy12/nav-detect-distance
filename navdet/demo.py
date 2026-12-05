import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from navdet.geometry.bev import ground_position, render_bev_panel
from navdet.geometry.calibrate import HeightCalibrator
from navdet.geometry.camera import Camera
from navdet.infer import (
    CLASS_COLORS,
    CLASS_LABELS,
    DEFAULT_WEIGHTS,
    GROUND_CLASSES,
    load_priors,
    process_frame,
)

DATAROOT = Path.home() / "data" / "nuscenes"
DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"
FRAME_WIDTH_PX = 800
BEV_WIDTH_PX = 280
FRAME_DURATION_MS = 300


def bev_items(records, camera):
    items = []
    for record in records:
        if record["depth_m"] is None:
            continue
        left, _, right, _ = record["box"]
        lateral_m, forward_m = ground_position(camera, (left + right) / 2, record["depth_m"])
        class_id = record["class_id"]
        items.append((lateral_m, forward_m, f"{record['depth_m']:.0f}", CLASS_COLORS[class_id]))
    return items


def compose(model, path, camera, priors, confidence, calibrator=None):
    frame = cv2.imread(str(path))
    factor = FRAME_WIDTH_PX / frame.shape[1]
    frame = cv2.resize(frame, (FRAME_WIDTH_PX, round(frame.shape[0] * factor)))
    scaled = camera.scaled(factor)
    annotated, records = process_frame(
        model, frame, scaled, priors, confidence, device=0, calibrator=calibrator
    )
    panel = render_bev_panel(bev_items(records, scaled), BEV_WIDTH_PX, annotated.shape[0])
    legend = " ".join(f"{CLASS_LABELS[c]}" for c in sorted(CLASS_COLORS))
    cv2.putText(panel, legend, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return np.hstack([annotated, panel])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--scene", default="scene-0061")
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.3)
    args = parser.parse_args()

    from nuscenes.nuscenes import NuScenes
    from ultralytics import YOLO

    nusc = NuScenes(version="v1.0-mini", dataroot=str(DATAROOT), verbose=False)
    scene = next(s for s in nusc.scene if s["name"] == args.scene)
    model, priors = YOLO(args.weights), load_priors()
    calibrator = HeightCalibrator(GROUND_CLASSES)
    token, frames = scene["first_sample_token"], []
    while token and len(frames) < args.start + args.frames:
        sample = nusc.get("sample", token)
        record = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
        calibration = nusc.get("calibrated_sensor", record["calibrated_sensor_token"])
        path = DATAROOT / record["filename"]
        frames.append(
            compose(model, path, Camera.from_nuscenes(calibration), priors, args.conf, calibrator)
        )
        token = sample["next"]
    frames = frames[args.start :]
    DOCS_DIR.mkdir(exist_ok=True)
    images = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
    images[0].save(
        DOCS_DIR / "demo.gif",
        save_all=True,
        append_images=images[1:],
        duration=FRAME_DURATION_MS,
        loop=0,
    )
    cv2.imwrite(
        str(DOCS_DIR / "demo_frame.jpg"), frames[len(frames) // 2], [cv2.IMWRITE_JPEG_QUALITY, 88]
    )
    size_mb = (DOCS_DIR / "demo.gif").stat().st_size / 1e6
    print(f"{len(frames)} frames, demo.gif {size_mb:.1f} MB")


if __name__ == "__main__":
    main()

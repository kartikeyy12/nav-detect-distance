import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from navdet.geometry.calibrate import (
    HeightCalibrator,
    implied_height_m,
    usable_for_calibration,
)
from navdet.geometry.camera import DEFAULT_CAMERA_HEIGHT_M, DEFAULT_HFOV_DEG, Camera
from navdet.geometry.distance import bottom_is_usable, ground_depth_m, size_depth_m
from navdet.geometry.fusion import fuse_log, ground_variance, size_variance

PRIORS_PATH = Path(__file__).resolve().parents[1] / "results" / "height_priors.json"
STOP_SIGN_PRIOR = {"median_m": 0.762, "relative_std": 0.15}
CLASS_LABELS = {0: "Cone", 1: "Barrier", 2: "Stop sign"}
CLASS_COLORS = {0: (0, 140, 255), 1: (60, 60, 255), 2: (40, 40, 200)}
GROUND_CLASSES = (0, 1)
EDGE_PX = 2
BOTTOM_MARGIN_PX = 3
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}
DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "yolo26n_navdet.pt"


def load_priors(path=PRIORS_PATH):
    classes = json.loads(Path(path).read_text())["classes"]
    return {0: classes["cone"], 1: classes["barrier"], 2: STOP_SIGN_PRIOR}


def estimate_depth(class_id, box, image_size, camera, priors):
    width_px, height_px = image_size
    left, top, right, bottom = box
    box_height_px = bottom - top
    prior = priors[class_id]
    touches_edge = (
        left <= EDGE_PX
        or top <= EDGE_PX
        or right >= width_px - EDGE_PX
        or bottom >= height_px - EDGE_PX
    )
    size_m, size_var = np.nan, np.nan
    if box_height_px > 0 and not touches_edge:
        size_m = size_depth_m(camera.focal_px, prior["median_m"], box_height_px)
        size_var = size_variance(prior["relative_std"], box_height_px)
    ground_m, ground_var = np.nan, np.nan
    if class_id in GROUND_CLASSES and bottom_is_usable(bottom, height_px, BOTTOM_MARGIN_PX):
        try:
            ground_m = ground_depth_m(
                camera.focal_px, camera.height_m, camera.pitch_rad, bottom, camera.cy_px
            )
        except ValueError:
            ground_m = np.nan
        if ground_m > 0:
            ground_var = ground_variance(ground_m, camera.focal_px, camera.height_m)
        else:
            ground_m = np.nan
    fused_m = fuse_log(size_m, size_var, ground_m, ground_var)
    return {
        "size_m": float(size_m),
        "ground_m": float(ground_m),
        "depth_m": None if np.isnan(fused_m) else float(fused_m),
    }


def label_text(class_id, depth_m):
    name = CLASS_LABELS[class_id]
    return f"{name}, n/a" if depth_m is None else f"{name}, {depth_m:.1f}m"


def draw_detection(frame, box, class_id, text):
    scale = max(frame.shape[1] / 1600, 0.45)
    thickness = max(round(2 * scale), 1)
    color = CLASS_COLORS[class_id]
    left, top, right, bottom = (round(v) for v in box)
    cv2.rectangle(frame, (left, top), (right, bottom), color, thickness)
    (text_w, text_h), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale + 0.2, thickness
    )
    label_top = max(top - text_h - baseline - 2, 0)
    cv2.rectangle(
        frame, (left, label_top), (left + text_w + 4, label_top + text_h + baseline + 2), color, -1
    )
    cv2.putText(
        frame,
        text,
        (left + 2, label_top + text_h + 1),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7 * scale + 0.2,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def process_frame(
    model, frame, camera, priors, confidence, imgsz=640, device=None, calibrator=None
):
    options = {} if device is None else {"device": device}
    result = model.predict(
        frame, conf=confidence, imgsz=imgsz, classes=list(CLASS_LABELS), verbose=False, **options
    )[0]
    height_px, width_px = frame.shape[:2]
    detections = [
        (int(class_id), score, box)
        for class_id, score, box in zip(
            result.boxes.cls.tolist(),
            result.boxes.conf.tolist(),
            result.boxes.xyxy.tolist(),
            strict=True,
        )
    ]
    size = (width_px, height_px)
    samples = [None] * len(detections)
    if calibrator is not None:
        for index, (class_id, _, box) in enumerate(detections):
            ground_m = estimate_depth(class_id, box, size, camera, priors)["ground_m"]
            if class_id in GROUND_CLASSES and usable_for_calibration(ground_m, box[1], EDGE_PX):
                samples[index] = implied_height_m(ground_m, box[3] - box[1], camera.focal_px)
    annotated, records = frame.copy(), []
    for index, (class_id, score, box) in enumerate(detections):
        active = priors
        if calibrator is not None and class_id in GROUND_CLASSES:
            others = [
                h
                for j, h in enumerate(samples)
                if j != index and h is not None and detections[j][0] == class_id
            ]
            active = {**priors, class_id: calibrator.prior(class_id, priors[class_id], others)}
        estimate = estimate_depth(class_id, box, size, camera, active)
        draw_detection(annotated, box, class_id, label_text(class_id, estimate["depth_m"]))
        records.append({"class_id": class_id, "confidence": score, "box": box, **estimate})
    if calibrator is not None:
        for class_id in GROUND_CLASSES:
            calibrator.add(
                class_id,
                [
                    h
                    for (c, _, _), h in zip(detections, samples, strict=True)
                    if c == class_id and h
                ],
            )
    return annotated, records


def source_files(source):
    path = Path(source)
    if path.is_dir():
        return sorted(
            p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES | VIDEO_SUFFIXES
        )
    return [path]


def run_image(model, path, out_dir, args, priors, calibrator=None):
    frame = cv2.imread(str(path))
    camera = Camera.from_fov(
        frame.shape[1], frame.shape[0], args.hfov, args.camera_height, args.pitch
    )
    annotated, records = process_frame(
        model, frame, camera, priors, args.conf, args.imgsz, args.device, calibrator
    )
    cv2.imwrite(str(out_dir / f"{path.stem}_annotated.jpg"), annotated)
    return [{"source": path.name, "frame": 0, **r} for r in records]


def run_video(model, path, out_dir, args, priors, calibrator=None):
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width_px = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height_px = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    camera = Camera.from_fov(width_px, height_px, args.hfov, args.camera_height, args.pitch)
    writer = cv2.VideoWriter(
        str(out_dir / f"{path.stem}_annotated.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width_px, height_px),
    )
    rows, index = [], 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        annotated, records = process_frame(
            model, frame, camera, priors, args.conf, args.imgsz, args.device, calibrator
        )
        writer.write(annotated)
        rows += [{"source": path.name, "frame": index, **r} for r in records]
        index += 1
    capture.release()
    writer.release()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--hfov", type=float, default=DEFAULT_HFOV_DEG)
    parser.add_argument("--camera-height", type=float, default=DEFAULT_CAMERA_HEIGHT_M)
    parser.add_argument("--pitch", type=float, default=0.0)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--no-calibrate", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    priors = load_priors()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in source_files(args.source):
        runner = run_video if path.suffix.lower() in VIDEO_SUFFIXES else run_image
        calibrator = None if args.no_calibrate else HeightCalibrator(GROUND_CLASSES)
        rows += runner(model, path, out_dir, args, priors, calibrator)
    with open(out_dir / "detections.csv", "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "source",
                "frame",
                "class_id",
                "confidence",
                "box",
                "size_m",
                "ground_m",
                "depth_m",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "detections written to", out_dir)


if __name__ == "__main__":
    main()

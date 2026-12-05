from types import SimpleNamespace

import numpy as np
import pytest

from navdet.geometry.camera import Camera
from navdet.infer import estimate_depth, label_text, process_frame

CAMERA = Camera(focal_px=1000.0, cx_px=800.0, cy_px=450.0, height_m=1.5, pitch_rad=0.0)
PRIORS = {
    0: {"median_m": 1.0, "relative_std": 0.2},
    1: {"median_m": 1.0, "relative_std": 0.15},
    2: {"median_m": 0.762, "relative_std": 0.15},
}
IMAGE_SIZE = (1600, 900)


def cone_box(forward_m, height_m=1.0):
    bottom = CAMERA.cy_px + CAMERA.focal_px * CAMERA.height_m / forward_m
    top = CAMERA.cy_px + CAMERA.focal_px * (CAMERA.height_m - height_m) / forward_m
    return (780.0, top, 820.0, bottom)


@pytest.mark.parametrize("forward_m", [6.0, 15.0, 30.0])
def test_both_estimators_recover_distance(forward_m):
    estimate = estimate_depth(0, cone_box(forward_m), IMAGE_SIZE, CAMERA, PRIORS)
    assert estimate["size_m"] == pytest.approx(forward_m)
    assert estimate["ground_m"] == pytest.approx(forward_m)
    assert estimate["depth_m"] == pytest.approx(forward_m)


def test_stop_sign_uses_size_only():
    box = (700.0, 300.0, 760.0, 300.0 + 762 * 1000 / 20000 * 0.001 * 1000)
    height_px = box[3] - box[1]
    estimate = estimate_depth(2, box, IMAGE_SIZE, CAMERA, PRIORS)
    assert np.isnan(estimate["ground_m"])
    assert estimate["depth_m"] == pytest.approx(1000 * 0.762 / height_px)


def test_box_on_image_edge_is_not_used():
    estimate = estimate_depth(0, (780.0, 700.0, 820.0, 900.0), IMAGE_SIZE, CAMERA, PRIORS)
    assert estimate["depth_m"] is None


def test_label_format():
    assert label_text(0, 1.54) == "Cone, 1.5m"
    assert label_text(2, 12.04) == "Stop sign, 12.0m"
    assert label_text(1, None) == "Barrier, n/a"


def test_process_frame_annotates_and_returns_records():
    box = cone_box(12.0)
    boxes = SimpleNamespace(
        cls=SimpleNamespace(tolist=lambda: [0.0]),
        conf=SimpleNamespace(tolist=lambda: [0.9]),
        xyxy=SimpleNamespace(tolist=lambda: [list(box)]),
    )
    model = SimpleNamespace(predict=lambda *a, **k: [SimpleNamespace(boxes=boxes)])
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    annotated, records = process_frame(model, frame, CAMERA, PRIORS, 0.3)
    assert annotated.any() and not frame.any()
    assert records[0]["depth_m"] == pytest.approx(12.0)


def fake_model(boxes_list):
    boxes = SimpleNamespace(
        cls=SimpleNamespace(tolist=lambda: [0.0] * len(boxes_list)),
        conf=SimpleNamespace(tolist=lambda: [0.9] * len(boxes_list)),
        xyxy=SimpleNamespace(tolist=lambda: [list(b) for b in boxes_list]),
    )
    return SimpleNamespace(predict=lambda *a, **k: [SimpleNamespace(boxes=boxes)])


def test_calibrator_removes_size_prior_bias_from_the_same_frame():
    from navdet.geometry.calibrate import HeightCalibrator

    distances = [8.0, 10.0, 12.0, 15.0, 40.0]
    model = fake_model([cone_box(d, height_m=1.0) for d in distances])
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    biased = {**PRIORS, 0: {"median_m": 1.5, "relative_std": 0.2}}
    _, plain = process_frame(model, frame, CAMERA, biased, 0.3)
    _, adapted = process_frame(
        model, frame, CAMERA, biased, 0.3, calibrator=HeightCalibrator((0, 1))
    )
    far_plain = abs(plain[-1]["depth_m"] - 40.0) / 40.0
    far_adapted = abs(adapted[-1]["depth_m"] - 40.0) / 40.0
    assert far_adapted < 0.01
    assert far_plain > 0.05


def test_calibrator_keeps_history_between_frames():
    from navdet.geometry.calibrate import HeightCalibrator

    calibrator = HeightCalibrator((0, 1))
    biased = {**PRIORS, 0: {"median_m": 1.5, "relative_std": 0.2}}
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    near = fake_model([cone_box(d) for d in (8.0, 10.0, 12.0)])
    process_frame(near, frame, CAMERA, biased, 0.3, calibrator=calibrator)
    far = fake_model([cone_box(40.0)])
    _, records = process_frame(far, frame, CAMERA, biased, 0.3, calibrator=calibrator)
    assert records[0]["depth_m"] == pytest.approx(40.0, rel=0.01)

import numpy as np
import pandas as pd
import pytest

from navdet.geometry.camera import Camera
from navdet.geometry.evaluate_distance import (
    box_iou,
    detected_geometry,
    estimate_row,
    match_boxes,
    summarize,
)

CAMERA = Camera(focal_px=1000.0, cx_px=800.0, cy_px=450.0, height_m=1.5, pitch_rad=0.0)
PRIORS = {"cone": {"median_m": 1.0, "relative_std": 0.2}}


def make_row(forward_m, **overrides):
    row = {
        "class": "cone",
        "focal_px": 1000.0,
        "cy_px": 450.0,
        "truncated": False,
        "bottom_truncated": False,
        "bottom_px": 450.0 + 1000 * 1.5 / forward_m,
        "height_px": 1000 * 1.0 / forward_m,
    }
    return {**row, **overrides}


def test_estimates_match_geometry():
    estimate = estimate_row(make_row(15.0), CAMERA, None, PRIORS)
    assert estimate["size"] == pytest.approx(15.0)
    assert estimate["ground_calib"] == pytest.approx(15.0)
    assert estimate["fused_calib"] == pytest.approx(15.0)
    assert np.isnan(estimate["ground_fit"])


def test_truncation_flags_remove_estimators():
    estimate = estimate_row(make_row(15.0, truncated=True), CAMERA, None, PRIORS)
    assert np.isnan(estimate["size"])
    assert estimate["fused_calib"] == pytest.approx(estimate["ground_calib"])
    estimate = estimate_row(make_row(15.0, bottom_truncated=True), CAMERA, None, PRIORS)
    assert np.isnan(estimate["ground_calib"])
    assert estimate["fused_calib"] == pytest.approx(estimate["size"])


def test_plane_fit_estimator_uses_fit_parameters():
    fit = {"camera_height_m": 3.0, "pitch_rad": 0.0}
    estimate = estimate_row(make_row(15.0), CAMERA, fit, PRIORS)
    assert estimate["ground_fit"] == pytest.approx(30.0)


def test_iou_and_matching():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    gt_rows = [
        {"class": "cone", "left_px": 0, "top_px": 0, "right_px": 10, "bottom_px": 10},
        {"class": "barrier", "left_px": 50, "top_px": 50, "right_px": 80, "bottom_px": 70},
    ]
    detections = [(1, (50, 50, 80, 71)), (0, (1, 0, 10, 10)), (0, (200, 200, 210, 210))]
    assert match_boxes(gt_rows, detections) == [(0, 1), (1, 0)]


def test_detected_geometry_flags_border_boxes():
    inside = detected_geometry((100, 100, 140, 200), 1600, 900)
    assert not inside["truncated"] and inside["height_px"] == 100
    assert detected_geometry((100, 100, 140, 899), 1600, 900)["bottom_truncated"]


def test_summarize_counts_objects_and_flags_thin_bins():
    rng = np.random.default_rng(0)
    count = 12
    frame = pd.DataFrame(
        {
            "class": ["cone"] * count,
            "instance_token": [f"i{k % 4}" for k in range(count)],
            "depth_center_m": np.linspace(11, 19, count),
            "depth_near_face_m": np.linspace(11, 19, count),
            "size": np.linspace(11, 19, count) * 1.1,
            "ground_calib": np.nan,
            "fused_calib": np.linspace(11, 19, count),
            "ground_fit": np.nan,
        }
    )
    table = summarize(frame, rng)
    size_row = table[(table["estimator"] == "size") & (table["gt"] == "depth_center_m")].iloc[0]
    assert size_row["range_m"] == "10-20"
    assert size_row["boxes"] == count and size_row["objects"] == 4 and size_row["thin"]
    assert size_row["median_abs_err_pct"] == pytest.approx(10.0, abs=0.1)
    assert (table["estimator"] != "ground_calib").all()


def test_visible_in_day_uses_occlusion_and_night_flags():
    from navdet.geometry.evaluate_distance import visible_in_day

    assert visible_in_day({"occlusion": 0.1, "night": False})
    assert not visible_in_day({"occlusion": 0.5, "night": False})
    assert not visible_in_day({"occlusion": 0.0, "night": True})
    assert visible_in_day({})

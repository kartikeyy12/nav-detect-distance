import numpy as np
import pandas as pd
import pytest

from navdet.geometry.calibrate import (
    HeightCalibrator,
    implied_height_m,
    pooled_height,
    usable_for_calibration,
)
from navdet.geometry.camera import Camera
from navdet.geometry.evaluate_distance import adaptive_depths, adaptive_estimates

BASE = {"median_m": 1.5, "relative_std": 0.2}


def test_pooled_height_falls_back_below_minimum_with_wide_uncertainty():
    prior = pooled_height([1.0, 1.0], BASE, 3)
    assert prior["median_m"] == BASE["median_m"]
    assert prior["relative_std"] >= 0.5
    assert not prior["calibrated"]


def test_pooled_height_uses_median_and_floors_spread():
    prior = pooled_height([1.0, 1.0, 1.0, 1.0], BASE, 3)
    assert prior["median_m"] == pytest.approx(1.0)
    assert prior["relative_std"] >= 0.08
    assert prior["calibrated"]


def test_usable_for_calibration_checks_range_and_top_edge():
    assert usable_for_calibration(10.0, 100.0)
    assert not usable_for_calibration(2.0, 100.0)
    assert not usable_for_calibration(40.0, 100.0)
    assert not usable_for_calibration(10.0, 1.0)
    assert not usable_for_calibration(float("nan"), 100.0)


def test_implied_height_inverts_size_depth():
    assert implied_height_m(10.0, 100.0, 1000.0) == pytest.approx(1.0)


def test_history_and_current_frame_are_pooled():
    calibrator = HeightCalibrator((0,))
    calibrator.add(0, [1.0, 1.0])
    assert calibrator.prior(0, BASE)["median_m"] == 1.5
    assert calibrator.prior(0, BASE, [1.0])["median_m"] == pytest.approx(1.0)


def scene_frame(depths, scene="s"):
    camera_focal = 1000.0
    rows = []
    for index, depth in enumerate(depths):
        rows.append(
            {
                "scene": scene,
                "class": "cone",
                "instance_token": f"i{index}",
                "image": f"samples/CAM_FRONT/n__CAM_FRONT__{1000 + index}.jpg",
                "focal_px": camera_focal,
                "height_px": camera_focal * 1.0 / depth,
                "truncated": False,
                "ground_calib": depth,
            }
        )
    return pd.DataFrame(rows)


def test_adaptive_estimates_remove_prior_bias_without_using_own_instance():
    cameras = {"s": Camera(1000.0, 800.0, 450.0, 1.5, 0.0)}
    frame = scene_frame([8.0, 10.0, 12.0, 15.0, 40.0])
    result = adaptive_estimates(frame, cameras, {"cone": BASE})
    assert result["size_adaptive"].iloc[-1] == pytest.approx(40.0, rel=0.01)
    assert result["fused_adaptive"].iloc[-1] == pytest.approx(40.0, rel=0.01)


def test_adaptive_estimates_fall_back_to_prior_in_sparse_scenes():
    cameras = {"s": Camera(1000.0, 800.0, 450.0, 1.5, 0.0)}
    frame = scene_frame([10.0, 12.0])
    result = adaptive_estimates(frame, cameras, {"cone": BASE})
    expected = 1000.0 * 1.5 / frame["height_px"]
    assert np.allclose(result["size_adaptive"], expected)


def test_online_estimate_only_uses_earlier_frames():
    cameras = {"s": Camera(1000.0, 800.0, 450.0, 1.5, 0.0)}
    frame = scene_frame([8.0, 10.0, 12.0, 15.0, 40.0])
    result = adaptive_estimates(frame, cameras, {"cone": BASE})
    cold = adaptive_depths(frame.iloc[0], pooled_height([], BASE), cameras["s"])[1]
    assert result["fused_online"].iloc[0] == pytest.approx(cold)
    assert result["fused_online"].iloc[-1] == pytest.approx(40.0, rel=0.01)


def test_every_estimator_column_is_summarized():
    from navdet.geometry.evaluate_distance import ESTIMATORS

    cameras = {"s": Camera(1000.0, 800.0, 450.0, 1.5, 0.0)}
    result = adaptive_estimates(scene_frame([8.0, 10.0, 12.0, 15.0]), cameras, {"cone": BASE})
    assert set(result.columns) <= set(ESTIMATORS)

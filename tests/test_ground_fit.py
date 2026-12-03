import math

import numpy as np
import pytest

from navdet.geometry.distance import ground_depth_m
from navdet.geometry.ground import fit_ground_plane

FOCAL_PX = 1000.0
CY_PX = 540.0
CAMERA_HEIGHT_M = 1.5
PITCH_RAD = 0.03


def ground_point_in_camera(forward_m, lateral_m):
    y_m = CAMERA_HEIGHT_M * math.cos(PITCH_RAD) - forward_m * math.sin(PITCH_RAD)
    z_m = CAMERA_HEIGHT_M * math.sin(PITCH_RAD) + forward_m * math.cos(PITCH_RAD)
    return np.array([lateral_m, y_m, z_m])


@pytest.mark.parametrize("forward_m", [5.0, 20.0, 50.0])
def test_ground_depth_matches_camera_axis_depth(forward_m):
    point = ground_point_in_camera(forward_m, 0.0)
    bottom_px = CY_PX + FOCAL_PX * point[1] / point[2]
    depth_m = ground_depth_m(FOCAL_PX, CAMERA_HEIGHT_M, PITCH_RAD, bottom_px, CY_PX)
    assert depth_m == pytest.approx(point[2])


def test_plane_fit_recovers_height_and_pitch_with_noise_and_outliers():
    rng = np.random.default_rng(0)
    points = np.array(
        [ground_point_in_camera(rng.uniform(5, 60), rng.uniform(-6, 6)) for _ in range(200)]
    )
    points[:, 1] += rng.normal(0, 0.02, len(points))
    points[:10, 1] -= 1.0
    fit = fit_ground_plane(points)
    assert fit["camera_height_m"] == pytest.approx(CAMERA_HEIGHT_M, abs=0.05)
    assert fit["pitch_rad"] == pytest.approx(PITCH_RAD, abs=0.005)
    assert fit["inliers"] >= 185


def test_plane_fit_rejects_too_few_points():
    with pytest.raises(ValueError):
        fit_ground_plane(np.zeros((5, 3)))

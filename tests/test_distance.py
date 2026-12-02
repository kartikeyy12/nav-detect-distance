import math

import pytest

from navdet.geometry.distance import bottom_is_usable, ground_forward_m, range_m, size_depth_m

FOCAL_PX = 1000.0
CX_PX = 960.0
CY_PX = 540.0
CAMERA_HEIGHT_M = 1.5


def project_ground_point(forward_m, lateral_m, pitch_rad):
    y_m = CAMERA_HEIGHT_M * math.cos(pitch_rad) - forward_m * math.sin(pitch_rad)
    z_m = CAMERA_HEIGHT_M * math.sin(pitch_rad) + forward_m * math.cos(pitch_rad)
    u_px = CX_PX + FOCAL_PX * lateral_m / z_m
    v_px = CY_PX + FOCAL_PX * y_m / z_m
    return u_px, v_px


def test_size_depth_recovers_distance():
    cone_height_m = 0.7
    forward_m = 12.0
    _, bottom_px = project_ground_point(forward_m, 0.0, 0.0)
    top_px = CY_PX + FOCAL_PX * (CAMERA_HEIGHT_M - cone_height_m) / forward_m
    depth_m = size_depth_m(FOCAL_PX, cone_height_m, bottom_px - top_px)
    assert depth_m == pytest.approx(forward_m)


@pytest.mark.parametrize("forward_m", [5.0, 12.0, 30.0, 60.0])
def test_ground_recovers_distance_with_pitch(forward_m):
    pitch_rad = 0.03
    _, bottom_px = project_ground_point(forward_m, 0.0, pitch_rad)
    estimate_m = ground_forward_m(FOCAL_PX, CAMERA_HEIGHT_M, pitch_rad, bottom_px, CY_PX)
    assert estimate_m == pytest.approx(forward_m)


def test_range_includes_lateral_offset():
    u_px, _ = project_ground_point(12.0, 2.0, 0.0)
    assert range_m(12.0, u_px, CX_PX, FOCAL_PX) == pytest.approx(math.hypot(2.0, 12.0))


def test_box_bottom_at_horizon_is_rejected():
    with pytest.raises(ValueError):
        ground_forward_m(FOCAL_PX, CAMERA_HEIGHT_M, 0.0, CY_PX, CY_PX)
    with pytest.raises(ValueError):
        ground_forward_m(FOCAL_PX, CAMERA_HEIGHT_M, 0.0, CY_PX - 10, CY_PX)


def test_truncated_bottom_is_not_usable():
    assert not bottom_is_usable(1080, 1080)
    assert not bottom_is_usable(1078, 1080)
    assert bottom_is_usable(1000, 1080)

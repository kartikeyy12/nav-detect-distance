import math

import numpy as np
import pytest

from navdet.geometry.bev import (
    bev_size_px,
    ground_homography,
    ground_position,
    pixel_to_ground,
    render_bev_panel,
    warp_to_bev,
)
from navdet.geometry.camera import Camera
from navdet.geometry.distance import ground_depth_m

CAMERA = Camera(focal_px=1000.0, cx_px=960.0, cy_px=540.0, height_m=1.5, pitch_rad=0.03)


def project_ground_point(forward_m, lateral_m):
    pitch = CAMERA.pitch_rad
    y_m = CAMERA.height_m * math.cos(pitch) - forward_m * math.sin(pitch)
    z_m = CAMERA.height_m * math.sin(pitch) + forward_m * math.cos(pitch)
    return (
        CAMERA.cx_px + CAMERA.focal_px * lateral_m / z_m,
        CAMERA.cy_px + CAMERA.focal_px * y_m / z_m,
        z_m,
    )


@pytest.mark.parametrize("forward_m, lateral_m", [(6.0, -2.0), (15.0, 1.5), (40.0, 4.0)])
def test_homography_matches_direct_projection(forward_m, lateral_m):
    u_px, v_px, _ = project_ground_point(forward_m, lateral_m)
    point = ground_homography(CAMERA) @ np.array([lateral_m, forward_m, 1.0])
    assert point[0] / point[2] == pytest.approx(u_px)
    assert point[1] / point[2] == pytest.approx(v_px)


@pytest.mark.parametrize("forward_m, lateral_m", [(6.0, -2.0), (15.0, 1.5), (40.0, 4.0)])
def test_pixel_to_ground_round_trip(forward_m, lateral_m):
    u_px, v_px, _ = project_ground_point(forward_m, lateral_m)
    lateral_est, forward_est = pixel_to_ground(CAMERA, u_px, v_px)
    assert lateral_est == pytest.approx(lateral_m)
    assert forward_est == pytest.approx(forward_m)


@pytest.mark.parametrize("forward_m, lateral_m", [(6.0, -2.0), (15.0, 1.5), (40.0, 4.0)])
def test_ground_position_inverts_depth_and_column(forward_m, lateral_m):
    u_px, v_px, depth_m = project_ground_point(forward_m, lateral_m)
    assert ground_depth_m(
        CAMERA.focal_px, CAMERA.height_m, CAMERA.pitch_rad, v_px, CAMERA.cy_px
    ) == pytest.approx(depth_m)
    lateral_est, forward_est = ground_position(CAMERA, u_px, depth_m)
    assert lateral_est == pytest.approx(lateral_m)
    assert forward_est == pytest.approx(forward_m)


def test_warp_output_shape():
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    bev = warp_to_bev(image, CAMERA, x_range_m=(-10, 10), f_range_m=(5, 45), px_per_m=10)
    assert bev.shape == (400, 200, 3)
    assert bev_size_px((-10, 10), (5, 45), 10) == (200, 400)


def test_warp_places_ground_marker_at_expected_cell():
    image = np.zeros((1080, 1920), dtype=np.uint8)
    u_px, v_px, _ = project_ground_point(20.0, 2.0)
    cv2_image = image.copy()
    cv2_image[round(v_px) - 3 : round(v_px) + 4, round(u_px) - 3 : round(u_px) + 4] = 255
    bev = warp_to_bev(cv2_image, CAMERA, x_range_m=(-10, 10), f_range_m=(5, 45), px_per_m=10)
    rows, cols = np.nonzero(bev > 100)
    assert abs(cols.mean() - 120) < 4
    assert abs(rows.mean() - 250) < 4


def test_panel_is_drawn():
    items = [(1.0, 20.0, "cone 20m", (0, 140, 255)), (50.0, 20.0, "outside", (0, 0, 255))]
    panel = render_bev_panel(items, 240, 500)
    assert panel.shape == (500, 240, 3)
    assert panel.max() > 100

import cv2
import numpy as np
import pytest

from navdet.track.flow import affine_expansion, farneback, flow_to_bgr, time_to_collision_s


def textured_image(size=480, seed=0):
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, (size, size), dtype=np.uint8)
    return cv2.GaussianBlur(noise, (0, 0), 2.5)


def warp(image, scale, shift=(0.0, 0.0)):
    center = image.shape[1] / 2
    matrix = np.array(
        [
            [scale, 0.0, center - scale * center + shift[0]],
            [0.0, scale, center - scale * center + shift[1]],
        ]
    )
    return cv2.warpAffine(image, matrix, image.shape[::-1], borderMode=cv2.BORDER_REFLECT)


def test_scaling_is_recovered():
    image = textured_image()
    flow = farneback(image, warp(image, 1.1))
    assert affine_expansion(flow, (100, 100, 380, 380)) == pytest.approx(0.1, abs=0.03)


def test_translation_has_no_expansion():
    image = textured_image()
    flow = farneback(image, warp(image, 1.0, shift=(6.0, 3.0)))
    assert abs(affine_expansion(flow, (100, 100, 380, 380))) < 0.01


def test_tiny_box_returns_nan():
    flow = np.zeros((100, 100, 2), dtype=np.float32)
    assert np.isnan(affine_expansion(flow, (10, 10, 14, 14)))


def test_flow_visualisation_shape():
    flow = np.zeros((40, 60, 2), dtype=np.float32)
    assert flow_to_bgr(flow).shape == (40, 60, 3)


def test_time_to_collision_from_expansion():
    depth_m, speed_mps, dt_s = 20.0, 8.0, 0.25
    expansion = depth_m / (depth_m - speed_mps * dt_s) - 1
    assert time_to_collision_s(expansion, dt_s) == pytest.approx(depth_m / speed_mps)
    assert np.isnan(time_to_collision_s(0.0, dt_s))

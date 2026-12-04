import math

import numpy as np
import pytest

from navdet.geometry.epipolar import (
    direction_error_deg,
    fundamental_from_pose,
    rotation_error_deg,
    sampson_distance,
)

INTRINSIC = np.array([[1200.0, 0.0, 800.0], [0.0, 1200.0, 450.0], [0.0, 0.0, 1.0]])


def rotation_about_y(angle_rad):
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def project(points):
    pixels = (INTRINSIC @ points.T).T
    return pixels[:, :2] / pixels[:, 2:3]


@pytest.fixture
def scene():
    rng = np.random.default_rng(0)
    points = np.column_stack(
        [rng.uniform(-8, 8, 200), rng.uniform(-1, 2, 200), rng.uniform(8, 50, 200)]
    )
    rotation = rotation_about_y(0.04)
    translation = np.array([0.3, 0.0, -2.5])
    points_b = (rotation @ points.T).T + translation
    return rotation, translation, project(points), project(points_b)


def test_epipolar_constraint_holds(scene):
    rotation, translation, pixels_a, pixels_b = scene
    fundamental = fundamental_from_pose(INTRINSIC, rotation, translation)
    a = np.column_stack([pixels_a, np.ones(len(pixels_a))])
    b = np.column_stack([pixels_b, np.ones(len(pixels_b))])
    residual = np.einsum("ij,jk,ik->i", b, fundamental, a)
    assert np.abs(residual / np.abs(fundamental).max()).max() < 1e-6


def test_sampson_zero_for_exact_and_grows_with_noise(scene):
    rotation, translation, pixels_a, pixels_b = scene
    fundamental = fundamental_from_pose(INTRINSIC, rotation, translation)
    exact = sampson_distance(fundamental, pixels_a, pixels_b)
    assert exact.max() < 1e-6
    rng = np.random.default_rng(1)
    small = sampson_distance(fundamental, pixels_a, pixels_b + rng.normal(0, 0.5, pixels_b.shape))
    large = sampson_distance(fundamental, pixels_a, pixels_b + rng.normal(0, 3.0, pixels_b.shape))
    assert np.median(small) < np.median(large)
    assert np.median(large) > 1.0


def test_angle_helpers():
    assert rotation_error_deg(np.eye(3), rotation_about_y(math.radians(2.0))) == pytest.approx(2.0)
    assert rotation_error_deg(np.eye(3), np.eye(3)) == pytest.approx(0.0, abs=1e-6)
    assert direction_error_deg([0, 0, 1], [0, 1, 0]) == pytest.approx(90.0)
    assert direction_error_deg([0, 0, 2], [0, 0, 5]) == pytest.approx(0.0, abs=1e-6)
    assert direction_error_deg([[0], [0], [1]], [0, 0, -1]) == pytest.approx(180.0)

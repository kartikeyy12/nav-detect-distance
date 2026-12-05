import pytest

from navdet.geometry.occlusion import occlusion_fraction


def box(left, top, right, bottom, depth_center=10.0, depth_near=9.0):
    return {
        "left_px": left,
        "top_px": top,
        "right_px": right,
        "bottom_px": bottom,
        "depth_center_m": depth_center,
        "depth_near_face_m": depth_near,
    }


def test_closer_box_covering_half_the_target_gives_half():
    target = box(0, 0, 100, 100, depth_near=20.0)
    occluder = box(0, 0, 50, 100, depth_center=5.0)
    assert occlusion_fraction(target, [occluder]) == pytest.approx(0.5)


def test_farther_box_does_not_occlude():
    target = box(0, 0, 100, 100, depth_near=10.0)
    assert occlusion_fraction(target, [box(0, 0, 100, 100, depth_center=30.0)]) == 0.0


def test_no_overlap_gives_zero():
    target = box(0, 0, 10, 10, depth_near=20.0)
    assert occlusion_fraction(target, [box(50, 50, 80, 80, depth_center=5.0)]) == 0.0

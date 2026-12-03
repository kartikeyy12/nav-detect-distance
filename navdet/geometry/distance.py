import math


def size_depth_m(focal_px: float, object_height_m: float, box_height_px: float) -> float:
    if box_height_px <= 0:
        raise ValueError("box height must be positive")
    return focal_px * object_height_m / box_height_px


# forward distance along the ground, not depth along the optical axis
def ground_forward_m(
    focal_px: float,
    camera_height_m: float,
    pitch_rad: float,
    box_bottom_px: float,
    cy_px: float,
) -> float:
    depression_rad = pitch_rad + math.atan((box_bottom_px - cy_px) / focal_px)
    if depression_rad <= 0:
        raise ValueError("box bottom is at or above the horizon")
    return camera_height_m / math.tan(depression_rad)


def bottom_is_usable(box_bottom_px: float, image_height_px: float, margin_px: float = 3) -> bool:
    return box_bottom_px < image_height_px - margin_px


def range_m(depth_m: float, u_px: float, cx_px: float, focal_px: float) -> float:
    lateral_m = (u_px - cx_px) * depth_m / focal_px
    return math.hypot(lateral_m, depth_m)


# forward ground distance converted to depth along the optical axis, comparable with size_depth_m
def ground_depth_m(
    focal_px: float,
    camera_height_m: float,
    pitch_rad: float,
    box_bottom_px: float,
    cy_px: float,
) -> float:
    forward_m = ground_forward_m(focal_px, camera_height_m, pitch_rad, box_bottom_px, cy_px)
    return forward_m * math.cos(pitch_rad) + camera_height_m * math.sin(pitch_rad)

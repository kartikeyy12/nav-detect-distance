import math

import numpy as np

PIXEL_SIGMA_PX = 2.0
PITCH_SIGMA_RAD = math.radians(1.0)


def size_variance(relative_std: float, box_height_px: float) -> float:
    return relative_std**2 + (PIXEL_SIGMA_PX / box_height_px) ** 2


def ground_variance(ground_m: float, focal_px: float, camera_height_m: float) -> float:
    angle_variance = (PIXEL_SIGMA_PX / focal_px) ** 2 + PITCH_SIGMA_RAD**2
    return angle_variance * (ground_m / camera_height_m) ** 2


def fuse_log(size_m: float, size_var: float, ground_m: float, ground_var: float) -> float:
    if np.isnan(size_m):
        return ground_m
    if np.isnan(ground_m):
        return size_m
    weight_size, weight_ground = 1 / size_var, 1 / ground_var
    log_depth = weight_size * math.log(size_m) + weight_ground * math.log(ground_m)
    return math.exp(log_depth / (weight_size + weight_ground))

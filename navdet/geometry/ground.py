import math

import numpy as np


# camera frame: x right, y down, z forward; ground plane y = a + b*z + c*x
def fit_ground_plane(points_m: np.ndarray, trim_m: float = 0.3) -> dict:
    if len(points_m) < 10:
        raise ValueError("need at least 10 ground points")
    x_m, y_m, z_m = points_m[:, 0], points_m[:, 1], points_m[:, 2]
    keep = np.ones(len(points_m), dtype=bool)
    for _ in range(3):
        design = np.column_stack([np.ones(keep.sum()), z_m[keep], x_m[keep]])
        a, b, c = np.linalg.lstsq(design, y_m[keep], rcond=None)[0]
        residual = y_m - (a + b * z_m + c * x_m)
        keep = np.abs(residual) < trim_m
        if keep.sum() < 10:
            raise ValueError("too few inliers after trimming")
    norm = math.sqrt(1 + b**2 + c**2)
    return {
        "camera_height_m": float(a / norm),
        "pitch_rad": float(math.asin(-b / norm)),
        "inliers": int(keep.sum()),
        "rms_m": float(np.sqrt(np.mean(residual[keep] ** 2))),
    }

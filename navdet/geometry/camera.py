import math
from dataclasses import dataclass

import numpy as np

DEFAULT_HFOV_DEG = 70.0
DEFAULT_CAMERA_HEIGHT_M = 1.5


@dataclass(frozen=True)
class Camera:
    focal_px: float
    cx_px: float
    cy_px: float
    height_m: float
    pitch_rad: float

    @classmethod
    def from_fov(
        cls,
        width_px: float,
        height_px: float,
        hfov_deg: float = DEFAULT_HFOV_DEG,
        height_m: float = DEFAULT_CAMERA_HEIGHT_M,
        pitch_deg: float = 0.0,
    ) -> "Camera":
        focal_px = (width_px / 2) / math.tan(math.radians(hfov_deg) / 2)
        return cls(focal_px, width_px / 2, height_px / 2, height_m, math.radians(pitch_deg))

    @classmethod
    def from_nuscenes(cls, calibration: dict) -> "Camera":
        from pyquaternion import Quaternion

        intrinsic = calibration["camera_intrinsic"]
        optical_axis = Quaternion(calibration["rotation"]).rotation_matrix @ np.array([0, 0, 1.0])
        return cls(
            focal_px=float(intrinsic[0][0]),
            cx_px=float(intrinsic[0][2]),
            cy_px=float(intrinsic[1][2]),
            height_m=float(calibration["translation"][2]),
            pitch_rad=float(-math.asin(optical_axis[2])),
        )

    def scaled(self, factor: float) -> "Camera":
        return Camera(
            self.focal_px * factor,
            self.cx_px * factor,
            self.cy_px * factor,
            self.height_m,
            self.pitch_rad,
        )

    def intrinsic(self) -> np.ndarray:
        return np.array(
            [[self.focal_px, 0.0, self.cx_px], [0.0, self.focal_px, self.cy_px], [0.0, 0.0, 1.0]]
        )

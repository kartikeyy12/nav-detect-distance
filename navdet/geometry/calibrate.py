import math
from collections import deque

import numpy as np

CALIBRATION_RANGE_M = (4.0, 25.0)
MIN_SAMPLES = 3
MIN_RELATIVE_STD = 0.08
MAD_TO_STD = 1.4826
UNCALIBRATED_RELATIVE_STD = 0.5


def implied_height_m(ground_m, height_px, focal_px):
    return ground_m * height_px / focal_px


def usable_for_calibration(ground_m, top_px, edge_px=2):
    low, high = CALIBRATION_RANGE_M
    return bool(not math.isnan(ground_m) and low <= ground_m <= high and top_px > edge_px)


def pooled_height(heights, base, min_samples=MIN_SAMPLES):
    heights = np.asarray(list(heights), dtype=float)
    if len(heights) < min_samples:
        return {
            **base,
            "relative_std": max(base["relative_std"], UNCALIBRATED_RELATIVE_STD),
            "calibrated": False,
        }
    median = float(np.median(heights))
    spread = MAD_TO_STD * float(np.median(np.abs(heights - median))) / median
    spread = max(spread, MIN_RELATIVE_STD)
    return {
        "median_m": median,
        "relative_std": spread * math.sqrt(1 + 1 / len(heights)),
        "calibrated": True,
    }


class HeightCalibrator:
    def __init__(self, classes, window=300, min_samples=MIN_SAMPLES):
        self.history = {c: deque(maxlen=window) for c in classes}
        self.min_samples = min_samples

    def prior(self, class_id, base, current_frame=()):
        pool = list(self.history[class_id]) + list(current_frame)
        return pooled_height(pool, base, self.min_samples)

    def add(self, class_id, heights):
        self.history[class_id].extend(heights)

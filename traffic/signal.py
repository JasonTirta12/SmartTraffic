from __future__ import annotations

import cv2
import numpy as np

# HSV hue ranges (OpenCV: H 0-179)
_RANGES = {
    "red": ((0, 10), (170, 179)),
    "yellow": ((15, 35),),
    "green": ((45, 90),),
}


def detect_light_state(
    frame: np.ndarray,
    roi: tuple[float, float, float, float],
    min_fraction: float = 0.02,
) -> str:
    """Return red / yellow / green / unknown for the traffic-light area.

    ``roi`` is (x1, y1, x2, y2) as fractions of the frame. Only bright, saturated
    pixels count, so a dull background does not look like a lit lamp.
    """
    height, width = frame.shape[:2]
    x1, y1 = int(roi[0] * width), int(roi[1] * height)
    x2, y2 = int(roi[2] * width), int(roi[3] * height)
    patch = frame[y1:y2, x1:x2]
    if patch.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    lit = (hsv[..., 1] > 100) & (hsv[..., 2] > 150)
    total = lit.size
    best, best_fraction = "unknown", min_fraction
    for name, hue_ranges in _RANGES.items():
        mask = np.zeros(lit.shape, dtype=bool)
        for low, high in hue_ranges:
            mask |= (hsv[..., 0] >= low) & (hsv[..., 0] <= high)
        fraction = float((mask & lit).sum()) / total
        if fraction > best_fraction:
            best, best_fraction = name, fraction
    return best

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import hypot

Point = tuple[float, float]


def _cross(a: Point, b: Point, point: Point) -> float:
    return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (
        point[0] - a[0]
    )


def crossed_line(previous: Point, current: Point, start: Point, end: Point) -> bool:
    """Return whether a moving point crosses a finite tripwire segment."""
    previous_side = _cross(start, end, previous)
    current_side = _cross(start, end, current)
    if previous_side == 0 or current_side == 0 or previous_side * current_side >= 0:
        return False

    movement = (current[0] - previous[0], current[1] - previous[1])
    line = (end[0] - start[0], end[1] - start[1])
    denominator = movement[0] * line[1] - movement[1] * line[0]
    if denominator == 0:
        return False

    offset = (start[0] - previous[0], start[1] - previous[1])
    movement_ratio = (offset[0] * line[1] - offset[1] * line[0]) / denominator
    line_ratio = (offset[0] * movement[1] - offset[1] * movement[0]) / denominator
    return 0 <= movement_ratio <= 1 and 0 <= line_ratio <= 1


def is_wrong_way(
    history: deque[Point], expected_direction: Point, minimum_distance: float = 12
) -> bool:
    if len(history) < 4:
        return False

    dx = history[-1][0] - history[0][0]
    dy = history[-1][1] - history[0][1]
    distance = hypot(dx, dy)
    expected_length = hypot(*expected_direction)
    if distance < minimum_distance or expected_length == 0:
        return False
    alignment = (
        dx * expected_direction[0] + dy * expected_direction[1]
    ) / (distance * expected_length)
    return alignment < -0.35


@dataclass(frozen=True)
class DetectionEvent:
    event_type: str
    track_id: int
    vehicle_class: str
    confidence: float


# --- Congestion -----------------------------------------------------------

CONGESTION_LEVELS = ("lancar", "padat", "macet")  # free-flowing, busy, jammed


def track_speed(history: deque[Point] | list[Point], diagonal: float) -> float | None:
    """Mean per-frame displacement of a track, as a fraction of the frame diagonal."""
    if len(history) < 3 or diagonal <= 0:
        return None
    points = list(history)
    total = sum(
        hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:])
    )
    return total / (len(points) - 1) / diagonal


def classify_congestion(
    vehicle_count: float,
    mean_speed: float | None,
    occupancy: float,
    *,
    jam_speed: float = 0.004,
    slow_speed: float = 0.010,
    min_vehicles: float = 3,
    busy_vehicles: float = 3,
    jam_occupancy: float = 0.30,
) -> str:
    """Classify traffic as lancar / padat / macet from density and speed.

    Speed is in frame-diagonals per frame, so it does not depend on resolution.
    With no speed estimate (too few tracks) only density can raise the level.
    """
    if mean_speed is None:
        return "padat" if occupancy >= jam_occupancy else "lancar"
    if (mean_speed < jam_speed and vehicle_count >= min_vehicles) or occupancy >= jam_occupancy * 1.5:
        return "macet"
    if (mean_speed < slow_speed and vehicle_count >= busy_vehicles) or occupancy >= jam_occupancy:
        return "padat"
    return "lancar"


# --- Red-light violation ---------------------------------------------------


def crossed_in_direction(
    previous: Point, current: Point, start: Point, end: Point, direction: Point
) -> bool:
    """A line crossing that also moves along the legal traffic direction."""
    if not crossed_line(previous, current, start, end):
        return False
    movement = (current[0] - previous[0], current[1] - previous[1])
    return movement[0] * direction[0] + movement[1] * direction[1] > 0

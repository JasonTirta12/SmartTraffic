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

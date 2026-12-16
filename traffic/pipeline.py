from __future__ import annotations

from collections import Counter, defaultdict, deque
from statistics import median
from math import hypot
from time import perf_counter

import cv2
import numpy as np
from ultralytics import YOLO

from traffic.analytics import (
    DetectionEvent,
    Point,
    classify_congestion,
    crossed_in_direction,
    crossed_line,
    is_wrong_way,
    track_speed,
)
from traffic.signal import detect_light_state

VEHICLE_CLASSES = ("car", "motorcycle", "bus", "truck")


class TrafficProcessor:
    def __init__(
        self,
        model_path: str,
        confidence: float,
        tripwire_y: float,
        expected_direction: Point,
        *,
        stop_line_y: float | None = None,
        light_mode: str = "off",
        light_roi: tuple[float, float, float, float] = (0.0, 0.0, 0.2, 0.2),
        congestion_window: int = 15,
    ) -> None:
        self.model = YOLO(model_path)
        self.class_ids = [i for i, n in self.model.names.items() if n in VEHICLE_CLASSES]
        self.confidence = confidence
        self.tripwire_y = tripwire_y
        self.expected_direction = expected_direction
        self.previous_positions: dict[int, Point] = {}
        self.trails: dict[int, deque[Point]] = defaultdict(lambda: deque(maxlen=8))
        self.counted_tracks: set[int] = set()
        self.reported_violations: set[int] = set()
        self.counts = {vehicle_class: 0 for vehicle_class in VEHICLE_CLASSES}
        # red-light enforcement: light_mode is off, auto, red, yellow or green
        self.stop_line_y = stop_line_y
        self.light_mode = light_mode
        self.light_roi = light_roi
        self.light_state = "unknown"
        self.red_light_reported: set[int] = set()
        # congestion: smoothed over the last few frames to avoid flicker
        self.vehicle_history: deque[int] = deque(maxlen=congestion_window)
        self.speed_history: deque[float] = deque(maxlen=congestion_window)
        self.occupancy_history: deque[float] = deque(maxlen=congestion_window)
        self.congestion_level = "lancar"
        self.congestion_events = 0
        self.congestion_votes: Counter[str] = Counter()

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, list[DetectionEvent], float]:
        started_at = perf_counter()
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=self.class_ids,
            conf=self.confidence,
            verbose=False,
        )
        result = results[0]
        annotated = result.plot()
        height, width = frame.shape[:2]
        line_start = (int(width * 0.05), int(height * self.tripwire_y))
        line_end = (int(width * 0.95), int(height * self.tripwire_y))
        cv2.line(annotated, line_start, line_end, (0, 210, 255), 2)
        events: list[DetectionEvent] = []

        stop_start = stop_end = None
        if self.stop_line_y is not None and self.light_mode != "off":
            if self.light_mode == "auto":
                self.light_state = detect_light_state(frame, self.light_roi)
                x1, y1, x2, y2 = self.light_roi
                cv2.rectangle(
                    annotated,
                    (int(x1 * width), int(y1 * height)),
                    (int(x2 * width), int(y2 * height)),
                    (255, 255, 255),
                    1,
                )
            else:
                self.light_state = self.light_mode
            stop_y = int(height * self.stop_line_y)
            stop_start = (int(width * 0.05), stop_y)
            stop_end = (int(width * 0.95), stop_y)
            colour = {"red": (0, 0, 255), "yellow": (0, 215, 255), "green": (0, 200, 0)}.get(
                self.light_state, (160, 160, 160)
            )
            cv2.line(annotated, stop_start, stop_end, colour, 3)
            cv2.putText(
                annotated, f"LAMPU: {self.light_state.upper()}", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2,
            )

        vehicle_count = 0
        frame_area = float(width * height)
        occupied_area = 0.0
        speeds: list[float] = []
        diagonal = hypot(width, height)

        if result.boxes is not None and result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            confidences = result.boxes.conf.cpu().numpy()
            track_ids = result.boxes.id.cpu().numpy().astype(int)

            for box, class_id, confidence, track_id in zip(
                boxes, class_ids, confidences, track_ids, strict=True
            ):
                vehicle_class = self.model.names[class_id]
                if vehicle_class not in self.counts:
                    continue
                center = (float((box[0] + box[2]) / 2), float((box[1] + box[3]) / 2))
                trail = self.trails[track_id]
                trail.append(center)
                previous = self.previous_positions.get(track_id)
                vehicle_count += 1
                occupied_area += float((box[2] - box[0]) * (box[3] - box[1]))
                speed = track_speed(trail, diagonal)
                if speed is not None:
                    speeds.append(speed)

                if (
                    stop_start is not None
                    and previous is not None
                    and self.light_state == "red"
                    and track_id not in self.red_light_reported
                    and crossed_in_direction(
                        previous,
                        center,
                        (float(stop_start[0]), float(stop_start[1])),
                        (float(stop_end[0]), float(stop_end[1])),
                        self.expected_direction,
                    )
                ):
                    self.red_light_reported.add(track_id)
                    events.append(
                        DetectionEvent("red_light", track_id, vehicle_class, float(confidence))
                    )
                if (
                    previous is not None
                    and track_id not in self.counted_tracks
                    and crossed_line(
                        previous,
                        center,
                        (float(line_start[0]), float(line_start[1])),
                        (float(line_end[0]), float(line_end[1])),
                    )
                ):
                    self.counted_tracks.add(track_id)
                    self.counts[vehicle_class] += 1
                    events.append(
                        DetectionEvent("count", track_id, vehicle_class, float(confidence))
                    )

                if (
                    track_id not in self.reported_violations
                    and is_wrong_way(trail, self.expected_direction)
                ):
                    self.reported_violations.add(track_id)
                    events.append(
                        DetectionEvent(
                            "wrong_way", track_id, vehicle_class, float(confidence)
                        )
                    )
                self.previous_positions[track_id] = center

        self.vehicle_history.append(vehicle_count)
        self.occupancy_history.append(min(1.0, occupied_area / frame_area))
        if speeds:
            self.speed_history.append(float(median(speeds)))
        previous_level = self.congestion_level
        self.congestion_level = classify_congestion(
            float(median(self.vehicle_history)),
            float(median(self.speed_history)) if self.speed_history else None,
            float(median(self.occupancy_history)),
        )
        self.congestion_votes[self.congestion_level] += 1
        if self.congestion_level != previous_level and self.congestion_level != "lancar":
            self.congestion_events += 1
            events.append(
                DetectionEvent("congestion", self.congestion_events, self.congestion_level, 1.0)
            )
        cv2.putText(
            annotated, f"LALU LINTAS: {self.congestion_level.upper()}",
            (10, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2,
        )

        elapsed_ms = (perf_counter() - started_at) * 1000
        return annotated, events, elapsed_ms

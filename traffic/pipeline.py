from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime
from math import hypot
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from ultralytics import YOLO

from traffic.analytics import DetectionEvent, Point, crossed_line, is_wrong_way

VEHICLE_CLASSES = ("car", "motorcycle", "bus", "truck")
COCO_CLASS_IDS = (2, 3, 5, 7)


class TrafficProcessor:
    def __init__(
        self,
        model_path: str,
        confidence: float,
        tripwire_y: float,
        expected_direction: Point,
    ) -> None:
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.tripwire_y = tripwire_y
        self.expected_direction = expected_direction
        self.previous_positions: dict[int, Point] = {}
        self.trails: dict[int, deque[Point]] = defaultdict(lambda: deque(maxlen=8))
        self.counted_tracks: set[int] = set()
        self.reported_violations: set[int] = set()
        self.counts = {vehicle_class: 0 for vehicle_class in VEHICLE_CLASSES}

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, list[DetectionEvent], float]:
        started_at = perf_counter()
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=list(COCO_CLASS_IDS),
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

        elapsed_ms = (perf_counter() - started_at) * 1000
        return annotated, events, elapsed_ms

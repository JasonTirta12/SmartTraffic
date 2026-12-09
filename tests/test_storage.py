import tempfile
import unittest
from pathlib import Path

from traffic.analytics import DetectionEvent
from traffic.storage import TrafficStore


class TrafficStoreTests(unittest.TestCase):
    def test_persists_events_and_aggregates_daily_and_hourly_counts(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = TrafficStore(Path(temporary_directory) / "events.sqlite3")
            event = DetectionEvent("count", 17, "car", 0.91)
            store.record_event(
                "session-a", "2026-10-20T09:15:00+07:00", "clip.avi", event, None
            )
            store.record_event(
                "session-b", "2026-10-20T09:45:00+07:00", "clip.avi", event, None
            )

            daily = store.daily_counts()
            hourly = store.hourly_counts()

            self.assertEqual([(row["day"], row["total"]) for row in daily], [("2026-10-20", 2)])
            self.assertEqual(
                [(row["hour"], row["total"]) for row in hourly],
                [("2026-10-20T09", 2)],
            )

    def test_ignores_duplicate_event_within_same_session(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = TrafficStore(Path(temporary_directory) / "events.sqlite3")
            event = DetectionEvent("wrong_way", 8, "truck", 0.84)
            arguments = ("session-a", "2026-10-20T10:00:00+07:00", "clip.avi", event, None)

            store.record_event(*arguments)
            store.record_event(*arguments)

            self.assertEqual(store.recent_violations()[0]["track_id"], 8)
            self.assertEqual(len(store.recent_violations()), 1)

    def test_clear_events_removes_all_records_and_returns_snapshot_paths(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = TrafficStore(Path(temporary_directory) / "events.sqlite3")
            count_event = DetectionEvent("count", 17, "car", 0.91)
            violation_event = DetectionEvent("wrong_way", 8, "truck", 0.84)
            store.record_event(
                "session-a", "2026-10-20T09:15:00+07:00", "clip.avi", count_event, None
            )
            store.record_event(
                "session-a",
                "2026-10-20T09:16:00+07:00",
                "clip.avi",
                violation_event,
                "data/snapshots/evidence.jpg",
            )

            snapshot_paths = store.clear_events()

            self.assertEqual(snapshot_paths, ["data/snapshots/evidence.jpg"])
            self.assertEqual(store.event_summary(), [])
            self.assertEqual(store.daily_counts(), [])
            self.assertEqual(store.hourly_counts(), [])
            self.assertEqual(store.recent_violations(), [])

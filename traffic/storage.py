from __future__ import annotations

import sqlite3
from pathlib import Path

from traffic.analytics import DetectionEvent


class TrafficStore:
    def __init__(self, database_path: Path) -> None:
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self.database_path = database_path
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS traffic_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    vehicle_class TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    event_type TEXT NOT NULL,
                    snapshot_path TEXT,
                    UNIQUE(session_id, track_id, event_type)
                )
                """
            )

    def record_event(
        self,
        session_id: str,
        occurred_at: str,
        source: str,
        event: DetectionEvent,
        snapshot_path: str | None,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO traffic_events (
                    session_id, occurred_at, source, track_id, vehicle_class,
                    confidence, event_type, snapshot_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    occurred_at,
                    source,
                    event.track_id,
                    event.vehicle_class,
                    event.confidence,
                    event.event_type,
                    snapshot_path,
                ),
            )

    def event_summary(self) -> list[sqlite3.Row]:
        with self.connect() as connection:
            return connection.execute(
                """
                SELECT vehicle_class, event_type, COUNT(*) AS total
                FROM traffic_events
                GROUP BY vehicle_class, event_type
                ORDER BY vehicle_class, event_type
                """
            ).fetchall()

    def daily_counts(self) -> list[sqlite3.Row]:
        with self.connect() as connection:
            return connection.execute(
                """
                SELECT substr(occurred_at, 1, 10) AS day, COUNT(*) AS total
                FROM traffic_events
                WHERE event_type = 'count'
                GROUP BY day
                ORDER BY day
                """
            ).fetchall()

    def hourly_counts(self) -> list[sqlite3.Row]:
        with self.connect() as connection:
            return connection.execute(
                """
                SELECT substr(occurred_at, 1, 13) AS hour, COUNT(*) AS total
                FROM traffic_events
                WHERE event_type = 'count'
                GROUP BY hour
                ORDER BY hour
                """
            ).fetchall()

    def recent_violations(self, limit: int = 24) -> list[sqlite3.Row]:
        with self.connect() as connection:
            return connection.execute(
                """
                SELECT occurred_at, source, track_id, vehicle_class, confidence,
                       snapshot_path, event_type
                FROM traffic_events
                WHERE event_type IN ('wrong_way', 'red_light')
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

    def congestion_history(self, limit: int = 50) -> list[sqlite3.Row]:
        """Congestion changes; the level (padat / macet) is stored in vehicle_class."""
        with self.connect() as connection:
            return connection.execute(
                """
                SELECT occurred_at, source, vehicle_class AS level
                FROM traffic_events
                WHERE event_type = 'congestion'
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

    def clear_events(self) -> list[str]:
        with self.connect() as connection:
            snapshot_paths = [
                row["snapshot_path"]
                for row in connection.execute(
                    "SELECT snapshot_path FROM traffic_events WHERE snapshot_path IS NOT NULL"
                )
            ]
            connection.execute("DELETE FROM traffic_events")
        return snapshot_paths

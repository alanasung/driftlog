"""SQLite persistence for samples, alarms and link statistics."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from driftlog.drift import Alarm

_SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
    boot_id INTEGER NOT NULL,
    seq INTEGER NOT NULL,
    t_us INTEGER NOT NULL,
    resistance_0_ohm REAL,
    resistance_1_ohm REAL,
    temperature_0_k REAL,
    temperature_1_k REAL,
    status_0 INTEGER NOT NULL,
    status_1 INTEGER NOT NULL,
    relative_humidity_percent REAL,
    air_temperature_k REAL,
    humidity_status INTEGER NOT NULL,
    PRIMARY KEY (boot_id, seq)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS alarms (
    t_s REAL NOT NULL,
    statistic REAL NOT NULL,
    direction INTEGER NOT NULL,
    onset_estimate_s REAL
);
CREATE TABLE IF NOT EXISTS link_stats (
    recorded_at_us INTEGER NOT NULL,
    stats_json TEXT NOT NULL
);
"""

SampleRow = tuple[
    int,
    int,
    int,
    float | None,
    float | None,
    float | None,
    float | None,
    int,
    int,
    float | None,
    float | None,
    int,
]


class SampleStore:
    """Buffers samples and commits in batches, so a crash loses at most one batch."""

    def __init__(
        self, path: Path | str, batch_size: int = 256, check_same_thread: bool = True
    ) -> None:
        # Pass check_same_thread=False only when the caller serializes all access itself.
        self._connection = sqlite3.connect(path, check_same_thread=check_same_thread)
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA synchronous=NORMAL")
        self._connection.executescript(_SCHEMA)
        self._batch_size = batch_size
        self._pending: list[SampleRow] = []

    def add_sample(self, row: SampleRow) -> None:
        self._pending.append(row)
        if len(self._pending) >= self._batch_size:
            self.flush()

    def add_alarm(self, alarm: Alarm) -> None:
        self._connection.execute(
            "INSERT INTO alarms VALUES (?, ?, ?, ?)",
            (alarm.t_s, alarm.statistic, alarm.direction, alarm.onset_estimate_s),
        )
        self._connection.commit()

    def add_link_stats(self, recorded_at_us: int, stats: dict[str, int]) -> None:
        self._connection.execute(
            "INSERT INTO link_stats VALUES (?, ?)", (recorded_at_us, json.dumps(stats))
        )
        self._connection.commit()

    def flush(self) -> None:
        if self._pending:
            # OR IGNORE keeps a replayed capture from failing on rows it already stored.
            placeholders = ", ".join("?" * len(self._pending[0]))
            self._connection.executemany(
                f"INSERT OR IGNORE INTO samples VALUES ({placeholders})", self._pending
            )
            self._connection.commit()
            self._pending.clear()

    def count_samples(self) -> int:
        self.flush()
        row = self._connection.execute("SELECT COUNT(*) FROM samples").fetchone()
        return int(row[0])

    def close(self) -> None:
        self.flush()
        self._connection.close()

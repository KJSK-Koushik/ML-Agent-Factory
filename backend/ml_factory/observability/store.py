from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from ml_factory.common.config import get_settings
from ml_factory.observability.states import AgentState, TelemetryEvent

_SCHEMA = """
CREATE TABLE IF NOT EXISTS telemetry_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL DEFAULT '',
    agent TEXT NOT NULL,
    kind TEXT NOT NULL,
    state TEXT,
    activity TEXT,
    correlation_id TEXT,
    timestamp TEXT NOT NULL,
    payload TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_telemetry_run ON telemetry_events (run_id, id);
CREATE INDEX IF NOT EXISTS idx_telemetry_corr ON telemetry_events (correlation_id);
"""


class TelemetryStore:
    """Durable telemetry log. SQLite in WAL mode so the SSE reader and pipeline
    writers do not block each other; one lock serializes writes from worker threads."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or (get_settings().registry_path.parent / "telemetry.sqlite3")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        # Live view of each agent's latest state, served without touching SQLite.
        self._agent_states: dict[str, dict[str, Any]] = {}

    def record(self, event: TelemetryEvent) -> TelemetryEvent:
        with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO telemetry_events (run_id, agent, kind, state, activity, correlation_id, timestamp, payload) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    event.run_id,
                    event.agent,
                    event.kind.value,
                    event.state.value if event.state else None,
                    event.activity,
                    event.correlation_id,
                    event.timestamp,
                    json.dumps(event.payload, default=str),
                ),
            )
            self._conn.commit()
            event.id = cursor.lastrowid
            if event.state is not None:
                self._agent_states[event.agent] = {
                    "agent": event.agent,
                    "state": event.state.value,
                    "activity": event.activity,
                    "run_id": event.run_id,
                    "since": event.timestamp,
                }
        return event

    def agent_snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._agent_states.values())

    def events_for_run(self, run_id: str, after_id: int = 0, limit: int = 2000) -> list[TelemetryEvent]:
        return self._query(
            "SELECT * FROM telemetry_events WHERE run_id = ? AND id > ? ORDER BY id ASC LIMIT ?",
            (run_id, after_id, limit),
        )

    def recent(self, limit: int = 200) -> list[TelemetryEvent]:
        rows = self._query(
            "SELECT * FROM telemetry_events ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        return list(reversed(rows))

    def _query(self, sql: str, params: tuple) -> list[TelemetryEvent]:
        with self._lock:
            cursor = self._conn.execute(sql, params)
            columns = [item[0] for item in cursor.description]
            rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
        events = []
        for row in rows:
            row["payload"] = json.loads(row.get("payload") or "{}")
            row["state"] = AgentState(row["state"]) if row.get("state") else None
            events.append(TelemetryEvent(**row))
        return events

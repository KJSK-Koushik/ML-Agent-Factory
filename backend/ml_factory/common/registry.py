from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ml_factory.common.config import get_settings
from ml_factory.common.utils import to_jsonable


class ExperimentRegistry:
    """SQLite-backed experiment registry with no process-local mutable state."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or get_settings().registry_path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _init(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    dataset_hash TEXT NOT NULL,
                    problem_type TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    hyperparameters TEXT NOT NULL,
                    metrics TEXT NOT NULL,
                    artifact_path TEXT NOT NULL,
                    is_production INTEGER NOT NULL DEFAULT 0,
                    tags TEXT NOT NULL DEFAULT '[]'
                )
                """
            )
            connection.commit()

    def record_run(
        self,
        *,
        run_id: str,
        dataset_hash: str,
        problem_type: str,
        algorithm: str,
        hyperparameters: dict[str, Any],
        metrics: dict[str, Any],
        artifact_path: Path,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, timestamp, dataset_hash, problem_type, algorithm,
                    hyperparameters, metrics, artifact_path, is_production, tags
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, COALESCE((SELECT is_production FROM runs WHERE run_id = ?), 0), COALESCE((SELECT tags FROM runs WHERE run_id = ?), '[]'))
                """,
                (
                    run_id,
                    datetime.now(timezone.utc).isoformat(),
                    dataset_hash,
                    problem_type,
                    algorithm,
                    json.dumps(to_jsonable(hyperparameters), sort_keys=True),
                    json.dumps(to_jsonable(metrics), sort_keys=True),
                    str(artifact_path),
                    run_id,
                    run_id,
                ),
            )
            connection.commit()

    def list_runs(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM runs ORDER BY timestamp DESC").fetchall()
        return [self._row_to_dict(row) for row in rows]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def tag_production(self, run_id: str) -> None:
        with self._connect() as connection:
            connection.execute("UPDATE runs SET is_production = 0 WHERE dataset_hash = (SELECT dataset_hash FROM runs WHERE run_id = ?)", (run_id,))
            connection.execute("UPDATE runs SET is_production = 1 WHERE run_id = ?", (run_id,))
            connection.commit()

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["hyperparameters"] = json.loads(data["hyperparameters"])
        data["metrics"] = json.loads(data["metrics"])
        data["tags"] = json.loads(data["tags"])
        data["is_production"] = bool(data["is_production"])
        return data


from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from ml_factory.common.config import get_settings
from ml_factory.evaluation.metrics import EvalRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS eval_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    created_at TEXT NOT NULL,
    scores TEXT NOT NULL DEFAULT '{}',
    composite REAL NOT NULL,
    grade TEXT NOT NULL,
    judge_model TEXT,
    details TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_eval_run ON eval_records (run_id, id);
"""


class EvalStore:
    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or (get_settings().registry_path.parent / "evaluations.sqlite3")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def save(self, record: EvalRecord) -> EvalRecord:
        with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO eval_records (run_id, subject, created_at, scores, composite, grade, judge_model, details) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.run_id,
                    record.subject,
                    record.created_at,
                    json.dumps(record.scores),
                    record.composite,
                    record.grade,
                    record.judge_model,
                    json.dumps(record.details, default=str),
                ),
            )
            self._conn.commit()
            record.id = cursor.lastrowid
        return record

    def for_run(self, run_id: str) -> list[EvalRecord]:
        return self._query("SELECT * FROM eval_records WHERE run_id = ? ORDER BY id ASC", (run_id,))

    def recent(self, limit: int = 50) -> list[EvalRecord]:
        return list(reversed(self._query("SELECT * FROM eval_records ORDER BY id DESC LIMIT ?", (limit,))))

    def _query(self, sql: str, params: tuple) -> list[EvalRecord]:
        with self._lock:
            cursor = self._conn.execute(sql, params)
            columns = [item[0] for item in cursor.description]
            rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
        records = []
        for row in rows:
            row["scores"] = json.loads(row.get("scores") or "{}")
            row["details"] = json.loads(row.get("details") or "{}")
            records.append(EvalRecord(**row))
        return records

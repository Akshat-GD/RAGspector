"""SQLite persistence for audits launched from the dashboard.

Artefacts of the research pipeline live in JSON Lines files (so they can be
inspected and handed around); the dashboard additionally keeps every audit it
launches -- its status, live selection trace and final result -- in a small
SQLite database, so audits survive a restart of the server.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS audits (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run         TEXT NOT NULL,
    policy      TEXT NOT NULL,
    budget      REAL NOT NULL,
    seed        INTEGER NOT NULL,
    status      TEXT NOT NULL,          -- queued | running | finished | failed | cancelled
    stop_reason TEXT,
    error       TEXT,
    created_at  TEXT NOT NULL,
    finished_at TEXT,
    summary     TEXT                    -- JSON: profile, counts
);
CREATE TABLE IF NOT EXISTS audit_steps (
    audit_id INTEGER NOT NULL REFERENCES audits(id),
    step     INTEGER NOT NULL,
    payload  TEXT NOT NULL,             -- JSON of one TraceStep
    PRIMARY KEY (audit_id, step)
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AuditStore:
    """Thread-safe wrapper around one SQLite file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._connection = sqlite3.connect(self.path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        with self._lock:
            self._connection.executescript(SCHEMA)
            # Audits that were running when the server stopped can never finish.
            self._connection.execute("UPDATE audits SET status = 'failed', error = 'server restarted' "
                                     "WHERE status IN ('queued', 'running')")
            self._connection.commit()

    def create(self, run: str, policy: str, budget: float, seed: int) -> int:
        with self._lock:
            cursor = self._connection.execute(
                "INSERT INTO audits (run, policy, budget, seed, status, created_at) VALUES (?, ?, ?, ?, 'queued', ?)",
                (run, policy, budget, seed, _now()))
            self._connection.commit()
            return int(cursor.lastrowid)

    def set_status(self, audit_id: int, status: str, stop_reason: Optional[str] = None, error: Optional[str] = None,
                   summary: Optional[dict[str, Any]] = None) -> None:
        finished = _now() if status in ("finished", "failed", "cancelled") else None
        with self._lock:
            self._connection.execute(
                "UPDATE audits SET status = ?, stop_reason = COALESCE(?, stop_reason), error = COALESCE(?, error), "
                "finished_at = COALESCE(?, finished_at), summary = COALESCE(?, summary) WHERE id = ?",
                (status, stop_reason, error, finished, json.dumps(summary) if summary is not None else None, audit_id))
            self._connection.commit()

    def add_step(self, audit_id: int, step: int, payload: dict[str, Any]) -> None:
        with self._lock:
            self._connection.execute("INSERT OR REPLACE INTO audit_steps (audit_id, step, payload) VALUES (?, ?, ?)",
                                     (audit_id, step, json.dumps(payload)))
            self._connection.commit()

    @staticmethod
    def _row(row: sqlite3.Row) -> dict[str, Any]:
        record = dict(row)
        record["summary"] = json.loads(record["summary"]) if record.get("summary") else None
        return record

    def get(self, audit_id: int) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._connection.execute("SELECT * FROM audits WHERE id = ?", (audit_id,)).fetchone()
            if row is None:
                return None
            steps = self._connection.execute(
                "SELECT payload FROM audit_steps WHERE audit_id = ? ORDER BY step", (audit_id,)).fetchall()
        record = self._row(row)
        record["steps"] = [json.loads(s["payload"]) for s in steps]
        return record

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute("SELECT * FROM audits ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [self._row(row) for row in rows]

    def close(self) -> None:
        with self._lock:
            self._connection.close()

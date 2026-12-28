"""Minimal local audit persistence. Stores no filenames, DICOM tags, or free-text notes."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any


def _db_path() -> Path:
    return Path(os.getenv("MAMMO_AUDIT_DB", "data/audit.sqlite3"))


def append_review_event(case_id: str, status: str, views_loaded: list[str], timestamp_utc: str) -> None:
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    case_ref = hashlib.sha256(case_id.strip().encode("utf-8")).hexdigest()[:16]
    payload = json.dumps(sorted(views_loaded))
    with sqlite3.connect(path) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS review_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                case_ref TEXT NOT NULL,
                event_type TEXT NOT NULL,
                status TEXT NOT NULL,
                views_loaded_json TEXT NOT NULL
            )"""
        )
        conn.execute(
            "INSERT INTO review_events(timestamp_utc, case_ref, event_type, status, views_loaded_json) VALUES (?, ?, ?, ?, ?)",
            (timestamp_utc, case_ref, "research_review_saved", status, payload),
        )
        conn.commit()


def read_recent_events(limit: int = 200) -> list[dict[str, Any]]:
    path = _db_path()
    if not path.exists():
        return []
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT timestamp_utc, case_ref, event_type, status, views_loaded_json FROM review_events ORDER BY id DESC LIMIT ?",
            (max(1, min(int(limit), 1000)),),
        ).fetchall()
    return [
        {
            "timestamp_utc": row["timestamp_utc"],
            "case_ref": row["case_ref"],
            "event": row["event_type"],
            "status": row["status"],
            "views_loaded": json.loads(row["views_loaded_json"]),
        }
        for row in rows
    ]

"""Append-only SQLite events. No graph field is fused using future observations."""

from __future__ import annotations

import json
import math
import sqlite3
import uuid
from pathlib import Path


class EventStore:
    def __init__(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("""CREATE TABLE IF NOT EXISTS events (
            seq INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE NOT NULL,
            episode TEXT NOT NULL, observed_at REAL NOT NULL, available_at REAL NOT NULL,
            kind TEXT NOT NULL, payload TEXT NOT NULL)""")
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS causal_events ON events(episode, available_at, observed_at)"
        )
        self.connection.commit()

    def append(self, episode, kind, observed_at, payload, available_at=None, event_id=None) -> int:
        observed_at = float(observed_at)
        available_at = observed_at if available_at is None else float(available_at)
        if not episode or not kind or not math.isfinite(observed_at) or not math.isfinite(available_at):
            raise ValueError("Invalid event metadata")
        if observed_at < 0 or available_at < observed_at:
            raise ValueError("available_at must be >= nonnegative observed_at")
        encoded = json.dumps(payload, sort_keys=True, allow_nan=False)
        event_id = event_id or uuid.uuid4().hex
        values = (event_id, str(episode), observed_at, available_at, kind, encoded)
        with self.connection:
            existing = self.connection.execute(
                "SELECT seq,episode,observed_at,available_at,kind,payload FROM events WHERE event_id=?",
                (event_id,),
            ).fetchone()
            if existing:
                if tuple(existing[1:]) != values[1:]:
                    raise ValueError("An existing event_id cannot be overwritten")
                return int(existing[0])
            cursor = self.connection.execute(
                "INSERT INTO events(event_id,episode,observed_at,available_at,kind,payload) VALUES(?,?,?,?,?,?)",
                values,
            )
        return int(cursor.lastrowid)

    def events(self, episode, as_of: float, version: int | None = None) -> list[dict]:
        if not math.isfinite(as_of) or as_of < 0:
            raise ValueError("as_of must be a finite nonnegative timestamp")
        version = self.version if version is None else int(version)
        rows = self.connection.execute(
            "SELECT seq,event_id,observed_at,available_at,kind,payload FROM events "
            "WHERE episode=? AND observed_at<=? AND available_at<=? AND seq<=? ORDER BY observed_at,seq",
            (episode, as_of, as_of, version),
        ).fetchall()
        return [
            {
                "seq": row[0],
                "event_id": row[1],
                "observed_at": row[2],
                "available_at": row[3],
                "kind": row[4],
                "payload": json.loads(row[5]),
            }
            for row in rows
        ]

    @property
    def version(self):
        return int(self.connection.execute("SELECT COALESCE(MAX(seq),0) FROM events").fetchone()[0])

    def close(self):
        self.connection.close()

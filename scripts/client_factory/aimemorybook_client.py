"""Local AI-Memory-Book retrieval over isolated, persistent turn archives."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text")
    return value


def _compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class AIMemoryBookClient:
    """Stage source turns in SQLite and rebuild one user's index per query."""

    def __init__(self):
        directory = Path(_text(os.getenv("AIMEMORYBOOK_DIR"), "AIMEMORYBOOK_DIR"))
        reader = os.getenv("AIMEMORYBOOK_READER", "0")
        if reader not in ("0", "1"):
            raise ValueError("AIMEMORYBOOK_READER must be 0 or 1")
        self.reader = reader == "1"
        self._ten = None
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = directory / "aimemorybook.sqlite3"
        with closing(self._connect()) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    seq INTEGER PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    session_key TEXT,
                    stamp TEXT NOT NULL,
                    turns TEXT NOT NULL,
                    UNIQUE(user_id, session_key)
                )
            """)

    def _connect(self):
        return sqlite3.connect(self.path, timeout=60)

    def add(self, messages, user_id, session_key=None):
        _text(user_id, "user_id")
        if session_key is not None:
            _text(session_key, "session_key")
        if not messages:
            raise ValueError("empty session")
        turns = []
        stamp = messages[0].get("chat_time")
        for message in messages:
            role = message.get("role")
            if role not in ("user", "assistant"):
                raise ValueError("unsupported message role")
            if message.get("chat_time") != stamp:
                raise ValueError("inconsistent session timestamps")
            turns.append({"role": role, "content": _text(message.get("content"), "content")})
        date = ""
        if stamp:
            instant = datetime.fromisoformat(stamp)
            if instant.tzinfo is not None:
                instant = instant.astimezone(timezone.utc)
            date = instant.strftime("%Y/%m/%d (%a) %H:%M")
        if self._ten is not None and self._ten[0] == user_id:
            self.close()
        payload = _compact(turns)
        with closing(self._connect()) as db, db:
            cursor = db.execute(
                "INSERT INTO sessions(user_id, session_key, stamp, turns) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(user_id, session_key) DO NOTHING",
                (user_id, session_key, date, payload),
            )
            if not cursor.rowcount:
                existing = db.execute(
                    "SELECT stamp, turns FROM sessions WHERE user_id=? AND session_key=?",
                    (user_id, session_key),
                ).fetchone()
                if existing != (date, payload):
                    raise ValueError("conflicting retry for existing session")

    def close(self):
        if self._ten is not None:
            self._ten[2].close()
            self._ten = None

    def search(self, query, user_id, top_k):
        _text(user_id, "user_id")
        _text(query, "query")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT stamp, turns FROM sessions WHERE user_id=? ORDER BY seq",
                (user_id,),
            ).fetchall()
        # Reuse an index only for a byte-equivalent snapshot of one user.
        # Re-read the archive even when another process owns ingestion.
        if self._ten is not None and (user_id != self._ten[0] or rows != self._ten[1]):
            self.close()
        if not rows:
            return []
        use_ten = os.getenv("AIMEMORYBOOK_TEN", "0") == "1"
        use_halu = os.getenv("AIMEMORYBOOK_HALU", "0") == "1"
        if use_ten and use_halu:
            raise ValueError("choose one cached retrieval mode")
        if use_ten or use_halu:
            if use_halu:
                from benchmarks.omni_halu.selector import Selector
            else:
                from benchmarks.omni_beam10.selector import Selector
            if self._ten is not None and not isinstance(self._ten[2], Selector):
                self.close()
            if self._ten is None:
                dates = [date for date, _ in rows]
                sessions = [json.loads(turns) for _, turns in rows]
                self._ten = (user_id, rows, Selector(sessions, dates))
            return self._ten[2].search(query)[:top_k]
        from benchmarks.thread_context import build_context

        dates = [date for date, _ in rows]
        sessions = [json.loads(turns) for _, turns in rows]
        if os.getenv("AIMEMORYBOOK_DIALOGUE", "0") == "1":
            from benchmarks.omni_locomo.dialogue import build_dialogue
            return build_dialogue(query, sessions, dates, top_k)
        if os.getenv("AIMEMORYBOOK_ARCHIVE", "0") == "1":
            from benchmarks.omni_beam.archive import build_context as build_archive
            return [_compact(item) for item in build_archive(query, sessions, dates)[:top_k]]
        if os.getenv("AIMEMORYBOOK_PAIRED", "0") == "1":
            from benchmarks.omni_beam.paired import build_context
        context = build_context(query, sessions, dates, max_bytes=58000)
        return [_compact(item) for item in context[:top_k]]

    def delete(self, user_id):
        _text(user_id, "user_id")
        if self._ten is not None and self._ten[0] == user_id:
            self.close()
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM sessions WHERE user_id=?", (user_id,))

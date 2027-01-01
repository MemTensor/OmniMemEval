"""Basira Cloud User Memory adapter. Use a disposable evaluation space."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from contextlib import closing, contextmanager
from pathlib import Path

from .base_client import env_str, require_env


def _digest(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class BasiraClient:
    """One service entity per (space, run, user), shared across pipeline processes."""

    def __init__(self):
        self.space = require_env("BASIRA_SPACE_ID")
        key = require_env("BASIRA_API_KEY")
        self.run_id = require_env("BASIRA_RUN_ID")
        try:
            from basira_client import BasiraClient as SDK
        except ImportError as exc:
            raise ImportError("Install the Basira Python SDK as described in docs/user_memory/basira.md") from exc

        root = Path(env_str("BASIRA_STATE_DIR") or ".local/basira")
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.db = root / (_digest(self.space, self.run_id) + ".sqlite3")
        with self._transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS users (uid TEXT PRIMARY KEY, entity TEXT UNIQUE)")
        self.api = SDK(self.space, key, timeout=60, max_retries=1)

    @contextmanager
    def _transaction(self):
        with closing(sqlite3.connect(self.db, timeout=180)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def _uid(user_id):
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        return _digest(user_id)

    def entity_id(self, user_id, *, create=False):
        """Never resolve a remote entity by a caller-supplied ID or display name."""
        uid = self._uid(user_id)
        with self._transaction() as db:
            found = db.execute("SELECT entity FROM users WHERE uid=?", (uid,)).fetchone()
            if found:
                return found[0]
            if not create:
                raise KeyError("No Basira mapping for this run and user")
            name = "omni-" + uuid.uuid4().hex
            row = self.api.create_entity("service", name)
            eid = row.get("entity_id")
            if (not eid or row.get("name") != name or row.get("entity_type") != "service"
                    or row.get("memory_space_id", self.space) != self.space):
                raise RuntimeError("Unexpected Basira entity receipt")
            db.execute("INSERT INTO users VALUES (?, ?)", (uid, eid))
            return eid

    def add(self, messages, user_id, session_key=None, batch_size=None):
        """Keep individual turns, speaker, session and source time. Wait for indexing."""
        self._uid(user_id)
        events = []
        for i, message in enumerate(messages):
            content = message["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Expected non-empty text in a Basira turn")
            speaker = message.get("name") or message.get("role") or "user"
            if not content.startswith(f"{speaker}:"):
                content = f"{speaker}: {content}"
            if message.get("name") and message.get("role"):
                content = f"{message['role']}: {content}"
            stamp = message.get("chat_time") or message.get("timestamp")
            session = session_key or message.get("session_id") or ""
            event = {
                "event_id": "turn-" + _digest(session, i, stamp, content),
                "kind": "document", "content": content,
                "title": f"Session {session} / turn {i + 1}"[:512],
            }
            if stamp:
                event["occurred_at"] = stamp
            events.append(event)
        if not events:
            return
        # A long turn can produce a manifest and several fragments across requests.
        expected_count = sum(len(self.api.prepare_document(event)) for event in events)
        eid = self.entity_id(user_id, create=True)
        receipts = self.api.events_batch(events, entity_id=eid, batch_size=batch_size or 100)
        if not receipts or any(
            r.get("entity_id") != eid or not r.get("job_id")
            or type(r.get("accepted_count")) is not int or r["accepted_count"] <= 0
            for r in receipts
        ):
            raise RuntimeError("Unexpected Basira batch receipt")
        if sum(r["accepted_count"] for r in receipts) != expected_count:
            raise RuntimeError("Basira batch count mismatch")
        jobs = self.api.wait_jobs(receipts, timeout=300)
        if len(jobs) != len(receipts) or any(
            job.get("entity_id") != eid or job.get("status") != "completed"
            or job.get("job_id") != receipt.get("job_id")
            or job.get("accepted_count", receipt["accepted_count"]) != receipt["accepted_count"]
            or job.get("completed_count") != receipt["accepted_count"]
            for job, receipt in zip(jobs, receipts)
        ):
            raise RuntimeError("Basira ingestion did not complete for this user")

    def search(self, query, user_id, top_k):
        adaptive = top_k == "adaptive"
        if not adaptive and (type(top_k) is not int or not 1 <= top_k <= 320):
            raise ValueError("Basira top_k must be an integer from 1 to 320 or adaptive")
        eid = self.entity_id(user_id)
        if not adaptive and top_k < 160:
            pages = [self.api.recall(query, entity_id=eid, limit=top_k)]
        else:
            pages = list(self.api.recall_pages(query, entity_id=eid, depth=top_k))
        if not pages or pages[-1].get("has_more"):
            raise RuntimeError("Incomplete Basira recall")
        # Validate the API bound without requesting a cap or truncating adaptive results.
        capacity = 320 if adaptive else top_k
        result = []
        for page in pages:
            if adaptive and page.get("depth_mode") != "adaptive":
                raise RuntimeError("Server did not confirm adaptive recall")
            result.extend(self._excerpts(page, eid, capacity - len(result)))
        return result

    def _excerpts(self, data, eid, remaining):
        hits = data.get("evidence")
        if (data.get("entity_id") != eid or data.get("memory_space_id") != self.space
                or data.get("flashback") is not False or not isinstance(hits, list)
                or data.get("count") != len(hits) or len(hits) > remaining):
            raise RuntimeError("Unexpected Basira recall scope or result count")
        if any(
            h.get("integrity_verified") is not True
            or not isinstance(h.get("excerpt"), str) or not h["excerpt"].strip()
            for h in hits
        ):
            raise RuntimeError("Incomplete or unverified Basira evidence")
        return [h["excerpt"] for h in hits]

    def delete(self, user_id):
        """Remove only an entity created by this run. Keep the mapping on failure."""
        uid = self._uid(user_id)
        with self._transaction() as db:
            row = db.execute("SELECT entity FROM users WHERE uid=?", (uid,)).fetchone()
            if row is None:
                return
            result = self.api.delete_entity(row[0])
            if (result.get("entity_id") != row[0] or result.get("status") != "deleted"
                    or not str(result.get("purge_receipt", "")).startswith("edp_")):
                raise RuntimeError("Invalid Basira deletion receipt")
            db.execute("DELETE FROM users WHERE uid=?", (uid,))

    def close(self):
        self.api.close()

"""KYB 0.10.10 User Memory adapter over its self-hosted HTTP API.

Stores raw turns without model calls. Tags filter users; they are not access
control. Retraction removes current entries but retains their Git history.
Use an explicit disposable benchmark endpoint, never a production store.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import date
from typing import Any
from urllib.parse import urlsplit

import requests

from .base_client import BaseApiClient, env_bool, env_int, env_str, require_env

SUPPORTED_KYB_VERSION = "0.10.10"


def _tag(user_id: str) -> str:
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a non-empty string")
    return "omni-" + hashlib.sha256(user_id.encode()).hexdigest()[:24]


class KybClient(BaseApiClient):
    def __init__(self) -> None:
        base_url = require_env("KYB_BASE_URL")
        parsed = urlsplit(base_url)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise ValueError("KYB_BASE_URL must be an HTTP(S) URL without credentials, query or fragment")
        token = env_str("KYB_API_TOKEN", "") or ""
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        super().__init__(
            base_url=base_url,
            headers=headers,
            qps=env_int("KYB_QPS", 0, min_value=0) or None,
            timeout=env_int("KYB_TIMEOUT", 60, min_value=1),
        )
        self.chunk_chars = env_int("KYB_CHUNK_CHARS", 1500, min_value=200)
        self.allow_delete = env_bool("KYB_ALLOW_DELETE", False)
        self.delete_max_pages = env_int("KYB_DELETE_MAX_PAGES", 100, min_value=1)

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        # Never expose response bodies, request URLs or transport exception text.
        try:
            response = getattr(self, f"_{method}")(path, **kwargs)
        except requests.RequestException:
            raise RuntimeError("KYB transport failed") from None
        if not 200 <= response.status_code < 300:
            raise RuntimeError(f"KYB HTTP {response.status_code}")
        try:
            data = response.json()
        except ValueError:
            raise RuntimeError("KYB returned invalid JSON") from None
        if not isinstance(data, dict):
            raise RuntimeError("KYB returned an invalid object")
        return data

    def _hits(self, tag: str, query: str, limit: int) -> list[dict[str, Any]]:
        data = self._request("get", "/search", params={
            "q": query, "tag": tag, "limit": limit, "deadlines": "false",
        })
        hits = data.get("hits")
        if not isinstance(hits, list) or len(hits) > limit:
            raise RuntimeError("KYB returned invalid hits")
        for hit in hits:
            if (not isinstance(hit, dict) or not isinstance(hit.get("key"), str)
                    or not hit["key"].startswith(tag + "-")
                    or ("tags" in hit and (not isinstance(hit["tags"], list) or tag not in hit["tags"]))):
                raise RuntimeError("KYB returned an out-of-scope or invalid hit")
        return hits

    def add(
        self, messages: list[dict[str, Any]], user_id: str,
        session_key: str | None = None, **_kw: Any,
    ) -> list[str]:
        tag = _tag(user_id)
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        if session_key is not None and not isinstance(session_key, str):
            raise ValueError("session_key must be a string")
        chunks: list[str] = []
        when = ""
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError("each message must be a dict")
            role = message.get("role", "user")
            content = message.get("content")
            if not all(isinstance(v, str) and v.strip() for v in (role, content)):
                raise ValueError("role and content must be non-empty strings")
            stamp = message.get("chat_time")
            if stamp and not when:
                if not isinstance(stamp, str):
                    raise ValueError("chat_time must be a date string")
                try:
                    date.fromisoformat(stamp[:10])
                except ValueError:
                    raise ValueError("chat_time must start with an ISO date") from None
                when = stamp
            line = f"{role}: {content}"
            if chunks and len(chunks[-1]) + 1 + len(line) <= self.chunk_chars:
                chunks[-1] += "\n" + line
            else:
                chunks.extend(line[i:i + self.chunk_chars] for i in range(0, len(line), self.chunk_chars))
        # Length-delimited input avoids ambiguities from embedded separators.
        batch = hashlib.sha256(json.dumps([tag, session_key, when, chunks]).encode()).hexdigest()[:24]
        keys = []
        for n, chunk in enumerate(chunks):
            entry: dict[str, Any] = {
                "key": f"{tag}-{batch}-{n}",
                "title": f"Conversation on {when}" if when else "Conversation",
                "body": chunk,
                "tags": [tag],
            }
            if when:
                entry["event_date"] = when[:10]
            self._request("post", "/knowledge", json=entry)
            keys.append(entry["key"])
        return keys

    def search(self, query: str, user_id: str, top_k: int = 20, **_kw: Any) -> list[str]:
        tag = _tag(user_id)
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        hits = self._hits(tag, query, top_k)
        if any(not all(isinstance(h.get(k), str) for k in ("title", "body")) for h in hits):
            raise RuntimeError("KYB returned invalid hit text")
        return [f"{h['title']}\n{h['body']}" for h in hits]

    def delete(self, user_id: str) -> None:
        tag = _tag(user_id)
        if not self.allow_delete:
            raise RuntimeError("Set KYB_ALLOW_DELETE=true only for a disposable benchmark instance")
        seen: set[str] = set()
        for _ in range(self.delete_max_pages):
            hits = self._hits(tag, "", 200)
            if not hits:
                return
            keys = [hit["key"] for hit in hits]
            if len(set(keys)) != len(keys) or seen.intersection(keys):
                raise RuntimeError("KYB cleanup made no progress")
            # Validate the entire page before retracting anything from it.
            if any(any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in key) for key in keys):
                raise RuntimeError("KYB returned an unsafe cleanup key")
            for key in keys:
                self._request("delete", f"/knowledge/{key}")
            seen.update(keys)
        if self._hits(tag, "", 1):
            raise RuntimeError("KYB cleanup page limit reached; cleanup may be partial")

    def await_indexing(self, timeout: float = 300) -> None:
        """Wait for server-wide vector work; lexical writes are synchronous."""
        if timeout < 0:
            raise ValueError("timeout must be non-negative")
        end = time.monotonic() + timeout
        while self._request("get", "/healthz").get("vectors_pending"):
            if time.monotonic() >= end:
                raise TimeoutError("KYB vectors still pending")
            time.sleep(0.1)

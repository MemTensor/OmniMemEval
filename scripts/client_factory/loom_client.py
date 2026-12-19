"""ClickHouse Loom adapter over its self-hosted HTTP API.

ClickHouse Loom (https://github.com/ClickHouse/loom) is an open-source
(Apache-2.0) context plane for coding agents providing persistent memory,
code intelligence, and documentation on one ClickHouse-backed server.

Each benchmark user_id is isolated in its own Loom namespace
(<LOOM_NAMESPACE_PREFIX>-<safe_user_id>) so conversations never leak
across users and delete(user_id) erases only that user's namespace via
POST /v1/erasure.request.

Configurable environment variables:
    LOOM_API_KEY                    - Bearer token for the Loom server (required)
    LOOM_BASE_URL                   - Loom server base URL (default: http://localhost:8000)
    LOOM_ORG                        - Loom organization name (default: default)
    LOOM_NAMESPACE_PREFIX           - Namespace prefix per benchmark user (default: omnimemeval)
    LOOM_SEARCH_MODE                - Optional search mode override (e.g. rrf)
    LOOM_RERANK                     - Optional reranker override (e.g. builtin:openai)
    LOOM_REGISTER_BENCH_NAMESPACE   - Register namespaces with traffic_class=bench (default: true)
    LOOM_QPS                        - Client-side QPS cap (default: 5; 0 disables)
    LOOM_TIMEOUT                    - HTTP request timeout in seconds (default: 120)
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from typing import Any

from .base_client import (
    BaseApiClient,
    env_bool,
    env_int,
    env_str,
    require_env,
)

log = logging.getLogger(__name__)

_SAFE_NS_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,120}$")
_NON_SAFE_CHAR_RE = re.compile(r"[^a-z0-9._-]+")


def _require_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _namespace_for_user(prefix: str, user_id: str) -> str:
    """Map user_id deterministically to a collision-free Loom namespace."""
    clean_prefix = _NON_SAFE_CHAR_RE.sub("-", prefix.lower()).strip("-._") or "omnimemeval"
    raw = _require_text(user_id, "user_id")
    lower = raw.lower()
    if _SAFE_NS_RE.match(lower) and lower == raw:
        candidate = f"{clean_prefix}-{lower}"
        if len(candidate) <= 120:
            return candidate
    slug = _NON_SAFE_CHAR_RE.sub("-", lower).strip("-._")[:48] or "user"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"{clean_prefix}-{slug}-{digest}"


def _extract_hit_text(item: Any) -> str:
    """Normalize a Loom memory.search hit into a plain text snippet."""
    if isinstance(item, str):
        return item.strip()
    if not isinstance(item, dict):
        return str(item).strip()
    for key in ("content", "text", "value", "memory", "summary", "fact"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            text = val.strip()
            obs = item.get("observation_date") or item.get("created_at")
            if isinstance(obs, str) and obs.strip():
                return f"[{obs.strip()}] {text}"
            return text
    return ""


class LoomClient(BaseApiClient):
    """REST client for ClickHouse Loom (/v1/memory.* and /v1/erasure.request)."""

    def __init__(self) -> None:
        api_key = require_env("LOOM_API_KEY")
        base_url = env_str("LOOM_BASE_URL", "http://localhost:8000") or "http://localhost:8000"
        qps = env_int("LOOM_QPS", 5, min_value=0)
        timeout = env_int("LOOM_TIMEOUT", 120, min_value=1)
        super().__init__(
            base_url=base_url,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            qps=qps or None,
            timeout=timeout,
        )
        self.org = env_str("LOOM_ORG", "default") or "default"
        self.namespace_prefix = env_str("LOOM_NAMESPACE_PREFIX", "omnimemeval") or "omnimemeval"
        self.search_mode = env_str("LOOM_SEARCH_MODE", "") or ""
        self.rerank = env_str("LOOM_RERANK", "") or ""
        self.register_bench_namespace = env_bool("LOOM_REGISTER_BENCH_NAMESPACE", True)
        self._registered_namespaces: set[str] = set()
        self._lock = threading.Lock()

    def _namespace(self, user_id: str) -> str:
        return _namespace_for_user(self.namespace_prefix, user_id)

    def _ensure_namespace(self, namespace: str) -> None:
        if not self.register_bench_namespace:
            return
        with self._lock:
            if namespace in self._registered_namespaces:
                return
        body = {
            "org": self.org,
            "namespace": namespace,
            "owner_email": "omnimemeval@loom.local",
            "description": f"OmniMemEval isolated namespace {namespace}",
            "traffic_class": "bench",
            "kind": "bench",
        }
        try:
            resp = self._post("/v1/namespace.register", json=body)
            if resp.status_code < 400 or resp.status_code == 409:
                with self._lock:
                    self._registered_namespaces.add(namespace)
        except Exception as exc:  # pragma: no cover - best-effort bookkeeping
            log.warning("Loom namespace.register failed for %s: %s", namespace, exc)

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        def _call() -> dict[str, Any]:
            resp = self._post(path, json=payload)
            resp.raise_for_status()
            return resp.json() if resp.content else {}

        return self.sdk_retry(_call)

    def add(
        self,
        messages: list[dict[str, Any]],
        user_id: str,
        session_key: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Ingest a batch of conversation messages into user_id's Loom namespace."""
        uid = _require_text(user_id, "user_id")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")

        namespace = self._namespace(uid)
        self._ensure_namespace(namespace)

        normalized: list[dict[str, str]] = []
        observation_date: str | None = kwargs.get("observation_date")
        for msg in messages:
            if not isinstance(msg, dict):
                raise ValueError("each message must be a dict")
            role = _require_text(msg.get("role", "user"), "role")
            content = _require_text(msg.get("content"), "content")
            normalized.append({"role": role, "content": content})
            if not observation_date and isinstance(msg.get("chat_time"), str) and msg["chat_time"].strip():
                observation_date = msg["chat_time"].strip()

        session_id = (
            f"{namespace}:{session_key.strip()}"
            if isinstance(session_key, str) and session_key.strip()
            else f"{namespace}:session"
        )
        payload: dict[str, Any] = {
            "org": self.org,
            "namespace": namespace,
            "user_id": uid,
            "session_id": session_id,
            "messages": normalized,
        }
        if observation_date:
            payload["observation_date"] = observation_date

        return self._post_json("/v1/memory.set_from_messages", payload)

    def search(
        self,
        query: str,
        user_id: str,
        top_k: int = 20,
        **kwargs: Any,
    ) -> list[str]:
        """Search memories inside user_id's isolated Loom namespace."""
        uid = _require_text(user_id, "user_id")
        q = _require_text(query, "query")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")

        namespace = self._namespace(uid)
        payload: dict[str, Any] = {
            "org": self.org,
            "namespace": namespace,
            "user_id": uid,
            "query": q,
            "top_k": top_k,
            "namespace_scope": "this",
        }
        if self.search_mode:
            payload["search_mode"] = self.search_mode
        if self.rerank:
            payload["rerank"] = self.rerank

        data = self._post_json("/v1/memory.search", payload)
        results = data.get("results") or []
        hits: list[str] = []
        for item in results:
            text = _extract_hit_text(item)
            if text:
                hits.append(text)
        return hits[:top_k]

    def delete(self, user_id: str) -> dict[str, Any]:
        """Erase all memory data in user_id's isolated Loom namespace."""
        uid = _require_text(user_id, "user_id")
        namespace = self._namespace(uid)
        payload = {
            "org": self.org,
            "scope_type": "namespace",
            "scope_value": namespace,
            "requester": "omnimemeval@loom.local",
        }
        result = self._post_json("/v1/erasure.request", payload)
        with self._lock:
            self._registered_namespaces.discard(namespace)
        return result

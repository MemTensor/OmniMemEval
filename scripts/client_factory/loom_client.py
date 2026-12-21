"""ClickHouse Loom adapter over its self-hosted HTTP API.

ClickHouse Loom (https://github.com/ClickHouse/loom) is an open-source
(Apache-2.0) context plane for coding agents providing persistent memory,
code intelligence, and documentation on one ClickHouse-backed server.

Supported Loom server version:
    ClickHouse Loom 1.4.2 (verified against main commit c2dd2f74b,
    /v1/namespace.register, /v1/memory.set_from_messages, /v1/memory.search,
    /v1/erasure.request, and /v1/erasure.status).

Each benchmark user_id is isolated in its own Loom namespace
(<LOOM_NAMESPACE_PREFIX>-<slug>-<sha256_16>) so conversations never leak
across users and delete(user_id) erases only that user's namespace via
POST /v1/erasure.request.

Configurable environment variables:
    LOOM_API_KEY                    - Bearer token for the Loom server (required)
    LOOM_BASE_URL                   - Loom server base URL (default: http://localhost:8000)
    LOOM_ORG                        - Loom organization name (default: default)
    LOOM_AGENT                      - Agent identifier sent on memory writes (default: omnimemeval)
    LOOM_NAMESPACE_PREFIX           - Namespace prefix per benchmark user (default: omnimemeval)
    LOOM_SEARCH_MODE                - Optional search mode override (e.g. rrf)
    LOOM_RERANK                     - Optional reranker override (e.g. builtin:openai)
    LOOM_REGISTER_BENCH_NAMESPACE   - Register namespaces with traffic_class=bench (default: true)
    LOOM_ERASURE_POLL_TIMEOUT       - Seconds to poll erasure.status if in_progress (default: 30; 0 disables)
    LOOM_ERASURE_POLL_INTERVAL      - Poll interval in seconds for erasure.status (default: 1)
    LOOM_QPS                        - Client-side QPS cap (default: 5; 0 disables)
    LOOM_TIMEOUT                    - HTTP request timeout in seconds (default: 120)
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
import time
from typing import Any

from .base_client import (
    BaseApiClient,
    env_bool,
    env_float,
    env_int,
    env_str,
    require_env,
)

log = logging.getLogger(__name__)

SUPPORTED_LOOM_VERSION = "1.4.2"

_NON_NS_CHAR_RE = re.compile(r"[^a-z0-9-]+")
_MULTI_HYPHEN_RE = re.compile(r"-{2,}")


def _require_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _sanitize_ns_part(text: str, max_len: int, fallback: str) -> str:
    cleaned = _MULTI_HYPHEN_RE.sub("-", _NON_NS_CHAR_RE.sub("-", text.lower())).strip("-")
    cleaned = cleaned[:max_len].rstrip("-")
    return cleaned or fallback


def _namespace_for_user(prefix: str, user_id: str) -> str:
    """Map user_id deterministically and unambiguously to a Loom namespace.

    Always appends a 16-hex-character SHA-256 digest of the exact user_id so
    no two distinct user_ids can collide across readable and hashed forms
    (for example, "User" vs "user-b512d97e7cbf"). Output uses only lowercase
    ASCII letters, digits, and hyphens, starts with an alphanumeric character,
    and stays well under Loom's 128-character namespace limit.
    """
    clean_prefix = _sanitize_ns_part(prefix, max_len=32, fallback="omnimemeval")
    raw = _require_text(user_id, "user_id")
    slug = _sanitize_ns_part(raw, max_len=48, fallback="user")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{clean_prefix}-{slug}-{digest}"


def _extract_hit_text(item: Any) -> str:
    """Normalize a Loom memory.search hit into a plain text snippet.

    Loom's _MemorySearchHit exposes content_excerpt as its primary text field;
    fallback keys are checked only if content_excerpt is absent.
    """
    if isinstance(item, str):
        return item.strip()
    if not isinstance(item, dict):
        return str(item).strip()
    for key in ("content_excerpt", "content", "text", "value", "memory", "summary", "fact"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            text = val.strip()
            obs = (
                item.get("temporal_anchor")
                or item.get("valid_at")
                or item.get("observation_date")
                or item.get("recorded_at")
                or item.get("created_at")
            )
            if isinstance(obs, str) and obs.strip():
                return f"[{obs.strip()}] {text}"
            return text
    return ""


class LoomClient(BaseApiClient):
    """REST client for ClickHouse Loom (/v1/memory.* and /v1/erasure.*)."""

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
        self.agent = env_str("LOOM_AGENT", "omnimemeval") or "omnimemeval"
        self.namespace_prefix = env_str("LOOM_NAMESPACE_PREFIX", "omnimemeval") or "omnimemeval"
        self.search_mode = env_str("LOOM_SEARCH_MODE", "") or ""
        self.rerank = env_str("LOOM_RERANK", "") or ""
        self.register_bench_namespace = env_bool("LOOM_REGISTER_BENCH_NAMESPACE", True)
        self.erasure_poll_timeout = env_float("LOOM_ERASURE_POLL_TIMEOUT", 30.0, min_value=0.0)
        self.erasure_poll_interval = env_float("LOOM_ERASURE_POLL_INTERVAL", 1.0, min_value=0.0)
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
            entry: dict[str, str] = {"role": role, "content": content}
            name = msg.get("name")
            if isinstance(name, str) and name.strip():
                entry["name"] = name.strip()[:80]
            normalized.append(entry)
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
            "agent": self.agent,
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

    def _poll_erasure_status(self, namespace: str, erasure_id: str) -> dict[str, Any]:
        deadline = time.monotonic() + self.erasure_poll_timeout
        last_result: dict[str, Any] = {"erasure_id": erasure_id, "status": "in_progress"}
        while time.monotonic() < deadline:
            if self.erasure_poll_interval > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(self.erasure_poll_interval, remaining))
            poll = self._post_json("/v1/erasure.status", {"erasure_id": erasure_id})
            if poll.get("found") is False:
                raise RuntimeError(
                    f"Loom erasure saga {erasure_id!r} for namespace {namespace!r} was not found"
                )
            last_result = poll
            status = str(poll.get("status") or "").strip().lower()
            if status != "in_progress":
                return poll
        return last_result

    def delete(self, user_id: str) -> dict[str, Any]:
        """Erase all memory data in user_id's isolated Loom namespace.

        Verifies that the Loom erasure saga reaches status == "completed"
        before evicting the namespace from the local registration cache. Raises
        RuntimeError if the erasure fails, times out while in_progress, or
        returns an unexpected status.
        """
        uid = _require_text(user_id, "user_id")
        namespace = self._namespace(uid)
        payload = {
            "org": self.org,
            "scope_type": "namespace",
            "scope_value": namespace,
            "requester": "omnimemeval@loom.local",
        }
        result = self._post_json("/v1/erasure.request", payload)
        status = str(result.get("status") or "").strip().lower()
        erasure_id = str(result.get("erasure_id") or "")

        if status == "in_progress" and erasure_id and self.erasure_poll_timeout > 0:
            result = self._poll_erasure_status(namespace, erasure_id)
            status = str(result.get("status") or "").strip().lower()

        if status == "completed":
            with self._lock:
                self._registered_namespaces.discard(namespace)
            return result

        if status == "failed":
            reason = str(result.get("failure_reason") or "unknown error")
            raise RuntimeError(
                f"Loom erasure failed for namespace {namespace!r} "
                f"(erasure_id={erasure_id!r}): {reason}"
            )

        if status == "in_progress":
            raise RuntimeError(
                f"Loom erasure for namespace {namespace!r} did not complete "
                f"(erasure_id={erasure_id!r}, status='in_progress')"
            )

        raise RuntimeError(
            f"Loom erasure for namespace {namespace!r} returned unexpected status "
            f"{status!r} (erasure_id={erasure_id!r})"
        )

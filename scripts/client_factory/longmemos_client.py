"""Pure Python stdlib client adapter for LongMemOS (UAMP v0.2 Memory Service)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import http.client
import json
import os
import re
import ssl
import threading
import time
from typing import Any
import unicodedata
from urllib.parse import urlsplit
import uuid

_SCOPE_PREFIX_RE = re.compile(
    r"\Aorg:[a-z0-9_-]+(/(branch|dept|proj|team|user):[a-z0-9_-]+)*\Z"
)
_SHA256_HEX_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")
_RFC3339_RE = re.compile(
    r"\A\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?(?:[Zz]|([+-])([01]\d|2[0-3]):([0-5]\d))\Z"
)
_SESSION_ID_RAW_MAX_BYTES = 4096
_CLASSIFICATIONS = frozenset({"public", "internal", "confidential", "restricted"})


def _is_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and bool(_SHA256_HEX_RE.match(val))


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _is_valid_rfc3339(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    m = _RFC3339_RE.match(val)
    if m is None:
        return False
    if m.group(2) is not None:
        hh = int(m.group(2))
        mm = int(m.group(3))
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            return False
    norm = re.sub(r"\.(\d{6})\d+", r".\1", val)
    if norm.endswith(("Z", "z")):
        norm = norm[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(norm)
    except ValueError:
        return False
    return dt.tzinfo is not None


def _validate_session_id(raw_sid: Any) -> str:
    if not isinstance(raw_sid, str):
        raise LongMemOSError("session_id must be a string", error_code="INVALID_SESSION_ID")
    if any(ord(c) < 0x20 or ord(c) == 0x7F or unicodedata.category(c) == "Cc" for c in raw_sid):
        raise LongMemOSError(
            "session_id must not contain control characters",
            error_code="INVALID_SESSION_ID",
        )
    if not raw_sid.strip():
        raise LongMemOSError("session_id must not be blank", error_code="INVALID_SESSION_ID")
    if len(raw_sid.encode("utf-8")) > _SESSION_ID_RAW_MAX_BYTES:
        raise LongMemOSError(
            "session_id exceeds 4096 UTF-8 bytes",
            error_code="INVALID_SESSION_ID",
        )
    return raw_sid
_CONSISTENCY_MODES = frozenset({"strong", "eventual"})
_RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})
_ORACLE_FIELDS = frozenset(
    {"answer", "expected_answer", "has_answer", "answer_session_ids", "judge_verdict"}
)


class LongMemOSError(RuntimeError):
    """Error raised when a LongMemOS HTTP API request fails."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        error_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.error_code = error_code


def _env_required(name: str, explicit: str | None = None) -> str:
    val = explicit if explicit is not None else os.environ.get(name)
    if val is None or not str(val).strip():
        raise ValueError(f"{name} environment variable is required")
    return str(val).strip()


def _env_str(name: str, default: str, explicit: str | None = None) -> str:
    raw = explicit if explicit is not None else os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip()


def _env_int(
    name: str,
    default: int,
    *,
    min_value: int | None = None,
    explicit: int | None = None,
) -> int:
    if explicit is not None:
        val = int(explicit)
    else:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            val = default
        else:
            try:
                val = int(raw.strip())
            except ValueError as exc:
                raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if min_value is not None and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    return val


def _env_float(
    name: str,
    default: float,
    *,
    min_exclusive: float | None = None,
    explicit: float | None = None,
) -> float:
    if explicit is not None:
        val = float(explicit)
    else:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            val = default
        else:
            try:
                val = float(raw.strip())
            except ValueError as exc:
                raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if min_exclusive is not None and val <= min_exclusive:
        raise ValueError(f"{name} must be > {min_exclusive}, got {val}")
    return val


def _parse_base_url(raw_url: str) -> tuple[str, str, int, str, str]:
    parsed = urlsplit(raw_url.strip())
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"LONGMEMOS_BASE_URL must be an http(s) URL: {raw_url!r}")
    if parsed.query or parsed.fragment or parsed.username or parsed.password:
        raise ValueError("LONGMEMOS_BASE_URL must not contain credentials, query, or fragment")
    host = parsed.hostname
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise ValueError(f"Invalid port in LONGMEMOS_BASE_URL: {raw_url!r}") from exc
    base_path = parsed.path.rstrip("/")
    clean_url = f"{scheme}://{host}"
    if (scheme == "http" and port != 80) or (scheme == "https" and port != 443):
        clean_url = f"{clean_url}:{port}"
    clean_url = f"{clean_url}{base_path}"
    return clean_url, scheme, port, host, base_path


def _to_rfc3339(value: Any) -> str | None:
    """Convert common benchmark timestamp values to UTC RFC3339."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        secs = float(value) / 1000.0 if abs(float(value)) >= 1e12 else float(value)
        try:
            dt = datetime.fromtimestamp(secs, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        if re.fullmatch(r"\d+(?:\.\d+)?", s):
            return _to_rfc3339(float(s))
        iso_cand = s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s
        try:
            dt = datetime.fromisoformat(iso_cand)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            pass
        for fmt in (
            "%I:%M %p on %d %B, %Y",
            "%I:%M %p on %d %b, %Y",
            "%Y/%m/%d %H:%M:%S",
            "%Y/%m/%d %H:%M",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d %H:%M",
        ):
            try:
                dt = datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
                return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            except ValueError:
                continue
    return None


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        secs = float(header_value.strip())
    except ValueError:
        return None
    return max(0.0, min(secs, 30.0))


class LongMemOSClient:
    """Thread-safe HTTP/HTTPS Keep-Alive client for LongMemOS UAMP v0.2 endpoints.

    Uses only the Python standard library (``http.client``). Credentials are
    read from environment variables by default:

    - ``LONGMEMOS_BASE_URL`` (required): Gateway base URL (http/https).
    - ``LONGMEMOS_API_KEY`` (required): Bearer token issued for evaluation.
    - ``LONGMEMOS_TOP_K`` (optional, default ``20``): Default recall top-k.
    - ``LONGMEMOS_TIMEOUT_SEC`` (optional, default ``60``): Socket timeout in seconds.
    - ``LONGMEMOS_MAX_RETRIES`` (optional, default ``4``): Retries for 429/5xx/socket resets.
    - ``LONGMEMOS_SCOPE_PREFIX`` (optional, default ``org:omnimemeval``): UAMP scope root.
    - ``LONGMEMOS_CONSISTENCY`` (optional, default ``strong``): ``strong`` or ``eventual``.
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        top_k: int | None = None,
        timeout_sec: float | None = None,
        max_retries: int | None = None,
        scope_prefix: str | None = None,
        consistency: str | None = None,
        actor_id: str | None = None,
        classification: str | None = None,
    ) -> None:
        raw_url = _env_required("LONGMEMOS_BASE_URL", base_url)
        self._api_key = _env_required("LONGMEMOS_API_KEY", api_key)
        self.base_url, self._scheme, self._port, self._host, self._base_path = _parse_base_url(raw_url)
        self.default_top_k = _env_int("LONGMEMOS_TOP_K", 20, min_value=1, explicit=top_k)
        self.timeout_sec = _env_float(
            "LONGMEMOS_TIMEOUT_SEC", 60.0, min_exclusive=0.0, explicit=timeout_sec
        )
        self.max_retries = _env_int("LONGMEMOS_MAX_RETRIES", 4, min_value=0, explicit=max_retries)

        prefix = _env_str("LONGMEMOS_SCOPE_PREFIX", "org:omnimemeval", scope_prefix)
        if not _SCOPE_PREFIX_RE.match(prefix) or len(prefix) > 160:
            raise ValueError(f"Invalid LONGMEMOS_SCOPE_PREFIX: {prefix!r}")
        self.scope_prefix = prefix

        cons = _env_str("LONGMEMOS_CONSISTENCY", "strong", consistency).lower()
        if cons not in _CONSISTENCY_MODES:
            raise ValueError(f"LONGMEMOS_CONSISTENCY must be 'strong' or 'eventual', got {cons!r}")
        self.consistency = cons

        actor = _env_str("LONGMEMOS_ACTOR_ID", "omnimemeval", actor_id)
        if len(actor) > 128 or any(ord(ch) < 32 for ch in actor):
            raise ValueError("Invalid LONGMEMOS_ACTOR_ID")
        self.actor_id = actor

        cls = _env_str("LONGMEMOS_CLASSIFICATION", "internal", classification).lower()
        if cls not in _CLASSIFICATIONS:
            raise ValueError(f"Invalid LONGMEMOS_CLASSIFICATION: {cls!r}")
        self.classification = cls

        self._ssl_ctx = ssl.create_default_context() if self._scheme == "https" else None
        self._local = threading.local()
        self._conns_lock = threading.Lock()
        self._open_conns: set[http.client.HTTPConnection] = set()
        self._scope_lock = threading.Lock()
        self._scope_to_user: dict[str, str] = {}

    def __repr__(self) -> str:
        return (
            f"LongMemOSClient(base_url={self.base_url!r}, "
            f"scope_prefix={self.scope_prefix!r}, default_top_k={self.default_top_k})"
        )

    def __enter__(self) -> LongMemOSClient:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close all thread-local Keep-Alive HTTP/HTTPS connections."""
        with self._conns_lock:
            conns = list(self._open_conns)
            self._open_conns.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass
        if getattr(self._local, "conn", None) is not None:
            self._local.conn = None

    def user_scope(self, user_id: str) -> str:
        """Deterministically map any ``user_id`` to a uniform, versioned, collision-free UAMP scope URI."""
        if not isinstance(user_id, str) or not user_id or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        # Hash raw UTF-8 bytes directly (including whitespace and case) via a single versioned path.
        digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()
        slug = re.sub(r"[^a-z0-9_-]", "-", user_id.lower()).strip("-")[:20].rstrip("-")
        seg = f"u1_{slug}_{digest}" if slug else f"u1_{digest}"
        scope = f"{self.scope_prefix}/user:{seg}"
        with self._scope_lock:
            existing = self._scope_to_user.get(scope)
            if existing is not None and existing != user_id:
                raise ValueError("Scope collision detected for distinct user_id values")
            self._scope_to_user[scope] = user_id
        return scope

    def _get_conn(self) -> http.client.HTTPConnection:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            return conn
        if self._scheme == "https":
            conn = http.client.HTTPSConnection(
                self._host,
                self._port,
                timeout=self.timeout_sec,
                context=self._ssl_ctx,
            )
        else:
            conn = http.client.HTTPConnection(
                self._host,
                self._port,
                timeout=self.timeout_sec,
            )
        self._local.conn = conn
        with self._conns_lock:
            self._open_conns.add(conn)
        return conn

    def _drop_conn(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            return
        self._local.conn = None
        with self._conns_lock:
            self._open_conns.discard(conn)
        try:
            conn.close()
        except Exception:
            pass

    def _full_path(self, route: str) -> str:
        if not route.startswith("/"):
            route = "/" + route
        return f"{self._base_path}{route}"

    def _backoff(self, attempt: int, retry_after: float | None = None) -> float:
        if retry_after is not None:
            return retry_after
        return min(8.0, 0.25 * (2**attempt))

    def _request_json(
        self,
        method: str,
        route: str,
        payload: dict[str, Any] | None = None,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        body_bytes = (
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if payload is not None
            else None
        )
        headers: dict[str, str] = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self._api_key}",
            "Connection": "keep-alive",
        }
        if body_bytes is not None:
            headers["Content-Type"] = "application/json"
        if extra_headers:
            headers.update(extra_headers)

        target = self._full_path(route)
        last_exc: BaseException | None = None

        for attempt in range(self.max_retries + 1):
            conn = self._get_conn()
            try:
                conn.request(method, target, body=body_bytes, headers=headers)
                resp = conn.getresponse()
                resp_bytes = resp.read()
                conn_hdr = (resp.getheader("Connection") or "").lower()
                retry_after = _parse_retry_after(resp.getheader("Retry-After"))
                status = resp.status
            except (
                http.client.RemoteDisconnected,
                http.client.CannotSendRequest,
                http.client.BadStatusLine,
                http.client.HTTPException,
                ConnectionError,
                TimeoutError,
                OSError,
            ) as exc:
                self._drop_conn()
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(self._backoff(attempt))
                    continue
                raise LongMemOSError(
                    f"LongMemOS {method} {route} transport failure after {attempt + 1} attempt(s): {type(exc).__name__}"
                ) from exc

            if resp.will_close or conn_hdr == "close":
                self._drop_conn()

            parsed: dict[str, Any] = {}
            decode_err: str | None = None
            if resp_bytes and resp_bytes.strip():
                try:
                    decoded = json.loads(resp_bytes.decode("utf-8"))
                    if isinstance(decoded, dict):
                        parsed = decoded
                    else:
                        decode_err = "PROTOCOL_INVALID_JSON"
                except (UnicodeDecodeError, json.JSONDecodeError):
                    decode_err = "PROTOCOL_INVALID_JSON"
            else:
                decode_err = "PROTOCOL_EMPTY_BODY"

            if 200 <= status < 300:
                if decode_err is not None:
                    raise LongMemOSError(
                        f"LongMemOS {method} {route} returned HTTP {status} without a valid JSON object",
                        status=status,
                        error_code=decode_err,
                    )
                return parsed

            error_code = parsed.get("error_code") if isinstance(parsed.get("error_code"), str) else None
            detail = (
                parsed.get("detail")
                or parsed.get("message")
                or resp_bytes[:200].decode("utf-8", errors="replace")
            )
            detail_str = str(detail).strip() or f"HTTP {status}"
            err = LongMemOSError(
                f"LongMemOS {method} {route} failed ({status}"
                + (f" {error_code}" if error_code else "")
                + f"): {detail_str}",
                status=status,
                error_code=error_code,
            )
            if status in _RETRYABLE_STATUS and attempt < self.max_retries:
                last_exc = err
                time.sleep(self._backoff(attempt, retry_after=retry_after))
                continue
            raise err

        if last_exc is not None:
            raise LongMemOSError(f"LongMemOS {method} {route} failed") from last_exc
        raise LongMemOSError(f"LongMemOS {method} {route} failed")

    def add(self, messages: list[dict[str, Any]], user_id: str, **kwargs: Any) -> list[dict[str, Any]]:
        """Ingest normalized messages for *user_id* into its isolated UAMP scope."""
        if not messages:
            return []

        scope = self.user_scope(user_id)
        session_ref: str | None = None
        for _skey in ("session_key", "conv_id", "session_id"):
            if _skey in kwargs and kwargs[_skey] is not None:
                validated = _validate_session_id(kwargs[_skey])
                if session_ref is None:
                    session_ref = validated
        default_ts = kwargs.get("timestamp")

        # Phase 1: pre-validate the entire batch in memory BEFORE any remote HTTP I/O
        prepared: list[tuple[dict[str, Any], str, int]] = []
        for idx, msg in enumerate(messages):
            if not isinstance(msg, dict):
                continue
            explicit_sid: str | None = None
            if "session_id" in msg and msg["session_id"] is not None:
                explicit_sid = _validate_session_id(msg["session_id"])

            content = str(msg.get("content") or "").strip()
            if not content:
                continue

            caption = str(msg.get("blip_caption") or "").strip()
            if caption and f"[image: {caption}]" not in content:
                content = f"{content} [image: {caption}]"

            name = str(msg.get("name") or "").strip()
            role = str(msg.get("role") or "user").strip().lower()
            if role == "assistant":
                event_kind = "assistant_turn"
            elif role == "system":
                event_kind = "system_event"
            else:
                event_kind = "user_turn"

            if name and not content.startswith(f"{name}:"):
                raw_payload = f"{name}: {content}"
            else:
                raw_payload = content

            raw_turn = msg.get("turn_index")
            turn_index = (
                raw_turn
                if isinstance(raw_turn, int) and not isinstance(raw_turn, bool) and raw_turn >= 0
                else idx
            )
            metadata: dict[str, Any] = {
                "role": role[:32],
                "turn_index": turn_index,
            }
            if name and not any(k in _ORACLE_FIELDS for k in (name.lower(),)):
                metadata["speaker"] = name[:64]
            if explicit_sid is not None:
                metadata["session_id"] = explicit_sid
            elif session_ref is not None:
                metadata["session_id"] = session_ref

            effective_at = _to_rfc3339(
                msg.get("chat_time") if msg.get("chat_time") is not None else msg.get("timestamp", default_ts)
            )

            body: dict[str, Any] = {
                "write_scope": scope,
                "classification": self.classification,
                "actor_id": self.actor_id,
                "source_runtime": "omnimemeval",
                "event_kind": event_kind,
                "raw_payload": raw_payload,
                "metadata": metadata,
            }
            if effective_at is not None:
                body["effective_at"] = effective_at

            raw_bytes = raw_payload.encode("utf-8")
            prepared.append((body, hashlib.sha256(raw_bytes).hexdigest(), len(raw_bytes)))

        # Phase 2: perform network I/O only after the full batch passes validation
        results: list[dict[str, Any]] = []
        for body, expected_sha, expected_len in prepared:
            idem_key = f"ome-{uuid.uuid4().hex}"
            res = self._request_json(
                "POST",
                "/v2/memories/ingest",
                body,
                extra_headers={
                    "Idempotency-Key": idem_key,
                    "X-LMOS-Consistency": self.consistency,
                },
            )
            logical_seq = res.get("logical_seq")
            if (
                not isinstance(res.get("event_id"), str)
                or not res["event_id"].strip()
                or res.get("write_scope") != scope
                or not _is_sha256_hex(res.get("payload_sha256"))
                or res["payload_sha256"].lower() != expected_sha
                or not _is_nonneg_int(res.get("utf8_byte_len"))
                or res["utf8_byte_len"] != expected_len
                or not _is_nonneg_int(logical_seq)
                or logical_seq < 1
                or not _is_valid_rfc3339(res.get("committed_at"))
                or not isinstance(res.get("idempotency_replayed"), bool)
            ):
                raise LongMemOSError(
                    "LongMemOS ingest returned invalid acknowledgement",
                    status=200,
                    error_code="PROTOCOL_INVALID_INGEST_ACK",
                )
            results.append(res)

        return results

    def recall_raw(
        self,
        query: str,
        user_id: str,
        top_k: int | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        """Execute ``POST /v2/memories/recall`` for *user_id* and return the raw JSON dict."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        k = self.default_top_k if top_k is None else int(top_k)
        if k < 1:
            raise ValueError(f"top_k must be >= 1, got {k}")
        scope = self.user_scope(user_id)
        res = self._request_json(
            "POST",
            "/v2/memories/recall",
            {
                "query": query,
                "read_scopes": [scope],
                "top_k": k,
            },
        )
        items = res.get("items")
        if not isinstance(items, list):
            raise LongMemOSError(
                "LongMemOS recall response missing items list",
                status=200,
                error_code="PROTOCOL_INVALID_RECALL_ACK",
            )
        for item in items:
            if not isinstance(item, dict):
                raise LongMemOSError(
                    "LongMemOS recall response contained non-object item",
                    status=200,
                    error_code="PROTOCOL_INVALID_RECALL_ITEM",
                )
            span = item.get("utf8_byte_span")
            excerpt = item.get("excerpt")
            classification = item.get("classification")
            version_state = item.get("version_state")
            superseded_by = item.get("superseded_by")
            excerpt_bytes = excerpt.encode("utf-8") if isinstance(excerpt, str) else b""
            if (
                not isinstance(item.get("event_id"), str)
                or not item["event_id"].strip()
                or item.get("source_scope") != scope
                or not isinstance(excerpt, str)
                or not excerpt.strip()
                or not _is_valid_rfc3339(item.get("effective_at"))
                or not _is_sha256_hex(item.get("sha256_digest"))
                or item["sha256_digest"].lower() != hashlib.sha256(excerpt_bytes).hexdigest()
                or not isinstance(span, list)
                or len(span) != 2
                or not _is_nonneg_int(span[0])
                or not _is_nonneg_int(span[1])
                or span[0] >= span[1]
                or (span[1] - span[0]) != len(excerpt_bytes)
                or not isinstance(classification, str)
                or classification not in _CLASSIFICATIONS
                or not isinstance(version_state, str)
                or version_state not in ("active", "superseded")
                or (
                    superseded_by is not None
                    and (not isinstance(superseded_by, str) or not superseded_by.strip())
                )
            ):
                raise LongMemOSError(
                    "LongMemOS recall response contained invalid item",
                    status=200,
                    error_code="PROTOCOL_INVALID_RECALL_ITEM",
                )
        return res

    def search(
        self,
        query: str,
        user_id: str,
        top_k: int | None = None,
        **kwargs: Any,
    ) -> list[str]:
        """Search *user_id*'s isolated scope and return formatted memory excerpts."""
        resp = self.recall_raw(query, user_id, top_k=top_k, **kwargs)
        out: list[str] = []
        for item in resp["items"]:
            excerpt = item["excerpt"].strip()
            ts = item["effective_at"].strip()
            out.append(f"[{ts}] {excerpt}")
        return out

    def verify(
        self,
        event_id: str,
        expected_sha256: str,
        utf8_byte_span: list[int] | None = None,
    ) -> dict[str, Any]:
        """Verify an ingested/recalled event's UTF-8 span SHA-256 via ``POST /v2/memories/verify``."""
        if not isinstance(event_id, str) or not event_id.strip():
            raise ValueError("event_id must be a non-empty string")
        if not _is_sha256_hex(expected_sha256):
            raise ValueError("expected_sha256 must be a 64-character hex string")
        payload: dict[str, Any] = {
            "event_id": event_id,
            "expected_sha256": expected_sha256,
        }
        if utf8_byte_span is not None:
            payload["utf8_byte_span"] = utf8_byte_span
        res = self._request_json("POST", "/v2/memories/verify", payload)
        verified = res.get("verified")
        recomputed = res.get("recomputed_sha256")
        raw_span_text = res.get("raw_span_text")
        local_sha = (
            hashlib.sha256(raw_span_text.encode("utf-8")).hexdigest()
            if isinstance(raw_span_text, str)
            else None
        )
        if (
            not isinstance(verified, bool)
            or not _is_sha256_hex(recomputed)
            or not isinstance(raw_span_text, str)
            or local_sha != recomputed.lower()
            or not isinstance(res.get("scope_uri"), str)
            or not res["scope_uri"].strip()
            or (verified is True and recomputed.lower() != expected_sha256.lower())
        ):
            raise LongMemOSError(
                "LongMemOS verify response invalid or digest mismatch",
                status=200,
                error_code="PROTOCOL_INVALID_VERIFY_ACK",
            )
        return res

    def delete(self, user_id: str) -> dict[str, Any]:
        """Reset *user_id*'s isolated scope via ``POST /v2/memories/scopes/reset``."""
        scope = self.user_scope(user_id)
        res = self._request_json(
            "POST",
            "/v2/memories/scopes/reset",
            {"scope": scope},
        )
        epoch_gen = res.get("epoch_gen")
        if (
            res.get("reset") is not True
            or res.get("scope") != scope
            or not isinstance(epoch_gen, int)
            or isinstance(epoch_gen, bool)
            or epoch_gen < 1
        ):
            raise LongMemOSError(
                "LongMemOS scope reset returned invalid acknowledgement",
                status=200,
                error_code="PROTOCOL_INVALID_RESET_ACK",
            )
        return res

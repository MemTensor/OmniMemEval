from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "http://localhost:8000"
DEFAULT_ORG = "default"
DEFAULT_NAMESPACE_PREFIX = "omnimemeval-agentbench"
DEFAULT_MCP_SERVER_NAME = "loom"
DEFAULT_TRAIN_TOOLSET = "core"
DEFAULT_TEST_TOOLSET = "readonly"
DEFAULT_AGENT = "omnimemeval"
DEFAULT_SENTINEL = "-"
DEFAULT_TIMEOUT = 120.0
DEFAULT_BATCH_SIZE = 50
DEFAULT_SETTLE_TIMEOUT = 600.0
DEFAULT_SETTLE_POLL_INTERVAL = 5.0
DEFAULT_ERASURE_POLL_TIMEOUT = 30.0
DEFAULT_ERASURE_POLL_INTERVAL = 1.0
MAX_LIST_LIMIT = 1000
MAX_BULK_GET_KEYS = 500
# Loom MCP connection binding: org/namespace. Code calls that omit a namespace
# run there, and lifecycle clear/export/restore pass the same pair explicitly.
MCP_SCOPE_HEADER = "X-Loom-Code-Scope"
_SCOPE_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
# memory.bulk_set verdicts that insert no row (version 0).
_REFUSED_BULK_VERDICTS = frozenset(
    {
        "blacklisted",
        "blacklist_unchecked",
        "pinned",
        "locked",
        "rejected",
        "checks_required",
        "review_required",
        "rejected_before",
    }
)
# Aggregate fields whose keys were not inserted as live rows.
_BULK_SET_REJECT_FIELDS = (
    "skipped_pinned",
    "skipped_locked",
    "skipped_blacklisted",
    "skipped_checks_required",
    "skipped_review_required",
    "rejected_pinned",
    "proposed",
    "identity_duplicates",
)


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def _env_float(name: str, default: float, *, min_value: float = 0.0) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if parsed < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {parsed}")
    return parsed


def _env_int(name: str, default: int, *, min_value: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if parsed < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {parsed}")
    return parsed


def _sanitize_ns_part(value: str, *, max_len: int, fallback: str) -> str:
    cleaned = re.sub(r"[^a-z0-9-]+", "-", value.strip().lower())
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-")
    if not cleaned:
        cleaned = fallback
    if not cleaned[0].isalnum():
        cleaned = f"n{cleaned}"
    return cleaned[:max_len].rstrip("-") or fallback


def namespace_for_domain(
    prefix: str,
    domain: str,
    *,
    explicit_namespace: str | None = None,
) -> str:
    """Build a deterministic, collision-free Loom namespace for an AgentBench domain."""
    if explicit_namespace and explicit_namespace.strip():
        return _sanitize_ns_part(explicit_namespace, max_len=128, fallback="omnimemeval-agentbench")
    clean_prefix = _sanitize_ns_part(prefix, max_len=32, fallback=DEFAULT_NAMESPACE_PREFIX)
    raw_domain = (domain or "").strip() or "default"
    slug = _sanitize_ns_part(raw_domain, max_len=48, fallback="default")
    digest = hashlib.sha256(raw_domain.encode("utf-8")).hexdigest()[:8]
    return f"{clean_prefix}-{slug}-{digest}"


def mcp_scope_value(org: str, namespace: str) -> str:
    """Return the ``org/namespace`` value Loom reads from ``X-Loom-Code-Scope``."""
    clean_org = org.strip()
    clean_namespace = namespace.strip()
    if not _SCOPE_PART.match(clean_org) or not _SCOPE_PART.match(clean_namespace):
        raise ValueError(
            "Loom MCP scope requires org and namespace to match "
            "X-Loom-Code-Scope name rules"
        )
    return f"{clean_org}/{clean_namespace}"


def build_mcp_url(base_url: str, toolset: str | None = None) -> str:
    """Build the ClickHouse Loom streamable-HTTP MCP URL with optional ?toolset=."""
    root = base_url.strip().rstrip("/")
    if not root:
        raise ValueError("LOOM_BASE_URL must not be empty")
    mcp_url = f"{root}/mcp"
    clean_toolset = (toolset or "").strip()
    if clean_toolset:
        mcp_url = f"{mcp_url}?{urllib.parse.urlencode({'toolset': clean_toolset})}"
    return mcp_url


def resolve_settings(domain: str | None = None) -> dict[str, Any]:
    api_key = (os.environ.get("LOOM_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("LOOM_API_KEY is required for ClickHouse Loom AgentBench lifecycle")
    base_url = (os.environ.get("LOOM_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
    if not base_url:
        raise ValueError("LOOM_BASE_URL must not be empty")
    org = (os.environ.get("LOOM_ORG") or DEFAULT_ORG).strip() or DEFAULT_ORG
    prefix = (
        os.environ.get("LOOM_NAMESPACE_PREFIX") or DEFAULT_NAMESPACE_PREFIX
    ).strip() or DEFAULT_NAMESPACE_PREFIX
    active_domain = (
        (domain or "").strip()
        or (os.environ.get("OMNIMEMEVAL_MEMORY_DOMAIN") or "").strip()
        or "default"
    )
    explicit_ns = (os.environ.get("LOOM_NAMESPACE") or "").strip() or None
    namespace = namespace_for_domain(prefix, active_domain, explicit_namespace=explicit_ns)
    config_path = Path(
        os.environ.get("OPENCLAW_CONFIG")
        or str(Path.home() / ".openclaw" / "openclaw.json")
    ).expanduser()
    return {
        "api_key": api_key,
        "test_api_key": (os.environ.get("LOOM_TEST_API_KEY") or "").strip() or api_key,
        "base_url": base_url,
        "org": org,
        "domain": active_domain,
        "namespace": namespace,
        "server_name": (
            os.environ.get("LOOM_MCP_SERVER_NAME") or DEFAULT_MCP_SERVER_NAME
        ).strip() or DEFAULT_MCP_SERVER_NAME,
        "train_toolset": (
            os.environ.get("LOOM_TRAIN_TOOLSET") or DEFAULT_TRAIN_TOOLSET
        ).strip() or DEFAULT_TRAIN_TOOLSET,
        "test_toolset": (
            os.environ.get("LOOM_TEST_TOOLSET") or DEFAULT_TEST_TOOLSET
        ).strip() or DEFAULT_TEST_TOOLSET,
        "test_allow_writes": _truthy(os.environ.get("LOOM_TEST_ALLOW_WRITES")),
        "register_bench_namespace": _truthy(
            os.environ.get("LOOM_REGISTER_BENCH_NAMESPACE", "true")
        ),
        "timeout": _env_float("LOOM_TIMEOUT", DEFAULT_TIMEOUT, min_value=1.0),
        "batch_size": _env_int("LOOM_BATCH_SIZE", DEFAULT_BATCH_SIZE, min_value=1),
        "settle_timeout": _env_float(
            "LOOM_SETTLE_TIMEOUT", DEFAULT_SETTLE_TIMEOUT, min_value=0.0
        ),
        "settle_poll_interval": _env_float(
            "LOOM_SETTLE_POLL_INTERVAL", DEFAULT_SETTLE_POLL_INTERVAL, min_value=0.0
        ),
        "settle_strict": _truthy(os.environ.get("LOOM_SETTLE_STRICT")),
        "erasure_poll_timeout": _env_float(
            "LOOM_ERASURE_POLL_TIMEOUT", DEFAULT_ERASURE_POLL_TIMEOUT, min_value=0.0
        ),
        "erasure_poll_interval": _env_float(
            "LOOM_ERASURE_POLL_INTERVAL", DEFAULT_ERASURE_POLL_INTERVAL, min_value=0.0
        ),
        "config_path": config_path,
    }


def _read_openclaw_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"OpenClaw config not found: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def _write_openclaw_config(config_path: Path, cfg: dict[str, Any]) -> None:
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _post_json(
    base_url: str,
    api_key: str,
    path: str,
    payload: dict[str, Any],
    *,
    timeout: float = DEFAULT_TIMEOUT,
    allow_conflict: bool = False,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}{path}"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        if allow_conflict and exc.code == 409:
            try:
                return json.loads(body) if body.strip() else {"status": "conflict"}
            except json.JSONDecodeError:
                return {"status": "conflict"}
        raise RuntimeError(
            f"Loom API {path} failed with HTTP {exc.code}: {body[:500]}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Loom API {path} connection error: {exc.reason}") from exc


def register_namespace(settings: dict[str, Any]) -> dict[str, Any] | None:
    if not settings.get("register_bench_namespace", True):
        return None
    payload = {
        "org": settings["org"],
        "namespace": settings["namespace"],
        "owner_email": "omnimemeval@loom.local",
        "description": f"OmniMemEval AgentBench namespace {settings['namespace']}",
        "traffic_class": "bench",
        # Memory MCP calls that omit a namespace land only in a memory-kind
        # namespace. kind bench is never that default, so the domain namespace
        # is registered as memory and a scoped token saves there.
        "kind": "memory",
    }
    return _post_json(
        settings["base_url"],
        settings["api_key"],
        "/v1/namespace.register",
        payload,
        timeout=settings["timeout"],
        allow_conflict=True,
    )


def configure_openclaw(settings: dict[str, Any], *, mode: str = "train") -> dict[str, Any]:
    if mode not in {"train", "test"}:
        raise ValueError("mode requires train or test")
    cfg = _read_openclaw_config(settings["config_path"])
    mcp = cfg.setdefault("mcp", {})
    if not isinstance(mcp, dict):
        mcp = {}
        cfg["mcp"] = mcp
    servers = mcp.setdefault("servers", {})
    if not isinstance(servers, dict):
        servers = {}
        mcp["servers"] = servers

    if mode == "train" or settings["test_allow_writes"]:
        toolset = settings["train_toolset"]
    else:
        toolset = settings["test_toolset"]

    minted = str(settings.get("mcp_token") or "").strip()
    if minted:
        token = minted
    elif mode == "train":
        token = settings["api_key"]
    else:
        token = settings["test_api_key"]
    mcp_url = build_mcp_url(settings["base_url"], toolset)
    scope = mcp_scope_value(str(settings["org"]), str(settings["namespace"]))
    servers[settings["server_name"]] = {
        "url": mcp_url,
        "transport": "streamable-http",
        "headers": {
            "Authorization": f"Bearer {token}",
            MCP_SCOPE_HEADER: scope,
        },
    }
    _write_openclaw_config(settings["config_path"], cfg)
    return {
        "configured": settings["server_name"],
        "mode": mode,
        "url": mcp_url,
        "namespace": settings["namespace"],
        "scope": scope,
    }


def _mint_mcp_token(settings: dict[str, Any], *, mode: str) -> str:
    """Mint a domain-scoped bearer; stop setup if its binding cannot be established.

    Loom fills an omitted memory namespace from the token workspace. A token
    limited to this namespace, with saves_to set when it can write, is the
    binding that sends agent memory reads and writes to the same namespace
    clear, export, and restore already address.
    """
    role = "writer" if mode == "train" or settings.get("test_allow_writes") else "viewer"
    digest = hashlib.sha256(
        f"{settings['namespace']}:{mode}:{time.time_ns()}".encode("utf-8")
    ).hexdigest()[:12]
    payload: dict[str, Any] = {
        "name": f"ome-{digest}",
        "namespaces": [settings["namespace"]],
        "role": role,
    }
    if role == "writer":
        payload["saves_to"] = settings["namespace"]
    response = _post_json(
        settings["base_url"],
        settings["api_key"],
        "/v1/me/service_accounts.create",
        payload,
        timeout=settings["timeout"],
    )
    token = response.get("token") if isinstance(response, dict) else None
    if not isinstance(token, str) or not token.strip():
        raise RuntimeError("Loom domain token mint did not return a bearer token")
    saves_to = response.get("saves_to")
    if role == "writer" and saves_to not in (None, "", settings["namespace"]):
        raise RuntimeError("Loom domain token saves_to does not match the lifecycle namespace")
    namespaces = response.get("namespaces")
    if isinstance(namespaces, list) and namespaces and settings["namespace"] not in namespaces:
        raise RuntimeError("Loom domain token does not include the lifecycle namespace")
    return token.strip()


def check_health(settings: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "org": settings["org"],
        "namespace": settings["namespace"],
        "agent": DEFAULT_SENTINEL,
    }
    data = _post_json(
        settings["base_url"],
        settings["api_key"],
        "/v1/memory.health",
        payload,
        timeout=settings["timeout"],
    )
    return {
        "namespace": settings["namespace"],
        "live": int(data.get("live", 0)),
        "recalled_ever": int(data.get("recalled_ever", 0)),
    }


def clear_namespace(settings: dict[str, Any]) -> dict[str, Any]:
    namespace = settings["namespace"]
    payload = {
        "org": settings["org"],
        "scope_type": "namespace",
        "scope_value": namespace,
        "requester": "omnimemeval@loom.local",
    }
    result = _post_json(
        settings["base_url"],
        settings["api_key"],
        "/v1/erasure.request",
        payload,
        timeout=settings["timeout"],
    )
    status = str(result.get("status") or "").strip().lower()
    erasure_id = str(result.get("erasure_id") or "")

    if status == "in_progress" and erasure_id and settings["erasure_poll_timeout"] > 0:
        deadline = time.monotonic() + settings["erasure_poll_timeout"]
        interval = settings["erasure_poll_interval"]
        while time.monotonic() < deadline:
            if interval > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(interval, remaining))
            poll = _post_json(
                settings["base_url"],
                settings["api_key"],
                "/v1/erasure.status",
                {"erasure_id": erasure_id},
                timeout=settings["timeout"],
            )
            if poll.get("found") is False:
                raise RuntimeError(
                    f"Loom erasure saga {erasure_id!r} for namespace {namespace!r} was not found"
                )
            result = poll
            status = str(poll.get("status") or "").strip().lower()
            if status != "in_progress":
                break

    if status == "completed":
        register_namespace(settings)
        return {
            "namespace": namespace,
            "erasure_id": erasure_id,
            "status": "completed",
        }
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


def wait_settle(settings: dict[str, Any]) -> dict[str, Any]:
    timeout_s = settings["settle_timeout"]
    interval_s = settings["settle_poll_interval"]
    deadline = time.monotonic() + timeout_s
    last_pending = 0
    last_failed = 0

    while True:
        data = _post_json(
            settings["base_url"],
            settings["api_key"],
            "/v1/memory.extraction_status",
            {
                "org": settings["org"],
                "namespace": settings["namespace"],
                "agent": "*",
                "limit": 500,
            },
            timeout=settings["timeout"],
        )
        last_pending = int(data.get("pending", 0) or 0)
        last_failed = int(data.get("failed", 0) or 0)
        if last_pending == 0:
            return {
                "namespace": settings["namespace"],
                "pending": 0,
                "failed": last_failed,
                "settled": True,
            }
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if settings["settle_strict"]:
                raise RuntimeError(
                    f"Loom extraction queue did not settle for namespace "
                    f"{settings['namespace']!r} (pending={last_pending}, failed={last_failed})"
                )
            return {
                "namespace": settings["namespace"],
                "pending": last_pending,
                "failed": last_failed,
                "settled": False,
                "warning": "loom extraction queue did not become idle before timeout",
            }
        if interval_s > 0:
            time.sleep(min(interval_s, remaining))


def _list_all_memories(settings: dict[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    offset = 0
    while True:
        data = _post_json(
            settings["base_url"],
            settings["api_key"],
            "/v1/memory.list",
            {
                "org": settings["org"],
                "namespace": settings["namespace"],
                "agent": "*",
                "limit": MAX_LIST_LIMIT,
                "offset": offset,
            },
            timeout=settings["timeout"],
        )
        page = data.get("entries") or []
        if not isinstance(page, list):
            raise RuntimeError("Loom memory.list returned non-list entries")
        entries.extend(item for item in page if isinstance(item, dict))
        rows_read = int(data.get("rows_read") or 0)
        step = rows_read if rows_read > 0 else len(page)
        if not data.get("truncated") or step == 0:
            break
        offset += step
    return entries


def _bulk_get_has_full_value(full_row: Any, *, missing: set[str], mem_key: str) -> bool:
    if mem_key in missing:
        return False
    return (
        isinstance(full_row, dict)
        and full_row.get("found") is not False
        and full_row.get("value") is not None
    )


def _hydrate_truncated_values(
    settings: dict[str, Any],
    entries: list[dict[str, Any]],
) -> None:
    unresolved: list[str] = []
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for entry in entries:
        if not (entry.get("value_truncated") or entry.get("value") is None):
            continue
        key = str(entry.get("memory_key") or "").strip()
        if not key:
            if entry.get("value_truncated"):
                unresolved.append("<missing memory_key>")
            continue
        ident = (
            str(entry.get("agent") or DEFAULT_AGENT),
            str(entry.get("user_id") or DEFAULT_SENTINEL),
            str(entry.get("session_id") or DEFAULT_SENTINEL),
        )
        grouped.setdefault(ident, []).append(entry)

    for (agent, user_id, session_id), group_entries in grouped.items():
        by_key = {str(e["memory_key"]): e for e in group_entries}
        keys = list(by_key.keys())
        for idx in range(0, len(keys), MAX_BULK_GET_KEYS):
            chunk = keys[idx : idx + MAX_BULK_GET_KEYS]
            data = _post_json(
                settings["base_url"],
                settings["api_key"],
                "/v1/memory.bulk_get",
                {
                    "org": settings["org"],
                    "namespace": settings["namespace"],
                    "agent": agent,
                    "user_id": user_id,
                    "session_id": session_id,
                    "memory_keys": chunk,
                },
                timeout=settings["timeout"],
            )
            raw_results = data.get("results")
            results = raw_results if isinstance(raw_results, dict) else None
            missing = {
                str(item)
                for item in (data.get("missing") or [])
                if str(item).strip()
            }
            for mem_key in chunk:
                full_row = None if results is None else results.get(mem_key)
                if _bulk_get_has_full_value(full_row, missing=missing, mem_key=mem_key):
                    by_key[mem_key]["value"] = full_row["value"]
                    by_key[mem_key]["value_truncated"] = False
                elif by_key[mem_key].get("value_truncated"):
                    unresolved.append(mem_key)

    still_truncated = [
        str(entry.get("memory_key") or "<missing memory_key>")
        for entry in entries
        if entry.get("value_truncated")
    ]
    for key in still_truncated:
        if key not in unresolved:
            unresolved.append(key)
    if unresolved:
        listed = ", ".join(unresolved)
        raise RuntimeError(
            "Loom export incomplete: truncated memory values were not recovered "
            f"from memory.bulk_get: {listed}"
        )


def export_memories(settings: dict[str, Any], output_path: Path) -> dict[str, Any]:
    entries = _list_all_memories(settings)
    _hydrate_truncated_values(settings, entries)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    exported = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            mem_key = str(entry.get("memory_key") or "").strip()
            value = entry.get("value")
            if not mem_key or value is None:
                continue
            record: dict[str, Any] = {
                "memory_key": mem_key,
                "memory_type": entry.get("memory_type") or "semantic",
                "value": value,
                "confidence": float(entry.get("confidence", 1.0)),
                "source_trace": str(entry.get("source_trace") or ""),
                "tags": list(entry.get("tags") or []),
                "entities": list(entry.get("entities") or []),
                "pinned": bool(entry.get("pinned", False)),
                "agent": str(entry.get("agent") or DEFAULT_AGENT),
                "user_id": str(entry.get("user_id") or DEFAULT_SENTINEL),
                "session_id": str(entry.get("session_id") or DEFAULT_SENTINEL),
            }
            for optional_field in ("valid_at", "valid_to", "char_limit", "sensitivity"):
                if entry.get(optional_field) not in (None, ""):
                    record[optional_field] = entry[optional_field]
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            exported += 1
    return {
        "namespace": settings["namespace"],
        "exported": exported,
        "output": str(output_path),
    }


def _to_bulk_set_entry(record: dict[str, Any]) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "memory_key": str(record["memory_key"]).strip(),
        "memory_type": str(record.get("memory_type") or "semantic"),
        "value": record["value"],
        "confidence": float(record.get("confidence", 1.0)),
        "source_trace": str(record.get("source_trace") or ""),
        "tags": list(record.get("tags") or []),
        "entities": list(record.get("entities") or []),
        "pinned": bool(record.get("pinned", False)),
    }
    for optional_field in ("valid_at", "valid_to", "char_limit", "sensitivity"):
        if record.get(optional_field) not in (None, ""):
            entry[optional_field] = record[optional_field]
    return entry


def _reject_keys_from_bulk_field(value: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        keys.update(str(key) for key in value if str(key).strip())
        return keys
    if not isinstance(value, list):
        return keys
    for item in value:
        if isinstance(item, str) and item.strip():
            keys.add(item)
        elif isinstance(item, dict):
            raw_key = item.get("memory_key")
            if raw_key is None:
                raw_key = item.get("key")
            if raw_key is not None and str(raw_key).strip():
                keys.add(str(raw_key))
    return keys


def _accepted_bulk_set_count(response: dict[str, Any], batch: list[dict[str, Any]]) -> int:
    """Count live inserts. Raise when any submitted entry was not inserted."""
    written = response.get("written")
    if not isinstance(written, list):
        raise RuntimeError(
            "Loom restore rejected: memory.bulk_set did not return per-entry results"
        )
    if len(written) != len(batch):
        raise RuntimeError(
            "Loom restore rejected: memory.bulk_set returned "
            f"{len(written)} results for {len(batch)} entries"
        )
    rejected_keys: set[str] = set()
    for field in _BULK_SET_REJECT_FIELDS:
        rejected_keys.update(_reject_keys_from_bulk_field(response.get(field)))

    problems: list[str] = []
    accepted = 0
    for entry, result in zip(batch, written):
        key = str(entry.get("memory_key") or "").strip()
        if not isinstance(result, dict):
            problems.append(f"{key or '<missing memory_key>'}: result is not an object")
            continue
        result_key = result.get("memory_key")
        if result_key is not None and str(result_key).strip() and str(result_key) != key:
            problems.append(f"{key}: result key {result_key} does not match the submitted key")
            continue
        verdict = str(result.get("conflict_verdict") or "")
        try:
            version = int(result.get("version"))
        except (TypeError, ValueError):
            version = 0
        named_in_reject_list = key in rejected_keys or (
            result_key is not None and str(result_key) in rejected_keys
        )
        if version > 0 and verdict not in _REFUSED_BULK_VERDICTS and not named_in_reject_list:
            accepted += 1
            continue
        detail = f"version {version}"
        if verdict:
            detail = f"{detail} verdict {verdict}"
        if named_in_reject_list:
            detail = f"{detail} listed as rejected"
        problems.append(f"{key or '<missing memory_key>'}: {detail}")

    if problems or accepted != len(batch):
        listed = "; ".join(problems) if problems else "verified count does not match the batch"
        raise RuntimeError(f"Loom restore rejected or incomplete: {listed}")
    return accepted


def import_memories(
    settings: dict[str, Any],
    input_path: Path,
    *,
    mode: str = "replace",
) -> dict[str, Any]:
    if mode not in {"replace", "append"}:
        raise ValueError("import mode must be 'replace' or 'append'")
    if not input_path.exists():
        raise FileNotFoundError(f"Backup JSONL file not found: {input_path}")

    if mode == "replace":
        clear_namespace(settings)
    else:
        register_namespace(settings)

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for raw_line in input_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            continue
        mem_key = str(record.get("memory_key") or "").strip()
        if not mem_key or record.get("value") is None:
            continue
        ident = (
            str(record.get("agent") or DEFAULT_AGENT),
            str(record.get("user_id") or DEFAULT_SENTINEL),
            str(record.get("session_id") or DEFAULT_SENTINEL),
        )
        grouped.setdefault(ident, []).append(_to_bulk_set_entry(record))

    imported = 0
    batch_size = settings["batch_size"]
    for (agent, user_id, session_id), items in grouped.items():
        for idx in range(0, len(items), batch_size):
            batch = items[idx : idx + batch_size]
            response = _post_json(
                settings["base_url"],
                settings["api_key"],
                "/v1/memory.bulk_set",
                {
                    "org": settings["org"],
                    "namespace": settings["namespace"],
                    "agent": agent,
                    "user_id": user_id,
                    "session_id": session_id,
                    "entries": batch,
                },
                timeout=settings["timeout"],
            )
            imported += _accepted_bulk_set_count(response, batch)

    return {
        "namespace": settings["namespace"],
        "imported": imported,
        "input": str(input_path),
        "mode": mode,
    }


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        raise SystemExit(
            "Usage: loom_lifecycle.py <configure|health|mode|clear|wait-settle|export|import> [args...]"
        )
    action = args[0]
    settings = resolve_settings()

    if action == "configure":
        register_namespace(settings)
        settings["mcp_token"] = _mint_mcp_token(settings, mode="train")
        out = configure_openclaw(settings, mode="train")
    elif action == "health":
        out = check_health(settings)
    elif action == "mode":
        if len(args) < 2:
            raise ValueError("mode requires train or test")
        register_namespace(settings)
        settings["mcp_token"] = _mint_mcp_token(settings, mode=args[1])
        out = configure_openclaw(settings, mode=args[1])
    elif action == "clear":
        out = clear_namespace(settings)
    elif action == "wait-settle":
        out = wait_settle(settings)
    elif action == "export":
        if len(args) < 2:
            raise ValueError("export requires output path")
        out = export_memories(settings, Path(args[1]))
    elif action == "import":
        if len(args) < 2:
            raise ValueError("import requires input path")
        import_mode = args[2] if len(args) >= 3 else "replace"
        out = import_memories(settings, Path(args[1]), mode=import_mode)
    else:
        raise ValueError(f"unknown action: {action}")

    print(json.dumps(out, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

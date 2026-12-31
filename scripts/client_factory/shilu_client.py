"""Shilu self-hosted User Memory adapter over the local ``shilu`` CLI binary.

Shilu (https://github.com/shilu-rs/shilu) is a single-binary Rust + SQLite
local AI memory engine (GNU AGPL-3.0-only) that stores verbatim originals with
zero write-time LLM calls, zero plain-text vector DB, bitemporal coordinates,
and per-unit cryptographic erasure.

Supported Shilu version:
    Shilu 0.3.3 (verified against ``shilu`` CLI ``init``, ``import --jsonl -``,
    ``locate --json -``, ``open --json -``, and ``forget --logical``).

Each benchmark ``user_id`` is isolated in its own directory under
``SHILU_STORE_DIR`` (``<slug>-<sha256_16>/canonical.db`` + ``trust/``) so
conversations never leak across users. Every ingested witness for a user shares
a deterministic per-user logical tag so ``delete(user_id)`` executes Shilu's
two-phase cryptographic erasure (``shilu forget``) before removing the user's
store directory.

Configurable environment variables:
    SHILU_BINARY       - Path to the ``shilu`` executable (default: resolved via PATH)
    SHILU_STORE_DIR    - Root directory for isolated per-user stores
                         (default: ``./shilu_stores``)
    SHILU_NAMESPACE    - Witness namespace grant (default: ``file``)
    SHILU_TIMEOUT      - Subprocess timeout in seconds (default: ``120``)
    SHILU_MAX_OPEN_LEN - Byte window size per ``shilu open`` call (default: ``4096``)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .base_client import env_int, env_str

SUPPORTED_SHILU_VERSION = "0.3.3"

_NON_SLUG_RE = re.compile(r"[^a-z0-9-]+")
_MULTI_HYPHEN_RE = re.compile(r"-{2,}")
_PLAN_RE = re.compile(r"plan=([a-f0-9]{64})")
_TAG_FILENAME = ".shilu_logical_tag"


def _require_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _user_dir_name(user_id: str) -> str:
    """Map ``user_id`` deterministically and unambiguously to a directory name."""
    raw = _require_text(user_id, "user_id")
    slug = _MULTI_HYPHEN_RE.sub("-", _NON_SLUG_RE.sub("-", raw.lower())).strip("-")
    slug = slug[:48].rstrip("-") or "user"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{slug}-{digest}"


def _parse_epoch_us(value: Any) -> int:
    """Parse an ISO-8601 string or numeric timestamp into UTC microseconds."""
    if value is None:
        return 0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        num = float(value)
        if num <= 0:
            return 0
        if num > 1e14:
            return int(num)
        if num > 1e11:
            return int(num * 1_000)
        return int(num * 1_000_000)
    if not isinstance(value, str):
        return 0
    text = value.strip()
    if not text:
        return 0
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return 0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max(0, int(dt.timestamp() * 1_000_000))


def _resolve_binary(configured: str | None = None) -> str:
    candidate = (configured or "").strip() or shutil.which("shilu")
    if not candidate:
        raise FileNotFoundError(
            "Shilu binary not found. Set SHILU_BINARY or add `shilu` to PATH."
        )
    path = Path(candidate).expanduser().resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise FileNotFoundError(
            f"SHILU_BINARY is not an executable file: {path}"
        )
    return str(path)


class ShiluClient:
    """Self-hosted local CLI adapter for Shilu (0 write-time LLM, 0 vectors)."""

    def __init__(self) -> None:
        configured_bin = env_str("SHILU_BINARY", "")
        self.binary = _resolve_binary(configured_bin)
        store_dir = env_str("SHILU_STORE_DIR", "./shilu_stores") or "./shilu_stores"
        self.store_root = Path(store_dir).expanduser().resolve()
        self.namespace = (env_str("SHILU_NAMESPACE", "file") or "file").strip()
        if not self.namespace or "," in self.namespace:
            raise ValueError("SHILU_NAMESPACE must be a single non-empty namespace name")
        self.timeout = env_int("SHILU_TIMEOUT", 120, min_value=1)
        self.open_window = env_int("SHILU_MAX_OPEN_LEN", 4096, min_value=256)
        self._locks_guard = threading.Lock()
        self._user_locks: dict[str, threading.Lock] = {}

    def _lock_for(self, user_id: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._user_locks.get(user_id)
            if lock is None:
                lock = threading.Lock()
                self._user_locks[user_id] = lock
            return lock

    def _user_store_dir(self, user_id: str) -> Path:
        return self.store_root / _user_dir_name(user_id)

    def _base_args(self, user_dir: Path) -> list[str]:
        return [
            self.binary,
            "--db",
            str(user_dir / "canonical.db"),
            "--trust",
            str(user_dir / "trust"),
            "--allow",
            self.namespace,
        ]

    def _run(self, user_dir: Path, *cmd_args: str, stdin_text: str | None = None) -> str:
        proc = subprocess.run(
            [*self._base_args(user_dir), *cmd_args],
            input=stdin_text,
            capture_output=True,
            encoding="utf-8",
            timeout=self.timeout,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(
                f"shilu {cmd_args[0]} failed (exit {proc.returncode}): {err}"
            )
        return proc.stdout.strip()

    def _ensure_initialized(self, user_dir: Path) -> None:
        db = user_dir / "canonical.db"
        trust = user_dir / "trust"
        if db.is_file() and trust.is_dir():
            return
        if db.exists() or trust.exists():
            raise RuntimeError(
                f"Incomplete Shilu store at {user_dir}: canonical.db and trust must both exist"
            )
        user_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._run(user_dir, "init")

    def _open_verified(self, user_dir: Path, witness_id: int, cursor: str, expected_sha256: str) -> str:
        data = bytearray()
        while True:
            payload = {
                "witness": witness_id,
                "cursor": cursor,
                "offset": len(data),
                "length": self.open_window,
            }
            raw = self._run(user_dir, "open", "--json", "-", stdin_text=json.dumps(payload))
            frame = json.loads(raw)
            evidence = frame.get("evidence") or []
            if len(evidence) != 1:
                raise RuntimeError(f"Expected 1 evidence frame for witness {witness_id}, got {len(evidence)}")
            row = evidence[0]
            if row.get("derived") is not False:
                raise RuntimeError(f"Refusing derived payload for witness {witness_id}")
            if "text" in row:
                part = row["text"].encode("utf-8")
            elif "bytes_hex" in row:
                part = bytes.fromhex(row["bytes_hex"])
            else:
                raise RuntimeError(f"Missing raw bytes in witness {witness_id}")
            if len(part) != row.get("length") or hashlib.sha256(part).hexdigest() != row.get("range_sha256"):
                raise RuntimeError(f"Range SHA-256 verification failed for witness {witness_id}")
            total_bytes = int(row.get("total_bytes", 0))
            if not part and total_bytes > len(data):
                raise RuntimeError(
                    f"Empty chunk returned for witness {witness_id} at offset {len(data)}/{total_bytes}"
                )
            data.extend(part)
            if len(data) >= total_bytes:
                if len(data) != total_bytes or hashlib.sha256(data).hexdigest() != expected_sha256:
                    raise RuntimeError(f"Quote SHA-256 verification failed for witness {witness_id}")
                return data.decode("utf-8", errors="replace")

    def add(
        self,
        messages: list[dict[str, Any]],
        user_id: str,
        session_key: str | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        """Ingest verbatim conversation messages into the user's isolated Shilu store."""
        uid = _require_text(user_id, "user_id")
        if not messages:
            return {"inserted": 0, "skipped_idempotent": 0}

        user_dir = self._user_store_dir(uid)
        logical_seed = f"omnimemeval-user:{_user_dir_name(uid)}"
        sess = (session_key or "default").strip() or "default"

        rows: list[dict[str, Any]] = []
        for idx, msg in enumerate(messages):
            if not isinstance(msg, dict):
                continue
            content = str(msg.get("content", "")).strip()
            if not content:
                continue
            role = str(msg.get("role", "user")).strip() or "user"
            chat_time = msg.get("chat_time") or msg.get("timestamp")
            observed_us = _parse_epoch_us(chat_time)

            prefix_parts: list[str] = []
            if isinstance(chat_time, str) and chat_time.strip():
                prefix_parts.append(f"[{chat_time.strip()}]")
            prefix_parts.append(f"{role}:")
            text = f"{' '.join(prefix_parts)} {content}"

            idem_src = f"{uid}\x00{sess}\x00{idx}\x00{text}"
            idem_key = hashlib.sha256(idem_src.encode("utf-8")).hexdigest()

            record: dict[str, Any] = {
                "namespace": self.namespace,
                "source": f"{sess}/{idx}",
                "logical": logical_seed,
                "family": sess,
                "text": text,
                "observed_us": observed_us,
                "auto_parent": True,
                "idempotency_key": idem_key,
            }
            if observed_us > 0:
                record["occurred_from"] = observed_us
                record["occurred_to"] = observed_us
            rows.append(record)

        if not rows:
            return {"inserted": 0, "skipped_idempotent": 0}

        jsonl_body = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
        with self._lock_for(uid):
            self._ensure_initialized(user_dir)
            out = self._run(user_dir, "import", "--jsonl", "-", stdin_text=jsonl_body)
            result = json.loads(out)
            tags = result.get("logical_tags") or []
            if tags:
                tag_value = str(tags[0]).strip()
                if tag_value:
                    tag_file = user_dir / _TAG_FILENAME
                    existing = tag_file.read_text(encoding="utf-8").strip() if tag_file.is_file() else ""
                    if not existing:
                        tmp_tag = user_dir / f"{_TAG_FILENAME}.tmp"
                        tmp_tag.write_text(tag_value, encoding="utf-8")
                        tmp_tag.replace(tag_file)
            return result

    def search(
        self,
        query: str,
        user_id: str,
        top_k: int = 20,
        **_kwargs: Any,
    ) -> list[str]:
        """Locate witnesses in the user's store and return SHA-256-verified raw texts."""
        uid = _require_text(user_id, "user_id")
        q = (query or "").strip()
        if not q:
            return []

        user_dir = self._user_store_dir(uid)
        if not (user_dir / "canonical.db").is_file():
            return []

        limit = max(1, min(int(top_k or 20), 64))
        req = {
            "query": q,
            "kind": 1,
            "fields": "index",
            "limit": limit,
        }
        with self._lock_for(uid):
            raw = self._run(user_dir, "locate", "--json", "-", stdin_text=json.dumps(req))
            frame = json.loads(raw)
            cursor = frame.get("cursor", "")
            hits = frame.get("evidence") or []
            texts: list[str] = []
            for hit in hits:
                w = int(hit["w"])
                sha = str(hit["quote_sha256"])
                texts.append(self._open_verified(user_dir, w, cursor, sha))
            return texts

    def delete(self, user_id: str) -> None:
        """Cryptographically erase the user's witnesses and remove their isolated store."""
        uid = _require_text(user_id, "user_id")
        user_dir = self._user_store_dir(uid)
        with self._lock_for(uid):
            if not user_dir.exists():
                return
            if (user_dir / "canonical.db").exists():
                tag_file = user_dir / _TAG_FILENAME
                if not tag_file.is_file():
                    raise RuntimeError(
                        f"Refusing to remove populated Shilu store at {user_dir}: "
                        f"missing {_TAG_FILENAME}; erasure cannot be confirmed"
                    )
                logical_tag = tag_file.read_text(encoding="utf-8").strip()
                if not logical_tag:
                    raise RuntimeError(
                        f"Refusing to remove populated Shilu store at {user_dir}: "
                        f"empty {_TAG_FILENAME}; erasure cannot be confirmed"
                    )
                preview = self._run(user_dir, "forget", "--logical", logical_tag)
                match = _PLAN_RE.search(preview)
                if not match:
                    raise RuntimeError(
                        f"Refusing to remove populated Shilu store at {user_dir}: "
                        f"could not parse forget plan from preview output"
                    )
                self._run(
                    user_dir,
                    "forget",
                    "--logical",
                    logical_tag,
                    "--expected",
                    match.group(1),
                )
            shutil.rmtree(user_dir)

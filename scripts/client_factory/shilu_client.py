"""Shilu self-hosted User Memory adapter for Shilu 0.5.0.

Shilu (https://github.com/shilu-rs/shilu) is a local Rust + SQLite memory
engine (GNU AGPL-3.0-only) that stores verbatim originals with zero write-time
LLM calls, zero plain-text vector DB, bitemporal coordinates, native session
turn adjacency, and per-unit cryptographic erasure.

Supported Shilu version:
    Shilu 0.5.0 (``shilu`` native binary plus ``shilu-adapter`` unified read
    engine; an explicit ``SHILU_READ_MODE=cli`` fallback is also supported for
    minimal binary-only setups).

Each benchmark ``user_id`` is isolated in its own directory under
``SHILU_STORE_DIR`` (``<slug>-<sha256_16>/canonical.db`` + ``trust/``) so
conversations never leak across users. Every ingested witness for a user shares
a deterministic per-user logical tag so ``delete(user_id)`` closes any active
read connection, executes Shilu's two-phase cryptographic erasure
(``shilu forget``), and only removes the user's store directory after confirmed
erasure.

Configurable environment variables:
    SHILU_BINARY             - Path to the ``shilu`` executable (default: PATH)
    SHILU_STORE_DIR          - Root directory for isolated per-user stores
                               (default: ``./shilu_stores``)
    SHILU_NAMESPACE          - Single witness namespace grant (default: ``file``)
    SHILU_TIMEOUT            - Subprocess / RPC timeout in seconds (default: ``120``)
    SHILU_READ_MODE          - ``adapter`` (default, full Shilu 0.5.0 unified read
                               via ``shilu-adapter``) or ``cli`` (bare locate+open)
    SHILU_TRANSPORT_MODE     - ``serve`` (default persistent stdio MCP) or ``cli``
                               for ``shilu_adapter.LocalProtocolClient``
    SHILU_COVERAGE_FIRST     - ``1`` (default) or ``0`` for coverage-first packing
    SHILU_READ_WHOLE_IF_FITS - ``1`` (default) or ``0`` for lossless <=256 KiB
                               whole-store reads when authorized bytes fit
    SHILU_DEEP_READ          - ``1`` (default) or ``0`` for 64 KiB deep-read cap
                               when a store exceeds the whole-read threshold
    SHILU_MAX_BYTES          - Optional explicit byte cap (1..65536). Leave unset
                               to preserve the 3-tier 16 KiB / 64 KiB / <=256 KiB
                               contract.
    SHILU_MAX_OPEN_LEN       - Byte window size per ``shilu open`` call in ``cli``
                               mode (default: ``4096``)
    SHILU_NAV_SIDECAR        - ``0`` (default, zero-vector) or ``1`` to mount the
                               optional external pure-coordinate semantic nav
                               sidecar via ``Adapter(nav_port=...)``
    SHILU_NAV_EMBED_URL      - Embedding server base URL when ``SHILU_NAV_SIDECAR=1``
    SHILU_NAV_EMBED_MODEL    - Embedding model identifier when ``SHILU_NAV_SIDECAR=1``
    SHILU_NAV_SIDECAR_PATH   - Optional directory containing ``semantic_nav.py``
    SHILU_NAV_TOP_K          - Coordinate budget for the optional sidecar (default: ``32``)
    SHILU_NAV_BATCH_SIZE     - Embedding micro-batch size (default: ``4``)
    SHILU_NAV_WORKERS        - Embedding concurrency (default: ``4``)
"""

from __future__ import annotations

import atexit
from collections import OrderedDict
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import weakref
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .base_client import env_int, env_str

SUPPORTED_SHILU_VERSION = "0.5.0"

_NON_SLUG_RE = re.compile(r"[^a-z0-9-]+")
_MULTI_HYPHEN_RE = re.compile(r"-{2,}")
_PLAN_RE = re.compile(r"plan=([a-f0-9]{64})")
_TAG_FILENAME = ".shilu_logical_tag"
_SIDECAR_DIRNAME = ".nav_sidecar"
_MAX_CACHED_CLIENTS = 4
_DEFAULT_WINDOW_TOKENS = 131072
_FALLBACK_DATE_FORMATS = (
    "%Y/%m/%d (%a) %H:%M",
    "%Y/%m/%d %H:%M",
    "%Y-%m-%d",
    "%b %d, %Y, %H:%M:%S",
    "%B-%d-%Y",
    "%b-%d-%Y",
)


def _require_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be a boolean (0/1/true/false), got {raw!r}")


def _user_dir_name(user_id: str) -> str:
    """Map ``user_id`` deterministically and unambiguously to a directory name."""
    raw = _require_text(user_id, "user_id")
    slug = _MULTI_HYPHEN_RE.sub("-", _NON_SLUG_RE.sub("-", raw.lower())).strip("-")
    slug = slug[:48].rstrip("-") or "user"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{slug}-{digest}"


def _parse_epoch_us(value: Any) -> int:
    """Parse an ISO-8601, benchmark date string, or numeric timestamp into UTC microseconds."""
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
    iso_text = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(iso_text)
    except ValueError:
        cleaned = text[:-4].strip() if text.endswith(" UTC") else text
        dt = None
        for fmt in _FALLBACK_DATE_FORMATS:
            try:
                dt = datetime.strptime(cleaned, fmt)
                break
            except ValueError:
                continue
        if dt is None:
            return 0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max(0, int(dt.timestamp() * 1_000_000))


def _normalize_role(raw_role: Any) -> str:
    role = str(raw_role or "user").strip().lower()
    if role in ("assistant", "model", "ai"):
        return "assistant"
    return "user"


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


def _load_shilu_adapter():
    try:
        return importlib.import_module("shilu_adapter")
    except ImportError as exc:
        raise ImportError(
            "SHILU_READ_MODE=adapter requires the `shilu-adapter` package (Shilu 0.5.0). "
            "Install `shilu-adapter` or explicitly set SHILU_READ_MODE=cli for bare CLI reads."
        ) from exc


def _load_semantic_nav(extra_path: str | None = None):
    if extra_path:
        resolved = str(Path(extra_path).expanduser().resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)
    try:
        return importlib.import_module("semantic_nav")
    except ImportError as exc:
        raise ImportError(
            "SHILU_NAV_SIDECAR=1 requires `semantic_nav` (from Shilu's "
            "`extras/semantic-nav-sidecar`). Add it to PYTHONPATH or set SHILU_NAV_SIDECAR_PATH."
        ) from exc


def _close_weak_client(client_ref: weakref.ReferenceType[ShiluClient]) -> None:
    client = client_ref()
    if client is not None:
        client.close()


class ShiluClient:
    """Self-hosted local adapter for Shilu 0.5.0 (0 write-time LLM, 0 default vectors)."""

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

        self.read_mode = (env_str("SHILU_READ_MODE", "adapter") or "adapter").strip().lower()
        if self.read_mode not in ("adapter", "cli"):
            raise ValueError("SHILU_READ_MODE must be 'adapter' or 'cli'")

        self.transport_mode = (env_str("SHILU_TRANSPORT_MODE", "serve") or "serve").strip().lower()
        if self.transport_mode not in ("serve", "cli"):
            raise ValueError("SHILU_TRANSPORT_MODE must be 'serve' or 'cli'")

        self.coverage_first = _env_bool("SHILU_COVERAGE_FIRST", True)
        self.read_whole_if_fits = _env_bool("SHILU_READ_WHOLE_IF_FITS", True)
        self.deep_read = _env_bool("SHILU_DEEP_READ", True)

        raw_max_bytes = env_str("SHILU_MAX_BYTES", "")
        if raw_max_bytes:
            self.max_bytes: int | None = env_int("SHILU_MAX_BYTES", 65536, min_value=1)
            if self.max_bytes > 65536:
                raise ValueError("SHILU_MAX_BYTES must be between 1 and 65536")
        else:
            self.max_bytes = None

        self.nav_sidecar = _env_bool("SHILU_NAV_SIDECAR", False)
        self.nav_embed_url = env_str("SHILU_NAV_EMBED_URL", "")
        self.nav_embed_model = env_str("SHILU_NAV_EMBED_MODEL", "")
        self.nav_sidecar_path = env_str("SHILU_NAV_SIDECAR_PATH", "")
        self.nav_top_k = env_int("SHILU_NAV_TOP_K", 32, min_value=1)
        self.nav_batch_size = env_int("SHILU_NAV_BATCH_SIZE", 4, min_value=1)
        self.nav_workers = env_int("SHILU_NAV_WORKERS", 4, min_value=1)
        if self.nav_sidecar:
            if self.read_mode != "adapter":
                raise ValueError("SHILU_NAV_SIDECAR=1 requires SHILU_READ_MODE=adapter")
            if not self.nav_embed_url or not self.nav_embed_model:
                raise ValueError(
                    "SHILU_NAV_SIDECAR=1 requires both SHILU_NAV_EMBED_URL and SHILU_NAV_EMBED_MODEL"
                )
            if self.nav_top_k > 64:
                raise ValueError("SHILU_NAV_TOP_K must be between 1 and 64")

        self._locks_guard = threading.Lock()
        self._user_locks: dict[str, threading.Lock] = {}
        self._cached_readers: OrderedDict[str, tuple[Any, Any | None]] = OrderedDict()
        atexit.register(_close_weak_client, weakref.ref(self))

    def _lock_for(self, user_id: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._user_locks.get(user_id)
            if lock is None:
                lock = threading.Lock()
                self._user_locks[user_id] = lock
            return lock

    def _user_store_dir(self, user_id: str) -> Path:
        return self.store_root / _user_dir_name(user_id)

    def _evict_reader(self, user_id: str) -> None:
        entry: tuple[Any, Any | None] | None = None
        with self._locks_guard:
            entry = self._cached_readers.pop(user_id, None)
        if entry is not None:
            proto_client, _sidecar = entry
            try:
                proto_client.close()
            except Exception:
                pass

    def close(self) -> None:
        """Close all cached ``shilu serve --stdio`` protocol clients."""
        with self._locks_guard:
            entries = list(self._cached_readers.values())
            self._cached_readers.clear()
        for proto_client, _sidecar in entries:
            try:
                proto_client.close()
            except Exception:
                pass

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

    def _get_reader(self, uid: str, user_dir: Path, adapter_mod: Any) -> tuple[Any, Any | None]:
        with self._locks_guard:
            cached = self._cached_readers.get(uid)
            if cached is not None:
                self._cached_readers.move_to_end(uid)
                return cached

        proto_client = adapter_mod.LocalProtocolClient(
            self.binary,
            user_dir / "canonical.db",
            user_dir / "trust",
            allow=[self.namespace],
            mode=self.transport_mode,
            timeout=self.timeout,
        )
        sidecar = None
        if self.nav_sidecar:
            try:
                nav_mod = _load_semantic_nav(self.nav_sidecar_path or None)
                embedder = nav_mod.LlamaServerEmbedder(
                    self.nav_embed_url,
                    self.nav_embed_model,
                    batch_size=self.nav_batch_size,
                    workers=self.nav_workers,
                    timeout=float(self.timeout),
                )
                sidecar = nav_mod.SemanticNavSidecar(
                    proto_client,
                    [self.namespace],
                    user_dir / _SIDECAR_DIRNAME,
                    embed_docs=embedder.embed_docs,
                    embed_query=embedder.embed_query,
                    model_id=self.nav_embed_model,
                    top_k=self.nav_top_k,
                    allow_row_prune=getattr(embedder, "row_independent", False),
                )
            except BaseException:
                try:
                    proto_client.close()
                except Exception:
                    pass
                raise

        evicted: list[Any] = []
        with self._locks_guard:
            self._cached_readers[uid] = (proto_client, sidecar)
            self._cached_readers.move_to_end(uid)
            while len(self._cached_readers) > _MAX_CACHED_CLIENTS:
                _, (old_proto, _old_sidecar) = self._cached_readers.popitem(last=False)
                evicted.append(old_proto)
        for old_proto in evicted:
            try:
                old_proto.close()
            except Exception:
                pass
        return proto_client, sidecar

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
        """Ingest verbatim conversation messages into the user's isolated Shilu store.

        Messages in one session are packed into a single Shilu ``SourceRevision``
        with S7 native turn-adjacency anchors (``session_thread``, ``turn_id``,
        ``prev_turn``), role metadata (``speaker``, ``actor``), bitemporal
        timestamps, and a shared per-user ``logical`` tag for cryptographic
        erasure on ``delete(user_id)``.
        """
        uid = _require_text(user_id, "user_id")
        if not messages:
            return {"inserted": 0, "skipped_idempotent": 0}

        user_dir = self._user_store_dir(uid)
        logical_seed = f"omnimemeval-user:{_user_dir_name(uid)}"
        explicit_sess = (session_key or "").strip()

        normalized_turns: list[tuple[str, int, str]] = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = str(msg.get("content", "")).strip()
            if not content:
                continue
            role = _normalize_role(msg.get("role", "user"))
            chat_time = msg.get("chat_time") or msg.get("timestamp")
            observed_us = _parse_epoch_us(chat_time)
            normalized_turns.append((role, observed_us, content))

        if not normalized_turns:
            return {"inserted": 0, "skipped_idempotent": 0}

        idem_hasher = hashlib.sha256()
        idem_hasher.update(f"{uid}\x00{explicit_sess}\x00".encode("utf-8"))
        for idx, (role, obs_us, content) in enumerate(normalized_turns):
            idem_hasher.update(f"{idx}\x00{role}\x00{obs_us}\x00{content}\x00".encode("utf-8"))
        idem_key = idem_hasher.hexdigest()

        sess = explicit_sess or f"batch-{idem_key[:12]}"
        session_thread = f"{_user_dir_name(uid)}:{sess}"

        records: list[dict[str, Any]] = []
        prev_turn_id: str | None = None
        for idx, (role, base_us, content) in enumerate(normalized_turns):
            turn_id = f"{session_thread}:{idx}"
            ts_us = (base_us + idx) if base_us > 0 else 0
            private_meta: dict[str, Any] = {
                "speaker": role,
                "actor": role,
                "family_kind": "append_container",
                "session_thread": session_thread,
                "turn_id": turn_id,
                "source_order": idx,
                "date_precision": "second" if base_us > 0 else "unknown",
            }
            if prev_turn_id is not None:
                private_meta["prev_turn"] = prev_turn_id
            prev_turn_id = turn_id

            item: dict[str, Any] = {
                "logical": logical_seed,
                "family": sess,
                "text": content,
                "observed_us": ts_us,
                "private_meta": private_meta,
            }
            if ts_us > 0:
                item["occurred_from"] = ts_us
                item["occurred_to"] = ts_us
            records.append(item)

        pack_row: dict[str, Any] = {
            "namespace": self.namespace,
            "source": sess,
            "idempotency_key": idem_key,
            "records": records,
        }
        jsonl_body = json.dumps(pack_row, ensure_ascii=False) + "\n"

        with self._lock_for(uid):
            self._evict_reader(uid)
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

    def _search_adapter(
        self,
        uid: str,
        user_dir: Path,
        query: str,
        top_k: int,
        now_us: int | None,
    ) -> list[str]:
        adapter_mod = _load_shilu_adapter()
        limit = max(1, min(int(top_k or 20), 32))
        cap = adapter_mod.ReaderCapability(
            effective_window_tokens=_DEFAULT_WINDOW_TOKENS,
            modalities=("text",),
            tool_use=False,
            long_context_stability=0.95,
            counter_evidence_habit=0.9,
            latency_budget_ms=self.timeout * 1000,
            auth_clearance=(self.namespace,),
        )
        proto_client, sidecar = self._get_reader(uid, user_dir, adapter_mod)
        try:
            adapter = adapter_mod.Adapter(
                proto_client,
                cap,
                domain_id=proto_client.capabilities["domain_id"],
                nav_port=sidecar.suggest if sidecar is not None else None,
            )
            result = adapter.read(
                query,
                path="thin",
                limit=limit,
                pack_context=True,
                pack_max_bytes=self.max_bytes,
                coverage_first=self.coverage_first,
                read_whole_if_fits=self.read_whole_if_fits,
                deep_read=self.deep_read,
                now_us=now_us,
            )
        except BaseException:
            self._evict_reader(uid)
            raise

        evidence = result.get("evidence") or []
        if not evidence:
            return []
        packet = adapter_mod.format_evidence_packet(
            evidence,
            include_weekday=True,
            coverage=result.get("coverage_summary"),
        )
        return [packet] if packet.strip() else []

    def _search_cli(self, user_dir: Path, query: str, top_k: int) -> list[str]:
        limit = max(1, min(int(top_k or 20), 64))
        req = {
            "query": query,
            "kind": 1,
            "fields": "index",
            "limit": limit,
        }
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

    def search(
        self,
        query: str,
        user_id: str,
        top_k: int = 20,
        question_date: str | None = None,
        **_kwargs: Any,
    ) -> list[str]:
        """Retrieve verified verbatim evidence from the user's isolated Shilu store."""
        uid = _require_text(user_id, "user_id")
        q = (query or "").strip()
        if not q:
            return []

        user_dir = self._user_store_dir(uid)
        if not (user_dir / "canonical.db").is_file():
            return []

        now_us = _parse_epoch_us(question_date) or None
        with self._lock_for(uid):
            if self.read_mode == "adapter":
                return self._search_adapter(uid, user_dir, q, top_k, now_us)
            return self._search_cli(user_dir, q, top_k)

    def delete(self, user_id: str) -> None:
        """Cryptographically erase the user's witnesses and remove their isolated store."""
        uid = _require_text(user_id, "user_id")
        user_dir = self._user_store_dir(uid)
        with self._lock_for(uid):
            self._evict_reader(uid)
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

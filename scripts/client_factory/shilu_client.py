"""Self-hosted User Memory adapter for Shilu 0.5.2.

Shilu (https://github.com/shilu-rs/shilu) is a local Rust + SQLite memory
engine (GNU AGPL-3.0-only) that stores verbatim originals with zero write-time
LLM calls, zero plain-text vector DB, bitemporal coordinates, native session
turn adjacency, and per-unit cryptographic erasure.

Supported Shilu version:
    Shilu 0.5.2 (``shilu`` native binary plus ``shilu-adapter`` unified read
    engine; an explicit ``SHILU_READ_MODE=cli`` fallback is also supported for
    minimal binary-only setups).

Each benchmark ``user_id`` is isolated in its own directory under
``SHILU_STORE_DIR`` (``<slug>-<sha256_16>/canonical.db`` + ``trust/``) so
conversations never leak across users. Every ingested witness for a user shares
a deterministic per-user logical tag so ``delete(user_id)`` closes any active
read connection, executes Shilu's two-phase cryptographic erasure
(``shilu forget``), persists a verifiable erasure receipt, removes sidecar
caches, and removes the user's store directory only after confirmed erasure.

Configurable environment variables:
    SHILU_BINARY             - Path to the ``shilu`` executable (default: PATH)
    SHILU_STORE_DIR          - Root directory for isolated per-user stores
                               (default: ``./shilu_stores``)
    SHILU_NAMESPACE          - Single witness namespace grant (default: ``file``)
    SHILU_TIMEOUT            - Subprocess / RPC timeout in seconds (default: ``120``)
    SHILU_READ_MODE          - ``adapter`` (default, unified read
                               via ``shilu-adapter``) or ``cli`` (bare locate+open)
    SHILU_TRANSPORT_MODE     - ``serve`` (default persistent stdio MCP) or ``cli``
                               for ``shilu_adapter.LocalProtocolClient``
    SHILU_COVERAGE_FIRST     - ``1`` (default) or ``0`` for coverage-first packing
    SHILU_READ_WHOLE_IF_FITS - ``1`` (default) or ``0`` for lossless <=256 KiB /
                               <=4,000-witness whole-store reads when eligible
    SHILU_DEEP_READ          - ``1`` (default) or ``0`` for implicit deep-read
                               packing up to ``min(64 KiB, window * 2)`` when
                               a store exceeds the whole-read threshold
                               (requires ``SHILU_COVERAGE_FIRST=1``)
    SHILU_MAX_BYTES          - Optional explicit byte cap (1..65536 by default,
                               or 1..262144 when ``SHILU_WIDE_BUDGET=1``) in
                               ``adapter`` mode (not applied in bare ``cli``
                               mode). Leave unset to preserve the default
                               16 KiB / 64 KiB deep-read / <=256 KiB whole-read
                               budgets.
    SHILU_WIDE_BUDGET        - ``0`` (default) or ``1`` to allow explicit caps up
                               to 256 KiB. Requires ``SHILU_READ_MODE=adapter``
                               and ``SHILU_COVERAGE_FIRST=1``. For partial reads
                               with a known store size, packing is also capped
                               at ``max(64 KiB, total_bytes // 8)``.
    SHILU_MAX_OPEN_LEN       - Byte window size per ``shilu open`` call in ``cli``
                               mode (default: ``4096``)
    SHILU_NAV_SIDECAR        - ``0`` (default, zero-vector) or ``1`` to mount the
                               optional external pure-coordinate semantic nav
                               sidecar via ``Adapter(nav_port=...)`` (requires
                               ``SHILU_READ_MODE=adapter`` and
                               ``SHILU_COVERAGE_FIRST=1``)
    SHILU_NAV_EMBED_URL      - Embedding server base URL when ``SHILU_NAV_SIDECAR=1``
    SHILU_NAV_EMBED_MODEL    - Embedding model identifier when ``SHILU_NAV_SIDECAR=1``
    SHILU_NAV_SIDECAR_PATH   - Optional directory containing ``semantic_nav.py``
    SHILU_NAV_TOP_K          - Coordinate budget for the optional sidecar (default: ``32``)
    SHILU_NAV_BATCH_SIZE     - Embedding micro-batch size (default: ``4``)
    SHILU_NAV_WORKERS        - Embedding concurrency (default: ``4``)
"""

from __future__ import annotations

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

SUPPORTED_SHILU_VERSION = "0.5.2"

_NON_SLUG_RE = re.compile(r"[^a-z0-9-]+")
_MULTI_HYPHEN_RE = re.compile(r"-{2,}")
_PLAN_RE = re.compile(r"plan=([a-f0-9]{64})")
_HEX64_RE = re.compile(r"^[a-f0-9]{64}$")
_VERIFY_LIVE_RE = re.compile(r"\blive=(\d+)\b")
_VERIFY_ERASED_RE = re.compile(r"\berased=(\d+)\b")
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

_LIVE_CLIENTS_LOCK = threading.Lock()
_LIVE_CLIENTS: weakref.WeakSet[ShiluClient] = weakref.WeakSet()
_DIR_LOCKS_GUARD = threading.Lock()
_DIR_LOCKS: dict[Path, threading.Lock] = {}


def _dir_lock_for(user_dir: Path) -> threading.Lock:
    """Process-wide lock per isolated user store dir to coordinate cross-instance R/W/delete."""
    with _DIR_LOCKS_GUARD:
        lock = _DIR_LOCKS.get(user_dir)
        if lock is None:
            lock = threading.Lock()
            _DIR_LOCKS[user_dir] = lock
        return lock


def _erasure_receipt_path(user_dir: Path) -> Path:
    """Store erasure recovery receipt outside ``user_dir`` so partial ``rmtree`` cannot erase it."""
    return user_dir.parent / f".{user_dir.name}.erasure.json"


class _ReaderSlot:
    """Reference-counted cache entry so active readers are never evicted mid-read."""

    __slots__ = ("proto_client", "sidecar", "user_dir", "in_use", "evicted", "closed")

    def __init__(self, proto_client: Any, sidecar: Any | None, user_dir: Path) -> None:
        self.proto_client = proto_client
        self.sidecar = sidecar
        self.user_dir = user_dir
        self.in_use = 0
        self.evicted = False
        self.closed = False


def _close_slots(slots: list[_ReaderSlot]) -> None:
    for slot in slots:
        try:
            slot.proto_client.close()
        except Exception:
            pass


def _close_reader_registry(
    readers: OrderedDict[str, _ReaderSlot],
    guard: threading.Lock,
) -> None:
    """Finalizer callback that owns no reference to ``ShiluClient``."""
    to_close: list[_ReaderSlot] = []
    with guard:
        slots = list(readers.values())
        readers.clear()
        for slot in slots:
            slot.evicted = True
            if not slot.closed:
                slot.closed = True
                to_close.append(slot)
    _close_slots(to_close)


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


_DATE_ONLY_RE = re.compile(
    r"^(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{8}|\d{4}-?W\d{2}-?[1-7]|[A-Za-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+[A-Za-z]{3,9}\.?,?\s+\d{4})$"
)


def _parse_epoch_us_with_precision(value: Any) -> tuple[int, str]:
    """Parse an ISO-8601, benchmark date string, or numeric timestamp into (utc_us, date_precision).

    Preserves raw input precision:
    - Date-only strings without a time component (e.g. ``2026-01-01``) -> ``"day"``
    - Timestamps with an explicit time component or numeric Unix timestamps
      (including exact UTC midnight like ``2026-01-01T00:00:00Z``, ``2026-01-01T08:00:00+08:00``,
      or ``1767225600``) -> ``"second"``
    - Missing or unparseable values -> ``(0, "unknown")``
    """
    if value is None:
        return 0, "unknown"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        num = float(value)
        if num <= 0:
            return 0, "unknown"
        if num > 1e14:
            return int(num), "second"
        if num > 1e11:
            return int(num * 1_000), "second"
        return int(num * 1_000_000), "second"
    if not isinstance(value, str):
        return 0, "unknown"
    text = value.strip()
    if not text:
        return 0, "unknown"
    is_date_only = bool(_DATE_ONLY_RE.match(text))
    iso_text = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(iso_text)
    except ValueError:
        cleaned = text[:-4].strip() if text.endswith(" UTC") else text
        dt = None
        for fmt in _FALLBACK_DATE_FORMATS:
            try:
                dt = datetime.strptime(cleaned, fmt)
                if "%H" not in fmt and "%I" not in fmt:
                    is_date_only = True
                break
            except ValueError:
                continue
        if dt is None:
            return 0, "unknown"
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    us = max(0, int(dt.timestamp() * 1_000_000))
    if us <= 0:
        return 0, "unknown"
    return us, ("day" if is_date_only else "second")


def _parse_epoch_us(value: Any) -> int:
    """Parse an ISO-8601, benchmark date string, or numeric timestamp into UTC microseconds."""
    return _parse_epoch_us_with_precision(value)[0]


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
            f"SHILU_READ_MODE=adapter requires the `shilu-adapter` package (Shilu {SUPPORTED_SHILU_VERSION}). "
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


def _atomic_write_text(path: Path, text: str) -> None:
    tmp_path = path.parent / f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class ShiluClient:
    """Self-hosted local adapter for Shilu (0 write-time LLM, 0 default vectors)."""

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

        self.wide_budget = _env_bool("SHILU_WIDE_BUDGET", False)
        if self.wide_budget:
            if self.read_mode != "adapter":
                raise ValueError("SHILU_WIDE_BUDGET requires SHILU_READ_MODE=adapter")
            if not self.coverage_first:
                raise ValueError("SHILU_WIDE_BUDGET requires SHILU_COVERAGE_FIRST=1")

        raw_max_bytes = env_str("SHILU_MAX_BYTES", "")
        if raw_max_bytes:
            self.max_bytes: int | None = env_int("SHILU_MAX_BYTES", 65536, min_value=1)
            max_allowed = 262144 if self.wide_budget else 65536
            if self.max_bytes > max_allowed:
                raise ValueError(f"SHILU_MAX_BYTES must be between 1 and {max_allowed}")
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
            if not self.coverage_first:
                raise ValueError("SHILU_NAV_SIDECAR=1 requires SHILU_COVERAGE_FIRST=1")
            if not self.nav_embed_url or not self.nav_embed_model:
                raise ValueError(
                    "SHILU_NAV_SIDECAR=1 requires both SHILU_NAV_EMBED_URL and SHILU_NAV_EMBED_MODEL"
                )
            if self.nav_top_k > 64:
                raise ValueError("SHILU_NAV_TOP_K must be between 1 and 64")

        self._locks_guard = threading.Lock()
        self._close_gen = 0
        self._cached_readers: OrderedDict[str, _ReaderSlot] = OrderedDict()
        # weakref.finalize owns only the registry + lock (no ref to self), so GC
        # or interpreter exit deterministically closes all child `shilu serve`
        # subprocesses even when callers never invoke close() explicitly.
        self._finalizer = weakref.finalize(
            self, _close_reader_registry, self._cached_readers, self._locks_guard
        )
        with _LIVE_CLIENTS_LOCK:
            _LIVE_CLIENTS.add(self)

    def __enter__(self) -> ShiluClient:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _lock_for_dir(self, user_dir: Path) -> threading.Lock:
        return _dir_lock_for(user_dir)

    def _user_store_dir(self, user_id: str) -> Path:
        return self.store_root / _user_dir_name(user_id)

    def _collect_idle_evictions_locked(self) -> list[_ReaderSlot]:
        to_close: list[_ReaderSlot] = []
        if len(self._cached_readers) <= _MAX_CACHED_CLIENTS:
            return to_close
        for key, slot in list(self._cached_readers.items()):
            if len(self._cached_readers) <= _MAX_CACHED_CLIENTS:
                break
            if slot.in_use == 0:
                self._cached_readers.pop(key, None)
                slot.evicted = True
                if not slot.closed:
                    slot.closed = True
                    to_close.append(slot)
        return to_close

    def _evict_reader_for_dir(self, user_dir: Path) -> None:
        to_close: list[_ReaderSlot] = []
        with self._locks_guard:
            for key, slot in list(self._cached_readers.items()):
                if slot.user_dir == user_dir:
                    self._cached_readers.pop(key, None)
                    slot.evicted = True
                    if slot.in_use == 0 and not slot.closed:
                        slot.closed = True
                        to_close.append(slot)
        _close_slots(to_close)

    def _evict_all_instances_for_dir(self, user_dir: Path) -> None:
        with _LIVE_CLIENTS_LOCK:
            clients = list(_LIVE_CLIENTS)
        for client in clients:
            client._evict_reader_for_dir(user_dir)

    def close(self) -> None:
        """Close all cached ``shilu serve --stdio`` protocol clients."""
        to_close: list[_ReaderSlot] = []
        with self._locks_guard:
            self._close_gen += 1
            slots = list(self._cached_readers.values())
            self._cached_readers.clear()
            for slot in slots:
                slot.evicted = True
                if slot.in_use == 0 and not slot.closed:
                    slot.closed = True
                    to_close.append(slot)
        _close_slots(to_close)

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

    def _acquire_reader(self, uid: str, user_dir: Path, adapter_mod: Any) -> _ReaderSlot:
        with self._locks_guard:
            cached = self._cached_readers.get(uid)
            if cached is not None and not cached.evicted and not cached.closed:
                self._cached_readers.move_to_end(uid)
                cached.in_use += 1
                return cached
            close_gen = self._close_gen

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
                embed_base = self.nav_embed_url.rstrip("/")
                if embed_base.endswith("/v1"):
                    embed_base = embed_base[:-3]
                embedder = nav_mod.LlamaServerEmbedder(
                    embed_base,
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

        slot = _ReaderSlot(proto_client, sidecar, user_dir)
        slot.in_use = 1
        evicted: list[_ReaderSlot] = []
        with self._locks_guard:
            if self._close_gen != close_gen:
                # close() ran while this client was initializing; do not register
                # into cache so _release_reader() deterministically closes it once
                # this in-flight read returns.
                slot.evicted = True
            else:
                previous = self._cached_readers.pop(uid, None)
                self._cached_readers[uid] = slot
                self._cached_readers.move_to_end(uid)
                evicted = self._collect_idle_evictions_locked()
                if previous is not None:
                    previous.evicted = True
                    if previous.in_use == 0 and not previous.closed:
                        previous.closed = True
                        evicted.append(previous)
        _close_slots(evicted)
        return slot

    def _release_reader(self, uid: str, slot: _ReaderSlot, *, evict: bool = False) -> None:
        to_close: list[_ReaderSlot] = []
        with self._locks_guard:
            slot.in_use = max(0, slot.in_use - 1)
            if evict:
                if self._cached_readers.get(uid) is slot:
                    self._cached_readers.pop(uid, None)
                slot.evicted = True
            to_close.extend(self._collect_idle_evictions_locked())
            if slot.evicted and slot.in_use == 0 and not slot.closed:
                slot.closed = True
                to_close.append(slot)
        _close_slots(to_close)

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

        normalized_turns: list[tuple[str, int, str, str]] = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = str(msg.get("content", "")).strip()
            if not content:
                continue
            role = _normalize_role(msg.get("role", "user"))
            chat_time = msg.get("chat_time") or msg.get("timestamp")
            observed_us, date_precision = _parse_epoch_us_with_precision(chat_time)
            normalized_turns.append((role, observed_us, date_precision, content))

        if not normalized_turns:
            return {"inserted": 0, "skipped_idempotent": 0}

        idem_hasher = hashlib.sha256()
        idem_hasher.update(f"{uid}\x00{explicit_sess}\x00".encode("utf-8"))
        for idx, (role, obs_us, date_precision, content) in enumerate(normalized_turns):
            idem_hasher.update(
                f"{idx}\x00{role}\x00{obs_us}\x00{date_precision}\x00{content}\x00".encode("utf-8")
            )
        idem_key = idem_hasher.hexdigest()

        sess = explicit_sess or f"batch-{idem_key[:12]}"
        session_thread = f"{_user_dir_name(uid)}:{sess}"
        batch_nonce = idem_key[:12]

        records: list[dict[str, Any]] = []
        prev_turn_id: str | None = None
        for idx, (role, base_us, date_precision, content) in enumerate(normalized_turns):
            # Include batch_nonce so distinct batches reusing the same session_key
            # never cross-link S7 turn_id/prev_turn anchors across revisions, while
            # identical retries keep identical deterministic turn IDs.
            turn_id = f"{session_thread}:{batch_nonce}:{idx}"
            # Keep exact base_us (no artificial +idx microsecond offset): Shilu's
            # Adapter sorts ties by witness ID `w`, keeping same-day sessions contiguous
            # (A0 A1 A2 B0 B1 B2) instead of interleaving them (A0 B0 A1 B1 ...).
            ts_us = base_us if base_us > 0 else 0
            private_meta: dict[str, Any] = {
                "speaker": role,
                "actor": role,
                "family_kind": "append_container",
                "session_thread": session_thread,
                "turn_id": turn_id,
                "source_order": idx,
                "date_precision": date_precision,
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
            "version": idem_key,
            "idempotency_key": idem_key,
            "records": records,
        }
        jsonl_body = json.dumps(pack_row, ensure_ascii=False) + "\n"

        with self._lock_for_dir(user_dir):
            self._evict_all_instances_for_dir(user_dir)
            self._ensure_initialized(user_dir)
            out = self._run(user_dir, "import", "--jsonl", "-", stdin_text=jsonl_body)
            result = json.loads(out)
            # Any new write invalidates a prior erasure completion receipt.
            _erasure_receipt_path(user_dir).unlink(missing_ok=True)
            tags = result.get("logical_tags") or []
            if tags:
                tag_value = str(tags[0]).strip()
                if tag_value:
                    tag_file = user_dir / _TAG_FILENAME
                    existing = tag_file.read_text(encoding="utf-8").strip() if tag_file.is_file() else ""
                    if not existing:
                        _atomic_write_text(tag_file, tag_value)
            return result

    def _render_packet_bounded(
        self,
        adapter_mod: Any,
        evidence: list[dict[str, Any]],
        coverage: dict[str, Any] | None,
    ) -> str:
        # Always keep weekday names in formatted headers; the loop below enforces
        # the exact hard UTF-8 byte ceiling when SHILU_MAX_BYTES is set.
        include_weekday = True
        items = list(evidence)
        cov = dict(coverage) if isinstance(coverage, dict) else coverage
        while items:
            packet = adapter_mod.format_evidence_packet(
                items,
                include_weekday=include_weekday,
                coverage=cov,
            )
            if self.max_bytes is None or len(packet.encode("utf-8")) <= self.max_bytes:
                return packet
            items.pop()
            if isinstance(cov, dict):
                cov["exhausted"] = False
                cov["shown_turns"] = len(items)
                cov["shown_sources"] = len({(it.get("namespace"), it.get("source")) for it in items})
                cov["omitted_by_budget"] = int(cov.get("omitted_by_budget", 0)) + 1
                ts_vals = [
                    t
                    for it in items
                    if isinstance((t := it.get("occurred_from") or it.get("observed_us")), int) and t > 0
                ]
                cov["min_ts"] = min(ts_vals) if ts_vals else None
                cov["max_ts"] = max(ts_vals) if ts_vals else None
        return ""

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
        slot = self._acquire_reader(uid, user_dir, adapter_mod)
        failed = False
        try:
            adapter = adapter_mod.Adapter(
                slot.proto_client,
                cap,
                domain_id=slot.proto_client.capabilities["domain_id"],
                nav_port=slot.sidecar.suggest if slot.sidecar is not None else None,
            )
            read_kwargs: dict[str, Any] = dict(
                path="thin",
                limit=limit,
                pack_context=True,
                pack_max_bytes=self.max_bytes,
                coverage_first=self.coverage_first,
                read_whole_if_fits=self.read_whole_if_fits,
                deep_read=self.deep_read,
                now_us=now_us,
            )
            if self.wide_budget:
                read_kwargs["wide_budget"] = True
            result = adapter.read(query, **read_kwargs)
        except BaseException:
            failed = True
            raise
        finally:
            self._release_reader(uid, slot, evict=failed)

        evidence = result.get("evidence") or []
        if not evidence:
            return []
        packet = self._render_packet_bounded(adapter_mod, evidence, result.get("coverage_summary"))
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
        now_us = _parse_epoch_us(question_date) or None
        with self._lock_for_dir(user_dir):
            if not (user_dir / "canonical.db").is_file():
                return []
            if self.read_mode == "adapter":
                return self._search_adapter(uid, user_dir, q, top_k, now_us)
            return self._search_cli(user_dir, q, top_k)

    def _check_erasure_receipt(self, user_dir: Path, expected_tag: str | None) -> bool:
        """Confirm an external erasure receipt against live ``shilu verify`` (``live=0``).

        Returns ``True`` only when a valid receipt is confirmed by ``shilu verify``
        (``PASS`` and ``live=0``). Returns ``False`` when no valid receipt exists or
        ``shilu verify`` succeeds with ``live > 0`` (stale/forged receipt). Raises
        without removing the receipt if ``shilu verify`` itself fails/times out so a
        subsequent retry can still recover.
        """
        receipt_file = _erasure_receipt_path(user_dir)
        if not receipt_file.is_file():
            return False
        try:
            receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if (
            not isinstance(receipt, dict)
            or not isinstance(receipt.get("logical_tag"), str)
            or not receipt["logical_tag"].strip()
            or not isinstance(receipt.get("plan"), str)
            or not _HEX64_RE.match(receipt["plan"])
        ):
            return False
        if expected_tag is not None and receipt["logical_tag"] != expected_tag:
            return False
        # Do not swallow verify failures/timeouts: preserve receipt_file and fail
        # closed so the next retry can finish cleanup once verify succeeds.
        verify_out = self._run(user_dir, "verify")
        live_match = _VERIFY_LIVE_RE.search(verify_out)
        erased_match = _VERIFY_ERASED_RE.search(verify_out)
        return (
            "PASS" in verify_out
            and live_match is not None
            and int(live_match.group(1)) == 0
            and (erased_match is None or int(erased_match.group(1)) >= 1)
        )

    def delete(self, user_id: str) -> None:
        """Cryptographically erase the user's witnesses and remove their isolated store."""
        uid = _require_text(user_id, "user_id")
        user_dir = self._user_store_dir(uid)
        receipt_file = _erasure_receipt_path(user_dir)
        with self._lock_for_dir(user_dir):
            self._evict_all_instances_for_dir(user_dir)
            if not user_dir.exists():
                receipt_file.unlink(missing_ok=True)
                return
            if (user_dir / "canonical.db").exists():
                tag_file = user_dir / _TAG_FILENAME
                existing_tag = tag_file.read_text(encoding="utf-8").strip() if tag_file.is_file() else None
                if not self._check_erasure_receipt(user_dir, existing_tag or None):
                    receipt_file.unlink(missing_ok=True)
                    if not tag_file.is_file():
                        raise RuntimeError(
                            f"Refusing to remove populated Shilu store at {user_dir}: "
                            f"missing {_TAG_FILENAME}; erasure cannot be confirmed"
                        )
                    logical_tag = existing_tag or ""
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
                    plan = match.group(1)
                    # Persist external recovery receipt BEFORE irreversible forget so
                    # ENOSPC fails closed while data is intact, and partial rmtree
                    # cannot destroy the recovery record.
                    _atomic_write_text(
                        receipt_file,
                        json.dumps({"logical_tag": logical_tag, "plan": plan}, sort_keys=True),
                    )
                    self._run(
                        user_dir,
                        "forget",
                        "--logical",
                        logical_tag,
                        "--expected",
                        plan,
                    )
            sidecar_dir = user_dir / _SIDECAR_DIRNAME
            if sidecar_dir.exists():
                shutil.rmtree(sidecar_dir)
            # Remove canonical.db before trust/ so if canonical.db hits EACCES,
            # trust/ remains intact for `shilu verify` on retry.
            db_file = user_dir / "canonical.db"
            if db_file.exists():
                db_file.unlink()
            shutil.rmtree(user_dir)
            receipt_file.unlink(missing_ok=True)

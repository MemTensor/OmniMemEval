"""Local Cortex 0.9.3 CLI adapter for disposable, public benchmark transcripts.

Set CORTEX_CLI to the absolute native executable and CORTEX_SCRATCH_DIR to a
fresh absolute directory for each run. Separate stages of that run may reopen
the directory. Use one writer process per user. No server, credentials,
embedding provider or LLM is used. The disposable store is unencrypted.

CORTEX_MAX_CHARS (1..36000) limits the native context pack. The harness top_k
selects passages by Cortex's session rank in transcript order. Only turns that
exceed the default 36,000-character pack or native 64 KiB line limit are split.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from .base_client import env_int, require_env

_VERSION = "cortex 0.9.3"
_MARKER = b"# OmniMemEval disposable Cortex 0.9.3 scratch, schema 1\n"
_SETUP = threading.Lock()
# Separate clients share locks within OmniMemEval's threaded runners.
_LOCKS = [threading.Lock() for _ in range(128)]
_HEX = re.compile("[a-f0-9]{64}")
# Escape embedded BOMs as JSON too. The native file decoder rejects raw U+FEFF.
_CONTROLS = {i: f"\\u{i:04x}" for i in (*range(0x7F, 0xA0), 0xFEFF)}


def _require(ok: bool, detail: str) -> None:
    if not ok:
        raise RuntimeError(f"Cortex: {detail}")


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"Cortex requires a non-empty {field}")
    return value


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_path(path: Path) -> None:
    """Reject redirects and shared files before reading or mutating a store."""
    _require(path.resolve(strict=True) == path and not path.is_symlink(),
             "redirected scratch path")
    _require(path.is_dir() or (path.is_file() and path.stat().st_nlink == 1),
             "unexpected scratch file")


def _project(message: dict, timestamp: str | None) -> list[bytes]:
    # Only these three fields enter the index. In particular, neither
    # benchmark labels nor session identifiers are searchable.
    date = message.get("chat_time") or timestamp
    if date is not None:
        instant = datetime.fromisoformat(_text(date, "timestamp"))
        if instant.utcoffset() is None:
            raise ValueError("Cortex requires a timestamp with a UTC offset")
        date = instant.isoformat()
    role = _text(message.get("role"), "role")
    if len(role.encode()) > 64:
        raise ValueError("Cortex transcript role exceeds 64 bytes")

    def lines(text: str) -> list[bytes]:
        record = {"date": date, "role": role, "text": text}
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")).translate(_CONTROLS)
        encoded = line.encode("utf-8")
        if len(line) <= 36000 and len(encoded) <= 64 * 1024:
            return [encoded]
        # Bisect at a nearby word boundary when possible. The separator stays
        # in the left part, so concatenating fragment text restores every byte.
        mid = len(text) // 2
        cut = text.rfind(" ", max(0, mid - 256), mid) + 1 or mid
        return lines(text[:cut]) + lines(text[cut:])

    return lines(_text(message.get("content"), "content"))


class CortexClient:
    def __init__(self):
        self.exe = Path(require_env("CORTEX_CLI"))
        self.root = Path(require_env("CORTEX_SCRATCH_DIR"))
        self.max_chars = env_int("CORTEX_MAX_CHARS", 36000, min_value=1, max_value=36000)
        self._failed_deletes: set[Path] = set()
        if (not self.exe.is_absolute() or not self.exe.is_file()
                or self.exe.suffix.lower() in {".cmd", ".bat", ".ps1"}):
            raise ValueError("CORTEX_CLI must be an absolute path to a native executable")
        if not self.root.is_absolute() or self.root.resolve() != self.root or self.root == self.root.parent:
            raise ValueError("CORTEX_SCRATCH_DIR must be an absolute, non-redirected run directory")
        self.config = self.root / "omnimemeval-cortex.toml"
        with _SETUP:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            if not any(self.root.iterdir()):
                with self.config.open("xb") as out:
                    out.write(_MARKER)
            self._check_root()
        if self._run(self.root, "--version").strip() != _VERSION.encode():
            raise ValueError(f"CORTEX_CLI requires {_VERSION}")

    def _check_root(self) -> None:
        _check_path(self.root)
        _require(self.config.is_file(), "refusing nonempty unowned CORTEX_SCRATCH_DIR")
        _check_path(self.config)
        _require(self.config.read_bytes() == _MARKER, "scratch configuration changed")

    def _run(self, folder: Path, *args: str) -> bytes:
        # Never inherit the operator's credentials, model settings or store paths.
        env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR") if k in os.environ}
        for key in ("HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "XDG_CONFIG_HOME",
                    "XDG_DATA_HOME", "XDG_CACHE_HOME", "TEMP", "TMP", "TMPDIR"):
            env[key] = str(folder)
        env.update(
            CORTEX_CONFIG=str(self.config),
            CORTEX_CONFIG_PATH=str(self.config),
            CORTEX_DATA_DIR=str(folder / "data"),
            CORTEX_DB_PATH=str(folder / "data" / "cortex.db"),
        )
        try:
            proc = subprocess.run(
                [str(self.exe), *args], cwd=folder, env=env, stdin=subprocess.DEVNULL,
                capture_output=True, timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired):
            raise RuntimeError("Cortex CLI could not start or timed out") from None
        # Do not echo the question, source paths, or CLI output into runner logs.
        _require(proc.returncode == 0, f"CLI failed with exit code {proc.returncode}")
        return proc.stdout

    def _object(self, folder: Path, action: str, *args: str) -> dict:
        raw = self._run(folder, "--json", "object", action, "--workspace-id", folder.name, *args)
        result = json.loads(raw)
        report = result.get("report")
        _require(result.get("command") == f"cortex.object.{action}" and result.get("exit_code") == 0
                 and result.get("outcome") == "ok" and isinstance(report, dict)
                 and report.get("authority") == "untrusted_candidate", "invalid object response")
        return report

    def _user(self, user_id: str) -> Path:
        self._check_root()
        return self.root / ("u-" + _digest(_text(user_id, "user_id").encode()))

    def _initialize(self, folder: Path) -> None:
        folder.mkdir(mode=0o700)
        try:
            layout = json.loads(self._run(folder, "--print-config"))
            data = folder / "data"
            _require(Path(layout["data_dir"]) == data and Path(layout["db_path"]) == data / "cortex.db"
                     and Path(layout["event_log_path"]) == data / "events.jsonl",
                     "CLI did not resolve the isolated store")
            self._run(folder, "init")
            self._save(folder, {})
        except Exception:
            # Only this call's exclusive mkdir can enter the rollback path.
            _check_path(folder)
            shutil.rmtree(folder)
            raise

    @staticmethod
    def _save(folder: Path, sources: dict) -> None:
        pending = folder / "index.tmp"
        with pending.open("x", encoding="utf-8") as out:
            json.dump({"workspace_id": folder.name, "sources": sources}, out)
        pending.replace(folder / "index.json")

    def _load(self, folder: Path, *, deleting: bool = False) -> dict:
        _require(deleting or folder not in self._failed_deletes, "previous cleanup failed")
        _check_path(folder)
        index = folder / "index.json"
        _check_path(index)
        state = json.loads(index.read_bytes())
        _require(state.get("workspace_id") == folder.name and isinstance(state.get("sources"), dict),
                 "unowned benchmark user directory")
        data = folder / "data"
        _check_path(data)
        for entry in data.iterdir():
            _check_path(entry)
        return state["sources"]

    def add(self, messages, user_id, session_id=None, timestamp=None, **kwargs):
        """Store one complete session. Retrying identical input is idempotent."""
        folder = self._user(user_id)
        if not messages or len(messages) > 10000:
            raise ValueError("Cortex requires 1..10000 messages per session")
        payload = bytearray()
        passages = 0
        for message in messages:
            for line in _project(message, timestamp):
                passages += 1
                payload.extend(line + b"\n")
                if len(payload) > 16 * 1024 * 1024 or passages > 10000:
                    raise ValueError("Cortex session exceeds 16 MiB or 10000 passages")
        digest = _digest(payload)
        key = digest if session_id is None else _digest(_text(session_id, "session_id").encode())
        with _LOCKS[hash(folder) % len(_LOCKS)]:
            _require(folder not in self._failed_deletes, "previous cleanup failed")
            if not folder.exists():
                self._initialize(folder)
            sources = self._load(folder)
            source = folder / f"{key}.txt"
            if source.exists():
                _check_path(source)
                _require(source.read_bytes() == payload, "session already has different content")
            else:
                with source.open("xb") as out:
                    out.write(payload)
            report = self._object(folder, "add", "--file", str(source), "--sensitivity", "public")
            receipt = report["receipt"]
            object_id = receipt["object_id"]
            _require(report.get("sensitivity") == "public" and re.fullmatch(r"obj_[A-Za-z0-9]{26}", object_id)
                     and receipt.get("disposition") in {"created", "unchanged"}
                     and receipt.get("extraction_status") == "complete" and receipt.get("version") == 1
                     and receipt.get("passage_count") == passages and receipt.get("content_sha256") == digest,
                     "receipt does not match the submitted session")
            record = {"key": key, "session_id": session_id, "sha256": digest, "passages": passages}
            _require(sources.setdefault(object_id, record) == record, "conflicting object receipt")
            self._save(folder, sources)
            return receipt

    def search(self, query, user_id, top_k=20, **kwargs) -> list[str]:
        """Expose only selected, dated turns to the benchmark answer model."""
        return [hit["text"] for hit in self.search_with_citations(query, user_id, top_k)]

    def search_with_citations(self, query, user_id, top_k=20) -> list[dict]:
        """Return the same turns with the native citation and session lineage."""
        folder = self._user(user_id)
        if type(top_k) is not int or top_k < 1:
            raise ValueError("Cortex top_k must be a positive integer")
        if len(_text(query, "query").encode()) > 4096:
            raise ValueError("Cortex query exceeds 4096 bytes")
        with _LOCKS[hash(folder) % len(_LOCKS)]:
            _require(folder not in self._failed_deletes, "previous cleanup failed")
            if not folder.exists():
                return []
            sources = self._load(folder)
            report = self._object(folder, "context-pack", f"--query={query}", "--session-rank",
                                  "--transcript-jsonl", "--max-context-chars", str(self.max_chars))
            _require(report.get("workspace_id") == folder.name
                     and report.get("schema") == "cortex.source_object_context_pack.v1"
                     and report.get("search_mode") == "session_rank"
                     and report.get("custody") == "verified_extracted_snapshot"
                     and report.get("max_context_chars") == self.max_chars
                     and report.get("context_chars") == len(report["context"]) <= self.max_chars,
                     "invalid context scope or budget")
            return self._bind(folder, sources, report, top_k)

    @staticmethod
    def _bind(folder: Path, sources: dict, report: dict, top_k: int) -> list[dict]:
        context = report["context"].encode("utf-8")
        lines = {}
        hits = []
        # Native ranks refer to the full corpus. A whole turn that does not
        # fit can leave a gap even between the two best available citations.
        total = sum(item["passages"] for item in sources.values())
        ranks = [cite.get("selection_rank") for cite in report["citations"]]
        _require(all(type(rank) is int and 0 <= rank < total for rank in ranks)
                 and len(set(ranks)) == len(ranks), "invalid context ranks")
        selected = set(sorted(ranks)[:top_k])
        seen = set()
        end = 0
        for cite in report["citations"]:
            ref = cite["object_id"]
            item = sources.get(ref)
            _require(item is not None and _HEX.fullmatch(item["key"])
                     and cite.get("version") == 1 and cite.get("content_sha256") == item["sha256"]
                     and _HEX.fullmatch(cite.get("snapshot_sha256", "")), "unbound context citation")
            if ref not in lines:
                source = folder / (item["key"] + ".txt")
                _check_path(source)
                payload = source.read_bytes()
                _require(_digest(payload) == item["sha256"], "session source changed")
                lines[ref] = payload.removesuffix(b"\n").split(b"\n")
            ordinal = cite["ordinal"]
            start, stop = cite["context_start_byte"], cite["context_end_byte"]
            _require(type(ordinal) is int and 0 <= ordinal < len(lines[ref])
                     and (ref, ordinal) not in seen
                     and type(start) is int and type(stop) is int and end <= start < stop <= len(context)
                     and context[end:start] == (b"\n" if end else b"")
                     and context[start:stop] == lines[ref][ordinal], "invalid context offsets or rank")
            end = stop
            seen.add((ref, ordinal))
            if cite["selection_rank"] in selected:
                turn = json.loads(context[start:stop])
                prefix = f"[{turn['date']}] " if turn["date"] else ""
                hits.append({"text": f"{prefix}{turn['role']}: {turn['text']}",
                             "timestamp": turn["date"], "role": turn["role"],
                             "session_id": item["session_id"], "citation": cite})
        _require(end == len(context), "uncited context")
        return hits

    def delete(self, user_id):
        """Delete only an owned, hashed user directory and fail closed on errors."""
        folder = self._user(user_id)
        with _LOCKS[hash(folder) % len(_LOCKS)]:
            self._failed_deletes.add(folder)
            if folder.exists():
                self._load(folder, deleting=True)
                shutil.rmtree(folder)
            self._failed_deletes.discard(folder)
            return True

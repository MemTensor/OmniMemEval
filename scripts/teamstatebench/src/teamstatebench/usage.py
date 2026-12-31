"""Aggregate observed token counts without recording API messages or credentials."""
from __future__ import annotations

import json
from pathlib import Path
from threading import Lock

from . import runner


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _add(a, b):
    return None if a is None or b is None else a + b


def _empty():
    return dict(calls=0, missing_usage=0, input_tokens=0, cached_input_tokens=0,
                output_tokens=0, total_tokens=0, known_tokens=0)


def _record(row, inp, out, cached):
    inp, out, cached = map(_count, (inp, out, cached))
    row["calls"] += 1
    row["missing_usage"] += int(inp is None or out is None)
    row["input_tokens"] = _add(row["input_tokens"], inp)
    row["output_tokens"] = _add(row["output_tokens"], out)
    row["cached_input_tokens"] = _add(row["cached_input_tokens"], cached)
    # Cached tokens are already part of input. Preserve a lower bound for partial reports.
    row["known_tokens"] += (inp or 0) + (out or 0)
    row["total_tokens"] = _add(row["input_tokens"], row["output_tokens"])


class GatewayMeter:
    """One run of the managed gateway. Task usage comes from the Codex receipts."""

    def __init__(self):
        self.rows = {"memory": _empty(), "embedding": _empty()}
        self.lock = Lock()

    def record(self, path, usage):
        usage = usage if isinstance(usage, dict) else {}
        inp = usage.get("prompt_tokens", usage.get("input_tokens"))
        with self.lock:
            if path == "/v1/embeddings":
                _record(self.rows["embedding"], inp if inp is not None else usage.get("total_tokens"), 0, 0)
            elif path == "/v1/chat/completions":
                details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details")
                cached = details.get("cached_tokens") if isinstance(details, dict) else usage.get("prompt_cache_hit_tokens")
                _record(self.rows["memory"], inp, usage.get("completion_tokens", usage.get("output_tokens")), cached)


class ReplyUsage:
    """Observe JSON or streaming chat replies without delaying the forwarded chunks."""

    def __init__(self, stream):
        self.stream = stream
        self.buffer = bytearray()
        self.usage = None

    def feed(self, chunk):
        if self.buffer is None:
            return
        self.buffer.extend(chunk)
        if self.stream:
            while b"\n" in self.buffer:
                line, _, self.buffer = self.buffer.partition(b"\n")
                if line.startswith(b"data:") and b'"usage"' in line:
                    self._read(line[5:])
        # A malformed reply or an oversized vector batch must not break forwarding.
        if len(self.buffer) > 16 * 1024 * 1024:
            self.buffer = None

    def _read(self, data):
        try:
            payload = json.loads(data)
        except (ValueError, RecursionError):
            return
        if isinstance(payload, dict) and isinstance(payload.get("usage"), dict):
            self.usage = payload["usage"]

    def finish(self):
        if self.buffer:
            if self.stream:
                self.feed(b"\n")
            else:
                self._read(self.buffer)
        return self.usage


def _read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def resources(folder: Path):
    """Include retries in local resource diagnostics, independently of the scored selection."""
    totals = {role: _empty() for role in ("task", "memory", "embedding")}
    attempts = []
    elapsed = 0
    for attempt in sorted(folder.glob("attempt-*")):
        manifest = _read(attempt / "manifest.json")
        end = _read(attempt / "finished.json")
        seconds = end.get("elapsed_seconds")
        elapsed = _add(elapsed, seconds)
        task = _empty()
        for log in attempt.glob("*/*/*/turn.jsonl"):
            evidence = _read(log.with_name("evidence.json"))
            usage = evidence["usage"] if evidence else runner.usage(log)
            _record(task, usage["in"], usage["out"], usage["cached"])
        gateway = _read(attempt / "gateway-usage.json")
        if gateway.get("namespace") != manifest["namespace"]:
            gateway = {}
        rows = dict(task=task, memory=gateway.get("memory"), embedding=gateway.get("embedding"))
        attempts.append(dict(attempt=attempt.name, elapsed_seconds=seconds, usage=rows))
        for role, row in rows.items():
            if row is None:
                totals[role] = None
            elif totals[role] is not None:
                for key, value in totals[role].items():
                    totals[role][key] = _add(value, row[key])
    return dict(elapsed_seconds=elapsed, usage=totals, attempts=attempts)

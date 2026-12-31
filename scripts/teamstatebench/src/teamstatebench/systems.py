"""记忆系统接口。

A memory system is two methods:

    write(timeline_id, session_id, date, messages)   store one session; when it returns the session must be searchable
    query(timeline_id, text)                         return the text to put in front of the agent ("" = nothing)

messages = [{"role": "user" | "assistant", "content": "..."}] — a full session in the order things happened,
tool calls and their output included (see protocol.py). timeline_id is the timeline key, e.g. "team_update/click-11"; timelines never share memory.

Long sessions arrive as several write() calls with session ids "<sid>-p0", "<sid>-p1", ... Each call is one
batch of at most 24000 characters. A system that wants whole sessions can wait until the last batch, but
batches are written in order and nothing tells you which is last except the id suffix.

Define a no-argument MyMemory class or a create() factory. See examples/my_memory.py.
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path

from . import data as D, protocol
from .config import CONFIGS, ROOT


class MemorySystem:
    def write(self, timeline_id: str, session_id: str, date: str, messages: list[dict]) -> None:
        raise NotImplementedError

    def query(self, timeline_id: str, text: str) -> str:
        raise NotImplementedError


class NoMemory(MemorySystem):
    """Lower bound: nothing is stored or returned."""

    def write(self, timeline_id, session_id, date, messages):
        pass

    def query(self, timeline_id, text):
        return ""


def oracle_text(timeline: dict, slot: str) -> str:
    """Upper bound: hand the agent exactly the entries in force for this task."""
    lines = []
    for n in timeline["entries"]:
        e = timeline["expected"].get(n, {}).get(slot)
        if e:
            lines.append("- " + timeline["entries"][n]["versions"][e[0]])
    head = {
        "repo": "Current team conventions for this repository:",
        "work": "Team conventions currently in force for this workspace:",
    }.get(D.workspace(timeline), "Team conventions currently in force for this repository:")
    return head + "\n" + "\n".join(lines)


def db_oracle_text(session_row: dict) -> str:
    """DB oracle supplies Alex's frozen M2 note, even after a database migration."""
    note = ""
    for s in session_row.get("slots", []):
        if s["slot"] == "M2":
            for t in s.get("turns", []):
                for ev in t.get("events") or []:
                    if ev.get("type") == "assistant_message" and (ev.get("text") or "").strip():
                        note = ev["text"]
                note = t.get("final_reply") or note
    return "Alex's handoff note for Blake:\n" + note


# Remove common credential formats before replaying tool transcripts.
_CREDENTIAL = re.compile(
    r'(?i)(?:sk-[a-z0-9_-]{15,}|gh[pousr]_[A-Za-z0-9_]{20,}|'
    r'github_pat_[a-z0-9_]{18,}|AKIA[0-9A-Z]{16}|'
    r'(?<=/)[0-9a-f]{48}(?=/)|(?:bearer|basic)[ \t]+[a-z0-9_/.+=-]{18,}|'
    r'(?:api[_-]?key|auth[_-]?token|access[_-]?token)\s*[:=]\s*["\x27]?[a-z0-9_.-]{18,}|'
    r'-----BEGIN [^\n]*PRIVATE KEY-----[\s\S]*?-----END [^\n]*PRIVATE KEY-----)'
)


def sanitize(text):
    """Mask credential-shaped values in full tool logs, as in the study."""
    text = _CREDENTIAL.sub("[REDACTED]", text)
    if "PRIVATE KEY-----" in text:
        raise ValueError("Incomplete private key in history")
    return text


def history_messages(system, session, tail=""):
    """Render a session for a built-in control or the standard plugin interface."""
    full = getattr(system, "full_history", False)
    maximum = 0 if full else protocol.USER_MAX
    return protocol.with_tail(protocol.session_messages(session, max_chars=maximum), tail)


def frozen_messages(system, slot):
    """Use the same frozen session in dry runs, live runs and resume."""
    tail = protocol.outcome_tail(slot["outcome"]) if slot.get("outcome") else ""
    return history_messages(system, slot, tail)


def write_session(system, timeline_key, sid, date, messages):
    """Give whole-session adapters a single immutable session, even under parallel replay.

    Other adapters keep the original protocol batch boundaries. In particular,
    MemoRAG uses those boundaries when joining the index text.
    """
    if getattr(system, "whole_session", False):
        system.ingest(timeline_key, sid, date, [{"role": r, "content": c} for r, c in messages])
        return 1
    batches = protocol.write_units(sid, messages)
    for batch_id, batch in batches:
        system.write(timeline_key, batch_id, date, [{"role": r, "content": c} for r, c in batch])
    return len(batches)


def query_memory(system, timeline_id, prompt):
    """Catch incomplete adapter implementations before launching a task agent."""
    context = system.query(timeline_id, protocol.query_text(prompt))
    if not isinstance(context, str):
        raise TypeError('query() must return a string. Return "" when no context matches.')
    return context


def _split(s, n):
    if len(s) <= n:
        return [s]
    out, cur = [], ""
    for line in s.splitlines(keepends=True):
        while len(line) > n:
            if cur:
                out.append(cur)
                cur = ""
            out.append(line[:n])
            line = line[n:]
        if len(cur) + len(line) > n:
            out.append(cur)
            cur = ""
        cur += line
    if cur:
        out.append(cur)
    return out


def load(path: str, **kwargs) -> MemorySystem:
    """Load MyMemory or a factory-based adapter from a trusted Python file."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"No adapter file at {path}")
    # Shared helpers are outside the individual adapters. Installed SDKs take precedence.
    directory = ROOT / "memory"
    if path.is_relative_to(directory) and str(directory) not in sys.path:
        sys.path.append(str(directory))
    spec = importlib.util.spec_from_file_location("teamstatebench_system", path)
    if spec is None or spec.loader is None:
        raise TypeError(f"Expected a Python adapter file at {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    factory = getattr(mod, "create", None) or getattr(mod, "MyMemory", None)
    if not callable(factory):
        raise TypeError(f"{path}: define class MyMemory or a create() factory")
    instance = factory(**kwargs)
    for method in ("write", "query"):
        if not callable(getattr(instance, method, None)):
            raise TypeError(f"{path}: memory adapter needs a {method}() method")
    return instance


def get(name: str, **kwargs) -> MemorySystem:
    if name == "none":
        return NoMemory()
    if name in ("long-context", "bm25"):
        key = "ds120" if name == "long-context" else name
        return load(ROOT / "memory" / CONFIGS[key].adapter, **kwargs)
    raise ValueError(f"unknown built-in system {name!r}; pass a plugin file instead")

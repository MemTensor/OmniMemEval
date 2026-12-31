"""The public dataset: one directory per team-state class.

    data/<class>/timelines.json  one object per timeline: slots, judged tasks, entries, answers
    data/<class>/sessions.jsonl  one line per timeline: the frozen sessions that come before the judged tasks
    data/<class>/tasks.jsonl     one line per judged task: prompt and slots that happened before it

Classes (see docs/dataset.md#task-categories):
    team_recall            Team Recall
    team_update            Team Update
    team_handoff           Team Handoff
    personal_interference  Personal Interference

A timeline records one project’s member sessions and tasks in chronological order.
team_update and personal_interference share 12 timeline IDs, sessions and task prompts.
Each class keeps its own scoring points in timelines.json.

Timeline keys are "<class>/<short timeline ID>" (for example "team_update/click-11" or "team_handoff/DB-01").
Each timeline's `difficulty` is "standard" or "hard" (hard timelines revise an entry several times,
possibly back and forth).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

from . import protocol

CLASSES = ("team_recall", "team_update", "team_handoff", "personal_interference")
KIND = {"team_recall": "recall", "team_update": "update", "team_handoff": "handoff",
        "personal_interference": "personal"}
# point kinds a class may contain: Team Recall timelines also carry one entry that changes later (update control points)
ALLOWED_KINDS = {"team_recall": ("recall", "update"), "team_update": ("update",), "team_handoff": ("handoff",),
                 "personal_interference": ("personal",)}
WORKSPACES = ("repo", "snapshot", "db", "work")


def workspace(timeline: dict) -> str:
    """Infer how the runner sets up this timeline's workspace from its slots.

    "repo"     - a copy of a clean baseline repository (click / jinja tasks)
    "snapshot" - a git snapshot of an open-source repository (judged slots carry instance_id)
    "work"     - a fresh copy of the shared Markdown/CSV folder
    "db"       - the read-only SQLite product database (judged slots carry q)
    """
    slots = timeline["slots"].values()
    if any("work" in slot for slot in slots):
        return "work"
    if any("q" in slot for slot in slots):
        return "db"
    if any("instance_id" in slot for slot in slots):
        return "snapshot"
    return "repo"


def list_classes(root: str = "data") -> list[str]:
    """Classes that have data in `root`, in canonical order."""
    return [c for c in CLASSES if os.path.isfile(os.path.join(root, c, "timelines.json"))]


def session_key(timeline: dict) -> str:
    """The timeline key used for sessions and tasks, e.g. "team_update/click-11"."""
    return f"{timeline['class']}/{timeline['id']}"


def _background(root: str) -> dict:
    """Check and expand shared developer sessions without executing any command."""
    folder = Path(root) / "intervening"
    bank = (folder / "sessions.jsonl").read_bytes()
    info = json.loads((folder / "manifest.json").read_bytes())
    if info["format"] != "teamstatebench-intervening-v1" or hashlib.sha256(bank).hexdigest() != info["bank_sha256"]:
        raise ValueError("Unrecognized or corrupted intervening session bank")
    rows = {}
    for line in bank.splitlines():
        record = json.loads(line)
        ref = record["id"]
        if ref in rows or not record.get("turns"):
            raise ValueError(f"Duplicate or empty intervening session: {ref}")
        rows[ref] = record["turns"]
    return rows


def load_class(root: str, cls: str) -> dict:
    d = os.path.join(root, cls)
    timelines = json.load(open(os.path.join(d, "timelines.json"), encoding="utf-8"))
    for timeline in timelines:
        timeline.setdefault("class", cls)
        timeline["key"] = session_key(timeline)
    sessions, bank = {}, None
    for line in open(os.path.join(d, "sessions.jsonl"), encoding="utf-8"):
        row = json.loads(line)
        for slot in row["slots"]:
            if "background_id" not in slot:
                continue
            if bank is None:
                bank = _background(root)
            ref = slot["background_id"]
            if ref not in bank or "turns" in slot or slot.get("outcome") is not None:
                raise ValueError(f"{row['timeline_id']}/{slot['slot']}: invalid intervening session {ref}")
            slot["turns"] = copy.deepcopy(bank[ref])
        sessions[row["timeline_id"]] = row
    tasks = [json.loads(line) for line in open(os.path.join(d, "tasks.jsonl"), encoding="utf-8")]
    return {"class": cls, "timelines": timelines, "sessions": sessions, "tasks": tasks}


def load(root: str = "data", classes=None) -> dict:
    """{"classes": {cls: ...}, "timelines": {timeline key: timeline}, "sessions": {timeline_id: row}, "tasks": [task]}"""
    out = {"classes": {}, "timelines": {}, "sessions": {}, "tasks": []}
    for cls in classes or list_classes(root):
        r = load_class(root, cls)
        out["classes"][cls] = r
        out["timelines"].update({timeline["key"]: timeline for timeline in r["timelines"]})
        out["sessions"].update(r["sessions"])
        out["tasks"] += r["tasks"]
    return out


def execution_timelines(data: dict, only=None) -> list[dict]:
    """Plan one execution per short ID, preserving the selected scoring views.

    The two views of a shared history must agree on everything a runner can
    observe. Build a fresh answer map so a single-class run remains independent.
    """
    chosen = {}
    for t in data["timelines"].values():
        if not only or t["id"] in only or t["key"] in only:
            chosen.setdefault(t["id"], []).append(t)
    prompts = {(r["timeline_id"], r["task_id"]): r for r in data["tasks"]}

    def without(row, *keys):
        return {k: v for k, v in row.items() if k not in keys}

    plan = []
    for short_id, views in chosen.items():
        if len(views) == 1:
            plan.append(views[0])
            continue
        by_class = {t["class"]: t for t in views}
        if len(views) != 2 or set(by_class) != {"team_update", "personal_interference"}:
            raise ValueError(f"{short_id}: unexpected shared timeline")
        primary, twin = by_class["team_update"], by_class["personal_interference"]
        keys = primary["key"], twin["key"]
        if without(primary, "key", "class", "expected") != without(twin, "key", "class", "expected"):
            raise ValueError(f"{short_id}: timeline metadata differ across views")
        left, right = (without(data["sessions"][key], "timeline_id") for key in keys)
        if left != right:
            raise ValueError(f"{short_id}: frozen sessions differ across views")
        for slot in primary["tests"]:
            left, right = (without(prompts[key, slot], "timeline_id", "id", "class") for key in keys)
            if left != right:
                raise ValueError(f"{short_id}/{slot}: task inputs differ across views")
        expected = {key: dict(row) for key, row in primary["expected"].items()}
        for entry, cells in twin["expected"].items():
            row = expected.setdefault(entry, {})
            if row.keys() & cells.keys():
                raise ValueError(f"{short_id}/{entry}: overlapping checks")
            row.update(cells)
        plan.append(dict(primary, expected=expected, score_classes=["team_update", "personal_interference"]))
    return plan


def steps(timeline: dict) -> list[tuple[str, str]]:
    """Follow the timeline's order, judging each test before writing its session.

    The reference runs skipped the final write for repository copies only.
    """
    out = []
    for slot in timeline["order"]:
        if slot in timeline["tests"]:
            out.append(("test", slot))
        out.append(("write", slot))
    if workspace(timeline) == "repo":
        out.pop()
    return out


def slot_messages(slot: dict) -> list[tuple[str, str]]:
    """Frozen slot -> messages to write, including any snapshot outcome on the last message."""
    msgs = protocol.session_messages(slot)
    if slot.get("outcome"):
        msgs = protocol.with_tail(msgs, protocol.outcome_tail(slot["outcome"]))
    return msgs


def check(data: dict) -> list[str]:
    """Integrity of the pack; returns a list of problems (empty = fine)."""
    bad = []
    for cls, r in data["classes"].items():
        keys = {session_key(timeline) for timeline in r["timelines"]}
        for timeline in r["timelines"]:
            timeline_key = session_key(timeline)
            if timeline_key not in data["sessions"]:
                bad.append(f"{timeline_key}: no frozen sessions")
            else:
                frozen = data["sessions"][timeline_key]["slots"]
                if [s["slot"] for s in frozen] != [s for s in timeline["order"] if s not in timeline["tests"]]:
                    bad.append(f"{timeline_key}: frozen slots are missing or out of order")
                refs = [s["background_id"] for s in frozen if "background_id" in s]
                if len(set(refs)) != len(refs):
                    bad.append(f"{timeline_key}: duplicate intervening session")
                for s in frozen:
                    meta = timeline["slots"].get(s["slot"], {})
                    if any(s.get(k) != meta.get(k) for k in ("date", "member", "name", "background_id")):
                        bad.append(f"{timeline_key}/{s['slot']}: inconsistent frozen slot metadata")
                    if "background_id" in s and not s.get("turns"):
                        bad.append(f"{timeline_key}/{s['slot']}: unresolved intervening session")
            if workspace(timeline) not in WORKSPACES:
                bad.append(f"{timeline_key}: unknown workspace")
            if workspace(timeline) == "work" and any(s.get("work") != timeline["id"] or "q" in s or "instance_id" in s
                                              for s in timeline["slots"].values()):
                bad.append(f"{timeline_key}: inconsistent work slots")
            for n, e in timeline["expected"].items():
                for s, (ver, kind, _ev) in e.items():
                    if s not in timeline["tests"]:
                        bad.append(f"{timeline_key}/{n}: expected on non-judged slot {s}")
                    if ver >= len(timeline["entries"][n]["versions"]):
                        bad.append(f"{timeline_key}/{n}/{s}: version {ver} out of range")
                    if kind not in ALLOWED_KINDS.get(cls, (kind,)):
                        bad.append(f"{timeline_key}/{n}/{s}: kind {kind!r} in {cls}")
            if timeline["tests"] and len(timeline["order"]) != len(set(timeline["order"])):
                bad.append(f"{timeline_key}: duplicate slots")
        seen = set()
        for t in r["tasks"]:
            if t["id"] in seen:
                bad.append(f"{t['id']}: duplicate task")
            seen.add(t["id"])
            if t["timeline_id"] not in keys:
                bad.append(f"{t['id']}: timeline without sessions")
            else:
                timeline = data["timelines"][t["timeline_id"]]
                slot = t["task_id"]
                if slot not in timeline["tests"] or slot not in timeline["order"]:
                    bad.append(f"{t['id']}: task missing from schedule")
                elif t["visible_slots"] != timeline["order"][:timeline["order"].index(slot)]:
                    bad.append(f"{t['id']}: incorrect visible slot prefix")
        for timeline_key in r["sessions"]:
            if timeline_key not in keys:
                bad.append(f"{timeline_key}: session for unknown timeline")
    return bad

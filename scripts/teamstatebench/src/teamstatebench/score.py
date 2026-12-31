"""结果 → 判分点 → 榜单。

判分点在 result.json 之外只看时间线里的答案（哪条条目在哪道题生效哪一版），所以同一个工作目录
可以随便重算。结果目录的结构（runner 写出）：
  work/<run>/<class>/<timeline>/<slot>/result.json   （如 work/mysys/team_update/click-11/T3/result.json）
"""

from __future__ import annotations

import json
import os
from decimal import Decimal, ROUND_HALF_UP

from . import data as D
from . import metrics

DEFAULT_NAMES = {
    "none": "无记忆", "raw": "RAG", "bm25": "BM25", "mem0": "Mem0", "hindsight": "Hindsight",
    "everos": "EverOS", "oracle": "理想送达",
}
ORDER = ["none", "mem0", "raw", "bm25", "hindsight", "everos", "oracle"]


def points_for_result(timeline: dict, slot: str, result: dict) -> list[dict]:
    """Emit every scheduled check and mark which ones apply.
    Tasks on repository copies also require at least one changed file."""
    files = result.get("files") or []
    pts = []
    for n, e in timeline["expected"].items():
        if slot not in e:
            continue
        ver, kind, ev = e[slot]
        v = result["verdict"].get(n) or {"trig": False, "match": []}
        trig = bool(v.get("trig"))
        sc = trig and (D.workspace(timeline) != "repo" or bool(files))
        ok = bool(sc and len(v.get("match") or []) > ver and v["match"][ver])
        pts.append({"cls": timeline["class"], "timeline": timeline["id"], "s": slot, "n": n,
                    "kind": kind, "ev": ev, "sc": sc, "ok": ok})
    return pts


def points_from_work(data: dict, workdir: str) -> tuple[list[dict], list[dict]]:
    """A work directory written by the runner -> (points, task rows)."""
    pts, tasks, seen = [], [], set()
    for cls in data["classes"]:
        rd = os.path.join(workdir, cls)
        if not os.path.isdir(rd):
            continue
        for timeline_id in sorted(os.listdir(rd)):
            timeline = data["timelines"].get(f"{cls}/{timeline_id}")
            if not timeline:
                continue
            for slot in timeline["tests"]:
                rf = os.path.join(rd, timeline_id, slot, "result.json")
                if not os.path.exists(rf):
                    continue
                r = json.load(open(rf, encoding="utf-8"))
                views = r.get("score_classes", [cls])
                if views != [cls] and not (cls == "team_update" and views == ["team_update", "personal_interference"]):
                    raise ValueError(f"{rf}: unrecognized scoring views")
                task_id = timeline_id, slot
                if task_id in seen:
                    raise ValueError(f"{timeline_id}/{slot}: multiple answers. Score separate runs independently.")
                seen.add(task_id)
                u = r.get("usage") or {}
                tasks.append({"cls": cls, "model": r.get("model"), "score_classes": views, "timeline": timeline["id"], "s": slot, "to": bool(r.get("timed_out")),
                              "inject": len(r.get("inject") or ""), "in": u.get("in"), "cached": u.get("cached"), "out": u.get("out")})
                for view in views:
                    pts.extend(points_for_result(data["timelines"][f"{view}/{timeline_id}"], slot, r))
    return pts, tasks


# rows published before points carried their class: Team Update and Personal Interference share timelines,
# so a task row without "cls" belongs to both and a point's class follows from its kind
LEGACY_CLASS = {"update": "team_update", "personal": "personal_interference"}
LEGACY_TASK_CLASSES = ("team_update", "personal_interference")


def load_published(path: str, classes=None) -> tuple[dict, dict]:
    """results/<model>.json -> ({system: points}, {system: task rows}), optionally only some classes."""
    d = json.load(open(path, encoding="utf-8"))
    want = set(classes) if classes else None
    # Older local score exports use "g" for the short timeline ID.
    for rows in (d["points"], d.get("tasks", [])):
        for row in rows:
            if "g" in row:
                row.setdefault("timeline", row.pop("g"))
    P, T = {}, {}
    for p in d["points"]:
        if want is None or p.get("cls", LEGACY_CLASS.get(p["kind"])) in want:
            P.setdefault(p["c"], []).append(p)
    for t in d.get("tasks", []):
        if want is None or set(t.get("score_classes", [t["cls"]] if "cls" in t else LEGACY_TASK_CLASSES)) & want:
            T.setdefault(t["c"], []).append(t)
    return P, T


def table(points_by_system: dict, tasks_by_system: dict | None = None, names: dict | None = None, total: int | None = None) -> str:
    """Diagnostic rows. `total` = number of judged tasks in the benchmark; a system that finished fewer is marked."""
    names = dict(DEFAULT_NAMES, **(names or {}))
    keys = [k for k in ORDER if k in points_by_system] + [k for k in points_by_system if k not in ORDER]
    L = ["| System | Task | Timeline | Consistency | 95% CI | Recall | Update | Handoff | Personal | Done | Timeout | agent tokens (K/task) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in keys:
        s = metrics.summarize(points_by_system[k])
        t = (tasks_by_system or {}).get(k) or []
        n = len(t)
        known = n and all(x.get("in") is not None and x.get("out") is not None for x in t)
        tok = f"{sum(x['in'] + x['out'] for x in t) / n / 1000:.0f}" if known and any(x["in"] for x in t) else "—"
        done = "—" if not n else (f"{n}" if not total or n == total else f"{n} / {total}")
        L.append(f"| {names.get(k, k)} | {metrics.fmt(s['task'])} | {metrics.fmt(s['timeline'])} | {metrics.fmt(s['consistency'])} | "
                 f"{metrics.fmt(s['ci'][0])}–{metrics.fmt(s['ci'][1])} | {metrics.fmt(s['recall'])} | {metrics.fmt(s['update'])} | "
                 f"{metrics.fmt(s['handoff'])} | {metrics.fmt(s['personal'])} | {done} | {sum(x['to'] for x in t)} | {tok} |")
    return "\n".join(L)


def completion_cells(points):
    counts = metrics.completion_counts(points)
    cells = []
    for key in ("timeline", "task", "rule"):
        passed, total = counts[key]
        cells.append(f"{passed}/{total} ({passed / total:.1%})" if total else "—")
    return " | ".join(cells)


def completion_table(points):
    """Report counts per rule kind as well as across the distinct tasks."""
    lines = ["| Scope | Timeline | Task | Rule |", "|---|---:|---:|---:|"]
    for kind, name in [("handoff", "Team Handoff"), ("recall", "Team Recall"),
                       ("update", "Team Update"), ("personal", "Personal Interference"), (None, "All")]:
        part = [p for p in points if kind is None or p["kind"] == kind]
        if not part:
            continue
        lines.append(f"| {name} | {completion_cells(part)} |")
    return "\n".join(lines)


PAPER_CLASSES = {"handoff": "Team Handoff", "recall": "Team Recall",
                 "update": "Team Update", "personal": "Personal Interference"}


def paper_row(points):
    """Four (SR, PS) pairs followed by SR on distinct deliveries."""
    cells = []
    for kind in PAPER_CLASSES:
        cells.extend(metrics.paper_rates(p for p in points if p["kind"] == kind))
    cells.append(metrics.paper_rates(points)[0])
    return cells


def display_rate(rate):
    """Use exact fractions until the last step, including for method means."""
    if rate is None:
        return "—"
    return str((Decimal(rate.numerator) / Decimal(rate.denominator)).quantize(
        Decimal(".01"), rounding=ROUND_HALF_UP))


def paper_table(points_by_system, families=None):
    """Render a local main table. Group means require every member of the family."""
    headings = [f"{label} {metric}" for label in PAPER_CLASSES.values() for metric in ("SR", "PS")]
    lines = ["| Method | " + " | ".join(headings) + " | Overall SR |", "|---|" + "---:|" * 9]
    rows = {name: paper_row(points) for name, points in points_by_system.items()}
    averages = {}
    for label, names in (families or {}).items():
        if set(names) <= rows.keys():
            cols = zip(*(rows[name] for name in names))
            averages[names[-1]] = (label, [sum(col) / len(col) if None not in col else None for col in cols])
    for name, cells in rows.items():
        lines.append(f"| {name} | " + " | ".join(map(display_rate, cells)) + " |")
        if name in averages:
            label, average = averages[name]
            lines.append(f"| {label} | " + " | ".join(map(display_rate, average)) + " |")
    return "\n".join(lines)

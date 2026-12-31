"""Completion rates and diagnostics for local benchmark runs.

A scheduled check (timeline, slot, entry) may or may not apply to the delivery.
A task passes with at least one applicable check and no incorrect applicable
check. Every scheduled task in the supplied points contributes once. Filtering
by kind before aggregation gives the four overlapping views.
"""

from __future__ import annotations

import random
from fractions import Fraction
from collections import defaultdict


def scored(points):
    return [p for p in points if p["sc"]]


def kind_rate(points, kind=None):
    P = [p for p in scored(points) if kind is None or p["kind"] == kind]
    return sum(p["ok"] for p in P) / len(P) if P else None


KINDS = ("recall", "update", "handoff", "personal")


def consistency(points):
    """Mean accuracy over the classes that have scored points (None when there are none)."""
    rs = [r for r in (kind_rate(points, k) for k in KINDS) if r is not None]
    return sum(rs) / len(rs) if rs else None


def _by_timeline(points):
    by = defaultdict(lambda: defaultdict(list))
    for p in scored(points):
        by[p["timeline"]][p["s"]].append(p["ok"])
    return by


def completion_counts(points):
    """Return numerator and denominator pairs for timelines, tasks and rules."""
    tasks = {}
    correct = applicable = 0
    for p in points:
        key = p["timeline"], p["s"]
        passed, count = tasks.get(key, (True, 0))
        if p["sc"]:
            count += 1
            passed = passed and bool(p["ok"])
            applicable += 1
            correct += int(p["ok"])
        tasks[key] = passed, count
    timelines = defaultdict(list)
    for (timeline, _), (passed, count) in tasks.items():
        timelines[timeline].append(passed and count > 0)
    return {
        "timeline": (sum(all(flags) for flags in timelines.values()), len(timelines)),
        "task": (sum(sum(flags) for flags in timelines.values()), len(tasks)),
        "rule": (correct, applicable),
    }


def _rate(counts):
    passed, total = counts
    return passed / total if total else None


def task_completion(points):
    """Fraction of the represented tasks that pass, weighting every task equally."""
    return _rate(completion_counts(points)["task"])


def timeline_completion(points):
    """Fraction of represented timelines on which all represented tasks pass."""
    return _rate(completion_counts(points)["timeline"])


def partial(points):
    """sPS：每个判分点算部分分，用于诊断，不进主表。"""
    by = _by_timeline(points)
    return sum(sum(sum(v) / len(v) for v in ts.values()) / len(ts) for ts in by.values()) / len(by) if by else None


def bootstrap_ci(points, n=1000, seed=1, alpha=0.05):
    """Timeline-level bootstrap 95% interval (consistency)."""
    timeline_ids = sorted({p["timeline"] for p in points})
    by = {timeline: [p for p in points if p["timeline"] == timeline] for timeline in timeline_ids}
    rnd = random.Random(seed)
    xs = []
    for _ in range(n):
        v = consistency([p for timeline in (rnd.choice(timeline_ids) for _ in timeline_ids) for p in by[timeline]])
        if v is not None:
            xs.append(v)
    xs.sort()
    return (xs[int(alpha / 2 * len(xs))], xs[int((1 - alpha / 2) * len(xs))]) if xs else (None, None)


def summarize(points):
    lo, hi = bootstrap_ci(points)
    return {"sr": task_completion(points), "ps": progress_score(points),
            "consistency": consistency(points), "ci": (lo, hi),
            **{k: kind_rate(points, k) for k in KINDS},
            "task": task_completion(points), "timeline": timeline_completion(points), "partial": partial(points),
            "points": sum(p["sc"] for p in points), "timelines": len({p["timeline"] for p in points})}



def fmt(x):
    return "—" if x is None else f"{100 * x:.0f}%"


def task_scores(points):
    """Return (success, progress) for every scheduled (timeline, task).

    Filter points by check type *before* this reduction for class scores.
    A scheduled task with no applicable checks contributes zero to both means.
    """
    counts = defaultdict(lambda: [0, 0])
    for p in points:
        row = counts[p["timeline"], p["s"]]
        if p["sc"]:
            row[0] += int(p["ok"])
            row[1] += 1
    return {key: (int(n > 0 and correct == n), Fraction(correct, max(1, n)))
            for key, (correct, n) in counts.items()}


def paper_rates(points):
    """Exact SR and task-macro PS. An empty selection has no defined score."""
    tasks = task_scores(points)
    if not tasks:
        return None, None
    passed, progress = zip(*tasks.values())
    return Fraction(sum(passed), len(tasks)), sum(progress) / len(tasks)


def progress_score(points):
    ps = paper_rates(points)[1]
    return float(ps) if ps is not None else None

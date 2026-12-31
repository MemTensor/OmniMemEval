"""`python -m teamstatebench check`：不需要 docker 的全部自检。

1. 数据包完整：按类核对时间线数、判分题数、判分点数，每个判分点都有答案
2. 写入协议没有被改动：每条时间线的全部写入消息与 data/protocol_digest.json 里的摘要一致
   （摘要按公开的冻结会话、消息截断和分批规则计算）
3. 判分脚本的自带用例
4. 用合成判分点验证指标聚合和零触发处理
5. 内置的 BM25 走一遍插件接口
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

from . import data as D
from . import metrics, protocol, systems


def main(data_root: str, results_root: str | None = None) -> int:
    """Check the pack offline. The optional second argument is kept for older callers."""
    bad = 0

    def report(name, problems):
        nonlocal bad
        bad += len(problems)
        print(("ok  " if not problems else "BAD ") + name)
        for p in problems[:10]:
            print("     " + p)

    d = D.load(data_root)
    # 1
    probs = D.check(d)
    want = {"team_recall": (12, 60, 180), "team_update": (12, 60, 120),
            "team_handoff": (12, 85, 173), "personal_interference": (12, 60, 148)}
    got = {}
    for cls, r in d["classes"].items():
        counts = got.setdefault(cls, [0, 0, 0])
        counts[0] += len(r["timelines"])
        counts[1] += len(r["tasks"])
        counts[2] += sum(len(e) for timeline in r["timelines"] for e in timeline["expected"].values())
    for cls, w in want.items():
        if cls in got and tuple(got[cls]) != w:
            probs.append(f"{cls}: expected {w[0]} timelines / {w[1]} tasks / {w[2]} points, got {got[cls][0]} / {got[cls][1]} / {got[cls][2]}")
        elif cls not in got:
            probs.append(f"{cls}: no data")
    release = json.loads(open(os.path.join(data_root, "timeline_ids.json"), encoding="utf-8").read())
    ids = {cls: sorted(t["id"] for t in r["timelines"]) for cls, r in d["classes"].items()}
    if ids != release:
        probs.append("Timeline IDs differ from the release manifest")
    plan = D.execution_timelines(d)
    n_timelines = len(plan)
    n_tasks = sum(len(t["tests"]) for t in plan)
    if (n_timelines, n_tasks) != (36, 205):
        probs.append("Expected 36 timelines and 205 distinct tasks")
    n_points = sum(v[2] for v in got.values())
    report("data pack: " + ", ".join(f"{c} {got[c][0]}/{got[c][1]}/{got[c][2]}" for c in D.CLASSES if c in got)
           + f" (timelines/tasks/points, distinct total {n_timelines}/{n_tasks}/{n_points})", probs)
    # 2
    digest = json.load(open(os.path.join(data_root, "protocol_digest.json")))
    probs = []
    if set(digest) != {t["id"] for t in plan}:
        probs.append("Protocol digest membership differs from the timeline manifest")
    for timeline_key, row in d["sessions"].items():
        short_id = timeline_key.rsplit("/", 1)[-1]
        h = hashlib.sha256()
        n_writes = n_chars = 0
        for s in row["slots"]:
            for sid, batch in protocol.write_units(f"{short_id}-{s['slot']}", D.slot_messages(s)):
                n_writes += 1
                n_chars += sum(len(c) for _, c in batch)
                h.update(json.dumps([sid, s["date"], batch], ensure_ascii=False).encode())
                if any(len(c) > protocol.USER_MAX + 400 for _r, c in batch[:-1]):
                    probs.append(f"{short_id}: a message longer than the per-message limit")
        if (h.hexdigest(), n_writes, n_chars) != (digest[short_id]["sha256"], digest[short_id]["writes"], digest[short_id]["chars"]):
            probs.append(f"{short_id}: write messages differ from the reference digest")
    report(f"write protocol: {sum(v['writes'] for v in digest.values())} writes, {sum(v['chars'] for v in digest.values())} characters", probs)
    # 3
    probs = []
    args = ["-m", "teamstatebench.checkers.entries"]
    r = subprocess.run([sys.executable] + args, capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)))
    last = (r.stdout.strip().splitlines() or ["?"])[-1]
    if r.returncode or not last.replace("，", " ").rstrip().endswith("bad 0"):
        probs.append(" ".join(args) + ": " + last[:200])
    report("checkers: built-in cases", probs)
    # 4. Synthetic points exercise different denominators without a model run.
    probs = []
    points = [
        dict(timeline="a", s="one", kind="recall", sc=True, ok=True),
        dict(timeline="a", s="one", kind="update", sc=True, ok=False),
        dict(timeline="a", s="two", kind="recall", sc=True, ok=True),
        dict(timeline="b", s="one", kind="update", sc=True, ok=True),
        dict(timeline="b", s="one", kind="personal", sc=True, ok=True),
        dict(timeline="b", s="two", kind="handoff", sc=False, ok=False),
    ]
    for fn, expected, no_checks in ((metrics.consistency, (1 + 1 / 2 + 1) / 3, None),
                                    (metrics.task_completion, 2 / 4, 0),
                                    (metrics.timeline_completion, 0, 0)):
        if fn(points) != expected or fn(points[-1:]) != no_checks or fn([]) is not None:
            probs.append(f"{fn.__name__}: unexpected aggregation or empty denominator")
    report("metrics: synthetic points and tasks without applicable checks", probs)
    # 5
    probs = []
    bm = systems.get("bm25")
    timeline = d["timelines"]["team_update/click-11"]
    row = d["sessions"][D.session_key(timeline)]
    for s in row["slots"]:
        for sid, batch in protocol.write_units(f"{timeline['id']}-{s['slot']}", D.slot_messages(s)):
            bm.write(timeline["key"], sid, s["date"], [{"role": r, "content": c} for r, c in batch])
    task = next(t for t in d["tasks"] if t["id"] == f"{D.session_key(timeline)}/T3")
    text = bm.query(timeline["key"], protocol.query_text(task["task_prompt"]))
    msg = protocol.task_message("repo", "click", "Blake", task["task_prompt"], text)
    if not text or "<team_memory>" not in msg or not msg.rstrip().endswith("conventions for this repository.)"):
        probs.append("BM25 round trip produced no usable task message")
    core_steps = [op for op, slot in D.steps(timeline) if "background_id" not in timeline["slots"][slot]]
    if core_steps != ["write", "write", "test", "write", "test", "write", "write", "test", "write", "test"]:
        probs.append("repo step order changed")
    if os.path.isfile(os.path.join(data_root, "intervening", "manifest.json")):
        for timeline in d["timelines"].values():
            timeline_key = timeline["key"]
            extra = {s for s in timeline["order"] if "background_id" in timeline["slots"][s]}
            after_background = [s for prev, s in zip(timeline["order"], timeline["order"][1:])
                                if s in timeline["tests"] and prev in extra]
            original = [s for s in timeline["order"] if s not in extra]
            after_frozen = [s for prev, s in zip(original, original[1:])
                            if s in timeline["tests"] and prev not in timeline["tests"]]
            if not extra or extra.intersection(timeline["tests"]) or after_background != after_frozen:
                probs.append(f"{timeline_key}: unexpected intervening session boundary")
    report("plugin interface: BM25 write / query / task message", probs)
    print("\nall checks passed" if not bad else f"\n{bad} problem(s)")
    return 1 if bad else 0

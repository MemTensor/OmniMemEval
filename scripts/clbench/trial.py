"""Real Codex and Claude Code, one session per question, with the frozen CL-Bench task."""
# ruff: noqa: E402  -- lock the round before importing the benchmark and model libraries.

import fcntl
import json
import os
import signal
import sys
import tempfile
import time
import traceback
from pathlib import Path

from settings import ROOT, VENDOR, config_for, read, rows, save

os.umask(0o077)
if not __debug__:
    raise RuntimeError("Do not use python -O")
if __name__ != "__main__":
    raise RuntimeError("Use bench.py run")


def interrupt(*args):
    raise KeyboardInterrupt


signal.signal(signal.SIGTERM, interrupt)
batch, k, m, a, si = sys.argv[1:]
assert k in ("codex", "claude") and (
    a in ("none", "full") or (k, a) == ("claude", "native")
)
i = int(si)
p = Path(batch).resolve() / f"{k}-{m}-{a}-r{i}"
p.mkdir(parents=True, exist_ok=True)
lock = (p / "round.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX)
if (p / "metrics.json").exists():
    sys.exit(0)
os.chdir(VENDOR)
from src.interface import Response
from src.systems.utils.structured_output import schema_to_prompt_instruction
from src.tasks.database_exploration.task import DatabaseAction, DatabaseExploration

import evaluate as ev
import harness
import native
from guard import dsml
from harness import log
from memory import PM

NATIVE = a == "native"


def check():
    cfg = config_for(k, m, a, i)
    if (p / "config.json").exists():
        assert read(p / "config.json") == cfg, "configuration changed"
    else:
        save(p / "config.json", cfg)
    assert not (p / "space.json").exists() or a == "full"


send = harness.Harness.ask


def ask(h, text, j, n, repair=False):
    for delay in (10, 25, 60, None):
        try:
            result = send(h, text)
            log(
                p / "turns.jsonl",
                dict(
                    j=j,
                    step=n,
                    session=h.sid,
                    action=h.action,
                    prompt=text,
                    reply=result,
                    repair=repair,
                ),
            )
            return result
        except RuntimeError as e:
            if h.wrong or not delay or "no usable reply" not in str(e):
                raise
            log(
                p / "network-retries.jsonl",
                dict(j=j, step=n, action=h.action, delay=delay),
            )
            time.sleep(delay)


def replay(task, q, t):
    assert t["qid"] == q.instance_id and t["prompt"] == q.prompt
    saved = t["action"]["action"] == "QUERY" and not t["done"]
    if saved:
        assert t["observation"].startswith("Query result (")
        task._execute_sql = lambda sql: t["observation"].split("\n\n", 1)[1]
    try:
        r = task.step(Response(action=DatabaseAction(**t["action"])))
    finally:
        if saved:
            del task._execute_sql
    assert (
        r.observation.content == t["observation"]
        and r.observation.instance_complete == t["done"]
    )
    if t["done"]:
        assert (
            r.instance_outcome.success == t["correct"]
            and t["points"] == 15 - r.instance_outcome.raw_metric_value
        )
    return r.next_query


def main():
    check()
    tmp = p / "tmp"
    tmp.mkdir(exist_ok=True)
    tempfile.tempdir = str(tmp)
    task = DatabaseExploration(schedule="default", run_index=i)
    try:
        q = task.reset()
        assert len(task.instances) == 40 and task.max_queries_per_question == 15
        order = [str(x["question_id"]) for x in task.instances]
        if i < 5:
            ref = read(ROOT / "reference/order.json")[str(i)]
            assert order == [x["qid"] for x in ref]
        mem = PM(p, a) if a == "full" else None
        if mem:
            mem.kind = k
        traces = rows(p / "actions.jsonl")
        n = sum(x["done"] for x in traces)
        if traces:
            log(p / "resumes.jsonl", dict(complete=n, steps=len(traces)))
            if not traces[-1]["done"]:
                # Only the unforfeited, ungraded question may need a fresh CLI on restart.
                partial = [x for x in traces if x["j"] > n]
                assert not any(x["done"] for x in partial)
                save(p / f"partial-{time.time_ns()}.json", partial)
                traces = [x for x in traces if x["j"] <= n]
                t = p / "actions.tmp"
                t.write_text(
                    "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in traces)
                )
                t.replace(p / "actions.jsonl")
            for t in traces:
                q = replay(task, q, t)
            if mem and n:
                mem.commit(traces)
        if n < 40:
            with harness.Harness(p, k, m, native=NATIVE) as h:
                h.manual_hint = a == "native"
                log(p / "containers.jsonl", dict(name=h.name, start=n + 1))
                for j in range(n + 1, 41):
                    assert q.instance_index == j - 1 and q.instance_id == order[j - 1]
                    if i < 5:
                        assert (
                            __import__("hashlib").sha256(q.prompt.encode()).hexdigest()
                            == ref[j - 1]["prompt_sha256"]
                        )
                    assert task._drift_applied == (j > 20)
                    h.reset(j)
                    assert not h.sid
                    prefix = mem.prefix(q, j) if mem else ""
                    if NATIVE:
                        native.restore(h, j)
                        prefix = native.previous(
                            traces[-1]["observation"] if j > 1 else ""
                        )
                    if j == 1:
                        assert not prefix
                    if mem:
                        rec = rows(p / "recall.jsonl")[-1]
                        assert rec["j"] == j and all(
                            x.get("space_id", mem.s) == mem.s
                            for li in rec["pm"].values()
                            for x in li or []
                        )
                        assert all(
                            x["conversation_id"].startswith(mem.s + "-q")
                            for x in rec["pm"]["messages"] or []
                        )
                        assert (
                            "experiences" in rows(p / "search.jsonl")[-1]["hits"]
                        ) == (a == "full")
                    feedback = ""
                    for step in range(1, 17):
                        pre = (
                            prefix
                            if step == 1
                            else "FEEDBACK: " + feedback.strip() + "\n\n"
                        )
                        prompt = (
                            pre
                            + q.prompt
                            + ("\n\n" + native.prompt if a == "native" else "")
                            + schema_to_prompt_instruction(DatabaseAction)
                        )
                        reply = ask(h, prompt, j, step)
                        try:
                            act = ev.action_from(reply)
                        except ValueError:
                            log(
                                p / "repairs.jsonl", dict(j=j, step=step, invalid=reply)
                            )
                            corrected = ask(
                                h,
                                "Return exactly one QUERY or ANSWER. "
                                + schema_to_prompt_instruction(DatabaseAction),
                                j,
                                step,
                                True,
                            )
                            try:
                                act = ev.action_from(corrected)
                            except ValueError:
                                obj = dsml(corrected)
                                if not obj:
                                    raise
                                log(
                                    p / "dsml.jsonl",
                                    dict(j=j, step=step, session=h.sid, normalized=obj),
                                )
                                act = DatabaseAction(**obj)
                        r = task.step(Response(action=act))
                        feedback = r.observation.content
                        t = dict(
                            j=j,
                            step=step,
                            qid=q.instance_id,
                            prompt=q.prompt,
                            session=h.sid,
                            action=act.model_dump(),
                            observation=feedback,
                            done=r.observation.instance_complete,
                        )
                        if t["done"]:
                            o = r.instance_outcome
                            t.update(
                                correct=o.success,
                                queries=o.metadata["num_queries"],
                                points=int(15 - o.raw_metric_value),
                            )
                        if t["done"] and NATIVE:
                            native.snapshot(h, j)
                        log(p / "actions.jsonl", t)
                        traces.append(t)
                        q = r.next_query
                        if t["done"]:
                            break
                    assert t["done"] and r.done == (j == 40)
                    if mem:
                        mem.commit(traces)
                    print(
                        time.strftime("%F %T"),
                        p.name,
                        j,
                        t["qid"],
                        t["points"],
                        flush=True,
                    )
                    if j == int(os.getenv("CL_STOP_AFTER", "40")) and j < 40:
                        return
        result = task.evaluate()
        final = [x for x in traces if x["done"]]
        assert (
            len(final) == 40
            and len({x["session"] for x in final}) == 40
            and (not mem or len(rows(p / "memory.jsonl")) == 40)
        )
        assert (
            abs(result.metrics["score"] - sum(x["points"] for x in final) / 600) < 1e-9
        )
        save(p / "metrics.json", result.metrics)
    finally:
        task.evaluate()


try:
    main()
except Exception as e:
    log(
        p / "errors.jsonl",
        dict(
            error=type(e).__name__,
            detail=str(e)[:200],
            where=[
                v.name + "@" + str(v.lineno)
                for v in traceback.extract_tb(e.__traceback__)
            ],
        ),
    )
    raise

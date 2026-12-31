"""Native project-memory transport. One space per independent 40-question run."""

import json
import time
from pathlib import Path

from evaluate import Memory, log, question_text
from icl_formatting import as_tools, validate
from transport import call

D = Path(__file__).resolve().parent
marker = "Project memory from previous questions (historical, verify against the live database):\n"
fields = ("decisions", "experiences", "timelines", "episodes", "messages", "topics")


def rows(p):
    return (
        [json.loads(x) for x in p.read_text().splitlines() if x] if p.exists() else []
    )


class PM(Memory):
    prepare = staticmethod(as_tools)

    def __init__(self, out, arm):
        self.arm = arm
        self.out = out
        self.kind = "claude"
        cfg = json.loads((D / "state/product/service.json").read_text())
        assert (
            cfg["commit"] == (D / "revision.txt").read_text().strip()
            and cfg["embedding"] == "bge-m3"
            and cfg["dim"] == 1024
        )
        if (out / "space.json").exists():
            self.s = json.loads((out / "space.json").read_text())["space_id"]
        else:
            assert not (out / "state.json").exists()
            super().__init__(out, self.kind)

    def request(self, path, **kw):
        if path == "add":
            n = validate(kw["messages"])
            assert kw["allow_memory_view"] == ["project"]
            log(
                self.out / "tool-input.jsonl",
                dict(conversation=kw["session_id"], calls=n, messages=kw["messages"]),
            )
        if path == "scheduler/status":
            acc = rows(self.out / "accepted.jsonl")[-1]
            assert acc["task"] == kw["task_id"]
            for ix in range(121):
                reply = call(path, **kw)
                if reply["status"] == "completed":
                    return reply
                if reply["status"] == "failed":
                    raise RuntimeError(
                        "MemOS task failed "
                        + acc["task"]
                        + " (see state/product/.memos/logs)"
                    )
                if ix in (5, 20, 50, 110):
                    more = call(
                        "flush_project_memory",
                        space_id=self.s,
                        conversation_id=acc["conversation"],
                        wait_seconds=90,
                    )
                    log(
                        self.out / "formation-retries.jsonl",
                        dict(
                            index=acc["index"],
                            attempt=ix,
                            status=reply["status"],
                            flush=more,
                        ),
                    )
                time.sleep(1)
            raise TimeoutError("waiting for topic formation")
        if path == "flush_project_memory":
            # The new native flush triggers topic formation on every invocation, even when a
            # previous unrelated topic is still staged. Poll the non-mutating scheduler instead.
            acc = rows(self.out / "accepted.jsonl")[-1]
            assert acc["conversation"] == kw["conversation_id"]
            start = time.time()
            # Close the current episode once. The native idle boundary otherwise lasts 15 minutes.
            initial = call(path, **kw)
            if not initial["pending_episode_ids"]:
                log(
                    self.out / "poll.jsonl",
                    dict(index=acc["index"], seconds=time.time() - start, flushes=1),
                )
                return initial
            while time.time() - start < 1200:
                status = call("scheduler/status", task_id=acc["task"])
                if status["status"] == "failed":
                    raise RuntimeError("failed memory write")
                if status["status"] == "completed" or status["memory_views"][
                    "project"
                ].get("metrics", {}).get("completed_at"):
                    break
                time.sleep(1)
            else:
                raise TimeoutError("waiting for scheduler")
            log(
                self.out / "poll.jsonl",
                dict(
                    index=acc["index"],
                    seconds=time.time() - start,
                    flushes=2,
                    initial=initial,
                ),
            )
            return call(path, **kw)
        if path != "search":
            return call(path, **kw)
        assert kw["include_memory_view"] == ["project"] and kw["space_ids"] == [self.s]
        j = len(rows(self.out / "memory.jsonl")) + 1
        for attempt in range(6):
            with (D / "state/product/provider-usage.jsonl").open("rb") as f:
                f.seek(0, 2)
                pm = call(path, **kw)["project_mem"]
                if j == 1 or any(
                    x.get("space_id") == self.s
                    and x.get("route") == "/product/search"
                    and x["emb"]
                    and x["response_model"] == x["model"] == "bge-m3"
                    for x in (json.loads(line) for line in f if line.endswith(b"\n"))
                ):
                    break
                log(self.out / "search-retries.jsonl", dict(j=j, attempt=attempt))
                time.sleep(3)
        else:
            raise RuntimeError("missing query embedding")
        assert set(pm) == set(fields)
        if j == 1:
            assert not any(pm.values())
        log(self.out / "recall.jsonl", dict(j=j, query=kw["query"], pm=pm))

        return {"project_mem": pm}

    def prefix(self, q, j):
        previous = rows(self.out / "search.jsonl")
        assert len(rows(self.out / "memory.jsonl")) == j - 1
        if len(previous) == j:
            assert previous[-1]["query"] == question_text(q.prompt)
            block = previous[-1]["inject"]
        else:
            assert len(previous) == j - 1
            block = self.search(q, j)
        return marker + block + "\n\n" if block else ""

    def commit(self, traces):
        j = traces[-1]["j"]
        assert traces[-1]["done"]
        accepted = rows(self.out / "accepted.jsonl")
        receipts = rows(self.out / "memory.jsonl")
        assert len(receipts) <= len(accepted) <= j and len(receipts) >= j - 1
        if len(accepted) < j:
            assert len(rows(self.out / "tool-input.jsonl")) == len(accepted), (
                "ambiguous add; inspect before retry"
            )
            turn = [t for t in traces if t["j"] == j]
            msg = [("user", question_text(turn[0]["prompt"]))]
            for t in turn:
                a = t["action"]
                ans = t["observation"]
                msg.extend(
                    [
                        (
                            "assistant",
                            a["action"].strip().upper() + ": " + a["content"],
                        ),
                        (
                            "user",
                            ans
                            if len(ans) <= 5000
                            else ans[:5000] + "\n[truncated in memory]",
                        ),
                    ]
                )
            self.add(j, msg)
        elif len(receipts) < j:
            a = accepted[-1]
            assert a["index"] == j
            for _ in range(20):
                flush = self.request(
                    "flush_project_memory",
                    space_id=self.s,
                    conversation_id=a["conversation"],
                    wait_seconds=90,
                )
                if not flush["pending_episode_ids"]:
                    break
            else:
                raise TimeoutError("pending")
            st = self.request("scheduler/status", task_id=a["task"])
            assert st["status"] == "completed"
            log(
                self.out / "memory.jsonl",
                dict(
                    **{k: a[k] for k in ("index", "task", "conversation")},
                    seconds=time.time() - a["ts"],
                    status=st,
                    flush=flush,
                ),
            )
        r = rows(self.out / "memory.jsonl")[-1]
        assert (
            r["index"] == j
            and r["status"]["status"] == "completed"
            and not r["flush"]["pending_episode_ids"]
        )
        (ep,) = r["status"]["memory_views"]["project"]["metrics"]["episodes"]
        assert ep["turns"] == 1 and ep["space_id"] == self.s

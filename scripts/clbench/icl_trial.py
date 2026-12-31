"""Official ICLSystem and run_task. Both arms reset the conversation between questions."""

# ruff: noqa: E402
import os
import sys
import time
import hashlib
import json
import fcntl
import logging
import traceback
import dataclasses
import tempfile
from pathlib import Path
from settings import (
    ROOT as D,
    VENDOR,
    BASE,
    KEY,
    models,
    BENCH as rev,
    config_for,
    path_for,
)

os.umask(0o077)
os.chdir(VENDOR)
from openai import OpenAI
from src.systems.icl import ICLSystem
from src.tasks.database_exploration.task import DatabaseExploration, DatabaseAction
from src.runtime.runner import run_task
from src.interface import Response
import litellm
import httpx

litellm.suppress_debug_info = True
logging.disable(logging.CRITICAL)
allow = {
    "ds": ["deepseek-v4.1-flash-1017", "deepseek-v4-1-flash-261017"],
    "luna": ["gpt-6-luna", "gpt-6-luna-2026-09-22"],
}
batch, k, label, arm, si = sys.argv[1:]
i = int(si)
assert k == "icl" and i in range(5)
base = BASE[label]
assert arm in ("none", "full")
reset = True
from memory import PM

revision = (D / "revision.txt").read_text().strip()
name = models[label]
out = path_for(Path(batch).resolve(), k, label, arm, i)
out.mkdir(exist_ok=True)
(out / "tmp").mkdir(exist_ok=True)
tempfile.tempdir = str(out / "tmp")
lock = (out / "round.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def save(f, x):
    t = out / (f + ".tmp")
    t.write_text(json.dumps(x, ensure_ascii=False))
    t.replace(out / f)


def log(f, **x):
    with (out / (f + ".jsonl")).open("a") as fp:
        print(
            json.dumps(dict(ts=time.time(), **x), ensure_ascii=False),
            file=fp,
            flush=True,
        )


def load(f):
    return json.loads((out / f).read_text())


def h(t):
    return hashlib.sha256(t.encode()).hexdigest()


if (out / "metrics.json").exists():
    sys.exit(0)


def redact(t):
    for v in KEY.values():
        if v:
            t = t.replace(v, "[hidden]")
    return t[:260]


key = KEY[label]
client = httpx.Client(trust_env=False)
client.timeout = httpx.Timeout(240, connect=14)
api = OpenAI(api_key=key, base_url=base, http_client=client, max_retries=0, timeout=240)
orig = litellm.completion


class WireError(Exception):
    pass


def complete(**kwargs):
    global last
    assert kwargs["model"] == "openai/" + name
    last = None
    meta = dict(
        req=system.interaction_count,
        j=system.q.instance_index + 1,
        nmsg=len(kwargs["messages"]),
        prompt_hash=h(json.dumps(kwargs["messages"], ensure_ascii=False)),
        schema=("response_format" in kwargs),
    )
    start = time.time()
    try:
        res = orig(
            **kwargs, client=api, api_key=key, api_base=base, timeout=240, num_retries=0
        )
    except Exception as e:
        log(
            "wire",
            **meta,
            duration=time.time() - start,
            status=getattr(e, "status_code", None),
            error=type(e).__name__,
            detail=redact(str(e)),
        )
        raise
    u = res.usage
    last = dict(
        **meta,
        duration=time.time() - start,
        status=200,
        model=res.model,
        n_in=u.prompt_tokens,
        n_out=u.completion_tokens,
        cached=getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0)
        or 0,
        finish=res.choices[0].finish_reason,
        content=res.choices[0].message.content,
    )
    log("wire", **last)
    if res.model not in allow[label] or not u.prompt_tokens:
        raise WireError("unexpected model id or usage")
    return res


litellm.completion = complete


class LoggedICL(ICLSystem):
    def respond(self, query):
        self.q = query
        first = not traces or traces[-1]["done"]
        if first and reset:
            assert not self.messages and not self.interaction_count
        if first and not reset and traces:
            assert self.messages
        self.prefix = (
            mem.prefix(query, query.instance_index + 1) if first and mem else ""
        )
        self.r = super().respond(
            dataclasses.replace(query, prompt=self.prefix + query.prompt)
            if self.prefix
            else query
        )
        return self.r

    def observe(self, observation, next_query=None):
        super().observe(observation, next_query)
        j = self.q.instance_index + 1
        r = self.r
        done = observation.instance_complete
        row = dict(
            idx=len(traces) + 1,
            req=self.interaction_count,
            prefix=self.prefix,
            j=j,
            qid=self.q.instance_id,
            prompt=self.q.prompt,
            action=r.action.model_dump(),
            observation=observation.content,
            done=done,
            wire=last,
            context_tokens=r.metadata["context_tokens"],
            truncated=self.truncation_count,
            kept=len(self.messages),
            ts=time.time(),
        )
        if done:
            o = task.get_instance_outcomes()[-1]
            assert o.instance_id == self.q.instance_id and o.instance_index == j - 1
            row.update(
                correct=o.success,
                queries=o.metadata["num_queries"],
                points=int(15 - o.raw_metric_value),
            )
        traces.append(row)
        # An atomic checkpoint includes official history and token counters. No prompts resampled on resume.
        save(
            "state.json",
            dict(
                messages=self.messages,
                token_budget=vars(self._token_budget),
                traces=traces,
            ),
        )
        if done and mem:
            mem.commit(traces)
        if done:
            print(
                time.strftime("%T"),
                j,
                row["points"],
                self.interaction_count,
                self.truncation_count,
                flush=True,
            )
        if done and j < 40 and j == int(os.getenv("CL_STOP_AFTER", "40")):
            raise SystemExit(0)


def main():
    global system, task, traces, mem
    system = LoggedICL(model="openai/" + name, provider_mode="litellm_chat")
    assert system._provider_client.state.provider == "litellm"
    task = DatabaseExploration(schedule="default", run_index=i)
    q = task.reset()
    assert len(task.instances) == 40 and task.max_queries_per_question == 15
    ref = json.loads((D / "reference/order.json").read_text())[str(i)]
    assert [str(x["question_id"]) for x in task.instances] == [x["qid"] for x in ref]
    mem = PM(out, arm) if arm == "full" else None
    if mem:
        mem.kind = "icl"
    cfg = dict(
        arm=arm,
        memos=revision if mem else None,
        embedding="bge-m3" if mem else None,
        model=name,
        provider_mode=system.provider_mode,
        context=system.max_tokens,
        reserve=system.reserve_tokens,
        benchmark=rev,
        seed=task.seed,
        run_index=i,
        system="icl",
        reset_between_instances=reset,
        schedule="default",
        version=litellm.__name__,
    )
    cfg.update(client_hashes=config_for(k, label, arm, i)["client_hashes"])
    if (out / "config.json").is_file():
        assert load("config.json") == cfg
    else:
        save("config.json", cfg)
    system.reset()
    traces = []
    if (out / "state.json").is_file():
        state = load("state.json")
        traces = state["traces"]
        for row in traces:
            assert q.instance_id == row["qid"] and q.prompt == row["prompt"]
            # Rebuild the official task counters with the original read-only SQL observations.
            # A timed-out historical query must not acquire a different answer on resume.
            recorded = (
                row["action"]["action"].strip().upper() == "QUERY" and not row["done"]
            )
            if recorded:
                assert (
                    row["observation"].startswith("Query result (")
                    and "\n\n" in row["observation"]
                )
                task._execute_sql = lambda sql: row["observation"].split("\n\n", 1)[1]
            try:
                step = task.step(Response(action=DatabaseAction(**row["action"])))
            finally:
                if recorded:
                    del task._execute_sql
            assert (
                step.observation.content == row["observation"]
                and step.observation.instance_complete == row["done"]
            )
            q = step.next_query
        system.messages = state["messages"]
        system.interaction_count = traces[-1]["req"]
        system.truncation_count = traces[-1]["truncated"]
        system.has_truncated_flag = bool(system.truncation_count)
        vars(system._token_budget).update(state["token_budget"])
        system._sync_provider_visible_count()
        if traces[-1]["done"]:
            if mem:
                mem.commit(traces)
            if reset:
                system.reset()
        log("resumes", steps=len(traces), complete=sum(t["done"] for t in traces))
    result = (
        run_task(
            task,
            system,
            initial_query=q,
            reset_system=False,
            reset_between_instances=reset,
            show_progress=False,
        )
        if q is not None
        else task.evaluate()
    )
    answers = [t for t in traces if t["done"]]
    assert len(answers) == 40 and len(result.instance_outcomes) == 40
    assert abs(result.metrics["score"] - sum(r["points"] for r in answers) / 600) < 1e-8
    save("metrics.json", result.metrics)
    print("complete", result.metrics["score"], flush=True)


try:
    main()
except Exception as e:
    log(
        "errors",
        error=type(e).__name__,
        reason=redact(str(e)),
        trace=[
            str(x.name) + "@" + str(x.lineno)
            for x in traceback.extract_tb(e.__traceback__)
        ],
    )
    print("error", type(e).__name__, redact(str(e))[:145], flush=True)
    sys.exit(1)
finally:
    if "task" in globals():
        task.evaluate()
    client.close()

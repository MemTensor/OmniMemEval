"""Run 40 sequential CL-Bench questions using the official task. No home or space sharing across conditions."""

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
import uuid

from deploy.transport import call, project
from harness import MODELS, ROOT, VERSIONS, Harness, log

BENCH = ROOT / "continual-learning-bench"
os.umask(0o077)
os.chdir(BENCH)
sys.path.insert(0, str(BENCH))
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
from src.interface import Response  # noqa: E402
from src.systems.utils.structured_output import schema_to_prompt_instruction  # noqa: E402
from src.tasks.database_exploration.task import DatabaseAction, DatabaseExploration  # noqa: E402


def commit(p):
    return subprocess.check_output(
        ["git", "-C", str(p), "rev-parse", "HEAD"], text=True
    ).strip()


def save(p, d):
    tmp = p.with_suffix(".writing")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2))
    tmp.replace(p)


def question_text(prompt):
    return prompt.split("You have access to a SQLite database")[0].strip()


class Memory:
    request = staticmethod(call)
    prepare = staticmethod(lambda rows: rows)

    def __init__(self, out, kind):
        self.out = out
        self.kind = kind
        self.s = self.request(
            "create_space",
            project_id=project,
            space_name=out.name + "-" + uuid.uuid4().hex[:8],
        )["space_id"]
        save(out / "space.json", dict(space_id=self.s, project_id=project))

    def search(self, q, index):
        query = question_text(q.prompt)
        t = time.time()
        result = self.request(
            "search",
            space_ids=[self.s],
            user_id="agent",
            include_memory_view=["project"],
            query=query,
            memory_limit_number=10,
        )["project_mem"]
        items = []
        for category in (
            "decisions",
            "experiences",
            "timelines",
            "episodes",
            "messages",
            "topics",
        ):
            for row in result.get(category) or []:
                if row.get("space_id") not in (None, self.s):
                    raise ValueError("wrong memory space")
                contents = (
                    row.get("content")
                    or row.get("summary")
                    or row.get("name")
                    or row.get("title")
                )
                if contents:
                    items.append(category + ": " + str(contents))
        block = "\n".join(items)[:12000]
        log(
            self.out / "search.jsonl",
            dict(
                seconds=time.time() - t,
                index=index,
                query=query,
                hits={k: len(v or []) for k, v in result.items()},
                inject=block,
            ),
        )
        return block

    def add(self, index, messages):
        cid = self.s + "-q" + str(index)
        t = time.time()
        start = datetime.datetime.now(datetime.timezone.utc)
        formatted = []
        for i, (role, text) in enumerate(messages):
            formatted.append(
                dict(
                    role=role,
                    content=text.replace("\x00", r"\x00"),
                    message_id=cid + "-" + str(i),
                    chat_time=(start + datetime.timedelta(milliseconds=i)).isoformat(),
                )
            )
        task = self.request(
            "add",
            user_id="agent",
            project_id=project,
            space_ids=[self.s],
            allow_memory_view=["project"],
            session_id=cid,
            info={"related_id": self.kind},
            messages=self.prepare(formatted),
        )["task_id"]
        log(
            self.out / "accepted.jsonl",
            dict(index=index, task=task, conversation=cid, n=len(messages)),
        )
        for _ in range(12):
            flush = self.request(
                "flush_project_memory",
                space_id=self.s,
                conversation_id=cid,
                wait_seconds=90,
            )
            if not flush["pending_episode_ids"]:
                break
        else:
            raise TimeoutError("Pending episodes")
        for _ in range(20):
            status = self.request("scheduler/status", task_id=task)
            if status.get("status") in ("failed", "completed"):
                break
            time.sleep(1)
        log(
            self.out / "memory.jsonl",
            dict(
                index=index,
                task=task,
                conversation=cid,
                seconds=time.time() - t,
                status=status,
                flush=flush,
            ),
        )
        if status.get("status") != "completed" or status["task_id"] != task:
            raise RuntimeError("project write did not complete")


def action_from(text):
    results = []
    for m in re.finditer(r"\{", text):
        try:
            obj = json.JSONDecoder().raw_decode(text[m.start() :])[0]
            if str(obj["action"]).strip().upper() in ("ANSWER", "QUERY"):
                results.append(
                    DatabaseAction(
                        action=str(obj["action"]).strip().upper(),
                        content=str(obj["content"]),
                    )
                )
        except (ValueError, KeyError, TypeError):
            pass
    if results:
        return results[-1]
    raise ValueError("no valid action")


def run(args, *, memory_factory=Memory, revision=None, profile=None):
    label, kind, mode, index = args.model, args.kind, args.mode, args.index
    out = ROOT / "run" / f"{kind}-{label}-{mode}-r{index}{args.suffix}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "tmp").mkdir()
    tempfile.tempdir = str(out / "tmp")
    save(
        out / "config.json",
        dict(
            model=MODELS[label],
            harness=kind,
            version=VERSIONS[kind],
            memory=mode,
            run_index=index,
            benchmark=commit(BENCH),
            memos=revision or commit(ROOT / "MemOS"),
            **({"profile": profile} if profile else {}),
            time=time.time(),
            seed=42,
            schedule="default",
            limit=15,
        ),
    )
    task = DatabaseExploration(schedule="default", run_index=index)
    q = task.reset()
    assert len(task.instances) == 40 and task.max_queries_per_question == 15
    try:
        mem = memory_factory(out, kind) if mode == "pm" else None
        with Harness(out, kind, label, native=mode == "native") as h:
            terminal = ""
            for j in range(1, 41):
                t = time.time()
                assert q.instance_index == j - 1 and task._drift_applied == (j > 20)
                h.reset(j)
                pm = mem.search(q, j) if mem else ""
                messages = [("user", question_text(q.prompt))]
                previous = terminal if mode == "native" else ""
                for step in range(1, 17):
                    pre = ""
                    if previous:
                        pre = "FEEDBACK FROM PREVIOUS ACTION: " + previous + "\n\n"
                    if step == 1 and pm:
                        pre += (
                            "Project memory from previous questions (historical, verify against the live database):\n"
                            + pm
                            + "\n\n"
                        )
                    prompt = (
                        pre
                        + q.prompt
                        + "\n\nMinimize exploration queries while answering correctly. The database is accessible only via QUERY actions. "
                    )
                    if mode == "native":
                        prompt += "Use your native memory in /tmp/home/.claude/projects/-workspace/memory. Read its MEMORY.md index at the start of each question and update it with useful findings for later questions. Use tools only for this memory."
                    else:
                        prompt += "Do not use external tools or files."
                    if step == 16:
                        prompt += " The query budget has been spent. Submit ANSWER now."
                    prompt += schema_to_prompt_instruction(DatabaseAction)
                    reply = h.ask(prompt)
                    try:
                        act = action_from(reply)
                    except ValueError:
                        log(out / "repairs.jsonl", dict(j=j, step=step, invalid=reply))
                        reply = h.ask(
                            "Return exactly one QUERY or ANSWER. "
                            + schema_to_prompt_instruction(DatabaseAction)
                        )
                        act = action_from(reply)
                    r = task.step(Response(action=act))
                    feedback = r.observation.content
                    log(
                        out / "actions.jsonl",
                        dict(
                            j=j,
                            step=step,
                            qid=q.instance_id,
                            action=act.action,
                            content=act.content,
                            feedback=feedback,
                            session=h.sid,
                            done=r.observation.instance_complete,
                        ),
                    )
                    messages.append(("assistant", act.action + ": " + act.content))
                    if len(feedback) > 5000 and not profile:
                        messages.append(
                            ("user", feedback[:5000] + "\n[truncated in memory]")
                        )
                    else:
                        messages.append(("user", feedback))
                    previous = feedback
                    q = r.next_query
                    if r.observation.instance_complete:
                        break
                assert r.instance_outcome is not None and r.done == (j == 40)
                terminal = feedback
                if mem:
                    mem.add(j, messages)
                item = dict(
                    j=j,
                    qid=r.instance_outcome.instance_id,
                    correct=r.instance_outcome.success,
                    reward=r.instance_outcome.reward,
                    queries=r.instance_outcome.metadata["num_queries"],
                    regret=r.instance_outcome.raw_metric_value,
                    seconds=round(time.time() - t, 2),
                )
                log(out / "outcomes.jsonl", item)
                print(out.name, item, flush=True)
        metrics = task.evaluate().metrics
        assert metrics["total_questions"] == 40
        metrics.pop("question_history")
        save(out / "metrics.json", metrics)
    except BaseException:
        (out / "failure.log").write_text(traceback.format_exc())
        task.evaluate()
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=VERSIONS)
    p.add_argument("model", choices=MODELS)
    p.add_argument("mode", choices=["none", "native", "pm"])
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--suffix", default="")
    run(p.parse_args())

"""CL-Bench project-memory formatting, write barrier and action parser."""

import datetime
import json
import re
import time
import uuid

from src.tasks.database_exploration.task import DatabaseAction

from harness import log
from transport import call, project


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

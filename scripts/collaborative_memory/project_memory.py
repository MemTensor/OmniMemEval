"""Isolated MemOS /product client for the two single-task Qwen checks."""

import json
import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

import requests


MODEL = "qwen3.8-flash"
GROUPS = ("decisions", "experiences", "timelines", "episodes", "messages", "topics")


class ProjectMemory:
    """One new project space per sample. Never retry an ambiguous Add."""

    def __init__(self, benchmark: str, output: Path):
        self.url = os.environ["MEMOS_PRODUCT_URL"].rstrip("/")
        self.http = requests.Session()
        self.http.trust_env = False
        self.project = f"{benchmark}-{uuid.uuid4().hex}"
        self.tasks = {}
        self.messages = set()
        self.episodes = set()
        self.log = output / "project.jsonl"
        self.log.touch(mode=0o600, exist_ok=False)
        self.space_id = self._call(
            "create_space", project_id=self.project, space_name=self.project
        )["space_id"]
        self._record("space", project=self.project, model=MODEL)

    def _record(self, event, **info):
        # No prompts, SQL, model responses or credentials in this audit.
        with self.log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(event=event, space=self.space_id, **info)) + "\n")

    def _call(self, route, **body):
        url = f"{self.url}/{route}"
        if route.startswith("scheduler/"):
            res = self.http.get(url + "?" + urlencode(body), timeout=30, allow_redirects=False)
        else:
            res = self.http.post(url, json=body, timeout=300, allow_redirects=False)
        res.raise_for_status()
        reply = res.json()
        if reply.get("code") != 200 or reply.get("degraded"):
            raise RuntimeError(f"{route} failed or degraded (code {reply.get('code')})")
        data = reply["data"]
        if route == "add" or route.startswith("scheduler/"):
            (item,) = data
            if item["task_id"] != body["task_id"] or item.get("success") is False:
                raise RuntimeError(f"Invalid {route} receipt")
            return item
        return data

    def _flush(self, session_id):
        flush = self._call(
            "flush_project_memory", space_id=self.space_id,
            conversation_id=session_id, wait_seconds=30,
        )
        formation = flush["formation"]
        if flush["space_id"] != self.space_id or formation.get("exhausted"):
            raise RuntimeError("Unexpected space or failed Formation")
        self._record("flush", pending=flush["pending_episode_ids"],
                     staged=flush["staged_remaining"], ran=formation["ran"],
                     reason=formation.get("reason"))
        return (not flush["pending_episode_ids"] and flush["staged_remaining"] == 0
                and (formation["ran"] or formation.get("reason") == "NO_STAGED"))

    def _receipt(self, task_id):
        state = self._call("scheduler/eval_status", task_id=task_id)
        if state["status"] == "failed" or any(e["stage"] == 6 for e in state["episodes"]):
            raise RuntimeError(f"Failed Episode for {task_id}")
        if state["status"] != "completed":
            return None
        episodes = state["episodes"]
        if not episodes or any((e["stage"], e["stage_name"]) != (5, "DONE") for e in episodes):
            raise RuntimeError(f"Inconsistent Episode status for {task_id}")
        status = self._call("scheduler/status", task_id=task_id)
        view = status["memory_views"]["project"]
        if status["status"] == "failed" or view.get("error"):
            raise RuntimeError(f"Failed Add receipt for {task_id}")
        metrics = view.get("metrics") or {}
        if (status["status"] != "completed" or view["open_episode_messages"] != 0
                or not metrics.get("completed_at")):
            return None
        ids = {e["episode_id"] for e in episodes}
        if ({e["episode_id"] for e in metrics["episodes"]} != ids
                or any(e["space_id"] != self.space_id for e in metrics["episodes"])):
            raise RuntimeError("Episode receipts disagree or refer to another space")
        models = metrics["usage"]["models"]
        if any(m["kind"] == "chat" and m["model"] != MODEL for m in models):
            raise RuntimeError("Unexpected memory model")
        self.episodes.update(ids)
        return dict(task_id=task_id, episodes=episodes, open_messages=0,
                    completed_at=metrics["completed_at"], models=models)

    def add(self, session_id: str, messages: list[dict]):
        if session_id in self.tasks or not messages:
            raise ValueError("Each nonempty sample session must be submitted only once")
        task = str(uuid.uuid4())
        self.tasks[session_id] = task
        start = datetime.now(timezone.utc)
        rows = []
        for index, msg in enumerate(messages):
            row = dict(msg)
            row.pop("user_id", None)
            row["content"] = row["content"].replace("\x00", r"\x00")
            row["message_id"] = f"{task}-{index}"
            row.setdefault("chat_time", (start + timedelta(milliseconds=index)).isoformat())
            self.messages.add(row["message_id"])
            rows.append(row)
        self._record("submit", task_id=task, session=session_id, count=len(rows))
        self._call("add", user_id=messages[0].get("user_id") or "agent",
                   project_id=self.project, space_ids=[self.space_id], session_id=session_id,
                   task_id=task, async_mode="async", allow_memory_view=["project"], messages=rows)
        # Closing the conversation may finish before the asynchronous workers.
        # Keep the task ID even if polling is interrupted.
        self._flush(session_id)
        deadline = time.monotonic() + 420
        while time.monotonic() < deadline:
            receipt = self._receipt(task)
            if receipt is not None:
                self._record("completed", **receipt)
                return
            time.sleep(1)
        raise TimeoutError(f"Add did not complete: {task}")

    def _before_search(self):
        if not self.tasks:
            return
        for attempt in range(4):
            if self._flush(None):
                receipts = [self._receipt(task) for task in self.tasks.values()]
                if all(receipts):
                    self._record("ready", tasks=len(receipts), episodes=len(self.episodes))
                    return
            time.sleep(2 ** attempt)
        raise RuntimeError("Incomplete Add or Formation before search")

    def search(self, query: str) -> str:
        self._before_search()
        data = self._call("search", project_id=self.project, user_id="agent",
                          space_ids=[self.space_id], include_memory_view=["project"],
                          query=query, memory_limit_number=10)["project_mem"]
        lines = []
        for group in GROUPS:
            for hit in data[group]:
                if group == "messages":
                    if hit["message_id"] not in self.messages:
                        raise RuntimeError("Message from another sample")
                elif hit["space_id"] != self.space_id:
                    raise RuntimeError("Retrieved content from another space")
                if group == "episodes" and hit["id"] not in self.episodes:
                    raise RuntimeError("Unknown Episode")
                if hit["content"]:
                    lines.append(f"{group}: {hit['content']}")
        text = "\n".join(lines)[:12000]
        self._record("search", hits={g: len(data[g]) for g in GROUPS}, chars=len(text))
        return text

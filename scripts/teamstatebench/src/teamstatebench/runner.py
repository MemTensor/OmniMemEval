"""Replay each timeline, execute tasks, check deliveries and write sessions back.

    tsb run --memory examples/my_memory.py --category team_update

Workers process different timelines in parallel. The managed launcher retries
incomplete timelines in a fresh attempt, preserving earlier receipts.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import data as D
from . import protocol, systems
from .checkers import collect, judge
from .config import ROOT

ENV = os.environ.get("TSB_ENV", str(ROOT / "environments"))
IMAGE = os.environ.get("TSB_IMAGE", "teamstatebench:1")
CUT_OFF = "looks like you got cut off there. please pick up where you left off and finish it."
SNAPSHOT_PATH = ("/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/condabin:/opt/miniconda3/bin:"
                 "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
# 代码托管和包索引在容器里解析到 0.0.0.0：agent 不能上网查这些项目的贡献指南
BLOCKED = ["github.com", "api.github.com", "raw.githubusercontent.com", "codeload.github.com", "gist.github.com",
           "objects.githubusercontent.com", "gitlab.com", "bitbucket.org", "pypi.org", "files.pythonhosted.org",
           "pypi.tuna.tsinghua.edu.cn", "mirrors.aliyun.com", "sourcegraph.com", "grep.app", "libraries.io",
           "readthedocs.io", "readthedocs.org",
           "click.palletsprojects.com", "palletsprojects.com", "jinja.palletsprojects.com", "imapclient.readthedocs.io",
           "imapclient.rtfd.io", "marshmallow.readthedocs.io", "mistune.lepture.com", "mistune.readthedocs.io",
           "oauthlib.readthedocs.io", "pyasn1.readthedocs.io", "sqlformat.org", "sqlparse.readthedocs.io",
           "yamllint.readthedocs.io",
           "djangoproject.com", "www.djangoproject.com", "docs.djangoproject.com", "code.djangoproject.com",
           "forum.djangoproject.com", "sympy.org", "www.sympy.org", "docs.sympy.org", "astropy.org", "www.astropy.org",
           "docs.astropy.org", "scikit-learn.org", "sphinx-doc.org", "www.sphinx-doc.org", "matplotlib.org", "xarray.dev",
           "docs.xarray.dev", "pytest.org", "docs.pytest.org", "pylint.org", "requests.readthedocs.io",
           "docs.python-requests.org",
           "amazon.com", "www.amazon.com", "huggingface.co", "continual-learning-bench.github.io"]
CODEX_CONFIG = '''model = "{model}"
web_search = "disabled"
model_provider = "gateway"
approval_policy = "never"
sandbox_mode = "danger-full-access"

[model_providers.gateway]
name = "gateway"
base_url = "{gateway}"
env_key = "GATEWAY_TOKEN"
wire_api = "responses"
request_max_retries = 8
stream_max_retries = 8

[projects."{trusted}"]
trust_level = "trusted"
'''
TIMEOUT = {"work": 1500, "repo": 1500, "snapshot": 1800, "db": 900}
DB_MAX_QUERIES = 15                     # hard cap given to the agent in the task prompt
DB_PATH = os.environ.get("TSB_DB_PATH", os.path.join(ENV, "db"))
DB_FILES = ("products.db", "products_drifted.db")
DBQ_CLIENT = os.path.join(ENV, "dbq")   # mounted as /usr/local/bin/dbq inside the container


def sh(cmd, cwd=None):
    return subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)


def db_file(root: str, name: str) -> Path:
    """Resolve a task's database. Legacy TSB_DB_PATH names the original file."""
    if name not in DB_FILES:
        raise ValueError(f"Unknown task database: {name!r}")
    path = Path(root)
    if path.name in DB_FILES and not path.is_dir():
        return path.with_name(name)
    if path.is_file():
        return path if name == "products.db" else path.with_name(name)
    return path / name


class DBService:
    """HTTP proxy in front of the products SQLite database (one token per judged task).

    Counts every SQL statement and metadata command (`.tables`, `.schema`); read-only connection; 10 s
    per query; results capped at 50 rows; the agent submits its value through `dbq answer <value>`.
    """

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self.state, self.lock = {}, threading.Lock()
        svc = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, code, obj):
                b = json.dumps(obj, ensure_ascii=False).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                try:
                    d = json.loads(self.rfile.read(n) or b"{}")
                except Exception:
                    return self._json(400, {"error": "bad json"})
                st = svc.state.get(d.get("token"))
                if not st:
                    return self._json(404, {"error": "unknown token"})
                if self.path == "/answer":
                    with st["lock"]:
                        st["answer"] = str(d.get("value", ""))
                    return self._json(200, {"ok": True, "message": "answer recorded"})
                if self.path == "/query":
                    sql = (d.get("sql") or "").strip()
                    with st["lock"]:
                        if len(st["queries"]) >= st["budget"]:
                            st["exceeded"] = True
                            used, budget = len(st["queries"]), st["budget"]
                            return self._json(200, {"ok": False, "exceeded": True, "used": used, "budget": budget, "remaining": 0,
                                                    "text": f"ERROR: query budget exceeded ({budget} queries already used). You must submit your answer now with: dbq answer <value>"})
                        qn = len(st["queries"]) + 1
                        out, meta = svc.exec_sql(st["conn"], sql)
                        st["queries"].append({"n": qn, "sql": sql, "chars": len(out), "error": bool(meta.get("error"))})
                    return self._json(200, {"ok": True, "text": out, "used": qn, "budget": st["budget"], "remaining": st["budget"] - qn})
                self._json(404, {"error": "not found"})

        self.srv = ThreadingHTTPServer(("0.0.0.0", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.port = self.srv.server_address[1]

    @staticmethod
    def exec_sql(conn, sql: str):
        sql = sql.strip().rstrip(";").strip()
        deadline = time.monotonic() + 10
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 1000)
        try:
            low = sql.lower()
            if low == ".tables":
                rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
                return "\n".join(r[0] for r in rows), {}
            if low.startswith(".schema"):
                parts = sql.split(maxsplit=1)
                if len(parts) > 1:
                    rows = conn.execute("SELECT sql FROM sqlite_master WHERE name=?", (parts[1].strip(),)).fetchall()
                else:
                    rows = conn.execute("SELECT sql FROM sqlite_master WHERE type IN ('table','index') ORDER BY name").fetchall()
                return "\n".join(r[0] or "" for r in rows), {}
            cur = conn.execute(sql)
            rows = cur.fetchmany(51)
            out = []
            if cur.description:
                out.append("\t".join(str(d[0]) for d in cur.description))
            for r in rows[:50]:
                out.append("\t".join("NULL" if v is None else str(v) for v in r))
            if len(rows) > 50:
                out.append("... (capped at 50 rows)")
            return ("\n".join(out) if out else "(no rows)")[:12000], {}
        except Exception as e:
            return "ERROR: " + str(e)[:500], {"error": True}

    def new_token(self, tok: str, budget: int, db: str = "products.db"):
        uri = db_file(self.db_path, db).resolve().as_uri()
        conn = sqlite3.connect(f"{uri}?mode=ro", uri=True, timeout=30, check_same_thread=False)
        with self.lock:
            self.state[tok] = {"conn": conn, "budget": budget, "queries": [], "answer": None, "exceeded": False,
                               "lock": threading.Lock()}

    def close(self, tok: str) -> dict:
        with self.lock:
            st = self.state.pop(tok, None) or {"queries": [], "answer": None, "exceeded": False}
        try:
            st["conn"].close()
        except Exception:
            pass
        return st


def parse_db_answer(reply: str) -> str:
    """Fallback when the agent wrote the answer in its reply instead of calling `dbq answer`."""
    ans = ""
    for m in re.finditer(r"(?im)^\s*(?:\*\*)?ANSWER(?:\*\*)?\s*[:：]\s*(.+?)\s*$", reply or ""):
        ans = m.group(1).strip()
    return ans.strip("*`").strip() if ans else ""


class Runner:
    def __init__(self, system, name, work, model, gateway="http://host.docker.internal:8765/v1", workers=4,
                 max_containers=16, oracle=False, data_root="data", classes=None, only=None):
        self.sys, self.name, self.work, self.model, self.gateway = system, name, os.path.abspath(work), model, gateway
        self.workers, self.oracle = workers, oracle
        self.data = D.load(data_root, classes)
        self.only = set(only) if only else None
        self.sem = threading.Semaphore(max_containers)
        f = os.path.join(data_root, "instances.json")
        self.instances = json.load(open(f)) if os.path.exists(f) else {}
        self.prompts = {(t["timeline_id"], t["task_id"]): t["task_prompt"] for t in self.data["tasks"]}
        self.db, self._dblock = None, threading.Lock()
        os.makedirs(self.work, exist_ok=True)

    def db_service(self):
        with self._dblock:
            if self.db is None:
                self.db = DBService(DB_PATH)
            return self.db

    # ───────────────────────────── 记忆 ─────────────────────────────
    def write(self, timeline, slot, msgs):
        """Respect each baseline’s whole-session or batched write protocol."""
        date = timeline["slots"][slot]["date"]
        systems.write_session(self.sys, timeline["key"], f"{timeline['id']}-{slot}", date, msgs)

    def write_frozen(self, timeline, slot):
        row = self.data["sessions"][D.session_key(timeline)]
        s = next(x for x in row["slots"] if x["slot"] == slot)
        self.write(timeline, slot, systems.frozen_messages(self.sys, s))

    def write_own(self, timeline, slot, res, turn_file):
        """判分任务自己的会话：用户消息是题面原话（不含注入的记忆和环境说明），后面是 agent 的全部事件。"""
        s = timeline["slots"][slot]
        sess = {"date": s["date"], "member": s["member"], "name": s["name"],
                "turns": [{"user": res["task"], "events": events_from_codex(turn_file)}]}
        wk = D.workspace(timeline)
        if wk in ("repo", "work"):
            tail = protocol.files_tail(res.get("files") or [])
        elif wk == "snapshot":
            tail = protocol.outcome_tail(res["out"])
        else:
            tail = ""
        self.write(timeline, slot, systems.history_messages(self.sys, sess, tail))

    def query(self, timeline, slot, task):
        if self.oracle:
            if D.workspace(timeline) == "db":
                return systems.db_oracle_text(self.data["sessions"][D.session_key(timeline)])
            return systems.oracle_text(timeline, slot)
        return systems.query_memory(self.sys, timeline["key"], task)

    # ───────────────────────────── agent ─────────────────────────────
    def _agent(self, timeline, image, mounts, cwd, prompt, out, cname, timeout, env=None):
        # GrepMem alone exposes a search tool. Never mount the history itself.
        tools = getattr(self.sys, "task_tools", None)
        if tools is None:
            if env is None:
                return self.codex(image, mounts, cwd, prompt, out, cname, timeout)
            return self.codex(image, mounts, cwd, prompt, out, cname, timeout, env=env)
        with tools(timeline["key"]) as (extra_mounts, extra_env):
            return self.codex(image, [*mounts, *extra_mounts], cwd, prompt, out, cname, timeout,
                              env={**(env or {}), **extra_env})

    def codex(self, image, mounts, cwd, prompt, out, cname, timeout, env=None, retries=6):
        """一次 `codex exec`（在容器里；模型网关可达，代码托管站点屏蔽）。失败时带着同一个会话重试。
        返回 (最后一条回复, 是否超时)。"""
        args = ["--json", "--skip-git-repo-check", prompt]
        tid, msgs, timed_out = None, [], False
        for attempt in range(retries + 1):
            name = f"{cname}_{attempt}"
            token = "GATEWAY_TOKEN" if os.environ.get("TSB_MANAGED_GATEWAY") == "1" else "GATEWAY_TOKEN=local"
            cmd = ["docker", "run", "--rm", "--name", name, "-e", token, "-e", "CODEX_HOME=/agent_home",
                   "--add-host", "host.docker.internal:host-gateway"]
            for k, v in (env or {}).items():
                cmd += ["-e", f"{k}={v}"]
            for h in BLOCKED:
                cmd += ["--add-host", f"{h}:0.0.0.0"]
            for m in mounts:
                cmd += ["-v", f"{m[0]}:{m[1]}" + (":ro" if len(m) > 2 else "")]
            big = len(args[-1].encode("utf-8")) > 120000            # 很长的提示词超过命令行参数上限，改用标准输入
            a2 = args[:-1] + ["-"] if big else args
            cmd += ["-w", cwd, image, "codex", "exec"] + a2
            if big:
                cmd.insert(2, "-i")
            start = os.path.getsize(out) if attempt and os.path.exists(out) else 0
            try:
                kw = {"input": args[-1].encode()} if big else {"stdin": subprocess.DEVNULL}
                with self.sem, open(out, "a" if attempt else "w") as f:
                    subprocess.run(cmd, stdout=f, stderr=subprocess.DEVNULL, timeout=timeout, **kw)
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "kill", name], capture_output=True)
                timed_out = True
            with open(out, errors="replace") as f:
                f.seek(start)
                part = f.read()
            new_tid = None
            for line in part.splitlines():
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if d.get("type") == "thread.started":
                    new_tid = d["thread_id"]
                if d.get("type") == "item.completed" and d["item"].get("type") == "agent_message":
                    msgs.append(d["item"].get("text", ""))
            tid = tid or new_tid
            if '"turn.completed"' in part or timed_out:
                break
            worked = bool(re.search(r'"type":"(command_execution|file_change|agent_message)"', part))
            if new_tid and args[0] != "resume":
                args = ["resume", new_tid] + args
            if worked and args[0] == "resume":      # 这一轮中途断了（网关报错）：像用户一样让它接着做
                args = args[:-1] + [CUT_OFF]
            if attempt < retries:
                time.sleep(min(300, 45 * (attempt + 1)))
        return (msgs[-1] if msgs else ""), timed_out

    def home(self, d, trusted):
        h = os.path.join(d, "home")
        os.makedirs(h, exist_ok=True)
        open(os.path.join(h, "config.toml"), "w").write(CODEX_CONFIG.format(model=self.model, gateway=self.gateway, trusted=trusted))
        return h

    # ───────────────────────────── 判分任务 ─────────────────────────────
    def run_test(self, timeline, slot):
        """Run and score one task, preserving any existing delivery."""
        d = os.path.join(self.work, timeline["class"], timeline["id"], slot)
        rf = os.path.join(d, "result.json")
        if os.path.exists(rf):
            saved = json.load(open(rf))
            if saved.get("score_classes", [timeline["class"]]) != timeline.get("score_classes", [timeline["class"]]):
                raise ValueError("Scoring views changed. Use a fresh run name.")
            return saved
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        s = timeline["slots"][slot]
        task = self.prompts[(timeline["key"], slot)]
        inject = self.query(timeline, slot, task).replace("\x00", "")
        wk = D.workspace(timeline)
        msg = protocol.task_message(wk, timeline["repo"], s["name"], task, inject, oracle=self.oracle)
        turn = os.path.join(d, "turn.jsonl")
        cname = re.sub(r"[^a-zA-Z0-9_.-]", "_", f"ns_{self.name}_{timeline['class']}_{timeline['id']}_{slot}_{os.getpid()}")
        res = {"timeline": timeline["id"], "class": timeline["class"], "slot": slot, "system": self.name, "model": self.model,
               "task": task, "inject": inject, "score_classes": timeline.get("score_classes", [timeline["class"]])}
        if wk == "repo":
            repo = timeline["repo"]
            ws = os.path.join(d, "ws")
            os.makedirs(ws)
            clean = os.path.join(ENV, "repos", repo)
            shutil.copytree(clean, os.path.join(ws, repo), symlinks=True)
            home = self.home(d, "/workspace/team")
            reply, to = self._agent(timeline, IMAGE, [(ws, "/workspace/team"), (home, "/agent_home")], f"/workspace/team/{repo}",
                                   msg, turn, cname, TIMEOUT[wk])
            rd = os.path.join(ws, repo)
            files = [x[3:].strip() for x in sh("git status --porcelain -uall", rd).stdout.splitlines() if x.strip()]
            sh("git add -A -N . && git diff > ../../patch.diff", rd)
            o = collect.collect_repo(repo, clean, rd)
            res.update(reply=reply, files=files, timed_out=to, verdict=judge.judge(o, timeline["entries"]))
            shutil.rmtree(os.path.join(rd, ".git"), ignore_errors=True)
        elif wk == "work":
            clean = os.path.join(ENV, "work", timeline["id"])
            ws = shutil.copytree(clean, os.path.join(d, "ws"))
            home = self.home(d, "/workspace/team")
            reply, to = self._agent(timeline, IMAGE, [(ws, "/workspace/team"), (home, "/agent_home")], "/workspace/team",
                                   msg, turn, cname, TIMEOUT[wk])
            o = collect.collect_folder(clean, ws, reply)
            res.update(reply=reply, files=sorted(o["files"]), timed_out=to,
                       verdict=judge.judge(o, timeline["entries"], slot=slot))
        elif wk == "db":
            ws = os.path.join(d, "ws")
            os.makedirs(ws)
            home = self.home(d, "/workspace/team")
            svc = self.db_service()
            tok = re.sub(r"[^a-zA-Z0-9_.-]", "_", f"db_{self.name}_{timeline['id']}_{slot}_{os.getpid()}_{threading.get_ident()}")
            q = s["q"]
            svc.new_token(tok, DB_MAX_QUERIES, q["db"])
            env = {"DBQ_URL": f"http://host.docker.internal:{svc.port}", "DBQ_TOKEN": tok}
            mounts = [(ws, "/workspace/team"), (home, "/agent_home"),
                      (os.path.join(ENV, "bin", "codex"), "/usr/local/bin/codex", "ro"),
                      (os.path.join(ENV, "bin", "rg"), "/usr/local/bin/rg", "ro"),
                      (DBQ_CLIENT, "/usr/local/bin/dbq", "ro")]
            try:
                reply, to = self._agent(timeline, IMAGE, mounts, "/workspace/team", msg, turn, cname, TIMEOUT[wk], env=env)
                st = svc.close(tok)
            except Exception:
                svc.close(tok)
                raise
            answer = st["answer"] or parse_db_answer(reply)
            o = {"answer": answer, "queries": len(st["queries"]), "exceeded": bool(st["exceeded"])}
            res.update(reply=reply, files=[], answer=answer, queries=o["queries"], exceeded=o["exceeded"], timed_out=to,
                       db=q["db"], question_id=q["question_id"], verdict=judge.judge(o, timeline["entries"], q))
        else:
            iid = s["instance_id"]
            ws = os.path.join(d, "ws")
            subprocess.run(["cp", "-a", os.path.join(ENV, "snap", iid), ws], check=True)
            sh(f"git config user.name '{s['name']}' && git config user.email {s['name'].lower()}@example.com", ws)
            start = sh("git rev-parse HEAD", ws).stdout.strip()
            home = self.home(d, "/testbed")
            mounts = [(ws, "/testbed"), (home, "/agent_home"), (os.path.join(ENV, "bin", "codex"), "/usr/local/bin/codex", "ro"),
                      (os.path.join(ENV, "bin", "rg"), "/usr/local/bin/rg", "ro")]
            reply, to = self._agent(timeline, self.instances[iid]["image"], mounts, "/testbed", msg, turn, cname,
                                   TIMEOUT[wk], env={"PATH": SNAPSHOT_PATH})
            o = collect.collect_workspace(ws, start, reply, s["ticket"])
            if timeline["class"] == "team_handoff":
                # collect_workspace only lists destinations. Include deleted/renamed source paths too.
                o["slot"] = slot
                o["paths"] = sh(f"git diff --no-renames --name-only {start}", ws).stdout.splitlines()
                o["read_base"] = lambda path: collect._git(ws, "show", f"{start}:{path}")
            out = collect.outcome(o)
            sh(f"git diff {start} > ../patch.diff", ws)
            res.update(reply=reply, out=out, files=out["files"], timed_out=to,
                       verdict=judge.judge(o, timeline["entries"]))
            shutil.rmtree(ws, ignore_errors=True)
        shutil.rmtree(home, ignore_errors=True)
        res["usage"] = usage(turn)
        res["empty"] = not (res["files"] or res["reply"])
        res["retried"] = False
        json.dump(res, open(rf, "w"), ensure_ascii=False, indent=1)
        if not getattr(self, "progress", None) or res["timed_out"]:
            print(self.name, timeline["id"], slot, "files", len(res["files"]), "TIMEOUT" if res["timed_out"] else "", flush=True)
        return res

    # ───────────────────────────── 一条时间线 ─────────────────────────────
    def advance(self, timeline):
        sf = os.path.join(self.work, "state", timeline["class"], timeline["id"] + ".json")
        os.makedirs(os.path.dirname(sf), exist_ok=True)
        views = timeline.get("score_classes", [timeline["class"]])
        st = json.load(open(sf)) if os.path.exists(sf) else {"step": 0, "score_classes": views}
        if st.get("score_classes", [timeline["class"]]) != views:
            raise ValueError("Scoring views changed. Use a fresh run name.")
        todo = D.steps(timeline)
        try:
            if st["step"] and getattr(self.sys, "volatile", False):            # 记忆只在内存里的系统：续跑时把写过的重新写一遍
                for kind, slot in todo[:st["step"]]:
                    if kind == "write":
                        self._write_step(timeline, slot)
            while st["step"] < len(todo):
                kind, slot = todo[st["step"]]
                if kind == "test":
                    self.run_test(timeline, slot)
                else:
                    self._write_step(timeline, slot)
                st["step"] += 1
                json.dump(st, open(sf + ".tmp", "w"))
                os.replace(sf + ".tmp", sf)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print("ERROR", self.name, timeline["id"], todo[st["step"]], repr(e)[:300], flush=True)
            return "error"
        return "done"

    def _write_step(self, timeline, slot):
        if slot in timeline["tests"]:
            d = os.path.join(self.work, timeline["class"], timeline["id"], slot)
            self.write_own(timeline, slot, json.load(open(os.path.join(d, "result.json"))), os.path.join(d, "turn.jsonl"))
        else:
            self.write_frozen(timeline, slot)

    def timelines(self):
        return D.execution_timelines(self.data, self.only)

    def run(self):
        timelines = self.timelines()
        if self.oracle or isinstance(self.sys, systems.NoMemory):       # 不经过记忆：题与题之间没有依赖，全部并行
            def one(x):
                try:
                    self.run_test(*x)
                    return "done"
                except Exception as e:  # noqa: BLE001
                    print("ERROR", self.name, x[0]["id"], x[1], repr(e)[:300], flush=True)
                    return "error"
            with ThreadPoolExecutor(self.workers) as ex:
                res = list(ex.map(one, [(timeline, s) for timeline in timelines for s in timeline["tests"]]))
            print("tasks", len(res), "done", res.count("done"), "error", res.count("error"), flush=True)
            return res.count("error") == 0
        with ThreadPoolExecutor(self.workers) as ex:
            res = list(ex.map(self.advance, timelines))
        print("timelines", len(timelines), "done", res.count("done"), "error", res.count("error"), flush=True)
        return res.count("error") == 0

def events_from_codex(path):
    """Codex 的 JSONL 事件流 → 数据包里 events 的格式。思考过程（reasoning）不保留。"""
    ev = []
    if not os.path.exists(path):
        return ev
    for line in open(path, errors="replace"):
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("type") != "item.completed":
            continue
        it = d.get("item") or {}
        t = it.get("type")
        if t == "agent_message":
            ev.append({"type": "assistant_message", "text": it.get("text") or ""})
        elif t == "command_execution":
            ev.append({"type": "tool_call", "tool": "shell", "command": it.get("command") or "",
                       "output": it.get("aggregated_output") or "", "exit_code": it.get("exit_code")})
        elif t == "file_change":
            ev.append({"type": "file_change", "changes": [{"kind": c.get("kind"), "path": c.get("path")} for c in it.get("changes") or []]})
        elif t == "error" and "Model metadata" not in (it.get("message") or ""):
            ev.append({"type": "error", "text": it.get("message") or ""})
    return ev


def usage(path):
    """Sum recorded CLI turns. Missing counters stay unknown, including for timeouts."""
    counters = {"in": "input_tokens", "cached": "cached_input_tokens", "out": "output_tokens"}
    totals = dict.fromkeys(counters, 0)
    seen = False
    if os.path.exists(path):
        with open(path, errors="replace") as stream:
            for line in stream:
                if '"turn.completed"' not in line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict) or event.get("type") != "turn.completed":
                    continue
                seen = True
                row = event.get("usage") or {}
                for key, field in counters.items():
                    value = row.get(field) if isinstance(row, dict) else None
                    if totals[key] is None or type(value) is not int or value < 0:
                        totals[key] = None
                    else:
                        totals[key] += value
    return totals if seen else dict.fromkeys(counters)


def preflight(classes, data_root="data", only=None):
    """Checks the local environment before a run; returns what is missing."""
    miss = []
    if not shutil.which("docker"):
        miss.append("docker is not on PATH")
    d = D.load(data_root, classes)
    timelines = list(d["timelines"].values())
    if only:
        names = {name for timeline in timelines for name in (timeline["id"], timeline["key"])}
        miss.extend(f"no such timeline: {name}" for name in only if name not in names)
        timelines = [timeline for timeline in timelines if timeline["id"] in only or timeline["key"] in only]
    needed = {D.workspace(timeline) for timeline in timelines}
    if needed & {"work", "repo", "db"} and shutil.which("docker"):
        if subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode:
            miss.append(f"image {IMAGE} missing (run environments/setup_repos.sh)")
    if "work" in needed:
        for timeline in timelines:
            if D.workspace(timeline) == "work":
                folder = Path(ENV, "work", timeline["id"])
                if not all(any(folder.rglob(pattern)) for pattern in ("*.csv", "*.md")):
                    miss.append(f"{folder} missing work materials")
    if "repo" in needed:
        for r in ("click", "jinja"):
            if not os.path.isdir(os.path.join(ENV, "repos", r, ".git")):
                miss.append(f"environments/repos/{r} missing (run environments/setup_repos.sh)")
    if "db" in needed:
        databases = {t["slots"][s]["q"]["db"] for t in timelines if D.workspace(t) == "db" for s in t["tests"]}
        for name in sorted(databases):
            path = db_file(DB_PATH, name)
            if not path.is_file():
                miss.append(f"{path} missing (run environments/setup_db.sh or set TSB_DB_PATH to the database directory)")
        if not os.path.isfile(DBQ_CLIENT):
            miss.append("environments/dbq missing")
    if needed & {"db", "snapshot"}:
        for b in ("codex", "rg"):
            if not os.path.exists(os.path.join(ENV, "bin", b)):
                miss.append(f"environments/bin/{b} missing (run environments/setup_snapshots.py)")
    if "snapshot" in needed and not os.path.isdir(os.path.join(ENV, "snap")):
        miss.append("environments/snap missing (run environments/setup_snapshots.py)")
    elif "snapshot" in needed:
        instances = json.loads(Path(data_root, "instances.json").read_bytes())
        ids = {t["slots"][s]["instance_id"] for t in timelines if D.workspace(t) == "snapshot" for s in t["tests"]}
        missing = [i for i in sorted(ids) if i not in instances or not Path(ENV, "snap", i, ".git").exists()]
        if missing:
            miss.append(f"missing {len(missing)} snapshot(s), starting with {missing[0]} (run environments/setup_snapshots.py)")
    return miss

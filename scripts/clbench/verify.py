"""Offline per-run validation and usage accounting. No requests to model or MemOS."""

import csv
import hashlib
from collections import Counter, defaultdict

import native
from settings import BENCH, REV, ROOT, S, models, read, rows

rates = {"ds": 0.102, "luna": 0.106}
keys = ["decisions", "experiences", "timelines", "episodes", "messages", "topics"]


def csvdata(f):
    with f.open(encoding="utf-8-sig") as c:
        return list(csv.DictReader(c))


def render(obj, arm):
    chunks = []
    for key in keys:
        if key == "experiences" and arm == "noexp":
            continue
        for row in obj[key] or []:
            text = (
                row.get("content")
                or row.get("summary")
                or row.get("name")
                or row.get("title")
            )
            if text:
                chunks.append(key + ": " + str(text))
    return "\n".join(chunks)[:12000]


class Verify:
    def __init__(self, service_dir=S):
        S = service_dir
        self.refs = read(ROOT / "reference/order.json")
        self.spaces = set()
        self.episodes = set()
        self.sessions = set()
        self.used = defaultdict(list)
        self.routes = defaultdict(Counter)
        self.ex = {}
        if S is None:
            return
        self.svc = read(S / "service.json")
        assert (
            self.svc["commit"] == REV
            and self.svc["embedding"] == "bge-m3"
            and self.svc["dim"] == 1024
        )
        for x in rows(S / "provider-usage.jsonl"):
            self.used[x.get("space_id")].append(x)
        for x in rows(S / "routes.jsonl"):
            if x.get("result") == 200:
                self.routes[x.get("space_id")][x["route"]] += 1
        self.ex = {x["episode"]: x for x in rows(S / "s2.jsonl") if not x["error"]}

    def run(self, p, m, a, i, k, final=True):
        assert k in ("codex", "claude")
        nat = a == "native"
        config = read(p / "config.json")
        pm = a == "full"
        assert (
            config["model"] == models[m]
            and config["harness"] == k
            and config["arm"] == a
            and config["run_index"] == i
        )
        assert (
            config["benchmark"] == BENCH
            and config["memos"] == (REV if pm else None)
            and config["embedding"] == ("bge-m3" if pm else None)
        )
        assert (
            config["reset_between_instances"]
            and config["native_memory"] == nat
            and config["version"] == ("2.1.333" if k == "claude" else "0.154.0")
            and config["limit"] == 15
            and config["seed"] == 42
        )
        tr = rows(p / "actions.jsonl")
        allsteps = defaultdict(list)
        for x in tr:
            allsteps[x["j"]].append(x)
        prompts = {
            (x["session"], x["step"]): x
            for x in rows(p / "turns.jsonl")
            if not x["repair"]
        }
        searches = rows(p / "search.jsonl")
        receipt = rows(p / "memory.jsonl")
        rec = {x["j"]: x["pm"] for x in rows(p / "recall.jsonl")}
        inputs = rows(p / "tool-input.jsonl")
        acc = rows(p / "accepted.jsonl")
        sid = None
        if pm:
            sid = read(p / "space.json")["space_id"]
            assert sid not in self.spaces
            self.spaces.add(sid)
            if final:
                assert (
                    len(searches)
                    == len(receipt)
                    == len(inputs)
                    == len(rec)
                    == len(acc)
                    == 40
                )
                assert (
                    self.routes[sid]["/product/add"] == 40
                    and self.routes[sid]["/product/search"] >= 40
                )
        else:
            assert not any(
                [searches, receipt, inputs, rec, acc, (p / "space.json").exists()]
            )
        qout = []
        earlier = set()
        cids = set()
        rawids = set()
        done = (
            40 if final else min(sum(t["done"] for t in tr), len(receipt) if pm else 40)
        )
        for j in range(1, done + 1):
            block = ""
            episode = ""
            drafts = 0
            shown = False
            hits = 0
            t = allsteps[j]
            assert t[-1]["done"] and not any(z["done"] for z in t[:-1])
            last = t[-1]
            q = last["qid"]
            if i < 5:
                ref = self.refs[str(i)][j - 1]
                assert (
                    ref["qid"] == q
                    and hashlib.sha256(t[0]["prompt"].encode()).hexdigest()
                    == ref["prompt_sha256"]
                )
            if pm:
                r = receipt[j - 1]
                s = searches[j - 1]
                raw = rec[j]
                ci = inputs[j - 1]
                ac = acc[j - 1]
                assert (
                    r["index"] == s["index"] == ac["index"] == j
                    and r["status"]["status"] == "completed"
                )
                assert (
                    not r["flush"]["pending_episode_ids"]
                    and ac["task"] == r["task"] == r["status"]["task_id"]
                )
                assert (
                    r["conversation"]
                    == ci["conversation"]
                    == ac["conversation"]
                    == sid + f"-q{j}"
                )
                assert s["ts"] <= t[0]["ts"] <= last["ts"] <= ac["ts"] <= r["ts"]
                if j > 1:
                    assert receipt[j - 2]["ts"] <= s["ts"] - s["seconds"] + 0.01
                    assert any(
                        x["emb"]
                        and x["route"] == "/product/search"
                        and x["model"] == x["response_model"] == "bge-m3"
                        and s["ts"] - s["seconds"] - 0.01 <= x["t"] <= s["ts"] + 0.01
                        for x in self.used[sid]
                    ), (p, j, "embedding")
                else:
                    assert not any(raw.values())
                assert set(raw) == set(keys) and ("experiences" in s["hits"]) == (
                    a == "full"
                )
                for cat, lst in raw.items():
                    for item in lst or []:
                        if cat == "messages":
                            assert (
                                item["conversation_id"] in cids
                                and item["message_id"] in rawids
                            )
                        else:
                            assert item["space_id"] == sid
                        if cat == "episodes":
                            assert item["id"] in earlier
                        for src in item.get("sources") or []:
                            assert src["conversation_id"] in cids
                            if src.get("message_id"):
                                assert src["message_id"] in rawids
                block = render(raw, a)
                assert s["inject"] == block
                hits = len(raw.get("experiences") or [])
                shown = bool(a == "full" and hits and block != render(raw, "noexp"))
                (ep,) = r["status"]["memory_views"]["project"]["metrics"]["episodes"]
                episode = ep["episode_id"]
                assert (
                    ep["turns"] == 1
                    and ep["space_id"] == sid
                    and episode not in self.episodes
                )
                assert episode in self.ex and self.ex[episode]["space"] == sid, (
                    p,
                    j,
                    episode,
                    "missing extraction",
                )
                drafts = sum(
                    z["kind"] == "experience" for z in self.ex[episode]["drafts"]
                )
                self.episodes.add(episode)
                earlier.add(episode)
                messages = ci["messages"]
                assert len(messages) == 2 * len(t) + 1
                cids.add(ci["conversation"])
                rawids.update(z["message_id"] for z in messages)
                assert (
                    messages[0]["content"]
                    == s["query"]
                    == t[0]["prompt"]
                    .split("You have access to a SQLite database")[0]
                    .strip()
                )
                for h, x in enumerate(t):
                    y, z = messages[1 + h * 2 : 3 + h * 2]
                    assert (
                        y["role"] == "assistant"
                        and z["role"] == "tool"
                        and y["tool_calls"][0]["id"] == z["tool_call_id"]
                    )
                    assert y["content"] == (
                        x["action"]["action"] + ": " + x["action"]["content"]
                    ).replace("\0", r"\x00")
                    text = x["observation"]
                    assert z["content"] == (
                        text
                        if len(text) <= 5000
                        else text[:5000] + "\n[truncated in memory]"
                    ).replace("\0", r"\x00")
            prefix = (
                "Project memory from previous questions (historical, verify against the live database):\n"
                + block
                + "\n\n"
                if block
                else ""
            )
            if nat:
                snapshot = read(native.snapfile(p, j))
                prev = native.load_files(p, j - 1)
                assert snapshot["before"] == native.digest(prev) and snapshot[
                    "after"
                ] == native.digest(snapshot["files"])
                assert snapshot["session"] == last["session"] and snapshot["j"] == j
                prefix = (
                    native.previous(allsteps[j - 1][-1]["observation"]) if j > 1 else ""
                )
            tools = list(snapshot["tools"].values()) if nat else []
            current_sessions = set()
            for h, x in enumerate(t):
                assert x["qid"] == q and x["step"] == h + 1
                current_sessions.add(x["session"])
                prompt = prompts[x["session"], h + 1]["prompt"]
                pre = (
                    "FEEDBACK: " + t[h - 1]["observation"].strip() + "\n\n"
                    if h
                    else prefix
                )
                assert prompt.startswith(
                    pre
                    + x["prompt"]
                    + ("\n\n" + native.prompt if a == "native" else "")
                    + "\n\nYou MUST respond with valid JSON"
                )
            assert not current_sessions.intersection(self.sessions)
            self.sessions.update(current_sessions)
            num = sum(z["action"]["action"] == "QUERY" for z in t)
            assert last["queries"] == num and last["correct"] == (
                ": CORRECT!" in last["observation"]
            )
            assert last["points"] == (15 - num if last["correct"] else 0)
            qout.append(
                dict(
                    harness=k,
                    model=m,
                    arm=a,
                    run=i + 1,
                    position=j,
                    id=q,
                    points=last["points"],
                    correct=int(last["correct"]),
                    queries=num,
                    timeout=sum(
                        "ERROR: query exceeded 10s timeout" in x["observation"]
                        for x in t
                    ),
                    drafts=drafts,
                    recalled=hits,
                    shown=int(shown),
                    episode=episode,
                    session_count=len(current_sessions),
                    file_calls=len(tools),
                    file_errors=sum(not t.get("ok") for t in tools),
                    memory_written=int(nat and snapshot["changed"]),
                    memory_prior=int(nat and bool(prev)),
                    memory_reads=sum(
                        x.get("name") == "Read"
                        and x.get("inside", False)
                        and bool(x.get("ok"))
                        for x in tools
                    ),
                )
            )
        if not final:
            return qout
        met = read(p / "metrics.json")

        def total(key):
            return sum(x[key] for x in qout)

        assert len(allsteps) == len(qout) == met["total_questions"] == 40 and met[
            "correct"
        ] == total("correct")
        assert (
            met["total_queries"] == total("queries")
            and abs(met["score"] - total("points") / 600) < 1e-8
        )
        wires = rows(p / "wire.jsonl")
        good = [x for x in wires if x["status"] == 200]
        assert all(x["match"] or not x.get("actual") for x in good)
        assert all(x["model"] == models[m] for x in wires)
        agent = sum((x.get("n_in") or 0) + (x.get("n_out") or 0) for x in good)
        assert agent > 0

        def usage(emb):
            return (
                sum(
                    x["usage"]["total_tokens"]
                    for x in self.used[sid]
                    if x["emb"] == emb
                )
                if pm
                else 0
            )

        chat, emb = usage(False), usage(True)
        r = dict(
            harness=k,
            model=m,
            arm=a,
            run=i + 1,
            reward=total("points") / 600,
            points=total("points"),
            correct=total("correct"),
            sql=total("queries"),
            sql_timeout=total("timeout"),
            agent_tokens=agent,
            chat=chat,
            emb=emb,
            tokens=agent + chat + emb,
            usd=(agent * rates[m] + chat * rates["ds"]) / 1e6,
            writes=len(receipt),
            drafts=total("drafts"),
            shown=total("shown"),
            calls=len(good),
            errors=len(wires) - len(good),
            resumes=len(rows(p / "resumes.jsonl")),
            repairs=len(rows(p / "repairs.jsonl")),
            dsml=len(rows(p / "dsml.jsonl")),
            partial=len(list(p.glob("partial-*.json"))),
            unmetered=sum(not x.get("usage") for x in good),
            space=sid or "",
            api=",".join(sorted({x["path"] for x in good})),
            actual=",".join(sorted({x.get("actual") or "?" for x in good})),
            splits=sum(x["session_count"] > 1 for x in qout),
        )
        r.update(
            memory_changes=total("memory_written"),
            file_calls=total("file_calls"),
            file_errors=total("file_errors"),
            tool_limit_hits=len(rows(p / "tool-cap.jsonl")),
        )
        return r, qout

"""Offline verification of ICLSystem runs. No LLM calls."""

from settings import REV
from pathlib import Path
import collections as C
import json
import hashlib
import random

D = Path(__file__).resolve().parent
REPORT = D / "report"
BENCH = "5f8c50eb1e84b2eda2ef4faff757dfc812a0ea26"
NAMES = {"ds": "deepseek-v4.1-flash-1017", "luna": "gpt-6-luna"}
ACTUAL = {
    "ds": ["deepseek-v4.1-flash-1017", "deepseek-v4-1-flash-261017"],
    "luna": ["gpt-6-luna", "gpt-6-luna-2026-09-22"],
}
RATES = {"ds": 0.102, "luna": 0.106}


def read(f):
    return json.loads(f.read_text())


def records(f):
    return (
        [json.loads(x) for x in f.read_text().splitlines() if x] if f.exists() else []
    )


def expected(i):
    a = list(range(1, 21))
    b = list(range(101, 121))
    for salt, items in zip([410917, 910357], [a, b]):
        random.Random(42 + salt + i * 100003).shuffle(items)
    return a + b


def digest(v):
    return hashlib.sha256(json.dumps(v, ensure_ascii=False).encode()).hexdigest()


def one(p, label, i, final):
    cfg = read(p / "config.json")
    a = cfg["arm"]
    assert p.name == f"{label}-{a}-r{i}"
    pm = a == "full"
    if pm:
        assert (
            cfg["embedding"] == "bge-m3"
            and cfg["memos"] == (D / "revision.txt").read_text().strip()
        )
    else:
        assert cfg["memos"] is None and not (p / "space.json").exists()
    info = records(p / "search.jsonl")
    assert (
        cfg["benchmark"],
        cfg["model"],
        cfg["seed"],
        cfg["run_index"],
        cfg["system"],
        cfg["schedule"],
        cfg["reset_between_instances"],
    ) == (BENCH, NAMES[label], 42, i, "icl", "default", a != "icl")
    state = read(p / "state.json")
    trace = state["traces"]
    order = expected(i)
    answers = []
    history = []
    prev_trunc = 0
    byq = []
    for ix, t in enumerate(trace, 1):
        j = len(answers) + 1
        assert int(t["qid"]) == order[j - 1] and t["j"] == j and t["idx"] == ix
        if not byq and a != "icl":
            history = []
            prev_trunc = 0
        prefix = ""
        if pm and not byq:
            block = info[j - 1]["inject"]
            if block:
                prefix = (
                    "Project memory from previous questions (historical, verify against the live database):\n"
                    + block
                    + "\n\n"
                )
        assert prefix == t["prefix"]
        history.append(dict(role="user", content=prefix + t["prompt"]))
        req = ix if a == "icl" else len(byq) + 1
        r = t["wire"]
        assert (
            r["model"] in ACTUAL[label]
            and r["status"] == 200
            and r["req"] == req == t["req"]
            and r["j"] == j
        )
        assert r["n_in"] > 0 and r["n_out"] >= 0
        assert 1 <= r["nmsg"] <= len(history)
        history = history[-r["nmsg"] :]
        assert digest(history) == r["prompt_hash"], (p, ix)
        data = t["action"]
        history.append(
            dict(
                role="assistant",
                content=json.dumps(data, ensure_ascii=False, separators=(",", ":")),
            )
        )
        if t["observation"].strip():
            history.append(
                dict(role="user", content="FEEDBACK: " + t["observation"].strip())
            )
        history = history[-t["kept"] :]
        assert (
            t["truncated"] >= prev_trunc and len(history) + t["truncated"] == req * 3
        ), (p, ix)
        prev_trunc = t["truncated"]
        byq.append(t)
        if not t["done"]:
            continue
        act = data["action"].strip().upper()
        success = ": CORRECT!" in t["observation"]
        queries = sum(x["action"]["action"].strip().upper() == "QUERY" for x in byq)
        assert (
            queries == t["queries"]
            and success == t["correct"]
            and t["points"] == (15 - queries if success else 0)
        )
        assert act == "ANSWER" or (
            "budget exceeded" in t["observation"] and queries == 16
        )
        answers.append(
            dict(
                model=label,
                arm=a,
                run=i + 1,
                position=j,
                id=int(t["qid"]),
                stage=1 if j <= 20 else 2,
                timeout=sum(
                    "ERROR: query exceeded 10s timeout" in x["observation"] for x in byq
                ),
                correct=int(success),
                queries=queries,
                points=t["points"],
                submitted=data["content"] if act == "ANSWER" else "",
                exhausted=int(queries > 15),
                calls=len(byq),
                tokens=sum(x["wire"]["n_in"] + x["wire"]["n_out"] for x in byq),
                first_context=byq[0]["wire"]["n_in"],
                cumulative_trunc=t["truncated"],
            )
        )
        byq = []
    assert history == state["messages"]
    if not final:
        return len(answers)
    assert not byq and len(answers) == 40
    metrics = read(p / "metrics.json")
    points = sum(q["points"] for q in answers)
    correct = sum(q["correct"] for q in answers)
    sql = sum(q["queries"] for q in answers)
    assert (
        metrics["correct"] == correct
        and metrics["total_queries"] == sql
        and metrics["total_questions"] == 40
        and metrics["variant_id"] == "schema_drift"
    )
    assert (
        abs(metrics["score"] - points / 600) < 1e-9
        and abs(metrics["accuracy"] - correct / 40) < 1e-9
    )
    assert metrics["loss_curve"] == [15 - q["points"] for q in answers]
    wire = records(p / "wire.jsonl")
    for ix, row in enumerate(wire):
        if row["status"] != 200:
            assert any(
                x["status"] == 200
                and (x["req"], x["j"], x["prompt_hash"])
                == (row["req"], row["j"], row["prompt_hash"])
                for x in wire[ix + 1 :]
            )
    good = [x for x in wire if x["status"] == 200]
    assert all(x["model"] in ACTUAL[label] for x in good)
    kept = C.Counter(json.dumps(x["wire"], sort_keys=True) for x in trace)
    allgood = C.Counter(
        json.dumps({k: v for k, v in x.items() if k != "ts"}, sort_keys=True)
        for x in good
    )
    assert not kept - allgood
    tok = sum(x["n_in"] + x["n_out"] for x in good)
    result = dict(
        model=label,
        arm=a,
        run=i + 1,
        reward=points / 600,
        correct=correct,
        accuracy=correct / 40,
        points=points,
        sql=sql,
        pre=sum(q["points"] for q in answers[:20]) / 300,
        post=sum(q["points"] for q in answers[20:]) / 300,
        over=sum(q["exhausted"] for q in answers),
        calls=len(trace),
        truncated=trace[-1]["truncated"],
        first_trunc=next((x["j"] for x in trace if x["truncated"]), None),
        peak=max(x["n_in"] for x in good),
        tokens=tok,
        usd=tok * RATES[label] / 1e6,
        errors=len(wire) - len(good),
        extra_200=len(good) - len(trace),
        resumes=len(records(p / "resumes.jsonl")),
    )
    return result, answers


def verify(p, m, i, a, usage, extract, spaces, final):
    v = one(p, m, i, final)
    if final:
        r, q = v
    else:
        q = []
    mem = a == "full"
    searches = records(p / "search.jsonl")
    raw = {x["j"]: x for x in records(p / "recall.jsonl")}
    accepted = records(p / "accepted.jsonl")
    writes = records(p / "memory.jsonl")
    tools = records(p / "tool-input.jsonl")
    if not mem:
        assert not any((raw, accepted, writes, searches, tools))
    if mem and final:
        assert (
            len(raw)
            == len(accepted)
            == len(writes)
            == len(searches)
            == len(tools)
            == 40
        )
    sid = read(p / "space.json")["space_id"] if mem else None
    if sid:
        assert sid not in spaces
        spaces.add(sid)
    logs = usage.get(sid, []) if mem else []
    t = read(p / "state.json")["traces"]
    counts = C.Counter()
    for j, (s, w, acc, tool) in enumerate(zip(searches, writes, accepted, tools), 1):
        ans = [x for x in t if x["j"] == j]
        assert (
            ans[-1]["done"]
            and s["index"] == acc["index"] == w["index"] == j
            and s["ts"] <= ans[0]["ts"] <= ans[-1]["ts"] <= acc["ts"] <= w["ts"]
        )
        if j > 1:
            assert writes[j - 2]["ts"] <= s["ts"] - s["seconds"] + 0.001
            assert any(
                x["emb"]
                and x["route"] == "/product/search"
                and s["ts"] - s["seconds"] - 0.001 <= x["t"] <= s["ts"]
                and x["model"] == x["response_model"] == "bge-m3"
                for x in logs
            )
        assert (
            acc["task"] == w["task"] == w["status"]["task_id"]
            and w["status"]["status"] == "completed"
        )
        assert (
            w["conversation"]
            == acc["conversation"]
            == tool["conversation"]
            == sid + "-q" + str(j)
        )
        assert not w["flush"]["pending_episode_ids"]
        (ep,) = w["status"]["memory_views"]["project"]["metrics"]["episodes"]
        assert ep["space_id"] == sid and ep["turns"] == 1
        episode = ep["episode_id"]
        assert episode in extract and extract[episode]["space"] == sid
        n = sum(x["kind"] == "experience" for x in extract[episode]["drafts"])
        msg = tool["messages"]
        assert (
            len(msg) == 1 + 2 * len(ans)
            and msg[0]["role"] == "user"
            and msg[0]["content"]
            == s["query"]
            == raw[j]["query"]
            == ans[0]["prompt"].split("You have access to a SQLite database")[0].strip()
        )
        for k, x in enumerate(ans):
            assistant, obs = msg[2 * k + 1 : 2 * k + 3]
            assert (
                assistant["role"] == "assistant"
                and obs["role"] == "tool"
                and assistant["tool_calls"][0]["id"] == obs["tool_call_id"]
            )
            assert assistant["content"] == (
                x["action"]["action"].strip().upper() + ": " + x["action"]["content"]
            ).replace("\0", r"\x00")
            fb = x["observation"]
            assert obs["content"] == (
                fb if len(fb) <= 5000 else fb[:5000] + "\n[truncated in memory]"
            ).replace("\0", r"\x00")
        parts = []
        visible = False
        pm = raw[j]["pm"]
        if j == 1:
            assert not any(pm.values())
        for cat in (
            "decisions",
            "experiences",
            "timelines",
            "episodes",
            "messages",
            "topics",
        ):
            if cat == "experiences" and a == "noexp":
                continue
            for x in pm[cat] or []:
                assert x.get("space_id") in (None, sid)
                body = (
                    x.get("content")
                    or x.get("summary")
                    or x.get("name")
                    or x.get("title")
                )
                if body:
                    if (
                        cat == "experiences"
                        and len("\n".join(parts)) + bool(parts) + len(cat) + 2 < 12000
                    ):
                        visible = True
                    parts.append(cat + ": " + str(body))
        assert "\n".join(parts)[:12000] == s["inject"]
        assert ("experiences" in s["hits"]) == (a == "full")
        counts.update(
            drafts=n,
            produced=int(n > 0),
            hit=int(bool(pm["experiences"])),
            shown=int(visible),
            formation_fail=int(
                w["flush"].get("formation", {}).get("reason")
                == "FORMATION_MODEL_UNAVAILABLE"
            ),
        )
        if final:
            q[j - 1].update(
                experience_drafts=n,
                recalled=len(pm["experiences"] or []),
                visible=int(visible),
                episode=episode,
            )
    if not final:
        return v
    for x in q:
        if not mem:
            x.update(experience_drafts=0, recalled=0, visible=0, episode="")
    chat = sum(x["usage"]["total_tokens"] for x in logs if not x["emb"])
    emb = sum(x["usage"]["total_tokens"] for x in logs if x["emb"])
    r.update(
        agent_tokens=r["tokens"],
        chat=chat,
        emb=emb,
        sql_timeout=sum(x["timeout"] for x in q),
        writes=len(writes),
        **{
            key: counts[key]
            for key in ["drafts", "produced", "hit", "shown", "formation_fail"]
        },
    )
    r["tokens"] += chat + emb
    r["usd"] += chat * RATES["ds"] / 1e6
    return r, q




def icl(v, p, m, a, i, final=True):
    sid = read(p / "space.json")["space_id"] if a == "full" else None

    cfg = read(p / "config.json")
    assert cfg["provider_mode"] == "litellm_chat" and cfg["memos"] == (
        REV if a == "full" else None
    )
    result = verify(p, m, i, a, v.used, v.ex, v.spaces, final)
    if not final:
        return result
    r, q = result
    if sid:
        assert (
            v.routes[sid]["/product/add"] == 40
            and v.routes[sid]["/product/search"] >= 40
        )
    state = read(p / "state.json")["traces"]
    first = {t["j"]: (t["qid"], t["prompt"]) for t in reversed(state)}
    for j, (qid, prompt) in first.items():
        ref = v.refs[str(i)][j - 1]
        assert (
            ref["qid"] == qid
            and hashlib.sha256(prompt.encode()).hexdigest() == ref["prompt_sha256"]
        )
    r.update(
        unmetered=0,
        harness="icl",
        space=sid,
        api="/v1/chat/completions",
        actual=",".join(sorted({t["wire"]["model"] for t in state})),
    )
    r["calls"] += r["extra_200"]
    for x in q:
        if sid:
            eid = x["episode"]
            assert eid not in v.episodes
            v.episodes.add(eid)
        x.update(
            harness="icl",
            drafts=x.pop("experience_drafts"),
            shown=x.pop("visible"),
            id=str(x["id"]),
        )
    return r, q

"""StateMem with the original encoder and state transition logic. The task runner consumes the rendered state."""

import os, json, time, threading, hashlib
from pathlib import Path
from _common import api_key, base_url, llm_model
import urllib.request

DS = llm_model()
from teamstatebench.config import MEMORY_MODEL
from teamstatebench.study_io import write_json
from teamstatebench.systems import sanitize
from _study.statemem import StateMem
from _study.statemem.llm import STRUCTURED_SYSTEM
from _study.statemem.prompts import RECOMPUTE_GUIDANCE
from _study.statemem.encoder import _parse_json


def sha(x):
    return hashlib.sha256(x.encode()).hexdigest()


def load(f):
    return json.loads(f.read_text())


def turns(messages, date):
    # One state update for each user-initiated turn, with all assistant messages/tool events.
    # Author's _render_turn reads only the first 500 characters per message. Never split messages.
    group = []
    for m in messages:
        role = m["role"]
        if role == "user" and group:
            yield group
            group = []
        s = sanitize(m["content"].replace(chr(0), ""))
        group.append(dict(content=s, role=role, source=role, date=date))
    if group:
        yield group


class Memory:
    whole_session = True
    volatile = True

    def __init__(self):
        self.root = Path(os.environ["TSB_MEM_DIR"])
        self.bygroup = {}
        self.local = threading.local()
        self.secret = api_key()
        self.lanes = threading.BoundedSemaphore(16)

    def llm(self, prompt):
        f = self.local.path
        d = sha(prompt)
        if f.exists():
            data = load(f)
            assert data["prompt"] == d
            return data["result"]
        if os.getenv("TSB_OFFLINE"):
            raise RuntimeError("Missing cached state update")
        req = dict(
            model=DS,
            messages=[dict(role="system", content=STRUCTURED_SYSTEM), dict(role="user", content=prompt)],
            temperature=0,
        )
        if DS == MEMORY_MODEL:
            req["thinking"] = {"type": "disabled"}
        payload = json.dumps(req, ensure_ascii=False).encode()
        with self.lanes:
            for attempt in range(4):
                start = time.time()
                req = urllib.request.Request(
                    base_url() + "/chat/completions",
                    payload,
                    {"Authorization": "Bearer " + self.secret, "Content-Type": "application/json"},
                )
                try:
                    with urllib.request.urlopen(req, timeout=575) as response:
                        obj = json.load(response)
                    item = obj["choices"][0]
                    reply = item["message"]["content"] or ""
                    parsed = _parse_json(reply, "{", "}", {})
                    if (
                        not isinstance(parsed, dict)
                        or not ("add" in parsed or "supersede" in parsed)
                        or item.get("finish_reason") == "length"
                    ):
                        raise ValueError("incomplete state JSON")
                    for field in ("add", "supersede"):
                        if not isinstance(parsed.get(field, []), list) or not all(
                            isinstance(x, dict) for x in parsed.get(field, [])
                        ):
                            raise ValueError("state JSON type")
                    write_json(
                        f,
                        dict(
                            prompt=d,
                            result=reply,
                            ts=start,
                            sec=time.time() - start,
                            model=obj.get("model"),
                            usage=obj.get("usage"),
                            attempt=attempt,
                        ),
                    )
                    return reply
                except Exception as e:
                    why = str(e) if type(e) == RuntimeError else type(e).__name__
                    write_json(
                        f.with_suffix(".failed-" + str(attempt) + "-" + str(time.time_ns())),
                        dict(prompt=d, ts=start, error=why),
                    )
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)

    def ingest(self, g, sid, date, messages):
        if g not in self.bygroup:
            enc = StateMem(self.llm)
            enc.reset(g)
            self.bygroup[g] = enc
        enc = self.bygroup[g]
        dest = self.root / g / sid
        for j, entries in enumerate(turns(messages, date)):
            self.local.path = dest / (str(j) + ".json")
            # StateMem.flush transitions without the catch-all that would silently discard encoder failures.
            idx = enc._turn_idx
            sources = {v["source"] for v in entries}
            enc._encoder.update(
                enc.store, entries, idx, turn_source=next(iter(sources)) if len(sources) == 1 else None
            )
            enc._rechecker.step(enc.store, idx, "\n".join(x["content"][:500] for x in entries))
            for u in enc.store.all_units():
                if u.source_turn == idx and date:
                    u.metadata.setdefault("date", date)
            enc._turn_idx += 1
        end = dest / "snapshot.json"
        snap = enc.snapshot()
        if end.exists():
            assert load(end) == snap
        else:
            write_json(end, snap)

    write = ingest

    def query(self, g, text):
        enc = self.bygroup[g]
        block = enc.store.render()
        return (
            "## Tracked state from prior sessions:\n"
            + (block or "(no state)")
            + "\n\n"
            + RECOMPUTE_GUIDANCE
        )


def create():
    return Memory()

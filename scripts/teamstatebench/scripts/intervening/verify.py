"""Verify the four-class extension against the 36 clean timelines prepared by prepare_base.py.

Reads only local data. Requires tiktoken for an independent token recount.
Reports the unchanged class rows and the number of unique merged tasks.
"""

from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

import tiktoken

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from teamstatebench import data as D, protocol as P, runner  # noqa: E402


def short(timeline):
    return timeline["id"]


def base_only(timeline):
    core = [s for s in timeline["order"] if "background_id" not in timeline["slots"][s]]
    return dict(timeline, order=core, slots={s:timeline["slots"][s] for s in core})


def original_row(r):
    return dict(r, slots=[s for s in r["slots"] if "background_id" not in s])


def combined(d, key):
    timeline = d["timelines"][key]
    if timeline["class"] != "team_update":
        return timeline
    twin = d["timelines"]["personal_interference/" + timeline["id"]]
    assert (timeline["slots"],timeline["order"],timeline["entries"]) == (twin["slots"],twin["order"],twin["entries"])
    labels = {n:dict(e) for n,e in timeline["expected"].items()}
    for n, e in twin["expected"].items():
        row = labels.setdefault(n,{})
        assert row.keys().isdisjoint(e.keys())
        row.update(e)
    return dict(timeline,expected=labels)


def oracle(d, timeline, s, task):
    proxy = runner.Runner.__new__(runner.Runner)
    proxy.oracle, proxy.data = True, d
    injection = proxy.query(timeline, s, task).replace("\0","")
    assert injection and injection.strip()
    return P.task_message(D.workspace(timeline),timeline["repo"],timeline["slots"][s]["name"],task,injection)


def verify(base, current):
    d = D.load(str(current))
    original = D.load(str(base))
    assert not D.check(d) and not D.check(original)
    assert (base/"instances.json").read_bytes() == (current/"instances.json").read_bytes()
    cfg = json.loads((current/"intervening"/"manifest.json").read_text(encoding="utf-8"))
    assert cfg["original_protocol_sha256"] == hashlib.sha256((base/"protocol_digest.json").read_bytes()).hexdigest()
    assert (base/"timeline_ids.json").read_bytes() == (current/"timeline_ids.json").read_bytes()
    assert cfg["tokenizer"] == "o200k_base"
    enc = tiktoken.get_encoding("o200k_base")
    assert set(d["timelines"]) == set(original["timelines"]) and len(d["timelines"]) == 48
    levels, placements, seen, tags = [], 0, set(), Counter()
    for key, timeline in d["timelines"].items():
        old = original["timelines"][key]
        assert base_only(timeline) == old and D.workspace(timeline) == D.workspace(old)
        session = d["sessions"][key]
        assert original_row(session) == original["sessions"][key]
        assert [slot for op,slot in D.steps(timeline) if op=="test"] == timeline["tests"]
        original_steps = [(op,s) for op,s in D.steps(timeline) if "background_id" not in timeline["slots"][s]]
        assert original_steps == D.steps(old)
        frozen = {s["slot"]:s for s in session["slots"]}
        if timeline["class"]=="personal_interference":
            match = d["sessions"]["team_update/"+timeline["id"]]
            assert session["slots"] == match["slots"]
            continue
        assert timeline["id"] not in seen
        seen.add(timeline["id"])
        blocks = list(cfg["timelines"][timeline["id"]])
        block, previous, count = [], None, 0
        for name in timeline["order"]:
            if "background_id" in timeline["slots"][name]:
                assert name not in timeline["tests"] and previous not in timeline["tests"]
                assert timeline["slots"][name]["date"] == timeline["slots"][previous]["date"]
                block.append(frozen[name])
                continue
            if name in timeline["tests"] and previous not in timeline["tests"]:
                assert block and previous is not None
                spec = blocks[count]
                count += 1
                ids = [x["background_id"] for x in block]
                assert (spec["after"],spec["before"],spec["phase"],spec["sessions"]) == (previous,name,count,ids)
                tags.update(ids)
                placements += len(block)
                full = [c for s in block for _,c in P.session_messages(s, max_chars=0)]
                assert full == [c for s in block for _,c in D.slot_messages(s)]
                text = "\n".join(full)
                assert hashlib.sha256(text.encode()).hexdigest() == spec["sha256"]
                ids = enc.encode(text,disallowed_special=())
                assert len(ids)==spec["tokens"] and 128000 <= len(ids) <= 160000
                assert all(marker not in text for marker in ("<team_memory>", "PR TITLE:", "PR DESCRIPTION:"))
                # The newest 120k tokens begin inside this write-only block.
                # Any following tasks in this phase can only push older source material farther away.
                assert len(ids)>120000
                levels.append(len(ids))
                block = []
            else:
                assert not block
            previous = name
        assert not block and count == len(blocks)
    assert len(seen)==len(cfg["timelines"])==36 and len(tags)==48 and len(levels)==58
    tasks = {(r["timeline_id"],r["task_id"]): r for r in original["tasks"]}
    hashes = {}
    class_count = 0
    for t in d["tasks"]:
        key, name, text = t["timeline_id"], t["task_id"], t["task_prompt"]
        timeline, old = d["timelines"][key], original["timelines"][key]
        visible = [s for s in t["visible_slots"] if "background_id" not in timeline["slots"][s]]
        assert dict(t,visible_slots=visible)==tasks[key,name]
        assert len(visible) < len(t["visible_slots"])
        assert oracle(d,timeline,name,text) == oracle(original,old,name,text)
        class_count+=1
        if timeline["class"] == "personal_interference":
            assert d["timelines"]["team_update/"+timeline["id"]]["tests"]==timeline["tests"]
            continue
        joint = combined(d,key)
        msg = oracle(d,joint,name,text)
        assert msg == oracle(original,combined(original,key),name,text)
        hashes[timeline["id"]+"/"+name] = hashlib.sha256(msg.encode()).hexdigest()
    assert class_count==len(tasks)==265 and len(hashes)==205
    report = dict(timelines=len(seen), windows=len(levels), inserted_sessions=placements, bank=len(tags),
                  class_oracle_messages=class_count, merged_oracle_messages=len(hashes), original_protocol_unchanged=True,
                  min_tokens=min(levels), median_tokens=statistics.median(levels), max_tokens=max(levels),
                  oracle_sha256=hashes)
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--data",type=Path,default=ROOT/"data")
    parser.add_argument("--report",type=Path)
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Use normal Python mode")
    audit=verify(args.base,args.data)
    if args.report:
        args.report.write_text(json.dumps(audit,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print({k:v for k,v in audit.items() if k!="oracle_sha256"})

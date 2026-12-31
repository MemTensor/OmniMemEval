"""Build the long-gap release from the 36 clean timelines prepared by prepare_base.py.

No model output, gold entries, model identifiers, or pilot selection are read by
the scheduler. The existing prompts, expected mappings and original dates are
carried through verbatim. All newly scheduled sessions are frozen write slots.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
from pathlib import Path
import shutil
import sys

import tiktoken

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from teamstatebench import data as D, protocol as P  # noqa: E402

SEED = 20261219
TOKENIZER = "o200k_base"
TARGET = 136000
LOW, HIGH = 128000, 160000
ENC = tiktoken.get_encoding(TOKENIZER)
MEMBERS = (("A", "Alex"), ("B", "Blake"), ("C", "Casey"))


def count(s):
    return len(ENC.encode(s, disallowed_special=()))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write(path, obj, **kwargs):
    path.write_text(json.dumps(obj, ensure_ascii=False, **kwargs) + "\n", encoding="utf-8")


def write_lines(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)


def order_for(timeline_id, names):
    return sorted(names, key=lambda name: hashlib.sha256(f"{SEED}|{timeline_id}|{name}".encode()).digest())


def prior_digest(timeline_id, slots):
    sha = hashlib.sha256()
    chars = writes = 0
    for s in slots:
        for unit, batch in P.write_units(f"{timeline_id}-{s['slot']}", D.slot_messages(s)):
            writes += 1
            chars += sum(len(c) for _, c in batch)
            sha.update(json.dumps([unit, s["date"], batch], ensure_ascii=False).encode())
    return dict(chars=chars, sha256=sha.hexdigest(), writes=writes)


def inject(timeline, row, pool, size):
    timeline_id = timeline["id"]
    order = timeline["order"]
    meta = timeline["slots"]
    tests = set(timeline["tests"])
    old = {s["slot"]:s for s in row["slots"]}
    assert all("background_id" not in s for s in old.values())
    assert list(old) == [s for s in order if s not in tests]
    deck = iter(order_for(timeline_id, pool))
    office = D.workspace(timeline) == "work"
    schedule, catalog, frozen, blocks = [], {}, [], []
    for i, slot in enumerate(order):
        if slot in tests and i > 0 and order[i-1] not in tests:
            anchor = order[i-1]
            day = meta[anchor]["date"]
            phase = len(blocks) + 1
            refs, body = [], []
            estimate = 0
            while estimate < TARGET:
                ref = next(deck, None)
                if ref is None:
                    raise ValueError(f"{timeline_id}: not enough unique background sessions")
                name = f"X{phase:02d}{len(refs)+1:02d}"
                member, human = MEMBERS[(phase+len(refs)) % len(MEMBERS)]
                m = dict(date=day, member=member, name=human, background_id=ref)
                if office:
                    m["work"] = timeline_id
                s = dict(slot=name, **m, outcome=None)
                schedule.append(name)
                catalog[name] = m
                refs.append(ref)
                frozen.append(s)
                hydrated = dict(s, turns=pool[ref])
                raw = P.session_messages(hydrated, max_chars=0)
                if D.slot_messages(hydrated) != raw:
                    raise ValueError(f"{ref} would be clipped under default message limits")
                body.extend(c for _, c in raw)
                estimate += size(ref, day, member, human)
            text = "\n".join(body)
            tokens = count(text)
            assert LOW <= tokens <= HIGH, (timeline_id, phase, tokens)
            blocks.append(dict(phase=phase, after=anchor, before=slot, sessions=refs, tokens=tokens,
                               sha256=hashlib.sha256(text.encode()).hexdigest()))
        schedule.append(slot)
        catalog[slot] = meta[slot]
        if slot in old:
            frozen.append(old[slot])
    assert blocks and len(tests) == len(timeline["tests"])
    timeline["order"], timeline["slots"] = schedule, catalog
    row["slots"] = frozen
    return blocks


def build(src, bank, out):
    if out.exists():
        raise FileExistsError("Choose a fresh output directory")
    if (src/"intervening"/"manifest.json").exists():
        raise ValueError("Expected data without intervening sessions")
    original = json.loads((src/"protocol_digest.json").read_text(encoding="utf-8"))
    rows = read_lines(bank)
    pool = {r["id"]:r["turns"] for r in rows}
    assert len(pool) == len(rows) == 48
    (out/"intervening").mkdir(parents=True)
    shutil.copyfile(bank, out/"intervening"/"sessions.jsonl")
    shutil.copyfile(src/"instances.json", out/"instances.json")
    shutil.copyfile(src/"timeline_ids.json", out/"timeline_ids.json")

    @functools.lru_cache(maxsize=None)
    def size(ref, date, member, name):
        stub = dict(turns=pool[ref], date=date, member=member, name=name)
        return count("\n".join(c for _,c in D.slot_messages(stub)))

    manifest = dict(format="teamstatebench-intervening-v1", seed=SEED, tokenizer=TOKENIZER,
                    target=TARGET, min_tokens=LOW, max_tokens=HIGH,
                    source="authored maintenance exercises with captured subprocess output",
                    bank_sha256=digest(bank), original_protocol_sha256=digest(src/"protocol_digest.json"),
                    timelines={}, placements={})
    digests = {}
    for cls in D.CLASSES:
        parent = out/cls
        parent.mkdir()
        timelines = json.loads((src/cls/"timelines.json").read_text(encoding="utf-8"))
        sessions = read_lines(src/cls/"sessions.jsonl")
        tasks = read_lines(src/cls/"tasks.jsonl")
        by_key = {r["timeline_id"]: r for r in sessions}
        lookup = {}
        count_before = count_extra = 0
        for timeline in timelines:
            timeline_id = timeline["id"]
            key = D.session_key(timeline)
            row = by_key[key]
            count_before += len(row["slots"])
            assert prior_digest(timeline_id, row["slots"]) == original[timeline_id]
            lookup[key] = timeline
            blocks = inject(timeline, row, pool, size)
            assert manifest["timelines"].setdefault(timeline_id, blocks) == blocks
            count_extra += sum(len(b["sessions"]) for b in blocks)
            slots = [dict(s, turns=pool[s["background_id"]]) if "background_id" in s else s for s in row["slots"]]
            sha = prior_digest(timeline_id, slots)
            assert digests.setdefault(timeline_id, sha) == sha
        for task in tasks:
            timeline = lookup[task["timeline_id"]]
            prefix = timeline["order"][:timeline["order"].index(task["task_id"])]
            assert task["visible_slots"] == [s for s in prefix if "background_id" not in timeline["slots"][s]]
            task["visible_slots"] = prefix
        manifest["placements"][cls] = dict(original=count_before, intervening=count_extra, total=count_before+count_extra)
        (parent/"timelines.json").write_text(json.dumps(timelines, ensure_ascii=False), encoding="utf-8")
        write_lines(parent/"sessions.jsonl", sessions)
        write_lines(parent/"tasks.jsonl", tasks)
        print(cls, manifest["placements"][cls], flush=True)
    assert len(digests) == 36 and sum(map(len, manifest["timelines"].values())) == 58
    write(out/"intervening"/"manifest.json", manifest, indent=2, sort_keys=True)
    write(out/"protocol_digest.json", digests, indent=1, sort_keys=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--bank",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without optimization so checks remain enabled")
    build(args.base, args.bank, args.out)

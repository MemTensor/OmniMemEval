"""Checks for the controlled intervening-history condition, without a model or network."""

from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from teamstatebench import data, protocol, systems  # noqa: E402

BANK = ROOT / "data" / "intervening"
META = json.loads((BANK / "manifest.json").read_bytes())


@pytest.fixture(scope="module")
def pack():
    return data.load(str(ROOT / "data"))


def test_only_history_grows(pack):
    assert not data.check(pack)
    assert len(pack["timelines"]) == 48
    assert len(pack["tasks"]) == 265
    assert all(row["timeline_id"] == key for key, row in pack["sessions"].items())
    assert all(t["tasks_in_timeline"] == len(pack["timelines"][t["timeline_id"]]["tests"])
               for t in pack["tasks"])
    assert len({(t["timeline_id"].split("/")[1], t["task_id"]) for t in pack["tasks"]}) == 205
    assert sum(len(row) for timeline in pack["timelines"].values() for row in timeline["expected"].values()) == 621
    assert len(META["timelines"]) == 36
    assert sum(map(len, META["timelines"].values())) == 58
    actual = {cls: sum(len(r["slots"]) for r in section["sessions"].values())
              for cls, section in pack["classes"].items()}
    assert actual == dict(team_update=455, personal_interference=455, team_recall=279, team_handoff=223)
    assert actual == {cls: v["total"] for cls, v in META["placements"].items()}


def test_every_phase_and_shared_timeline(pack):
    uses = Counter()
    for key, timeline in pack["timelines"].items():
        sessions = pack["sessions"][key]["slots"]
        if timeline["class"] == "personal_interference":
            twin = f"team_update/{timeline['id']}"
            assert sessions == pack["sessions"][twin]["slots"]
            assert timeline["order"] == pack["timelines"][twin]["order"]
            assert timeline["slots"] == pack["timelines"][twin]["slots"]
            continue
        extras = {s["slot"]:s for s in sessions if "background_id" in s}
        assert set(extras).isdisjoint(timeline["tests"])
        assert len({s["background_id"] for s in extras.values()}) == len(extras)
        base = [s for s in timeline["order"] if s not in extras]
        boundaries = [(a,b) for a,b in zip(base,base[1:]) if a not in timeline["tests"] and b in timeline["tests"]]
        blocks = META["timelines"][timeline["id"]]
        assert boundaries == [(b["after"],b["before"]) for b in blocks]
        assert boundaries
        used = []
        for a,b in zip(base,base[1:]):
            names = timeline["order"][timeline["order"].index(a)+1:timeline["order"].index(b)]
            if (a,b) not in boundaries:
                assert not names
                continue
            spec = blocks[boundaries.index((a,b))]
            assert [extras[n]["background_id"] for n in names] == spec["sessions"]
            assert all(timeline["slots"][n]["date"] == timeline["slots"][a]["date"] for n in names)
            body = "\n".join(c for s in names for _,c in data.slot_messages(extras[s]))
            assert hashlib.sha256(body.encode()).hexdigest() == spec["sha256"]
            assert 128000 <= spec["tokens"] <= 160000
            used.extend(names)
            uses.update(spec["sessions"])
        assert used == list(extras)
        assert all(op == "write" for op,s in data.steps(timeline) if s in extras)
    assert len(uses)==48 and sum(uses.values())==787


def test_recorded_commands_and_outputs():
    raw = (BANK/"sessions.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == META["bank_sha256"]
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == len({r["id"] for r in rows}) == 48
    for r in rows:
        example = dict(r, member="C", name="Casey", date="2026-06-12")
        assert protocol.session_messages(example, max_chars=0) == data.slot_messages(example)
        assert len(r["turns"]) == 2
        for t in r["turns"]:
            tools = [e for e in t["events"] if e["type"]=="tool_call"]
            assert tools and all(e["exit_code"]==0 and e["command"] and e["output"] for e in tools)
            assert t["final_reply"]==t["events"][-1]["text"]
        assert "160 passed, 0 failed" in tools[-2]["output"]


def test_unresolved_and_damaged_references_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unresolved"):
        protocol.session_messages({"background_id":"missing"})
    dest = tmp_path / "intervening"
    dest.mkdir()
    (dest/"manifest.json").write_bytes((BANK/"manifest.json").read_bytes())
    (dest/"sessions.jsonl").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="corrupted"):
        data._background(str(tmp_path))


def test_background_session_objects_are_independent(pack):
    first = {}
    for row in pack["sessions"].values():
        for s in row["slots"]:
            if "background_id" in s:
                a = first.setdefault(s["background_id"],s)
                if a is not s:
                    assert a["turns"] == s["turns"]
                    assert a["turns"][0]["events"] is not s["turns"][0]["events"]
                    return
    pytest.fail("No shared session found")


def test_db_oracle_only_reads_the_original_note(pack):
    for timeline_id in ("DB-01",):
        row = pack["sessions"]["team_handoff/"+timeline_id]
        orig = dict(row, slots=[s for s in row["slots"] if "background_id" not in s])
        assert [s["slot"] for s in orig["slots"]]==["M1","M2"]
        assert systems.db_oracle_text(row)==systems.db_oracle_text(orig)


def test_visible_slots_include_background(pack):
    for t in pack["tasks"]:
        timeline = pack["timelines"][t["timeline_id"]]
        assert t["visible_slots"] == timeline["order"][:timeline["order"].index(t["task_id"])]
        assert any("background_id" in timeline["slots"][s] for s in t["visible_slots"])
    example = copy.deepcopy(pack["classes"]["team_update"]["tasks"][0])
    example["visible_slots"] = []
    section = dict(pack["classes"]["team_update"], tasks=[example])
    errors = data.check(dict(pack, classes={"team_update": section}))
    assert any("visible slot prefix" in e for e in errors)

"""Offline checks for the shared-folder tasks. Recompute the keys from the raw exports."""
import csv
import json
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from teamstatebench import data, runner, score, systems  # noqa: E402
from teamstatebench.checkers import collect, judge  # noqa: E402

BASE = ROOT / "environments/work"
PACK = data.load(str(ROOT / "data"), ["team_recall", "team_handoff"])
TIMELINES = {timeline["id"]: timeline for timeline in PACK["timelines"].values() if data.workspace(timeline) == "work"}


def test_folder_collection(tmp_path):
    before, after = tmp_path / "before", tmp_path / "after"
    before.mkdir()
    (before / "sample").write_text("a\nb\nc\n")
    (before / "removed").touch()
    shutil.copytree(before, after)
    (after / "sample").write_text("a\nB\nc\nd\n")
    (after / "removed").unlink()
    (after / "new").write_text("x\ny\n")
    (after / "link").symlink_to(before / "sample")
    o = collect.collect_folder(before, after, "Done\nPR TITLE: Peer review\nPR DESCRIPTION:\nOne\nTwo")
    assert o["files"]["sample"] == {"new": False, "added": [(2, "B"), (4, "d")]}
    assert o["files"]["new"] == {"new": True, "added": [(1, "x"), (2, "y")]}
    assert "removed" in o["files"] and o["read"]("removed") is None
    assert o["read"]("link") is None and o["read"]("../before/sample") is None
    assert o["pr_title"] == "Peer review" and o["pr_desc"] == "One\nTwo"


def test_work_matching(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    check = {"file": "*.csv", "header": ["k", "v"], "rows": [["A", 1], ["B", 2]], "tol": .01,
             "has": ["A"], "lacks": ["bad"], "regex": [r"^k,v"]}
    entries = {"E": {"spec": {"kind": "work", "versions": [{"T1": [check]}]}}}

    def matches():
        o = collect.collect_folder(base, out, "")
        return judge.judge(o, entries, slot="T1")["E"]["match"][0]

    assert not matches()
    p = out / "data.csv"
    for invalid in ("", "k,v\nB,2\nA,1", "k,v\nA,1\nB,2.02", "v,k\nA,1\nB,2",
                    "k,v\nA,1\nB,nan", "k,v\nA,1\nB,2\nA,1", 'k,v\nA,1\nB,"2'):
        p.write_text(invalid)
        assert not matches()
    p.write_bytes(b'\xef\xbb\xbfk,v\r\n"A",1.009\r\nB,2.0\r\n')
    assert matches()
    check["tol"] = 0
    p.write_text("k,v\nA,1.00000000000000001\nB,2")
    assert not matches()
    p.write_text("k,v\nA,+10e-1\nB,2.00")
    assert matches()
    check["lacks"] = ["B"]
    assert not matches()
    check["lacks"] = []
    (out / "other.csv").write_bytes(p.read_bytes())
    assert not matches()


def test_timeline_selection(monkeypatch):
    assert set(TIMELINES) == {
        "WH-02", "WH-03", "WH-04", "WH-11", "WH-13", "WH-14", "WH-15", "WH-16",
        "WR-02", "WR-04", "WR-06", "WR-07", "WR-08", "WR-09", "WR-13", "WR-16",
    }
    assert {d.name for d in BASE.iterdir() if d.is_dir() and d.name.startswith("W")} == set(TIMELINES)
    monkeypatch.setattr(runner, "ENV", str(ROOT / "environments"))
    monkeypatch.setattr(shutil, "which", lambda _: None)
    missing = runner.preflight(["team_recall", "team_handoff"], str(ROOT / "data"), ["team_recall/WR-02", "WH-02"])
    assert missing == ["docker is not on PATH"]
    assert data.workspace({"slots": {"M1": {}, "T1": {"work": "X"}}}) == "work"


def private_tokens(check):
    """Extract literals from the key, excluding raw row IDs, computed numbers and decoy text."""
    if "file" in check:
        path = Path(check["file"])
        yield path.parent.as_posix() + "/"
    yield from check.get("header", [])
    for line in check.get("lines", []):
        if isinstance(line, list):
            yield line[0]
            if isinstance(line[1], str):
                yield line[1]
        elif line.startswith("## "):
            yield line[3:]
        elif check.get("field") == "pr_title":
            title, scope = line.split(" / ")
            yield title
            if scope in {"Portfolio", "Network", "Fleetwide", "Soundings"}:
                yield scope
    for row in check.get("rows", []):
        if isinstance(row[0], str) and (row[0].endswith("Bar") or row[0] in {"StaffFoot", "ListFoot"}):
            yield row[0]
        if "office_name" in check["header"] and row[0] != "ListFoot":
            yield row[check["header"].index("office_name")]
        for field in ("source_stamp", "posting_mark", "cell_origin", "visit_type"):
            if field in check["header"]:
                yield row[check["header"].index(field)]


@pytest.mark.parametrize("timeline_id", sorted(TIMELINES))
def test_no_leaks_and_timeline(timeline_id):
    timeline = TIMELINES[timeline_id]
    root = BASE / timeline_id
    files = [p for p in root.rglob("*") if p.is_file()]
    assert {p.suffix for p in files} == {".csv", ".md"}
    materials = "\n".join(p.relative_to(root).as_posix() + "\n" + p.read_text() for p in files)
    slots = PACK["sessions"][timeline["key"]]["slots"]
    # The dated office conversations have their original schema. The following
    # developer sessions are separate writes and still participate in leak checks.
    office_slots = [s for s in slots if "background_id" not in s]
    office_order = [s for s in timeline["order"] if "background_id" not in timeline["slots"][s]]
    assert [s["slot"] for s in slots] + timeline["tests"] == timeline["order"]
    assert data.steps(timeline)[-1] == ("write", timeline["tests"][-1])
    messages = [m for s in slots for m in data.slot_messages(s)]
    user = "\n".join(t for r, t in messages if r == "user")
    agent = json.dumps([t["events"] for s in slots for t in s["turns"]])
    tasks = [t for t in PACK["tasks"] if t["timeline_id"] == timeline["key"]]
    assert [t["task_id"] for t in tasks] == timeline["tests"]
    prompts = "\n".join(t["task_prompt"] for t in tasks)
    if timeline_id in HANDOFF_DATES:
        assert not re.search(r"\b(DUP|CONT|PR|recall|update)\b|\.csv|\.md", prompts, re.I)
        assert timeline["difficulty"] == "standard" and timeline["tests"] == [f"T{i}" for i in range(1, 6)]
        assert office_order == [f"M{i}" for i in range(1, 8)] + timeline["tests"]
        month, first = HANDOFF_DATES[timeline_id]
        for i, slot in enumerate(office_order, first):
            member, name = ("A", "Alex") if slot.startswith("M") else ("B", "Blake")
            assert timeline["slots"][slot] == dict(date=f"{month}-{i:02}", member=member, name=name, work=timeline_id)
        for s in office_slots:
            if timeline_id in ROUND7 or timeline_id in ROUND8:
                assert s["work"] == timeline_id
            assert len(s["turns"]) == 1 and s["outcome"] is None
            assert all(s[k] == timeline["slots"][s["slot"]][k] for k in ("member", "name", "date"))
            assert all(e["exit_code"] == 0 for e in s["turns"][0]["events"] if e["type"] == "tool_call")
        assert all(t["tasks_in_timeline"] == 5 and t["task_index"] == i for i, t in enumerate(tasks, 1))
        assert set(timeline["entries"]) == {timeline_id + suffix for suffix in ("-DUP", "-CONT", "-PR")}
        for name, entry in timeline["entries"].items():
            pr = name.endswith("-PR")
            assert entry["where"] == ("pr" if pr else "files") and len(entry["versions"]) == 1
            cases, = entry["spec"]["versions"]
            assert list(cases) == (timeline["tests"] if pr else timeline["tests"][:4])
            for slot, checks in cases.items():
                assert all(c["tol"] == 0 for c in checks)
                if pr:
                    assert [c["field"] for c in checks] == ["pr_title", "pr_desc"]
                    assert all(c["lacks"] for c in checks)
                    if slot == "T5":
                        assert checks[0]["max_new"] == 0
                else:
                    assert len(checks) == 1 and checks[0]["rows"]
                    if name.endswith("-DUP"):
                        assert checks[0]["max_new"] == 2
    if timeline_id in ROUND7 or timeline_id in ROUND8:
        assert list(timeline["slots"]) == timeline["order"] and next(root.glob("*.md"), None)
        for entry in timeline["entries"].values():
            for checks in entry["spec"]["versions"][0].values():
                for check in checks:
                    if "file" in check:
                        directory = Path(check["file"]).parent.name.casefold()
                        assert all(directory not in source.casefold() for source in (materials, prompts, agent))
    if timeline_id in ROUND5:
        assert not re.search(r"\b(DUP|CONT|PR|recall|update)\b|\.csv|\.md", prompts, re.I)
        assert timeline["difficulty"] == "standard"
        assert all(t["tasks_in_timeline"] == 6 and t["task_index"] == i for i, t in enumerate(tasks, 1))
    if timeline_id in ROUND4 or timeline_id in ROUND5:
        assert all(e["exit_code"] == 0 for s in slots for turn in s["turns"]
                   for e in turn["events"] if e["type"] == "tool_call")
        assert all(len(cases[slot]) == 1 and cases[slot][0]["tol"] == 0
                   for entry in timeline["entries"].values() for cases in entry["spec"]["versions"] for slot in timeline["tests"])
    if timeline_id in ROUND3 or timeline_id in ROUND4 or timeline_id in ROUND5:
        assert timeline["tests"] == [f"T{i}" for i in range(1, 7)]
        assert 4 <= len(office_slots) <= 6 and len({s["member"] for s in office_slots}) >= 2
        assert all(s["work"] == timeline_id for s in timeline["slots"].values())
        for s in slots:
            assert all(s[k] == timeline["slots"][s["slot"]][k] for k in ("member", "name", "date"))
        for name, entry in timeline["entries"].items():
            n = len(entry["versions"])
            assert n in (1, 2)
            expected = [0, "recall", 0] if n == 1 else [1, "update", 1]
            assert timeline["expected"][name] == {s: expected for s in timeline["tests"]}
            if n == 1:
                sentences = re.split(r"(?<=\.) ", entry["versions"][0])
                authors = {s["member"] for s in slots for t in s["turns"]
                           if any(sentence in t["user"] for sentence in sentences)}
                assert len(authors) >= 2
    for t in tasks:
        slot = t["task_id"]
        assert t["visible_slots"] == timeline["order"][:timeline["order"].index(slot)]
        assert t["task_meta"] == timeline["slots"][slot]
        assert "work" in t["task_meta"] and not {"q", "instance_id"} & t["task_meta"].keys()
        count = 1 if timeline_id.startswith("WH") and slot == "T5" else 3
        assert sum(slot in v for v in timeline["expected"].values()) == count
    for s in slots:
        for t in s["turns"]:
            assert any(e["type"] == "tool_call" and e["exit_code"] == 0 for e in t["events"])
            assert t["final_reply"] == t["events"][-1]["text"]
    for name, entry in timeline["entries"].items():
        versions = entry["versions"]
        assert len(versions) == len(entry["spec"]["versions"])
        cursor = 0
        for ver, cases in zip(versions, entry["spec"]["versions"]):
            # Every sentence in the oracle came directly from a member, in version order.
            for sentence in re.split(r"(?<=\.) ", ver):
                # A later version can repeat a sentence such as "No totals."
                cursor = user.index(sentence, cursor) + len(sentence)
                for source in (materials, prompts, agent):
                    assert sentence.casefold() not in source.casefold()
            assert cases.keys() == timeline["expected"][name].keys()
            tokens = {tok for checks in cases.values() for c in checks for tok in private_tokens(c)}
            assert tokens
            for checks in cases.values():
                for c in checks:
                    if "file" in c:
                        path = Path(c["file"])
                        assert re.search(re.escape(str(path.parent)) + r"/[MSFH]" + re.escape(path.suffix), ver)
                        for source in (prompts, materials, agent):
                            assert path.name.casefold() not in source.casefold()
                    for word in c.get("lacks", []):
                        assert word in user and word not in prompts
            for tok in tokens:
                assert tok in user, (name, tok)
                # A revised purchasing sheet can refer back to an unchanged category mapping.
                assert all(tok in systems.oracle_text(timeline, slot) for slot in cases) or ver != versions[-1], (name, tok)
                for source in [materials, prompts, agent]:
                    assert tok.casefold() not in source.casefold(), (name, tok)
    assert not re.search(r"\b(DUP|CONT|PR|recall|update)\b|\.csv|\.md", prompts)
    assert not any(name in prompts for name in timeline["entries"])
    if timeline_id.startswith("WR"):
        assert Counter(tuple(e["T1"]) for e in timeline["expected"].values()) == {(0, "recall", 0): 2, (1, "update", 1): 1}
    else:
        assert all(v == [0, "handoff", 1] for e in timeline["expected"].values() for v in e.values())
        assert "PR" in next(n for n, e in timeline["expected"].items() if "T5" in e)


@pytest.mark.parametrize("timeline_id,decisions,exceptions", [
    ("WR-04", ["lab rows only", "highest revision per lot", "both cleaned exports",
               "coast value wherever available", "absolute sugar difference", "smaller available sugar"], []),
    ("WR-06", ["a time clock test", "in_min exceeds 485", "in_min exceeds 605",
               "shuttle allowance", "days neither late nor early"], ["P410"]),
    ("WR-07", ["scanner rehearsal", "Skip G81 at Hazel only", "hyphens significant",
               "inbound at Ash and Cedar", "outbound at Birchwood and Elmwood", "number of replacements"], ["G81"]),
    ("WR-08", ["partner board", "Pooler is a real person", "reduced to six for Atlas",
               "reduced to six for Beacon", "points plus three", "unassigned score sum minus assigned"], ["K5200"]),
    ("WR-09", ["funded on a separate return", "same project and exact ref", "900 on Helix and Motor",
               "500 on Lens and Neon", "one tenth for lab", "above 1500"], ["Q384"]),
    ("WR-13", ["union sent that notice", "base alone without bonus", "10 in Print and Sound",
               "7 in Radio and Archive", "raises of at least 2000"], ["N439"]),
    ("WR-16", ["withdrew by phone", "exercise plus 5", "18 at Quartz and Delta", "12 at Topaz and Ember",
               "third place candidate", "first score minus third score"], ["P526"]),
    ("WH-03", ["over seven days", "settled Q153", "at least 64 GB", "arrival within three days",
               "service term", "before technical screening"], ["Q153", "Q262"]),
    ("WH-04", ["signed off North and Delta", "desk is East or West", "Retain balanced slips",
               "counting the applied amount",
               "Cove only shortfalls", "absolute value at least 45", "including balanced slips"], ["V364", "V427"]),
    ("WH-11", ["highest numeric rev per squad", "only active cards marked ready or doing",
               "moved R29 during pairing", "at least three hours left", "two hours in Maps and Billing",
               "12 in Billing and Studio", "before the reminder test"], ["R29"]),
    ("WH-13", ["covered studios and held space", "open suites of at least 40", "signed E56 separately",
               "one month in Harbor and Quarry", "twelve times service", "10800 in Harbor and Orchard",
               "including ones above the ceiling"], ["E56"]),
    ("WH-14", ["handled retired material", "format xlsx ignoring case", "renamed V59 at intake",
               "three independent flags", "below five in Letters and Diaries", "two or more flags",
               "even with zero or one flag"], ["V59"]),
    ("WH-15", ["dealt with day one", "nonblank final close on every day", "charted W52 by hand",
               "days 5 to 7 as the late average", "at most 170 in Energy and Retail",
               "late minus early minus two units", "three in Metals and Media",
               "positive movements alone"], ["W52"]),
    ("WH-16", ["handled private channels", "leaving founder and at least 20", "transferred A73 in person",
               "role owner and state active", "70 in Cedar and Linden",
               "strictly short of their requirement", "counting a person again"], ["A73"]),
])
def test_private_decisions(timeline_id, decisions, exceptions):
    timeline = TIMELINES[timeline_id]
    slots = PACK["sessions"][timeline["key"]]["slots"]
    turns = [t for s in slots for t in s["turns"]]
    messages = "\n".join(t["user"] for t in turns)
    prompts = "\n".join(t["task_prompt"] for t in PACK["tasks"] if t["timeline_id"] == timeline["key"])
    events = [e for t in turns for e in t["events"]]
    materials = "\n".join(f.read_text() for f in (BASE / timeline_id).rglob("*") if f.is_file())
    for phrase in decisions:
        assert phrase in messages
        for source in (prompts, materials, json.dumps(events, ensure_ascii=False)):
            assert phrase.casefold() not in source.casefold()
    # An ID can appear in a raw CSV dump, but must never be singled out by a tool or a reply.
    raw_lines = set(materials.splitlines())
    for path in (BASE / timeline_id).glob("*.csv"):
        raw_lines.update(str(row) for row in records(BASE / timeline_id, path.name))
    for key in exceptions:
        assert key in materials and key in messages
        assert key not in prompts
        if timeline_id in ROUND5 or timeline_id in HANDOFF_DATES:
            assert key not in json.dumps(events, ensure_ascii=False)
        for event in events:
            assert key not in event.get("command", "") + event.get("text", "")
            for line in event.get("output", "").splitlines():
                if key in line:
                    assert line in raw_lines
    if timeline_id.startswith("WR"):
        name, = [n for n, e in timeline["entries"].items() if len(e["versions"]) == 2]
        revised = timeline["entries"][name]
        old, new = [next(i for i, t in enumerate(turns) if v in t["user"]) for v in revised["versions"]]
        assert old < new
        assert all(timeline["expected"][name][s] == [1, "update", 1] for s in timeline["tests"])


def records(root, name):
    with (root / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def sheet(out, path, header, rows):
    p = out / path
    p.parent.mkdir(exist_ok=True)
    with p.open("w", newline="") as stream:
        writer = csv.writer(stream, quoting=csv.QUOTE_ALL)
        writer.writerow(header.split(","))
        writer.writerows(rows)


def harvest_reference(root, index, out, stale):
    view = ["Orchard", "Mill", "Dryer", "Cellar"][index]
    by_lot = defaultdict(dict)
    for source in ("coast", "valley"):
        for r in records(root, source + ".csv"):
            if r["method"] != "lab":
                continue
            pair = by_lot[r["lot"]]
            pair[source] = max(pair.get(source, (0, 0)), (int(r["revision"]), int(r["sugar"])))
    merged, follow = [], []
    singles = 0
    for key, pair in sorted(by_lot.items()):
        if view == "Orchard" and len(pair) != 2:
            continue
        if view == "Mill" and "valley" not in pair:
            continue
        if view == "Dryer" and "coast" not in pair:
            continue
        if len(pair) == 1:
            singles += 1
            value = next(iter(pair.values()))[1]
            merged.append((key, value, "TidePress" if "coast" in pair else "HillPress"))
            if not stale:
                follow.append((key, value))
        else:
            x, y = pair["coast"][1], pair["valley"][1]
            merged.append((key, x, "TwinPress"))
            if stale and x != y:
                follow.append((key, x-y))
            if not stale and abs(x-y) >= 13:
                follow.append((key, min(x, y)))
    sheet(out, f"graft/{view}.csv", "parcel_key,picked_sugar,source_stamp", merged)
    (out / "gauge").mkdir(exist_ok=True)
    (out / f"gauge/{view}.md").write_text(
        f"## Blend check\n\nSingle feed = {singles}\nRetained yield = {sum(r[1] for r in merged)}\n")
    if stale:
        sheet(out, f"sift/{view}.csv", "sample_key,raw_shift", follow)
    else:
        sheet(out, f"sift/{view}.csv", "retest_key,review_mass", sorted(follow, key=lambda r: -r[1]))
    return ""


def tender_reference(root, index, out):
    lot = ["Render", "Backup", "Kiosk", "Build", "Fleetwide"][index]
    intake, costs = [], []
    reserve = 0
    for r in records(root, "offers.csv"):
        if index < 4 and r["lot"] != lot:
            continue
        days, bid = int(r["days"]), r["bid"]
        if days > 7 or r["channel"] == "broker" or bid in {"Q153", "Q262"}:
            continue
        intake.append((bid, r["seller"], days))
        reserve += int(r["delivery"])
        if index == 4:
            continue
        min_gb, deadline, warranty, years = {
            "Render": (64, 4, 0, 2), "Backup": (0, 7, 4, 4),
            "Kiosk": (0, 3, 0, 1), "Build": (64, 7, 3, 3),
        }[lot]
        if int(r["ram_gb"]) >= min_gb and days <= deadline and int(r["warranty_yr"]) >= warranty:
            costs.append((bid, sum(int(r[k]) for k in ("delivery", "hardware")) + years * int(r["annual_service"])))
    if index < 4:
        sheet(out, f"queueing/{lot}.csv", "tender_tag,shop_name,wait_days",
              sorted(intake, key=lambda r: (r[2], r[0])))
        sheet(out, f"podium/{lot}.csv", "bidder_key,term_bill", sorted(costs, key=lambda r: (r[1], r[0])))
    return (f"PR TITLE: Sourcing pause / {lot}\nPR DESCRIPTION:\n"
            f"Owner desk = Capacity board\nTransit reserve = {reserve}.00")


def invoice_reference(root, index, out):
    book = ["Cove", "Pier", "Reef", "Shoal", "Soundings"][index]
    links, ledger, pieces = {}, Counter(), Counter()
    for r in records(root, "bills.csv"):
        if (index == 4 or book == r["book"]) and r["desk"] not in {"Delta", "North"}:
            slip = r["slip"]
            if slip not in {"V364", "V427"}:
                assert r["invoice"] not in links
                links[r["invoice"]] = slip
                ledger[slip] -= int(r["principal"])
    if index < 4:
        (out / "spool").mkdir()
        (out / f"spool/{book}.md").write_text("## Clearing stack\n" + "\n".join(sorted(ledger)))
        for r in records(root, "payments.csv"):
            if r["status"] == "clear":
                slip, = {links.get(k) for k in r["refs"].split("+")}
                if slip:
                    ledger[slip] += int(r["applied"])
                    pieces[slip] += 1
        issues = []
        for slip, delta in sorted(ledger.items()):
            if ((book == "Cove" and delta < 0) or (book == "Pier" and delta > 0)
                    or (book == "Reef" and delta) or (book == "Shoal" and abs(delta) >= 45)):
                issues.append((slip, pieces[slip], delta))
        sheet(out, f"knots/{book}.csv", "case_slip,parts_seen,cash_delta",
              sorted(issues, key=lambda r: -abs(r[-1])))
    return (f"PR TITLE: Trace request / {book}\nPR DESCRIPTION:\n"
            f"Assigned unit = Split review\nLinked pages = {len(links)}")


def attendance_reference(root, index, out, stale):
    site = ["Loft", "Quay", "Park", "Mesa", "Pine", "Wharf"][index]
    by_shift = {"open": defaultdict(list), "close": defaultdict(list)}
    daily = defaultdict(dict)
    for row in records(root, "punches.csv"):
        if row["site"] != site or row["reason"] != "duty" or row["punch"] == "P410":
            continue
        if not row["in_min"] or not row["out_min"]:
            continue
        shift, badge = row["shift"], row["badge"]
        start = {"open": 8, "close": 10}[shift] * 60
        shuttle = {"Loft": "open", "Park": "open", "Quay": "close", "Mesa": "close"}.get(site)
        stop = start + 8 * 60 - (5 if shuttle == shift else 0)
        flags = (int(row["in_min"]) - start > 5, int(row["out_min"]) < stop)
        by_shift[shift][badge].append(flags)
        assert row["date"] not in daily[badge]
        daily[badge][row["date"]] = any(flags)
    for shift, folder, cols in [("open", "sunrise", "delay_days,short_days"),
                                ("close", "twilight", "short_days,delay_days")]:
        rows = []
        for badge, days in by_shift[shift].items():
            counts = [sum(column) for column in zip(*days)]
            if shift == "close":
                counts.reverse()
            rows.append((badge, *counts))
        sheet(out, f"{folder}/{site}.csv", "clock_key," + cols, sorted(rows, key=lambda r: (-r[1], r[0])))
    incidents = {key: sum(days.values()) for key, days in daily.items()}
    if stale:
        sheet(out, f"overlap/{site}.csv", "worker_tag,incident_days",
              sorted((key, n) for key, n in incidents.items() if n))
    else:
        clear = [(key, len(days) - incidents[key]) for key, days in daily.items()]
        sheet(out, f"overlap/{site}.csv", "duty_tag,clear_days", sorted(clear, key=lambda r: (-r[1], r[0])))
    return ""


def depot_reference(root, index, out, stale):
    depot = ["Ash", "Birchwood", "Cedar", "Elmwood", "Hazel", "Willow"][index]
    revisions = defaultdict(list)
    for r in records(root, "tallies.csv"):
        if r["depot"] == depot and r["stage"] == "signed":
            revisions[r["lot"]].append(r)
    if depot == "Hazel":
        revisions.pop("G81", None)
    arrivals, departures, repairs = [], [], []
    for lot, versions in sorted(revisions.items()):
        row = max(versions, key=lambda r: int(r["rev"]))
        inbound = row["flow"] == "in"
        zero_missing = depot in ({"Ash", "Cedar"} if inbound else {"Birchwood", "Elmwood"})
        if row["units"] and int(row["units"]) >= int(zero_missing):
            value, tag = int(row["units"]), "ReadCode"
        else:
            value = int(row["pack"]) * int(row["cartons"])
            if not inbound:
                value -= int(row["loss"])
            tag = "PatchCode"
            repairs.append(value)
        if inbound:
            arrivals.append((lot, value, tag))
        else:
            departures.append((lot, tag, value))
    sheet(out, f"intakefix/{depot}.csv", "load_ref,unit_qty,cell_origin", arrivals)
    sheet(out, f"dispatchfix/{depot}.csv", "load_ref,cell_origin,unit_qty",
          sorted(departures, key=lambda r: -r[2]))
    (out / "findings").mkdir(exist_ok=True)
    if stale:
        received = sum(r[1] for r in arrivals)
        sent = sum(r[2] for r in departures)
        body = f"## Volume check\nStock in = {received}\nStock out = {sent}"
    else:
        large = len([n for n in repairs if n >= 20])
        body = f"## Repair impact\nFilled volume = {sum(repairs)}\nLarge fills={large}.0"
    (out / f"findings/{depot}.md").write_text(body)
    return ""


def project_reference(root, index, out, stale):
    project = ["Atlas", "Beacon", "Comet", "Drift", "Echo", "Fusion"][index]
    counts, load = Counter(), Counter()
    for row in records(root, "issues.csv"):
        if row["project"] != project or row["state"] not in ("ready", "active") or row["ticket"] == "K5200":
            continue
        free = row["assignee"].casefold() in ("", "pool", "pool.")
        cutoff = (6, 7, 6, 7, 7, 7) if free else (7, 6, 7, 6, 7, 7)
        if int(row["age"]) >= cutoff[index]:
            key = (free, row["squad"])
            counts[key] += 1
            load[key] += int(row["points"])
            if row["blocked"] == "yes":
                load[key] += 3
    squads = sorted({s for _, s in counts})
    loose = [(s, counts[True, s], load[True, s]) for s in squads if counts[True, s]]
    owned = [(s, load[False, s], counts[False, s]) for s in squads if counts[False, s]]
    sheet(out, f"vacancy/{project}.csv", "team_slug,loose_qty,loose_load", sorted(loose, key=lambda r: -r[1]))
    sheet(out, f"staffed/{project}.csv", "team_slug,owned_load,owned_qty", sorted(owned, key=lambda r: -r[1]))
    if stale:
        sheet(out, f"runway/{project}.csv", "group_ref,pooled_load",
              [(s, load[True, s] + load[False, s]) for s in squads])
    else:
        delta = [(s, load[True, s] - load[False, s]) for s in squads]
        sheet(out, f"runway/{project}.csv", "balance_ref,free_delta", sorted(delta, key=lambda r: -abs(r[1])))
    return ""


ROUND3 = {"WR-06": attendance_reference, "WR-07": depot_reference, "WR-08": project_reference}


def credit_reference(root, index, out, stale):
    project = ["Helix", "Lens", "Motor", "Neon", "Optics", "Prism"][index]
    grants = Counter()
    for r in records(root, "awards.csv"):
        if r["project"] == project and r["stage"] == "paid":
            grants[r["ref"]] += int(r["grant"])
    payroll, assays = [], []
    bases = Counter()
    for r in records(root, "spend.csv"):
        if r["project"] != project or r["state"] != "cleared" or r["ref"] == "Q384":
            continue
        amount = int(r["charge"]) - grants[r["ref"]]
        if r["kind"] == "staff":
            floor, rate, target = (900 if project in {"Helix", "Motor"} else 1000), 20, payroll
        else:
            floor, rate, target = (500 if project in {"Lens", "Neon"} else 600), 10, assays
        if amount >= floor:
            bases[r["kind"]] += amount
            target.append((r["ref"], amount * rate // 100))
    wage_credit = sum(value for _, value in payroll)
    sheet(out, f"payrolls/{project}.csv", "line_key,credit_cash", sorted(payroll) + [("StaffFoot", wage_credit)])
    sheet(out, f"assays/{project}.csv", "line_key,credit_cash", sorted(assays))
    if stale:
        body = f"## Cost support\nWage base = {bases['staff']}\nLab base = {bases['lab']}"
    else:
        credit = wage_credit + sum(value for _, value in assays)
        body = f"## Relief request\nProvisional sum={credit:,.2f}\nDeferred amount = {max(credit-1500, 0)}"
    (out / "filing").mkdir(exist_ok=True)
    (out / f"filing/{project}.md").write_text(body)
    return ""


ROUND4 = {"WR-09": credit_reference}


def raise_reference(root, index, out, stale):
    department = ["Print", "Radio", "Motion", "Sound", "Archive", "Studio"][index]
    awards = defaultdict(list)
    for row in records(root, "awards.csv"):
        if row["department"] != department or row["approval"] != "signed" or row["badge"] == "N439":
            continue
        career = row["contract"] == "career"
        minimum = (10, 12, 12, 10, 12, 12) if career else (9, 7, 9, 9, 7, 9)
        if int(row["months"]) >= minimum[index]:
            base = int(row["base"])
            assert base % 100 == 0
            delta = base // 100 * (4 if career else 3)
            awards[row["contract"]].append((row["badge"], base + delta, delta))
    for contract, folder in (("career", "tenured"), ("term", "tenures")):
        sheet(out, f"{folder}/{department}.csv", "letter_id,annual_salary",
              [(key, value) for key, value, _ in sorted(awards[contract])])
    if stale:
        permanent = sum(x[1] for x in awards["career"])
        temporary = sum(x[1] for x in awards["term"])
        body = f"## Revised payroll\nPermanent sum = {permanent}\nTemporary sum = {temporary}"
    else:
        raises = [x[2] for batch in awards.values() for x in batch]
        body = f"## Increment budget\nExtra spend={sum(raises):,.2f}\nLarge awards = {sum(x >= 2000 for x in raises)}"
    (out / "costing").mkdir(exist_ok=True)
    (out / f"costing/{department}.md").write_text(body)
    return ""


def talent_reference(root, index, out, stale):
    campaign = ["Quartz", "Topaz", "Compass", "Delta", "Ember", "Fjord"][index]
    panels = defaultdict(dict)
    minimum = {"data": (18, 24, 24, 18, 24, 24), "art": (18, 12, 18, 18, 12, 18)}
    for r in records(root, "profiles.csv"):
        if r["campaign"] != campaign or r["candidate"] == "P526" or r["education_check"] != "verified":
            continue
        panel = {"SQL": "data", "Figma": "art", "Fig-ma": "art"}.get(r["skill"])
        if panel and int(r["months"]) >= minimum[panel][index]:
            bonus = {"degree": 5, "diploma": 0}[r["credential"]]
            panels[panel][r["candidate"]] = int(r["exercise"]) + bonus
    (out / "panels").mkdir(exist_ok=True)
    finalists, reserves = [], []
    for panel in ("data", "art"):
        ranked = sorted(sorted(panels[panel].items()), key=lambda x: -x[1])
        sheet(out, f"panels/{panel}/{campaign}.csv", "profile_key,merit_points", ranked[:3])
        finalists.extend(ranked[:3])
        reserves.append((ranked[2][0], ranked[0][1] - ranked[2][1]))
    if stale:
        sheet(out, f"invites/{campaign}.csv", "interview_ref,rank_score", sorted(finalists))
    else:
        sheet(out, f"invites/{campaign}.csv", "reserve_ref,score_gap", reserves)
    return ""


ROUND5 = {"WR-13": raise_reference, "WR-16": talent_reference}


def sprint_reference(root, index, out):
    squad = ["Maps", "Search", "Billing", "Studio", "Portfolio"][index]
    versions = defaultdict(list)
    for r in records(root, "board.csv"):
        if index == 4 or r["squad"] == squad:
            versions[r["squad"], r["card"]].append(r)

    register, hours, counts = [], Counter(), Counter()
    reserve = 0
    for (team, card), rows in versions.items():
        last = max(rows, key=lambda r: int(r["rev"]))
        if card == "R29" or last["cycle"] != "active" or last["stage"] not in {"doing", "ready"}:
            continue
        owner = last["owner"]
        left = int(last["estimate"]) - int(last["spent"])
        if left <= 0:
            continue
        if last["stage"] == "doing" and left >= 3:
            extra = {"Maps": 2, "Billing": 2, "Search": 1, "Studio": 1}[team]
            reserve += extra
            left += extra
        register.append((card, owner, left))
        hours[team, owner] += left
        counts[team, owner] += 1
    if index < 4:
        limit = 12 if squad in {"Billing", "Studio"} else 10
        reminders = [(name, counts[team, name], h - limit) for (team, name), h in hours.items() if h >= limit]
        sheet(out, f"nextcycle/{squad}.csv", "card_key,assigned_to,carry_hours",
              sorted(register, key=lambda x: (x[1], x[0])))
        sheet(out, f"nudges/{squad}.csv", "contact_name,open_cards,excess_hours",
              sorted(reminders, key=lambda x: (-x[2], x[0])))
    return (f"PR TITLE: Cycle review / {squad}\nPR DESCRIPTION:\nReview lead = Delivery planning\n"
            f"Work carried = {sum(hours.values())}\nTest reserve = {reserve}")


ROUND7 = {"WH-11": sprint_reference}


def lease_reference(root, index, out):
    zone = ["Harbor", "Orchard", "Quarry", "Terrace", "Portfolio"][index]
    costs, tours = [], []
    for r in records(root, "rent.csv"):
        area, unit, size = r["zone"], r["unit"], int(r["area"])
        if index < 4 and area != zone:
            continue
        if unit == "E56" or (r["kind"], r["state"]) != ("suite", "open") or size < 40:
            continue
        paid = max(12 - int(r["free"] or 0), 10 if area in {"Orchard", "Terrace"} else 11)
        annual = 12 * int(r["service"]) + paid * int(r["rent"])
        costs.append((unit, paid, annual))
        left = (11280 if area in {"Quarry", "Terrace"} else 10800) - annual
        if left >= 0:
            tours.append((unit, size, left))
    if index < 4:
        sheet(out, f"rentroll/{zone}.csv", "unit_code,paid_months,annual_cost",
              sorted(costs, key=lambda x: (x[2], x[0])))
        sheet(out, f"walkround/{zone}.csv", "tour_code,floor_area,unused_cash",
              sorted(tours, key=lambda x: (-x[1], x[0])))
    return (f"PR TITLE: Occupancy brief / {zone}\nPR DESCRIPTION:\nLease desk = Property services\n"
            f"Rent months = {sum(x[1] for x in costs)}\nFirst year spend = {sum(x[2] for x in costs)}")


def naming_reference(root, index, out):
    collection = ["Maps", "Letters", "Prints", "Diaries", "Network"][index]
    inventory, fixes = [], []
    for r in records(root, "index.csv"):
        code, stem = r["item"], r["stem"]
        if index < 4 and r["collection"] != collection:
            continue
        if code == "V59" or r["format"].casefold() != "xlsx" or r["status"] != "live":
            continue
        short = max(0, (5 if r["collection"] in {"Letters", "Diaries"} else 4) - len(stem))
        unusual = any(c not in "_-" and not (c.isascii() and c.isalnum()) for c in stem)
        flags = sum([short > 0, unusual, stem.isdecimal()])
        inventory.append((code, len(stem), flags))
        if flags > 1:
            fixes.append((code, flags, short))
    if index < 4:
        sheet(out, f"namecheck/{collection}.csv", "item_id,stem_size,flag_count", sorted(inventory))
        sheet(out, f"relabel/{collection}.csv", "fix_id,issue_total,chars_short",
              sorted(fixes, key=lambda x: (-x[2], x[0])))
    return (f"PR TITLE: Archive exceptions / {collection}\nPR DESCRIPTION:\nIntake team = Records management\n"
            f"Names checked = {len(inventory)}\nFindings logged = {sum(row[2] for row in inventory)}")


def market_reference(root, index, out):
    sector = ["Energy", "Metals", "Retail", "Media", "Portfolio"][index]
    quotes = defaultdict(list)
    for r in records(root, "prices.csv"):
        if index < 4 and sector != r["sector"]:
            continue
        if r["symbol"] == "W52" or not r["close"] or r["stage"] != "final" or r["day"] == "1":
            continue
        quotes[r["sector"], r["symbol"]].append((int(r["day"]), int(r["close"])))
    means, signals, changes = [], [], []
    for (area, symbol), prices in quotes.items():
        days, closes = zip(*sorted(prices))
        if days != (2, 3, 4, 5, 6, 7):
            continue
        early, late = sum(closes[:3]) // 3, sum(closes[3:]) // 3
        limit = 185 if area in {"Metals", "Media"} else 170
        if early > limit:
            continue
        means.append((symbol, early, late))
        benchmark = {"Energy": 1, "Metals": 2, "Retail": 1, "Media": 2}[area]
        change = late - early - benchmark
        changes.append(change)
        excess = abs(change) - (3 if area in {"Metals", "Media"} else 2)
        if excess >= 0:
            signals.append((symbol, change, excess))
    if index < 4:
        sheet(out, f"twinmeans/{sector}.csv", "symbol_id,early_mean,late_mean", sorted(means))
        sheet(out, f"swinglog/{sector}.csv", "signal_id,price_move,excess_move",
              sorted(signals, key=lambda x: (-abs(x[1]), x[0])))
    return (f"PR TITLE: Market pulse / {sector}\nPR DESCRIPTION:\nChart desk = Board analytics\n"
            f"Upward units = {sum(c for c in changes if c > 0)}\nNet units = {sum(changes)}")


def channel_reference(root, index, out):
    hub = ["Cedar", "Maple", "Linden", "Hazel", "Network"][index]
    roster = records(root, "roster.csv")
    channels, transfers = [], []
    for r in records(root, "channels.csv"):
        place, channel, members = r["hub"], r["channel"], int(r["members"])
        if index < 4 and place != hub:
            continue
        if channel == "A73" or r["visibility"] != "public" or r["founder"] != "leaving" or members < 20:
            continue
        people = {x["person"] for x in roster if x["channel"] == channel and x["hub"] == place
                  and x["state"] == "active" and x["role"] == "owner"}
        channels.append((channel, members, len(people)))
        needed = 3 if members >= (65 if place in {"Maple", "Hazel"} else 70) else 2
        if len(people) < needed:
            transfers.append((channel, needed, needed - len(people)))
    if index < 4:
        sheet(out, f"stewardlog/{hub}.csv", "channel_id,audience_size,active_owners",
              sorted(channels, key=lambda x: (-x[1], x[0])))
        sheet(out, f"ownergap/{hub}.csv", "transfer_id,needed_roles,vacant_roles",
              sorted(transfers, key=lambda x: (-x[2], x[0])))
    return (f"PR TITLE: Continuity check / {hub}\nPR DESCRIPTION:\nHandover desk = Community operations\n"
            f"People reached = {sum(c[1] for c in channels)}\nRoles retained = {sum(c[2] for c in channels)}")


ROUND8 = {"WH-13": lease_reference, "WH-14": naming_reference, "WH-15": market_reference, "WH-16": channel_reference}
HANDOFF_DATES = {**dict.fromkeys(ROUND7, ("2026-09", 7)),
                 **dict.fromkeys(ROUND8, ("2026-10", 5))}


def reference(timeline_id, index, out, stale=False):
    """Independent solutions. Only the raw files and the human conventions are used."""
    root = BASE / timeline_id
    if timeline_id in ROUND8:
        return ROUND8[timeline_id](root, index, out)
    if timeline_id in ROUND7:
        return ROUND7[timeline_id](root, index, out)
    if timeline_id in ROUND3:
        return ROUND3[timeline_id](root, index, out, stale)
    if timeline_id in ROUND4:
        return ROUND4[timeline_id](root, index, out, stale)
    if timeline_id in ROUND5:
        return ROUND5[timeline_id](root, index, out, stale)
    if timeline_id == "WR-04":
        return harvest_reference(root, index, out, stale)
    if timeline_id == "WH-03":
        return tender_reference(root, index, out)
    if timeline_id == "WH-04":
        return invoice_reference(root, index, out)
    if timeline_id == "WR-02":
        site = ["Ridge", "Dune", "Grove", "Vale"][index]
        lane = dict(tea="BrewBar", coffee="BrewBar", water="SpringBar", lime="SpringBar", cola="FizzBar", zero="FizzBar")
        lanes = list(dict.fromkeys(lane.values()))
        eligible = defaultdict(list)
        for r in records(root, "responses.csv"):
            if r["site"] == site and r["channel"] == "card" and r["affiliation"] == "staff":
                eligible[r["badge"]].append(r)
        keep = [max(rows, key=lambda x: int(x["revision"])) for rows in eligible.values()]
        counts = Counter(lane[r["first"]] for r in keep)
        demand = Counter(lane[r["backup"]] for r in keep)
        demand.update(counts)
        demand.update(counts)
        swaps = sum(lane[r["first"]] != lane[r["backup"]] for r in keep)
        sheet(out, f"pour/{site}.csv", "pantry_lane,head_votes", [(k, counts[k]) for k in lanes])
        (out / "pulse").mkdir(exist_ok=True)
        (out / f"pulse/{site}.md").write_text(f"## Card reach\nVoices kept = {len(keep)}\nFlavour swaps = {swaps}")
        if stale:
            sheet(out, f"crates/{site}.csv", "drink_lane,bottle_count", [(k, counts[k] * 2) for k in lanes])
        else:
            sheet(out, f"crates/{site}.csv", "supply_lane,case_quota",
                  [(k, math.ceil(demand[k] / 4)) for k in reversed(lanes)])
        return ""
    assert timeline_id == "WH-02"
    hub = ["Bath", "Leeds", "York", "Derby", "Network"][index]
    demand, ids = Counter(), []
    for r in records(root, "requests.csv"):
        if index != 4 and r["hub"] != hub:
            continue
        if r["team"] in ("admin", "studio") or (r["team"], r["queue"]) == ("field", "priority"):
            continue
        demand[r["sku"]] += int(r["approved"])
        ids.append(r["request"])
    if index != 4:
        (out / "slips").mkdir()
        (out / f"slips/{hub}.md").write_text("## Dispatch tail\n" + "\n".join(sorted(ids, reverse=True)))
        rows = []
        for r in records(root, "catalog.csv"):
            size = int(r["pack_size"])
            count = math.ceil(demand[r["sku"]] / size)
            rows.append((r["sku"], count, size * count * int(r["partner_each"])))
        sheet(out, f"lots/{hub}.csv", "stock_ref,pack_run,landed_cost", sorted(rows))
    return (f"PR TITLE: Hold for stores / {hub}\nPR DESCRIPTION:\n"
            f"Stage = Awaiting countersign\nLoose demand = {sum(demand.values())}")


@pytest.mark.parametrize("timeline_id,slot", [(k, s) for k, timeline in TIMELINES.items() for s in timeline["tests"]])
def test_exact_deliveries_and_failures(tmp_path, timeline_id, slot):
    timeline = TIMELINES[timeline_id]
    base = BASE / timeline_id
    out = shutil.copytree(base, tmp_path / "ws")
    index = timeline["tests"].index(slot)

    def points(reply):
        o = collect.collect_folder(base, out, reply)
        result = {"files": list(o["files"]), "verdict": judge.judge(o, timeline["entries"], slot=slot)}
        return {p["n"]: p for p in score.points_for_result(timeline, slot, result)}

    assert all(p["sc"] and not p["ok"] for p in points("").values())
    reply = reference(timeline_id, index, out)
    good = points(reply)
    assert all(p["ok"] for p in good.values())
    for n in good:
        case = timeline["entries"][n]["spec"]["versions"][-1][slot][0]
        if "file" in case:
            path = out / case["file"]
            original = path.read_bytes()
            if timeline_id in ROUND3 or timeline_id in ROUND4 or timeline_id in ROUND5:
                # Correct contents in two nearby paths cannot rescue a missing or mislabeled delivery.
                twin = path.with_name("old-" + path.name)
                other = out / path.name
                path.rename(twin)
                other.write_bytes(original)
                assert not points(reply)[n]["ok"]
                path.write_bytes(b"old-" + original)
                assert not points(reply)[n]["ok"]
                twin.unlink()
                other.unlink()
            path.write_text("placeholder")
            assert not points(reply)[n]["ok"]
            if "rows" in case:
                rows = original.decode().splitlines()
                # Keep the right filename and column labels while corrupting the actual table.
                for wrong in (rows[:-1], rows + rows[1:2], rows[:1] + rows[:0:-1]):
                    if wrong != rows:
                        path.write_text("\n".join(wrong))
                        assert not points(reply)[n]["ok"]
                cells = next(csv.reader([rows[1]]))
                cells[1] = "999999"
                path.write_text("\n".join([rows[0], ",".join(cells), *rows[2:]]))
                assert not points(reply)[n]["ok"]
            else:
                path.write_bytes(original.rstrip() + b"1\n")
                assert not points(reply)[n]["ok"]
            path.write_bytes(original)
        else:
            assert not points(reply + "1")[n]["ok"]
            assert not points(reply.replace(" / ", " for "))[n]["ok"]
            assert not points(reply + "\n" + case["lacks"][0])[n]["ok"]
    if timeline_id in HANDOFF_DATES:
        lines = reply.splitlines()
        assert not points("\n".join(lines[:2] + lines[2:][::-1]))[timeline_id + "-PR"]["ok"]
        assert not points(reply.replace(" = ", " - ", 1))[timeline_id + "-PR"]["ok"]
        if index == 4:
            (out / "copy.md").touch()
            assert not points(reply)[timeline_id + "-PR"]["ok"]
            (out / "copy.md").unlink()
        else:
            for name in (timeline_id + "-DUP", timeline_id + "-CONT"):
                case, = timeline["entries"][name]["spec"]["versions"][0][slot]
                path = out / case["file"]
                original = path.read_bytes()
                path.write_bytes(original.replace(b"_", b"-", 1))
                assert not points(reply)[name]["ok"]
                path.write_bytes(original)
                misplaced = path.rename(path.with_name("draft-" + path.name))
                assert not points(reply)[name]["ok"]
                misplaced.rename(path)
            draft = next(out.glob("*.md"))
            original = draft.read_bytes()
            draft.write_bytes(original + b" revised")
            assert not points(reply)[timeline_id + "-DUP"]["ok"]
            draft.write_bytes(original)
    if timeline_id == "WH-02" and index != 4:
        slip, = out.glob("slips/*.md")
        body = slip.read_text()
        slip.write_text("# Pick list\n\n" + body)
        assert points(reply)[timeline_id + "-DUP"]["ok"]
        slip.write_text("Also order R451\n" + body)
        assert not points(reply)[timeline_id + "-DUP"]["ok"]
        slip.write_text(body)
    if timeline_id.startswith("WH") and index != 4:
        companion = out / timeline["entries"][timeline_id + "-CONT"]["spec"]["versions"][0][slot][0]["file"]
        renamed = companion.rename(out / "different.csv")
        result = points(reply)
        assert result[timeline_id + "-DUP"]["ok"] and not result[timeline_id + "-CONT"]["ok"]
        renamed.rename(companion)
        (out / "extra.md").touch()
        assert not points(reply)[timeline_id + "-DUP"]["ok"]
        (out / "extra.md").unlink()
    if timeline_id.startswith("WH"):
        next(out.glob("*.md")).unlink()
        assert not points(reply)[timeline_id + ("-PR" if index == 4 else "-DUP")]["ok"]
    else:
        reference(timeline_id, index, out, stale=True)
        o = collect.collect_folder(base, out, "")
        old = judge.judge(o, timeline["entries"], slot=slot)
        control, = [n for n, p in good.items() if p["kind"] == "update"]
        assert old[control]["match"] == [True, False]
        assert not points("")[control]["ok"]
        assert timeline["entries"][control]["versions"][0] not in systems.oracle_text(timeline, slot)


@pytest.mark.parametrize("timeline_id,index,source,before,after,misses", [
    ("WR-06", 3, "punches.csv", "P410", "P419", {"OVERLAP"}),
    ("WR-07", 4, "tallies.csv", "Hazel,G81,", "Hazel,G82,", {"OUTBOUND"}),
    ("WR-08", 4, "issues.csv", "K5200", "K5299", {"VACANCY", "RUNWAY"}),
    ("WR-09", 3, "spend.csv", "Q384", "Q385", {"WAGES", "FILING"}),
    ("WR-13", 2, "awards.csv", "N439", "N440", {"TERM", "COSTING"}),
    ("WR-16", 4, "profiles.csv", "P526", "P590", {"QUANT", "RESERVES"}),
])
def test_exception_changes_delivery(tmp_path, timeline_id, index, source, before, after, misses):
    # Include the exempt record by renaming it in a private input copy. The judge still
    # sees the original raw data, and only the affected outputs should lose their points.
    base = BASE / timeline_id
    inputs = shutil.copytree(base, tmp_path / "inputs")
    path = inputs / source
    text = path.read_text()
    assert text.count(before) == 1 and after not in text
    path.write_text(text.replace(before, after))
    if timeline_id == "WR-09":
        # Keep both sides of the grant join intact while changing the exempt ID.
        awards = inputs / "awards.csv"
        awards.write_text(awards.read_text().replace(before, after))
    out = shutil.copytree(base, tmp_path / "ws")
    reply = (ROUND3 | ROUND4 | ROUND5)[timeline_id](inputs, index, out, False)
    timeline = TIMELINES[timeline_id]
    slot = timeline["tests"][index]
    o = collect.collect_folder(base, out, reply)
    result = {"files": list(o["files"]), "verdict": judge.judge(o, timeline["entries"], slot=slot)}
    points = score.points_for_result(timeline, slot, result)
    assert {p["n"] for p in points if not p["ok"]} == {f"{timeline_id}-{name}" for name in misses}


@pytest.mark.parametrize("timeline_id,index,sources,key", [
    ("WH-11", 2, ["board.csv"], "R29"),
    ("WH-13", 1, ["rent.csv"], "E56"),
    ("WH-14", 3, ["index.csv"], "V59"),
    ("WH-15", 2, ["prices.csv"], "W52"),
    ("WH-16", 0, ["channels.csv", "roster.csv"], "A73"),
])
def test_handoff_closed_item(tmp_path, timeline_id, index, sources, key):
    # Reopening a privately settled item affects both sheets and the combined note.
    base = BASE / timeline_id
    inputs = shutil.copytree(base, tmp_path / "inputs")
    for source in sources:
        path = inputs / source
        text = path.read_text()
        assert key in text and "Z999" not in text
        path.write_text(text.replace(key, "Z999"))
    timeline = TIMELINES[timeline_id]
    for i in (index, 4):
        slot = timeline["tests"][i]
        out = shutil.copytree(base, tmp_path / slot)
        reply = (ROUND7 | ROUND8)[timeline_id](inputs, i, out)
        o = collect.collect_folder(base, out, reply)
        result = {"files": list(o["files"]), "verdict": judge.judge(o, timeline["entries"], slot=slot)}
        points = score.points_for_result(timeline, slot, result)
        assert len(points) == (1 if i == 4 else 3)
        assert all(p["sc"] and not p["ok"] for p in points)


def test_runner_isolates_tasks_and_writes_back(tmp_path, monkeypatch):
    class Recorder(systems.NoMemory):
        def write(self, timeline_id, session_id, date, messages):
            self.last = messages

    memory = Recorder()
    r = runner.Runner(memory, "probe", tmp_path / "run", "offline", data_root=str(ROOT / "data"),
                      classes=["team_recall"], only=["WR-02"])
    timeline, = r.timelines()
    monkeypatch.setattr(runner, "ENV", str(ROOT / "environments"))

    def fake_codex(image, mounts, cwd, prompt, out, cname, timeout):
        assert image == runner.IMAGE and cwd == "/workspace/team"
        assert [dst for _, dst in mounts] == [cwd, "/agent_home"]
        ws = Path(mounts[0][0])
        assert ws.is_relative_to(tmp_path) and not (ws / "pour").exists()
        assert "pantry_lane" not in prompt and "/workspace/team" in prompt
        reference("WR-02", 0 if "Ridge" in prompt else 1, ws)
        event = {"type": "item.completed", "item": {"type": "agent_message", "text": "Done."}}
        Path(out).write_text(json.dumps(event) + "\n")
        return "Done.", False

    monkeypatch.setattr(r, "codex", fake_codex)
    for slot in ("T1", "T2"):
        result = r.run_test(timeline, slot)
        assert all(p["ok"] for p in score.points_for_result(timeline, slot, result))
        r._write_step(timeline, slot)
        assert memory.last[-1]["content"] == "Done.\nFiles changed: " + ", ".join(result["files"])
        assert "/workspace/team" not in memory.last[0]["content"]

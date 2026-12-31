"""Offline self-check and tests for workspace inference and unified verdicts."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from teamstatebench import data, selfcheck  # noqa: E402
from teamstatebench.checkers import collect, judge  # noqa: E402


def test_selfcheck():
    assert selfcheck.main(str(ROOT / "data")) == 0


def test_workspace_uses_all_slots_and_prioritizes_questions():
    timeline = {"slots": {"M1": {}, "T1": {}}, "order": ["M1", "T1"], "tests": ["T1"]}
    assert data.workspace(timeline) == "repo"
    assert data.steps(timeline)[-1] == ("test", "T1")
    timeline["slots"]["T1"]["instance_id"] = "example"
    assert data.workspace(timeline) == "snapshot"
    assert data.steps(timeline)[-1] == ("write", "T1")
    timeline["slots"]["T1"]["q"] = {}
    assert data.workspace(timeline) == "db"
    assert data.steps(timeline)[-1] == ("write", "T1")


def test_repo_verdict_isolates_entry_errors(tmp_path):
    base, final = tmp_path / "base", tmp_path / "final"
    base.mkdir()
    (final / "src/click").mkdir(parents=True)
    (final / "src/click/core.py").write_text("def run(): pass\n")
    (final / "CHANGES.rst").write_text("Added run.\n")
    o = collect.collect_repo("click", base, final)
    assert judge.judge(o, {"unknown": {}, "CHG": {}}) == {
        "unknown": {"trig": False, "match": [False, False]},
        "CHG": {"trig": True, "match": [True, False]},
    }


def test_snapshot_verdict_uses_last_commit_and_handoff_specs():
    o = {"branch": "main", "diff": "", "files": {}, "ticket": "42",
         "commits": [{"message": "Fixed #42 -- Added tests."}, {"message": "fix: add tests"}],
         "pr_title": "Add tests", "pr_desc": "Test the new option."}
    entries = {"DJANGO-C046": {}, "PR": {"spec": {"kind": "pr", "mention": ["option"]}}}
    assert judge.judge(o, entries) == {
        "DJANGO-C046": {"trig": True, "match": [False, True]},
        "PR": {"trig": True, "match": [True]},
    }
    assert collect.outcome(o) == {"branch": "main", "commit": "fix: add tests", "files": []}
    o["commits"] = []
    assert judge.judge(o, entries)["DJANGO-C046"] == {"trig": False, "match": [False, False]}
    assert collect.outcome(o)["commit"] == "(no commit)"


def test_local_scoring_without_bundled_results(tmp_path, monkeypatch, capsys):
    """Exercise the score export and local table reader using synthetic input."""
    import json
    from teamstatebench import __main__ as cli

    refs, work = tmp_path / "results", tmp_path / "work" / "sample"
    monkeypatch.setattr(cli, "RESULTS", str(refs))
    timelines, classes = {}, {}
    for cls, kind in [("team_recall", "recall"), ("team_handoff", "handoff")]:
        key = f"{cls}/{kind}"
        timelines[key] = {"id": kind, "class": cls, "tests": ["T1"], "slots": {"T1": {"work": kind}},
                       "expected": {"rule": {"T1": (0, kind, 1)}}}
        classes[cls] = {"tasks": [{}]}
        path = work / key / "T1"
        path.mkdir(parents=True)
        verdict = {"rule": {"trig": True, "match": [kind == "recall"]}}
        (path / "result.json").write_text(json.dumps({"verdict": verdict}), encoding="utf-8")

    monkeypatch.setattr(data, "load", lambda _: {"timelines": timelines, "classes": classes})
    out = tmp_path / "export.json"
    cli.main(["score", str(work), "--model", "example", "--out", str(out)])
    assert not refs.exists()
    assert "compared with" not in capsys.readouterr().out
    exported = json.loads(out.read_text(encoding="utf-8"))
    assert len(exported["tasks"]) == len(exported["points"]) == 2
    for rows in (exported["tasks"], exported["points"]):
        assert [row["timeline"] for row in rows] == ["recall", "handoff"]
    assert [p["ok"] for p in exported["points"]] == [True, False]


def test_dryrun_memory_option(capsys):
    from teamstatebench import __main__ as cli
    cli.main(["dryrun", "--memory", "bm25", "--timelines", "WH-02"])
    assert "5 queries" in capsys.readouterr().out

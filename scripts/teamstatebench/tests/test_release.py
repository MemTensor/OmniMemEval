"""Offline tests for the default execution and its four overlapping scoring views."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from teamstatebench import data, metrics, runner, score, systems  # noqa: E402


@pytest.fixture(scope="module")
def pack():
    return data.load(ROOT / "data")


def test_execution_plan_and_workspaces(pack):
    plan = data.execution_timelines(pack)
    ids = json.loads((ROOT / "data/timeline_ids.json").read_bytes())
    assert set(ids) == set(data.CLASSES)
    assert ids["team_update"] == ids["personal_interference"]
    assert len(plan) == len({t["id"] for t in plan}) == 36
    assert {t["id"] for t in plan} == set().union(*ids.values())
    assert all(len(set(values)) == 12 for values in ids.values())
    assert sum(len(t["tests"]) for t in plan) == 205
    assert sum(len(r) for t in plan for r in t["expected"].values()) == 621
    assert Counter(data.workspace(t) for t in plan) == {"work": 16, "snapshot": 13, "db": 1, "repo": 6}
    instances = json.loads((ROOT / "data/instances.json").read_bytes())
    needed = {t["slots"][s]["instance_id"] for t in plan if data.workspace(t) == "snapshot" for s in t["tests"]}
    assert len(needed) == 54 and needed == set(instances)
    assert len({row["image"] for row in instances.values()}) == 24


def test_joint_selection_is_reversible_and_order_independent(pack):
    a, b = "team_update/click-11", "personal_interference/click-11"
    left, = data.execution_timelines(pack, [a])
    right, = data.execution_timelines(pack, [b])
    both, = data.execution_timelines(pack, ["click-11"])
    reverse = dict(pack, timelines={b: right, a: left})
    assert data.execution_timelines(reverse) == [both]
    assert both["key"] == a
    assert both["score_classes"] == ["team_update", "personal_interference"]
    for t in (left, right):
        assert "score_classes" not in t
        assert t["expected"] != both["expected"]
        assert all(both["expected"][e].items() >= r.items() for e, r in t["expected"].items())
    assert data.execution_timelines(pack, [b, a]) == [both]


def test_joint_selection_rejects_unequal_inputs(pack):
    k = "personal_interference/click-11"
    unequal = [dict(r, task_prompt="changed") if r["timeline_id"] == k else r for r in pack["tasks"]]
    with pytest.raises(ValueError, match="task inputs differ"):
        data.execution_timelines(dict(pack, tasks=unequal))
    sessions = dict(pack["sessions"])
    sessions[k] = dict(sessions[k], slots=[])
    with pytest.raises(ValueError, match="frozen sessions differ"):
        data.execution_timelines(dict(pack, sessions=sessions))
    views = dict(pack["timelines"])
    views[k] = dict(views[k], expected=views["team_update/click-11"]["expected"])
    with pytest.raises(ValueError, match="overlapping checks"):
        data.execution_timelines(dict(pack, timelines=views))


def test_one_answer_per_task_and_rule_denominators(pack, tmp_path):
    # Synthetic all-pass deliveries exercise the real work-tree reader, without a model.
    for t in data.execution_timelines(pack):
        for s in t["tests"]:
            path = tmp_path / t["key"] / s
            path.mkdir(parents=True)
            verdict = {name: {"trig": True, "match": [True] * (row[s][0] + 1)}
                       for name, row in t["expected"].items() if s in row}
            result = dict(verdict=verdict, files=["example"], score_classes=t.get("score_classes", [t["class"]]))
            (path / "result.json").write_text(json.dumps(result))
    points, tasks = score.points_from_work(pack, tmp_path)
    assert len(tasks) == len({(t["timeline"], t["s"]) for t in tasks}) == 205
    assert len(points) == 621
    assert metrics.completion_counts(points) == {"timeline": (36, 36), "task": (205, 205), "rule": (621, 621)}
    by_kind = defaultdict(list)
    for p in points:
        by_kind[p["kind"]].append(p)
    assert {k: tuple(v[1] for v in metrics.completion_counts(rows).values()) for k, rows in by_kind.items()} == {
        "handoff": (12, 85, 173), "recall": (12, 60, 120), "update": (24, 114, 180), "personal": (12, 60, 148),
    }
    other = tmp_path / "personal_interference/click-11/T3"
    other.mkdir(parents=True)
    (other / "result.json").write_text('{"verdict": {}}')
    with pytest.raises(ValueError, match="multiple answers"):
        score.points_from_work(pack, tmp_path)


def test_failed_and_inapplicable_checks():
    points = [
        dict(timeline="a", s="T1", kind="recall", sc=True, ok=True),
        dict(timeline="a", s="T1", kind="update", sc=True, ok=False),
        dict(timeline="a", s="T2", kind="update", sc=False, ok=False),
        dict(timeline="b", s="T1", kind="handoff", sc=True, ok=True),
    ]
    assert metrics.completion_counts(points) == {"timeline": (1, 2), "task": (1, 3), "rule": (2, 3)}
    assert metrics.task_completion(points) == 1 / 3
    assert metrics.timeline_completion(points) == 1 / 2
    assert metrics.task_completion(points[2:3]) == 0
    assert metrics.kind_rate(points[2:3]) is None


def test_runner_has_one_copy_of_each_task(tmp_path, monkeypatch):
    executed = []
    job = runner.Runner(systems.NoMemory(), "offline", tmp_path, "example",
                        data_root=str(ROOT / "data"), workers=1)

    def capture(timeline, slot):
        executed.append((timeline["id"], slot))

    monkeypatch.setattr(job, "run_test", capture)
    assert job.run()
    assert len(executed) == len(set(executed)) == 205


def test_cli_usage_keeps_missing_counters_unknown(tmp_path):
    path = tmp_path / "turn.jsonl"
    assert runner.usage(path) == {"in": None, "cached": None, "out": None}

    def log(*rows):
        path.write_text("".join(json.dumps({"type": "turn.completed", "usage": row}) + "\n"
                                for row in rows))
        return runner.usage(path)

    first = {"input_tokens": 80, "cached_input_tokens": 20, "output_tokens": 40}
    assert log(first) == {"in": 80, "cached": 20, "out": 40}
    assert log(first, {"input_tokens": 20, "output_tokens": 10}) == {"in": 100, "cached": None, "out": 50}
    assert log(first, None) == {"in": None, "cached": None, "out": None}
    assert log({"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}) == {
        "in": 0, "cached": 0, "out": 0,
    }


def test_diagnostics_select_kinds_after_merging():
    base = dict(c="demo", cls="team_recall", timeline="example", s="T1", sc=True)
    rows = [dict(base, kind="recall", ok=True), dict(base, kind="update", ok=False)]
    lines = score.completion_table(rows).splitlines()[2:]
    assert [line.split("|")[1].strip() for line in lines] == ["Team Recall", "Team Update", "All"]
    assert lines[-1] == "| All | 0/1 (0.0%) | 0/1 (0.0%) | 1/2 (50.0%) |"

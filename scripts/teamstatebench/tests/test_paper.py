"""Offline regression tests for the released main-table protocol."""
import hashlib
import json
import os
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from teamstatebench import __main__ as cli
from teamstatebench import data as D, metrics, paper, protocol, runner, score, study_io, systems, usage

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pack():
    return paper.plan(ROOT)


def test_main_table_plan(pack):
    _, timelines = pack
    config = paper.CONFIGS
    assert list(config) == [
        "qw120", "gpt120", "ds120", "mem0", "letta", "hindsight", "grep", "state",
        "everos", "graphrag", "dense", "bm25", "memorag", "none", "oracle",
    ]
    assert Counter(c.model for c in config.values()) == {
        "deepseek-v4.1-flash-1017": 13, "qwen3.8-flash": 1, "gpt-6-luna": 1,
    }
    for spec in config.values():
        assert (ROOT / "environments/requirements" / (spec.environment + ".txt")).is_file()
    assert [k for keys in paper.FAMILIES.values() for k in keys] == list(config)[:-2]
    assert sum(len(t["order"]) for t in timelines) == 1162
    assert sum(sum(a == "write" for a, _ in D.steps(t)) for t in timelines) == 1156
    ids = {t["slots"][s]["instance_id"] for t in timelines if D.workspace(t) == "snapshot" for s in t["tests"]}
    assets = json.loads((ROOT / "environments/paper_inputs.json").read_bytes())
    assert ids == set(assets["snapshot_trees"]) and len(ids) == 54
    assert all(len(v) == 40 for v in assets["snapshot_trees"].values())
    assert sum(D.workspace(t) == "db" for t in timelines) == 1
    assert (ROOT / "memory/_study/grep_history").stat().st_mode & 0o111


def test_cross_user_definition(pack):
    _, timelines = pack
    counts = Counter()
    for t in timelines:
        source_users = {slot["member"] for key, slot in t["slots"].items()
                        if key not in t["tests"] and "background_id" not in slot}
        for i, task in enumerate(t["tests"]):
            if t["slots"][task]["member"] not in source_users:
                counts["first"] += i == 0
                counts["all"] += 1
                counts.update({row[task][1] for row in t["expected"].values() if task in row})
    assert counts == dict(handoff=85, recall=24, update=63, personal=42, all=151, first=30)


def test_schedule_and_merged_views():
    _, (t,) = paper.plan(ROOT, "click-11")
    assert t["score_classes"] == ["team_update", "personal_interference"]
    for bad in ("", "team_update/click-11", "WH-02,WH-02", "unknown"):
        with pytest.raises(ValueError):
            paper.plan(ROOT, bad)


def test_authoritative_controls(pack, tmp_path):
    _, timelines = pack
    job = runner.Runner(systems.NoMemory(), "oracle", tmp_path, paper.DEEPSEEK,
                        oracle=True, data_root=ROOT / "data")
    inputs = {}
    for t in timelines:
        for slot in t["tests"]:
            task = job.prompts[t["key"], slot]
            text = job.query(t, slot, task)
            args = D.workspace(t), t["repo"], t["slots"][slot]["name"], task
            if args[0] == "db":
                assert text.startswith("Alex's handoff note for Blake:\n")
            msg = protocol.task_message(*args, text, oracle=True)
            assert msg.startswith(protocol.ORACLE_INSTRUCTION)
            assert protocol.ORACLE_INSTRUCTION not in protocol.task_message(*args, text)
            assert "<team_memory>" not in protocol.task_message(*args)
            inputs[t["id"] + "/" + slot] = msg
    # Only the frozen benchmark inputs, independent of any model or output.
    assert len(inputs) == 205
    raw = json.dumps(inputs, sort_keys=True, ensure_ascii=False).encode()
    assert hashlib.sha256(raw).hexdigest() == "2dd2bfa5e978ca3d4cc2bb5c5a84fc5ebba8cacca8f68796c817ac7d951840d6"
    with pytest.raises(ValueError):
        protocol.inject_block("", oracle=True)


def test_macro_scores_and_empty_checks():
    def pt(slot, correct, applicable=True, kind="handoff"):
        return dict(timeline="example", s=slot, kind=kind, sc=applicable, ok=correct)

    rows = [pt(1, True), pt(2, True), pt(2, False), pt(2, False),
            pt(3, False, False), pt(1, False, False)]
    assert metrics.paper_rates(rows) == (F(1, 3), F(4, 9))
    assert metrics.paper_rates(rows[4:]) == (0, 0)
    assert metrics.paper_rates([]) == (None, None)
    assert score.display_rate(F(33, 40)) == "0.83"
    # One delivery can pass a class and fail overall. No unit with no checks is added.
    mixed = [pt(1, True, kind="update"), pt(1, False, kind="personal")]
    assert score.paper_row(mixed) == [None] * 4 + [1, 1, 0, 0, 0]
    assert metrics.paper_rates(mixed)[1] == F(1, 2)
    assert "Avg" not in score.paper_table({"a": rows}, {"Avg": ["a", "b"]})
    assert "Avg" in score.paper_table({"a": rows, "b": mixed}, {"Avg": ["a", "b"]})


def test_full_session_boundaries():
    class Recorder:
        whole_session = True

        def __init__(self):
            self.calls = []

        def ingest(self, *args):
            self.calls.append(args)

        write = ingest

    messages = [("assistant", str(i) * 3000) for i in range(10)]
    recorder = Recorder()
    assert systems.write_session(recorder, "one", "sid", "date", messages) == 1
    assert len(recorder.calls) == 1 and len(recorder.calls[0][-1]) == 10
    recorder.whole_session = False
    assert systems.write_session(recorder, "two", "sid", "date", messages) == 2
    assert [row[1] for row in recorder.calls] == ["sid", "sid-p0", "sid-p1"]


def test_incomplete_and_interrupted_cli(tmp_path):
    path = tmp_path / "turn.jsonl"
    command = {"type": "item.completed", "item": {"type": "command_execution", "exit_code": 0}}
    completed = {"type": "turn.completed"}
    for events in ([], [completed], [command, {"type": "turn.failed"}], [command, completed, completed]):
        path.write_text("".join(json.dumps(ev) + "\n" for ev in events))
        with pytest.raises(ValueError):
            study_io.turn_evidence(path, False)
    path.write_text(json.dumps(command) + "\n")
    assert study_io.turn_evidence(path, True)["actions"] == 1
    with path.open("a") as out:
        print(json.dumps({"type": "error", "message": "Reconnecting... "}), file=out)
    with pytest.raises(ValueError):
        study_io.turn_evidence(path, True)
    with pytest.raises(ValueError):
        study_io.prompt_record(tmp_path, "unseen request")


def fake_agent(self, image, mounts, cwd, prompt, out, cname, timeout, env=None, retries=0):
    assert retries == 0
    folder = Path(out).parent
    log = folder / "home/sessions/2026/01/01/rollout-test.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps({"type": "response_item", "payload": {
        "role": "user", "content": [{"type": "input_text", "text": prompt}]}}) + "\n")
    events = [{"type": "turn.started"},
              {"type": "item.completed", "item": {"type": "agent_message", "text": "stub"}},
              {"type": "turn.completed", "usage": {"input_tokens": 2, "output_tokens": 1}}]
    Path(out).write_text("".join(json.dumps(ev) + "\n" for ev in events))
    return "stub", False


@pytest.mark.parametrize("key", ["none", "oracle", "bm25"])
def test_local_office_run_and_receipts(tmp_path, monkeypatch, capsys, key):
    monkeypatch.setattr(runner.Runner, "codex", fake_agent)
    monkeypatch.setattr(runner, "preflight", lambda *args: [])
    args = SimpleNamespace(config=key, work=tmp_path, workers=2, root=ROOT, retry_incomplete=False,
                           gateway="http://host.docker.internal:8765/v1")
    data, selected = paper.plan(ROOT, "WH-02")
    sig = paper.fingerprint(ROOT)
    with patch.dict(os.environ):
        paper.run(args, data, selected, sig)
        with pytest.raises(ValueError, match="already exists"):
            paper.run(args, data, selected, sig)
    paper.report(args, data, selected, sig)
    assert "5 distinct tasks" in capsys.readouterr().out
    with pytest.raises(ValueError, match="Incompatible"):
        paper.report(args, data, selected, "other-code")
    delivery = next((tmp_path / key).glob("attempt-*/*/*/*/result.json"))
    delivery.write_bytes(delivery.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Changed"):
        paper.report(args, data, selected, sig)


def test_only_incomplete_timelines_restarted(tmp_path, monkeypatch):
    def interrupted(self, image, mounts, cwd, prompt, out, *rest, **kwargs):
        if "WH-02/T2" in str(out) and "attempt-0001" in str(out):
            raise RuntimeError("temporary upstream error")
        return fake_agent(self, image, mounts, cwd, prompt, out, *rest, **kwargs)

    monkeypatch.setattr(runner.Runner, "codex", interrupted)
    monkeypatch.setattr(runner, "preflight", lambda *args: [])
    data, selected = paper.plan(ROOT, "WH-02,WH-03")
    args = SimpleNamespace(config="bm25", work=tmp_path, workers=2, root=ROOT,
                           retry_incomplete=False, gateway="http://host.docker.internal:8765/v1")
    with patch.dict(os.environ):
        with pytest.raises(ValueError, match="1/2 complete"):
            paper.run(args, data, selected, "signature")
        with pytest.raises(ValueError, match="incomplete"):
            paper.report(args, data, selected, "signature")
        args.retry_incomplete = True
        paper.run(args, data, selected, "signature")
        paper.run(args, data, selected, "signature")
    files = sorted((tmp_path / "bm25").glob("attempt-*/manifest.json"))
    first, second = [paper.read(path) for path in files]
    assert first["namespace"] != second["namespace"] and second["scheduled"] == ["WH-02"]
    assert not (files[1].parent / "team_handoff/WH-03").exists()
    paper.report(args, data, selected, "signature")
    costs = usage.resources(tmp_path / "bm25")
    # The first task ran twice but is graded once.
    tasks = sum(len(t["tests"]) for t in selected)
    assert costs["usage"]["task"]["total_tokens"] == 3 * (tasks + 1)
    assert costs["usage"]["memory"] is None
    assert [a["usage"]["task"]["calls"] for a in costs["attempts"]] == [
        1 + len(selected[1]["tests"]), len(selected[0]["tests"])]


def test_custom_task_model_cannot_enter_paper_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.Runner, "codex", fake_agent)
    monkeypatch.setattr(runner, "preflight", lambda *args: [])
    subset = ["--timelines", "WH-02"]
    args = ["run", "--memory", "bm25", "--task-model", "other-model",
            "--gateway", "http://localhost:8765/v1", "--output", str(tmp_path), *subset]
    with patch.dict(os.environ):
        cli.main(args)
        cli.main([*args, "--resume"])
    folder = tmp_path / "bm25"
    assert len(list(folder.glob("attempt-*"))) == 1
    summary = paper.read(folder / "summary.json")
    assert summary["models"] == dict(task="other-model", memory=None, embedding=None)
    assert summary["usage"]["task"]["total_tokens"] == 15
    assert summary["scores"][-1]["tasks"] == 5
    (folder / "summary.json").unlink()
    cli.main(["score", str(folder)])
    assert paper.read(folder / "summary.json") == summary
    with pytest.raises(SystemExit, match="Incompatible"):
        cli.main(["paper", "score", "--config", "bm25", "--work", str(tmp_path), *subset])

"""Exercise the real WR-09 loader, prompt, judge and write-back without Docker or APIs."""

import json
from pathlib import Path

import pytest

from collaborative_memory import team_sample as sample
from collaborative_memory.team_gateway import Audit, MODEL
from teamstatebench import runner


class Memory:
    space_id = "isolated-sample"

    def __init__(self, context="recalled agreement"):
        self.context = context
        self.adds = {}
        self.queries = []

    def add(self, session_id, messages):
        self.adds[session_id] = messages

    def search(self, query):
        self.queries.append(query)
        return self.context


def test_shortened_task_uses_official_runner_and_writes_clean_history(tmp_path, monkeypatch):
    memory = Memory()
    timeline = sample.selection()
    audit = Audit(None)

    def fake_codex(self, image, mounts, cwd, prompt, out, *args, **kwargs):
        assert self.model == MODEL
        assert audit.expected in prompt
        assert "I'm Casey." in prompt
        assert memory.queries == [self.prompts[(timeline["key"], "T1")]]
        assert list(memory.adds) == [f"WR-09-M{i}" for i in range(1, 7)]
        assert memory.adds["WR-09-M1"][0]["user_id"] == "Blake"
        assert memory.adds["WR-09-M2"][0]["user_id"] == "Alex"
        audit.injected = True
        audit.rows.append(dict(model=MODEL, input_tokens=153, output_tokens=22))
        rollout = Path(out).parent / "home/sessions/2000/01/01/rollout-test.jsonl"
        rollout.parent.mkdir(parents=True)
        rollout.write_text(json.dumps(dict(type="response_item",
                                           payload=dict(role="user", content=[dict(text=prompt)]))) + "\n")
        events = [
            {"type": "item.completed", "item": {"type": "command_execution", "command": "ls",
                                                  "aggregated_output": "claim.md", "exit_code": 0}},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "Reviewed."}},
            {"type": "turn.completed", "usage": {"input_tokens": 153, "output_tokens": 22}},
        ]
        Path(out).write_text("".join(json.dumps(e) + "\n" for e in events))
        return "Reviewed.", False

    monkeypatch.setattr(runner.Runner, "codex", fake_codex)
    report = sample.run(tmp_path, timeline, memory, "unused", audit)
    assert report == json.loads((tmp_path / "summary.json").read_bytes())
    assert report["task"] == "team_recall/WR-09/T1"
    assert len(report["omitted_history"]) == 13
    assert report["usage_matches"] and report["task_written_back"]
    assert report["scheduled"] == 3 and report["sr"] == report["ps"] == 0
    assert len(memory.adds) == 7
    trajectory = memory.adds["WR-09-T1"]
    assert trajectory[0]["user_id"] == "Casey"
    history = "\n".join(m["content"] for m in trajectory)
    assert memory.queries[0] in history and "claim.md" in history and "Reviewed." in history
    assert memory.context not in history


def test_empty_memory_stops_before_task_execution(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("No Codex calls with empty memory")

    monkeypatch.setattr(runner.Runner, "codex", forbidden)
    with pytest.raises(ValueError, match="no context"):
        sample.run(tmp_path, sample.selection(), Memory(" \x00 "), "unused", Audit(None))
    assert not (tmp_path / "summary.json").exists()

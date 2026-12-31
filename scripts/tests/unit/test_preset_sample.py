"""Exercise preset selection, SDK batching and the released one-task scorer offline."""

import json
from pathlib import Path
from threading import Barrier

import pytest

from collaborative_memory import preset_sample as sample
from teamstatebench import runner


def test_plan_only_resolves_used_roles(monkeypatch, capsys):
    monkeypatch.setattr(sample.runtime, "settings", lambda *_: pytest.fail("read secrets"))
    assert sample.main(["--plan", "--memory", *sample.CONFIGS]) == 0
    assert "15 task(s)" in capsys.readouterr().out
    assert sample.main(["--plan", "--memory", "bm25", "mem0", "--task-model", "agent",
                        "--memory-model", "chat", "--embedding-model", "encoder"]) == 0
    text = capsys.readouterr().out
    assert "bm25 {'task': 'agent', 'memory': None, 'embedding': None}" in text
    assert "mem0 {'task': 'agent', 'memory': 'chat', 'embedding': 'encoder'}" in text


@pytest.mark.parametrize("args", [
    ["bm25", "bm25"], ["qw120", "gpt120", "--task-model", "same"], ["none", "--parallel", "0"],
])
def test_reject_ambiguous_or_duplicate_runs(args):
    with pytest.raises(SystemExit, match="2"):
        sample.main(["--plan", "--memory", *args])


def test_parallel_failure_keeps_other_results_and_prepares_sdk_once(monkeypatch, tmp_path):
    prepared, started = [], []
    barrier = Barrier(2)
    runtime = sample.runtime
    monkeypatch.setattr(runtime, "settings", lambda _: {})
    monkeypatch.setattr(runtime, "provider_routes", lambda _: ())
    monkeypatch.setattr(runtime, "docker_bridge", lambda _: "localhost")

    def prepare(root, selected, config, env):
        prepared.append(config.environment)
        return "python"

    def launch(key, conf, folder, *args):
        assert folder == tmp_path / "run" / key and conf.model == "test"
        started.append(key)
        barrier.wait(timeout=5)
        if key == "oracle":
            raise RuntimeError("failed")
        return dict(sr=0, ps=0, injected_chars=0)

    monkeypatch.setattr(runtime, "prepare", prepare)
    monkeypatch.setattr(sample, "launch", launch)
    args = ["--memory", "none", "oracle", "--task-model", "test", "--output", str(tmp_path / "run")]
    assert sample.main(args) == 1
    assert sorted(started) == ["none", "oracle"] and prepared == ["base"]
    with pytest.raises(FileExistsError):
        sample.main(args)


@pytest.mark.parametrize("key", ["none", "oracle", "bm25"])
def test_one_scored_task_per_preset(key, monkeypatch, tmp_path):
    # Keep the real adapter, prompt construction, scoring and write-back.
    monkeypatch.setattr(sample.os, "environ", sample.os.environ.copy())
    calls = []

    def codex(self, image, mounts, cwd, prompt, out, *args, **kwargs):
        calls.append(prompt)
        rollout = Path(out).parent / "home/sessions/2000/01/01/rollout-test.jsonl"
        rollout.parent.mkdir(parents=True)
        rollout.write_text(json.dumps(dict(type="response_item",
                                           payload=dict(role="user", content=[dict(text=prompt)]))) + "\n")
        events = [
            {"type": "item.completed", "item": {"type": "agent_message", "text": "Reviewed."}},
            {"type": "turn.completed", "usage": {"input_tokens": 100, "output_tokens": 10}},
        ]
        Path(out).write_text("".join(json.dumps(e) + "\n" for e in events))
        return "Reviewed.", False

    monkeypatch.setattr(runner.Runner, "codex", codex)
    sample.run_task(key, tmp_path, "unused", sample.CONFIGS[key].with_models(key, "test"))
    result = json.loads((tmp_path / "sample.json").read_text())
    assert len(calls) == 1 and len(result["checks"]) == 3
    assert result["models"]["task"] == "test" and result["ps"] == result["sr"] == 0
    assert (result["injected_chars"] > 0) == (key != "none")
    writes = tmp_path / "writes/team_recall/WR-09"
    assert len(list(writes.glob("*.json"))) == (7 if key == "bm25" else 0)
    assert result["written_back"] == (key == "bm25")

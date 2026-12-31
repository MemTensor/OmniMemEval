"""Contracts used by the public installation, evaluation and memory examples."""
import json
from pathlib import Path

import pytest

from teamstatebench import __main__ as cli
from teamstatebench import config, paper, systems


def test_real_example_needs_no_factory(tmp_path):
    adapter = tmp_path / "my_memory.py"
    adapter.write_bytes((config.ROOT / "examples/my_memory.py").read_bytes())
    memory = systems.load(adapter)
    assert type(memory).__name__ == "MyMemory"
    memory.write("one", "session-1", "2026-01-02", [{"role": "user", "content": "Record progress"}])
    assert memory.query("one", "progress") == "Record progress"
    assert memory.query("two", "progress") == ""


def test_existing_factory_is_supported(tmp_path):
    path = tmp_path / "adapter.py"
    path.write_text("from teamstatebench.systems import NoMemory\n"
                    "def create():\n    return NoMemory()\n")
    assert isinstance(systems.load(path), systems.NoMemory)


@pytest.mark.parametrize("source,required", [
    ("class Other: pass", "MyMemory"),
    ("class MyMemory: pass", "write"),
    ("class MyMemory:\n    def write(self, *args): pass", "query"),
])
def test_invalid_plugin_explains_which_method_is_missing(tmp_path, source, required):
    module = tmp_path / "example.py"
    module.write_text(source)
    with pytest.raises(TypeError, match=required):
        systems.load(module)


def test_quick_start_directories(capsys):
    cli.main(["run", "--memory", "bm25", "--model", "deepseek-v4.1-flash-1017", "--workers", "4", "--plan"])
    assert "Output: outputs/bm25\n" in capsys.readouterr().out
    cli.main(["run", "--memory", "bm25", "--category", "team_handoff", "--plan"])
    out = capsys.readouterr().out
    assert "Output: outputs/team_handoff/bm25\n" in out
    assert "team_handoff: 85 tasks, 173 checks" in out
    cli.main(["run", "--memory", "bm25", "--category", "team_handoff", "--work", "other", "--plan"])
    assert "Output: other/bm25\n" in capsys.readouterr().out


def test_registry_controls_both_plan_and_protocol_signature(tmp_path):
    folder = tmp_path / "configs/memory"
    folder.mkdir(parents=True)
    path = folder / "presets.json"
    data = json.loads((config.ROOT / "configs/memory/presets.json").read_bytes())
    path.write_text(json.dumps(data))
    before = paper.fingerprint(tmp_path)
    data["RAG Avg"]["bm25"]["agent"] = "qwen"
    path.write_text(json.dumps(data))
    specs, families = config.load_presets(path, config.MODELS)
    assert specs["bm25"].model == config.MODELS["qwen"]
    assert specs["bm25"].adapter == "bm25/adapter.py"
    assert families == paper.FAMILIES
    assert paper.fingerprint(tmp_path) != before
    data["RAG Avg"]["bm25"]["adapter"] = "../unrelated.py"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="adapter path"):
        config.load_presets(path, config.MODELS)


def test_registry_pins_and_models_are_part_of_run_signature(tmp_path):
    previous = paper.fingerprint(tmp_path)
    for name in ("configs/agents/models.json", "configs/memory/settings.json",
                 "environments/requirements/base.constraints", "memory/bm25/adapter.py"):
        target = tmp_path / name
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes((config.ROOT / name).read_bytes())
        current = paper.fingerprint(tmp_path)
        assert current != previous
        previous = current


def test_unimplemented_query_fails_before_agent_execution(tmp_path):
    module = tmp_path / "stub.py"
    module.write_text("class MyMemory:\n    def write(self, *args): ...\n    def query(self, *args): ...\n")
    memory = systems.load(module)
    with pytest.raises(TypeError, match="must return a string"):
        systems.query_memory(memory, "project", "test prompt")

"""Run settings must reach the right model, service and verified report."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from teamstatebench import MemoryClient, config, paper, runtime, usage
from teamstatebench import __main__ as cli
from teamstatebench.progress import Progress

ROOT = config.ROOT


def test_preset_model_matrix():
    for key, spec in config.CONFIGS.items():
        original = spec.models(key)
        expected = {"task": spec.model, "memory": None, "embedding": None}
        if key in ("mem0", "letta", "hindsight", "state", "everos", "graphrag", "memorag"):
            expected["memory"] = config.MEMORY_MODEL
        if key in ("mem0", "hindsight", "everos", "graphrag", "dense", "memorag"):
            expected["embedding"] = config.EMBEDDING
        assert original == expected
        changed = spec.with_models(key, "other-task", "other-chat" if original["memory"] else None,
                                   "other-vector" if original["embedding"] else None)
        assert changed.models(key)["task"] == "other-task"
        assert config.CONFIGS[key].models(key) == original
        assert changed.adapter == spec.adapter


def test_preview_overrides_and_aliases(capsys):
    cli.main(["run", "--memory", "mem0", "--task-model", "provider/task-2", "--memory-model", "chat-v1",
              "--embedding-model", "vectors", "--output", "my-runs", "--plan"])
    text = capsys.readouterr().out
    assert all(k in text for k in ("custom configuration", "provider/task-2", "chat-v1", "vectors", "my-runs/mem0"))
    cli.main(["run", "--memory", "bm25", "--model", "new-model", "--work", "more", "--plan"])
    text = capsys.readouterr().out
    assert "new-model" in text and "more/bm25" in text and text.count("not used") == 2
    cli.main(["run", "--memory", "mem0", "--plan"])
    assert "paper preset" in capsys.readouterr().out


def test_missing_attempt_cannot_start_a_paid_resume(tmp_path):
    with pytest.raises(SystemExit, match="No attempts"):
        cli.main(["run", "--memory", "none", "--resume", "--output", str(tmp_path)])


def test_route_fallback_credentials_and_child_env(tmp_path):
    base = {"OPENAI_BASE_URL": "https://task.invalid/v1/", "OPENAI_API_KEY": "task-value"}
    other = {"UPSTREAM_CHAT_BASE_URL": "https://legacy.invalid/v1", "UPSTREAM_CHAT_API_KEY": "legacy",
             "MEMORY_BASE_URL": "https://chat.invalid/v1", "MEMORY_API_KEY": "chat-value",
             "EMBEDDING_BASE_URL": "https://enc.invalid/v1", "EMBEDDING_API_KEY": "vector-value"}
    assert runtime.provider_routes(base) == (("https://task.invalid", "task-value"), {})
    with patch.dict(os.environ, {**base, **other}, clear=True):
        default, routes = runtime.provider_routes(runtime.settings(tmp_path))
        assert default == ("https://task.invalid", "task-value")
        assert routes == {"/v1/chat/completions": ("https://chat.invalid", "chat-value"),
                          "/v1/embeddings": ("https://enc.invalid", "vector-value")}
        assert not runtime.child_env()
        for name in ("MEMORY_API_KEY", "EMBEDDING_BASE_URL"):
            with pytest.raises(ValueError, match=name):
                runtime.provider_routes({**base, **other, name: ""})


@pytest.mark.parametrize("service", ["hindsight", "everos"])
def test_service_receives_selected_models(monkeypatch, tmp_path, service):
    gateway_env = {"TSB_BASE_URL": "http://127.0.0.1:1/v1", "TSB_API_KEY": "ephemeral",
                   "TSB_LLM": "memory-model", "TSB_EMB": "embedding-model"}
    launched = []

    def popen(cmd, **kwargs):
        launched.append((cmd, kwargs["env"]))
        return SimpleNamespace(pid=1234, wait=lambda **kw: None)

    monkeypatch.setattr(runtime.subprocess, "Popen", popen)
    monkeypatch.setattr(runtime, "wait_for_service", lambda *args: None)
    monkeypatch.setattr(os, "killpg", lambda *args: None)
    monkeypatch.setattr(runtime.socket, "socket", MagicMock())
    with runtime.service(ROOT, service, Path(sys.executable), gateway_env, "postgresql://localhost/demo"):
        pass
    cmd, child = launched[0]
    assert "HINDSIGHT_API_DATABASE_URL" not in gateway_env
    with patch.dict(os.environ, child, clear=True):
        script = runpy.run_path(str(ROOT / cmd[1]))
        memory = cmd[cmd.index("--memory-model") + 1]
        encoder = cmd[cmd.index("--embedding-model") + 1]
        script["service_command"](service, tmp_path, 9000, memory, encoder)
        if service == "hindsight":
            assert os.environ["HINDSIGHT_API_LLM_MODEL"] == "memory-model"
            assert os.environ["HINDSIGHT_API_EMBEDDINGS_OPENAI_MODEL"] == "embedding-model"
        else:
            assert os.environ["EVEROS_LLM__MODEL"] == "memory-model"
            assert os.environ["EVEROS_EMBEDDING__MODEL"] == "embedding-model"


def test_state_and_dense_follow_override(tmp_path, monkeypatch):
    import io
    import urllib.request

    calls = []

    def urlopen(req, timeout):
        data = json.loads(req.data)
        calls.append(data)
        if "messages" in data:
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": '{"add":[]}'}}]}).encode())
        return io.BytesIO(json.dumps({"data": [{"index": i, "embedding": [1] * 1536}
                                               for i in range(len(data["input"]))]}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with patch.dict(os.environ, {}, clear=True):
        paper.configure(tmp_path, "namespace", "other-chat", "other-encoder")
        dense = paper.make_system(ROOT, "dense")
        dense.write("timeline", "s", "date", [{"content": "a message"}])
        assert dense.query("timeline", "a question") == "a message"
        assert len(calls) == 2 and all(c["model"] == "other-encoder" for c in calls)
        state = paper.make_system(ROOT, "state")
        state.local.path = tmp_path / "state-test.json"
        assert state.llm("test") == '{"add":[]}'
        assert calls[-1]["model"] == "other-chat" and "thinking" not in calls[-1]


def test_gateway_model_specific_options():
    gateway = runpy.run_path(str(ROOT / "environments/gateway_proxy.py"))
    gateway["ALLOWED"]["/v1/embeddings"].add("text-embedding-3-large")
    gateway["ALLOWED"]["/v1/chat/completions"].add("custom-llm")
    _, body = gateway["prepare"]("/rag/v1/chat/completions", '{"model":"custom-llm","max_completion_tokens":10}')
    assert json.loads(body) == {"model": "custom-llm", "max_completion_tokens": 10}
    _, body = gateway["prepare"]("/v1/embeddings", '{"model":"text-embedding-3-large"}')
    assert json.loads(body)["dimensions"] == 1536
    _, body = gateway["prepare"]("/v1/embeddings", json.dumps(dict(model=paper.EMBEDDING)))
    assert "dimensions" not in json.loads(body)


def test_client_offline_and_input_validation():
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(RuntimeError, match="tsb run"):
            MemoryClient()
    with patch.dict(os.environ, {"TSB_BASE_URL": "http://localhost/v1", "TSB_API_KEY": "test",
                                 "TSB_LLM": "chat", "TSB_EMB": "embed"}):
        client = MemoryClient()
        with pytest.raises(ValueError):
            client.chat([], model="different")
        with pytest.raises(ValueError):
            client.chat([], stream=True)
        assert client.embed([]) == []
        with pytest.raises(ValueError):
            client.embed("string")
        with patch.object(client, "_post", return_value={"data": []}), pytest.raises(ValueError):
            client.embed(["one"])


@pytest.mark.parametrize("stream", [False, True])
def test_fragmented_usage_and_cached_input(stream):
    response = usage.ReplyUsage(stream)
    payload = b'{"usage":{"prompt_tokens":10,"completion_tokens":4,"prompt_tokens_details":{"cached_tokens":6}}}'
    if stream:
        payload = b'data: {"usage":null}\r\n\r\ndata: ' + payload + b'\n\ndata: [DONE]'
    for i in range(0, len(payload), 7):
        response.feed(payload[i:i+7])
    meter = usage.GatewayMeter()
    meter.record("/v1/chat/completions", response.finish())
    assert meter.rows["memory"] == dict(calls=1, missing_usage=0, input_tokens=10, cached_input_tokens=6,
                                         output_tokens=4, total_tokens=14, known_tokens=14)
    meter.record("/v1/chat/completions", None)
    assert meter.rows["memory"]["total_tokens"] is None
    assert meter.rows["memory"]["known_tokens"] == 14 and meter.rows["memory"]["missing_usage"] == 1


def test_meter_parallel_counts_and_unknowns():
    meter = usage.GatewayMeter()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda _: meter.record("/v1/embeddings", {"total_tokens": 7}), range(100)))
    assert meter.rows["embedding"]["total_tokens"] == 700
    meter.record("/v1/embeddings", {"total_tokens": -1})
    assert meter.rows["embedding"]["total_tokens"] is None
    assert meter.rows["embedding"]["known_tokens"] == 700


def test_progress_includes_prior_successes_and_handles_write_failure(capsys):
    selected = [{"id": "done", "tests": [1, 2]}, {"id": "next", "tests": [1, 2]}]
    progress = Progress(selected, {"done": []}, False)
    progress.task("next", "T1", True)
    progress.timeline("next", False)
    text = capsys.readouterr().out
    assert "Tasks 3/4 | Timelines 1/2 | Errors 0 | ETA ~" in text
    assert "Tasks 3/4 | Timelines 1/2 | Errors 1 | ETA --" in text
    controls = Progress(selected, {}, True)
    for name in ("done", "next"):
        controls.task(name, "T1", True)
        controls.task(name, "T2", name == "done")
    assert "Tasks 3/4 | Timelines 1/2 | Errors 1 | ETA --" in capsys.readouterr().out

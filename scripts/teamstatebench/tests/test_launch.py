"""Offline checks for the public entry points, including an isolated worker."""
from __future__ import annotations

import csv
import http.client
import io
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
from urllib.request import OpenerDirector
from urllib.parse import urlsplit

import pytest

from teamstatebench import __main__ as cli
from teamstatebench import paper, runtime

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("category,scheduled,focus", [
    ("team_handoff", "12 timelines, 85 distinct tasks", "85 tasks, 173 checks"),
    ("team_recall", "12 timelines, 60 distinct tasks", "60 tasks, 120 checks"),
    ("team_update", "24 timelines, 120 distinct tasks", "114 tasks, 180 checks"),
    ("personal_interference", "12 timelines, 60 distinct tasks", "60 tasks, 148 checks"),
])
def test_check_categories(capsys, category, scheduled, focus):
    cli.main(["run", "--memory", "bm25", "--category", category, "--plan"])
    text = capsys.readouterr().out
    assert scheduled in text and f"{category}: {focus}" in text


def test_plan_is_side_effect_free(tmp_path, monkeypatch, capsys):
    plugin = tmp_path / "memory.py"
    plugin.write_text("raise RuntimeError('adapter was executed')\n")
    monkeypatch.setattr(runtime, "settings", lambda root: pytest.fail("opened credentials"))
    monkeypatch.setattr(runtime, "prepare", lambda *args: pytest.fail("ran setup"))
    cli.main(["run", "--memory", str(plugin), "--work", str(tmp_path), "--plan"])
    assert "36 timelines, 205 distinct tasks, 621 checks" in capsys.readouterr().out
    assert not (tmp_path / "memory").exists()
    cli.main(["run", "--memory", "gpt120", "--timelines", "WH-02", "--plan"])
    assert "gpt-6-luna" in capsys.readouterr().out


@pytest.mark.parametrize("args", [
    ["bm25", "--model", "invalid name"], ["not-a-preset"], ["bm25", "--workers", "0"],
    ["bm25", "--memory-model", "unused"], ["state", "--embedding-model", "unused"],
    ["mem0", "--memory-model", ""], ["mem0", "--embedding-model", "bad\nmodel"],
    ["bm25", "--timelines", "WH-02", "--category", "team_recall"],
    ["bm25", "--timelines", "WH-02,WH-02"], ["bm25", "--classes", "team_update"],
    ["examples/my_memory.py", "--name", "oracle"], ["examples/my_memory.py", "--name", "../bad"],
])
def test_invalid_requests_fail_before_setup(args):
    with pytest.raises(SystemExit):
        cli.main(["run", "--memory", *args, "--plan"])


def test_credentials_are_literal_and_private(tmp_path):
    path = tmp_path / ".env"
    sentinel = tmp_path / "unexpected"
    path.write_text(f"ignored=$(touch {sentinel})\nOPENAI_BASE_URL='https://example.invalid/v1'\n"
                    "OPENAI_API_KEY='local-value'\nUPSTREAM_CHAT_API_KEY=only-one\n")
    with patch.dict(os.environ, {"OPENAI_API_KEY": "priority"}, clear=True):
        values = runtime.settings(tmp_path)
        assert not sentinel.exists() and "ignored" not in values
        assert "OPENAI_API_KEY" not in runtime.child_env()
        with pytest.raises(ValueError, match="UPSTREAM_CHAT_BASE_URL"):
            runtime.provider_routes(values)
        values["UPSTREAM_CHAT_BASE_URL"] = "https://chat.invalid/v1"
        default, overrides = runtime.provider_routes(values)
        assert default == ("https://example.invalid", "priority")
        assert overrides == {"/v1/chat/completions": ("https://chat.invalid", "only-one")}
        values["OPENAI_BASE_URL"] = "https://user:secret@example.invalid/v1"
        with pytest.raises(ValueError) as e:
            runtime.provider_routes(values)
        assert "secret" not in str(e.value)


def test_workspace_setup_respects_selection(tmp_path, monkeypatch):
    from subprocess import CompletedProcess

    calls = []

    def record(cmd, **kwargs):
        calls.append(list(cmd))
        return CompletedProcess(cmd, 0)

    monkeypatch.setattr(runtime.runner, "ENV", str(tmp_path / "environments"))
    monkeypatch.setattr(paper, "check_env", lambda *a: None)
    monkeypatch.delenv("TSB_DB_PATH", raising=False)
    office = paper.plan(ROOT, "WH-02")[1]
    database = paper.plan(ROOT, "DB-01")[1]
    repo = paper.plan(ROOT, "click-11")[1]
    monkeypatch.setattr(runtime.subprocess, "run", record)
    runtime.prepare(tmp_path, office, None, {})
    assert len(calls) == 1 and calls[0][:3] == ["docker", "image", "inspect"]
    calls.clear()
    runtime.prepare(tmp_path, database, None, {})
    assert calls[1][1:] == ["environments/setup_snapshots.py", "--timelines", "DB-01"]
    assert calls[2:] == [["bash", "environments/setup_db.sh"]]
    calls.clear()
    (tmp_path / "environments/repos/click").mkdir(parents=True)
    with pytest.raises(ValueError, match="unmarked checkout"):
        runtime.prepare(tmp_path, repo, None, {})
    assert calls == []


def test_proxy_forwards_only_run_token_to_clients():
    import io
    from urllib.request import OpenerDirector

    class Reply(io.BytesIO):
        headers = {"Content-Type": "text/event-stream"}

        def getcode(self):
            return 200

    env = {}
    upstream = (("https://provider.invalid", "upstream"), {})
    with patch.object(OpenerDirector, "open", return_value=Reply(b"data: [DONE]\n\n")) as send:
        with runtime.gateway(ROOT, "127.0.0.1", upstream, "test-model", env) as api:
            conn = http.client.HTTPConnection("127.0.0.1", urlsplit(api).port, timeout=3)
            conn.request("POST", "/v1/responses", b'{"model":"test-model","stream":true}',
                         {"Authorization": "Bearer " + env["GATEWAY_TOKEN"]})
            resp = conn.getresponse()
            assert resp.status == 200 and resp.read() == b"data: [DONE]\n\n"
            conn.close()
        send.assert_called_once()
        req = send.call_args.args[0]
        assert req.full_url == "https://provider.invalid/v1/responses"
        assert req.get_header("Authorization") == "Bearer upstream"
        assert json.loads(req.data) == {"model": "test-model", "stream": True}
        assert env["GATEWAY_TOKEN"] != "upstream"


def test_proxy_auth_and_shutdown():
    env = {}
    with runtime.gateway(ROOT, "127.0.0.1", (("http://127.0.0.1:1", "upstream"), {}),
                         paper.DEEPSEEK, env, rag=True) as api:
        assert env["TSB_BASE_URL"] == api.removesuffix("/v1") + "/rag/v1"
        assert env["GATEWAY_TOKEN"] == env["TSB_API_KEY"] != "upstream"
        port = urlsplit(api).port
        for headers, expected in [({}, 401), ({"Authorization": "Bearer " + env["GATEWAY_TOKEN"]}, 400)]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            conn.request("POST", "/v1/responses", b'{"model":"foreign"}', headers)
            assert conn.getresponse().status == expected
            conn.close()
    with pytest.raises(OSError):
        http.client.HTTPConnection("127.0.0.1", port, timeout=1).connect()


@pytest.mark.parametrize("key", ["bm25", "examples/my_memory.py", "routed.py"])
def test_managed_run_and_scoring(key, tmp_path, monkeypatch, capsys):
    """Run the real CLI child, proxy, workspace, write-back and scorer with a fake Docker CLI."""
    docker = tmp_path / "docker"
    docker.write_text(r'''#!/usr/bin/env python3
import http.client, json, os, re, sys
from pathlib import Path
from urllib.parse import urlsplit
if sys.argv[1:3] == ["image", "inspect"]:
    sys.exit(0)
assert sys.argv[1] == "run" and "GATEWAY_TOKEN" in sys.argv
assert os.environ["GATEWAY_TOKEN"] == os.environ["TSB_API_KEY"] != "stub-upstream"
assert "UPSTREAM_API_KEY" not in os.environ
assert "MEMORY_API_KEY" not in os.environ and "EMBEDDING_API_KEY" not in os.environ
home = Path(next(a for a in sys.argv if a.endswith(":/agent_home")).split(":")[0])
if os.environ.get("TSB_LLM") == "memory-test":
    assert 'model = "task-test"' in (home / "config.toml").read_text()
host = urlsplit(re.search(r'base_url = "([^"]+)"', (home / "config.toml").read_text())[1])
assert host.hostname == "127.0.0.1"
conn = http.client.HTTPConnection(host.hostname, host.port, timeout=3)
conn.request("GET", "/health")
assert conn.getresponse().status == 204
conn.close()
prompt = sys.stdin.read() if sys.argv[-1] == "-" else sys.argv[-1]
p = home / "sessions/2026/01/01/rollout-fixture.jsonl"
p.parent.mkdir(parents=True)
p.write_text(json.dumps({"type":"response_item","payload":{"role":"user","content":[
    {"type":"input_text","text":prompt}]}}) + "\n")
print(json.dumps({"type":"turn.started"}))
print(json.dumps({"type":"item.completed","item":{"type":"agent_message","text":"fixture"}}))
print(json.dumps({"type":"turn.completed","usage":{"input_tokens":1,"output_tokens":1}}))
''')
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "src"))
    monkeypatch.setattr(runtime, "docker_bridge", lambda env: "127.0.0.1")
    monkeypatch.setattr(runtime, "settings", lambda root: {
        "OPENAI_BASE_URL": "https://example.invalid/v1", "OPENAI_API_KEY": "stub-upstream",
        "MEMORY_BASE_URL": "https://chat.invalid/v1", "MEMORY_API_KEY": "stub-chat",
        "EMBEDDING_BASE_URL": "https://vector.invalid/v1", "EMBEDDING_API_KEY": "stub-emb"})
    monkeypatch.setattr(runtime, "prepare", lambda *args: Path(sys.executable))
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "outputs"
    if key == "examples/my_memory.py":
        (tmp_path / "my_memory.py").write_bytes((ROOT / key).read_bytes())
        key = "my_memory.py"
    if key == "routed.py":
        (tmp_path / key).write_text('''from teamstatebench import MemoryClient
class MyMemory:
    def __init__(self):
        self.client = MemoryClient()
    def write(self, *args):
        pass
    def query(self, timeline_id, text):
        assert self.client.embed(["a", "b"]) == [[1], [2]]
        return self.client.chat([{"role": "user", "content": "question"}], temperature=0)
''')

        class Reply(io.BytesIO):
            headers = {"Content-Type": "application/json"}

            def getcode(self):
                return 200

        def upstream(self, req, **kwargs):
            payload = json.loads(req.data)
            if req.full_url == "https://chat.invalid/v1/chat/completions":
                assert req.get_header("Authorization") == "Bearer stub-chat"
                assert payload["model"] == "memory-test" and "thinking" not in payload
                return Reply(json.dumps({"choices": [{"message": {"content": "context"}}],
                                         "usage": {"prompt_tokens": 5, "completion_tokens": 3,
                                                   "prompt_tokens_details": {"cached_tokens": 2}}}).encode())
            assert req.full_url == "https://vector.invalid/v1/embeddings"
            assert req.get_header("Authorization") == "Bearer stub-emb"
            assert payload["model"] == "vector-test"
            return Reply(json.dumps({"data": [{"index": 1, "embedding": [2]}, {"index": 0, "embedding": [1]}],
                                     "usage": {"prompt_tokens": 4}}).encode())
        monkeypatch.setattr(OpenerDirector, "open", upstream)
    args = ["run", "--memory", key, "--timelines", "WH-02"]
    if key == "routed.py":
        out = tmp_path / "my-runs"
        args += ["--task-model", "task-test", "--memory-model", "memory-test",
                 "--embedding-model", "vector-test", "--output", str(out)]
    elif key.endswith(".py"):
        args += ["--model", "custom-agent", "--category", "team_handoff"]
        out /= "team_handoff"
    folder = out / Path(key).stem
    cli.main(args)
    assert len(list(folder.glob("attempt-*/*/*/*/receipt.json"))) == 5
    manifest = json.loads((folder / "attempt-0001/manifest.json").read_bytes())
    assert manifest["selection"] == ["WH-02"]
    report = json.loads((folder / "summary.json").read_bytes())
    assert report["selection"] == ["WH-02"] and report["elapsed_seconds"] >= 0
    assert report["usage"]["task"]["total_tokens"] == 10
    assert report["usage"]["task"]["cached_input_tokens"] is None
    with (folder / "scores.csv").open() as f:
        exported = list(csv.DictReader(f))
    assert [row["category"] for row in exported] == [row["category"] for row in report["scores"]]
    assert [float(row["ps"]) for row in exported] == [row["ps"] for row in report["scores"]]
    assert not any(secret in str(report) for secret in ("stub-chat", "stub-emb", "stub-upstream"))
    if key == "routed.py":
        assert manifest["models"] == {"task": "task-test", "memory": "memory-test", "embedding": "vector-test"}
        assert report["usage"]["embedding"]["total_tokens"] == 20
        assert report["usage"]["memory"]["total_tokens"] == 40
        assert report["usage"]["memory"]["cached_input_tokens"] == 10
        for option in ("--task-model", "--memory-model", "--embedding-model"):
            changed = args.copy()
            changed[changed.index(option) + 1] = "new-model"
            with pytest.raises(SystemExit, match="Incompatible"):
                cli.main(changed + ["--resume"])
    elif key.endswith(".py"):
        assert manifest["model"] == "custom-agent" and manifest["adapter"].startswith("plugin:")
    else:
        assert report["usage"]["memory"]["calls"] == report["usage"]["embedding"]["calls"] == 0
    assert "Task tokens: 10" in capsys.readouterr().out  # automatic score
    (folder / "scores.csv").unlink()
    cli.main(["score", str(folder)])
    assert (folder / "scores.csv").is_file()
    assert report == json.loads((folder / "summary.json").read_bytes())
    text = capsys.readouterr().out
    assert "Team Handoff" in text and "1 verified timeline" in text
    assert ("Overall" in text) == (key != "my_memory.py")
    with pytest.raises(SystemExit, match="already exists"):
        cli.main(args)
    cli.main(args + ["--retry-incomplete" if key == "bm25" else "--resume"])
    assert not (folder / "attempt-0002").exists()
    with pytest.raises(SystemExit, match="method folder"):
        cli.main(["score", str(folder / "attempt-0001")])
    next(folder.rglob("result.json")).write_bytes(b"{}")
    with pytest.raises(SystemExit, match="Changed"):
        cli.main(["score", str(folder)])

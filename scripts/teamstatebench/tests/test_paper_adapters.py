"""Adapter and service contract tests with local fixtures and fake upstream responses."""
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import urllib.request
from unittest.mock import patch

import pytest

from teamstatebench import paper, protocol, systems

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def isolated(tmp_path):
    with patch.dict(os.environ, {"TSB_GREP_TIMEOUT": "1", "TSB_API_KEY": "local", "TSB_OFFLINE": "1"}):
        paper.configure(tmp_path, "test")
        yield


def test_gateway_options():
    proxy = module("gateway", "environments/gateway_proxy.py")
    payload = json.dumps({"model": paper.DEEPSEEK, "stream": True, "max_completion_tokens": 800})
    path, body = proxy.prepare("/rag/v1/chat/completions", payload)
    req = json.loads(body)
    assert path == "/v1/chat/completions"
    assert req["max_tokens"] == 800 and "max_completion_tokens" not in req
    assert req["thinking"] == {"type": "disabled"} and req["stream_options"]["include_usage"]
    assert "max_tokens" not in json.loads(proxy.prepare(path, payload)[1])
    message = {"model": "gpt-6-luna", "input": ["alpha", "omega"]}
    assert json.loads(proxy.prepare("/v1/responses", json.dumps(message))[1]) == message
    for path in ("/v1/embeddings", "/v1/chat/completions", "/v1/unknown"):
        with pytest.raises(ValueError):
            proxy.prepare(path, json.dumps(message))


def test_service_flags(monkeypatch, tmp_path):
    services = module("start_services", "scripts/memory_service.py")
    monkeypatch.delenv("HINDSIGHT_API_DATABASE_URL", raising=False)
    with pytest.raises(SystemExit):
        services.service_command("hindsight", tmp_path, 8898)
    monkeypatch.setenv("HINDSIGHT_API_DATABASE_URL", "postgresql://localhost/test")
    cmd = services.service_command("hindsight", tmp_path, 8898)
    assert cmd[0].endswith("/hindsight-api")
    assert os.environ["HINDSIGHT_API_LLM_MODEL"] == paper.DEEPSEEK
    assert os.environ["HINDSIGHT_API_EMBEDDINGS_OPENAI_MODEL"] == paper.EMBEDDING
    assert os.environ["HINDSIGHT_API_RERANKER_PROVIDER"] == "rrf"
    cmd = services.service_command("everos", tmp_path, 8011)
    assert cmd[2].endswith("everos_chunks.py") and Path(cmd[2]).is_file()
    assert os.environ["EVEROS_EMBEDDING__DIM"] == "1536"
    assert os.environ["EVEROS_LLM__MODEL"] == paper.DEEPSEEK


def test_everos_first_launch_and_restart(monkeypatch, tmp_path):
    services = module("start_services", "scripts/memory_service.py")
    root = tmp_path / "everos"
    calls = []

    def init(cmd, *, check):
        assert check and Path(cmd[0]) == Path(sys.executable).with_name("everos")
        assert cmd[1:] == ["init", "--root", str(root)]
        calls.append(cmd)
        root.mkdir(exist_ok=True)
        for name in ("everos.toml", "ome.toml"):
            if not (root / name).exists():
                (root / name).write_text("starter")

    monkeypatch.setattr(subprocess, "run", init)
    monkeypatch.setattr(sys, "argv", ["memory_service.py", "everos", "--work", str(tmp_path)])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os, "execv", lambda *args: None)
    services.main()
    assert (root / "everos.toml").read_text() == "starter"
    (root / "everos.toml").write_text("local settings")
    services.main()
    assert len(calls) == 1
    (root / "ome.toml").unlink()
    services.main()
    assert len(calls) == 2
    assert (root / "ome.toml").is_file()
    assert (root / "everos.toml").read_text() == "local settings"


def test_graphrag_index_uses_encoder_width(monkeypatch, tmp_path):
    yaml = pytest.importorskip("yaml")
    monkeypatch.syspath_prepend(str(ROOT / "memory"))
    graph = module("graph", "memory/graphrag/adapter.py")

    def template(root):
        (root / "prompts").mkdir(parents=True)
        cfg = {role + "_models": {"default_" + role + "_model": {"retry": {}}}
               for role in ("completion", "embedding")}
        cfg.update(vector_store={"type": "lancedb", "db_uri": "output/lancedb"},
                   chunking={}, extract_graph={}, local_search={})
        (root / "settings.yaml").write_text(yaml.safe_dump(cfg))
        return root

    def worker(cmd, *, cwd, **kwargs):
        cfg = yaml.safe_load((cwd / "settings.yaml").read_text())
        assert cfg["vector_store"] == {"type": "lancedb", "db_uri": "output/lancedb",
                                       "vector_size": paper.MEMORY["embedding_dimensions"]}
        assert cfg["chunking"] == {"size": 3072, "overlap": 100}
        key = cmd[-1]
        graph.write_json(cwd / (key + ".response.json"), {
            "key": key, "answer": "ok", "sizes": {}, "sha256": graph.digest("ok")})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(graph, "initialize", template)
    monkeypatch.setattr(subprocess, "run", worker)
    adapter = graph.Graph()
    adapter.write("timeline", "s", "2026-01-01", [{"content": "a prior session"}])
    assert adapter.query("timeline", "a new task") == "ok"


def test_grep_history_isolation_and_context(tmp_path):
    pytest.importorskip("regex")
    adapter = paper.make_system(ROOT, "grep")
    from _study.grepmem import grep_call

    for name in ("one", "two"):
        sessions = [("user", f"lookup {name}"), ("assistant", "[终端] grep_history lookup"),
                    ("assistant", "[输出] lookup duplicated"), ("assistant", "[输出] " + "A" * 6000 + name)]
        systems.write_session(adapter, name, "t1", "2026-01-01", sessions)
    assert adapter.full_history and adapter.whole_session
    history = (tmp_path / "memory/one/history.jsonl").read_text().splitlines()
    history = list(map(json.loads, history))
    res = grep_call(history, {"pattern": "LOOKUP", "context_lines": 0})
    assert "1 matching line(s)" in res and "lookup one" in res and "duplicated" not in res
    assert "No matches" in grep_call(history, {"pattern": "two"})
    assert "A" * 5000 in history[-1] and "grep_history" in adapter.query("one", "request")


def test_grep_task_client(monkeypatch):
    pytest.importorskip("regex")
    monkeypatch.setenv("TSB_TOOL_BIND", "127.0.0.1")
    adapter = paper.make_system(ROOT, "grep")
    systems.write_session(adapter, "one", "m", "2026-01-01", [("user", "remember this")])
    with adapter.task_tools("one") as (mounts, env):
        env["TSB_GREP_URL"] = env["TSB_GREP_URL"].replace("host.docker.internal", "127.0.0.1")
        systems.write_session(adapter, "one", "n", "2026-01-02", [("user", "remember later")])
        out = subprocess.check_output([sys.executable, mounts[0][0], "remember"], text=True,
                                      env={**os.environ, **env}, timeout=10)
        assert "remember this" in out and "remember later" not in out


def test_state_updates_and_input_cap():
    state = paper.make_system(ROOT, "state")
    seen = []

    def llm(prompt):
        seen.append(prompt)
        item = {"content": "Keep the summary short", "priority": "hard"}
        if len(seen) == 1:
            return json.dumps({"add": [item]})
        previous, = state.bygroup["one"].store.active_units()
        return json.dumps({"supersede": [{"unit_id": previous.id, "replacement": {"content": "Use a full report"}}]})

    state.llm = llm
    systems.write_session(state, "one", "s", "2026-01-01",
                          [("user", "A" * 500 + "UNREAD_SUFFIX"), ("assistant", "ack"), ("user", "update")])
    assert len(seen) == 2 and "UNREAD_SUFFIX" not in seen[0]
    assert "Use a full report" in state.query("one", "request")
    assert [unit.content for unit in state.bygroup["one"].store.active_units()] == ["Use a full report"]


def test_letta_scope_and_limits(tmp_path):
    sys.path.append(str(ROOT / "memory"))
    adapter = module("memfs", "memory/letta/fresh.py")
    timeline = SimpleNamespace(root=tmp_path, writing=True)

    def tool(path, content):
        return {"type": "function", "function": {"name": "Write", "arguments": json.dumps(
            {"file_path": str(path), "content": content})}}

    assert adapter.a.MAX_TURNS == 12
    index = tmp_path / "MEMORY.md"
    adapter.check_batch([tool(index, "x" * 20000)], timeline)
    for invalid in (tool(index, "x" * 20001), tool(tmp_path / "other.md", "x"), tool(index, "---\n")):
        with pytest.raises(ValueError):
            adapter.check_batch([invalid], timeline)
    timeline.writing = False
    with pytest.raises(ValueError):
        adapter.check_batch([tool(index, "x")], timeline)


def test_dense_top_twelve_and_cache(monkeypatch):
    pytest.importorskip("numpy")
    dense = paper.make_system(ROOT, "dense")
    batches = []

    def embed(req, timeout):
        data = json.loads(req.data)
        assert data["model"] == paper.EMBEDDING
        batches.append(data["input"])
        rows = [{"index": i, "embedding": [int(text) + 1, 1] + [0] * 1534}
                for i, text in enumerate(data["input"])]
        return io.BytesIO(json.dumps({"data": rows[::-1]}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", embed)
    systems.write_session(dense, "a", "s", "date", [("user", str(i)) for i in range(13)])
    assert dense.query("a", "20").splitlines() == [str(x) for x in range(1, 13)]
    assert dense.query("b", "20") == ""
    assert dense.query("a", "20") and len(batches) == 2


def test_hindsight_and_everos_stores(monkeypatch):
    client = SimpleNamespace()
    client.create_bank = lambda **kw: None
    client.retain = lambda **kw: SimpleNamespace(success=True, items_count=1)
    queries = []
    client.recall = lambda **kw: queries.append(kw) or SimpleNamespace(results=[{"text": "prior"}] * 5)
    monkeypatch.setitem(sys.modules, "hindsight_client", SimpleNamespace(Hindsight=lambda **kw: client))
    hs = paper.make_system(ROOT, "hindsight")
    systems.write_session(hs, "class/a", "s", "date", [("user", "data")])
    assert "prior" in hs.query("class/a", "test")
    assert queries[0]["max_tokens"] == 4096 and queries[0]["bank_id"] == "test-class--a"
    ev = module("ev", "memory/everos/adapter.py")
    calls = []

    def post(url, body):
        calls.append((url, body))
        return {"data": {"episodes": [{"session_id": "s", "episode": "prior"}]}}

    monkeypatch.setattr(ev, "_post", post)
    adapter = ev.create()
    systems.write_session(adapter, "class/b", "s", "2026-01-01", [("user", "data")])
    assert "prior" in adapter.query("class/b", "text")
    assert [u.split("/")[-1] for u, _ in calls] == ["add", "flush", "search", "search"]
    assert calls[-1][1]["top_k"] == 12 and calls[-1][1]["method"] == "hybrid"
    assert calls[-1][1]["project_id"] == "test-class--b"


def test_memo_and_graph_prefixes(monkeypatch, tmp_path):
    pytest.importorskip("yaml")
    pytest.importorskip("numpy")
    pytest.importorskip("openai")
    tokens = pytest.importorskip("tiktoken")
    pytest.importorskip("semantic_text_splitter")
    monkeypatch.setattr(tokens, "get_encoding", lambda name: None)
    sys.path.append(str(ROOT / "memory"))
    graph_mod = module("graph", "memory/graphrag/adapter.py")
    monkeypatch.setattr(graph_mod, "initialize", lambda target: target)
    graph = graph_mod.Graph()
    memo = paper.make_system(ROOT, "memorag")
    try:
        msgs = [("user", str(i) * 3000) for i in range(10)]
        for mem in (graph, memo):
            assert systems.write_session(mem, "group", "s", "date", msgs) == 2
        assert graph.docs["group"]["s"] == memo.docs["group"]
        assert len(protocol.query_text("q" * 2000)) == 1500
    finally:
        memo.close()

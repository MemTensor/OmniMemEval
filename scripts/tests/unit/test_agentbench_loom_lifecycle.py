from __future__ import annotations

import json
import sys
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

from agentbench.config import load_yaml
from agentbench.memory_lifecycle import CommandMemoryLifecycle
from agentbench.plugin_lifecycle import loom_lifecycle as ll
from agentbench.run_agent_eval import _agent_config_for_memory_protocol


class _FakeLoomState:
    def __init__(self, expected_token: str = "test-secret") -> None:
        self.expected_token = expected_token
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.namespaces: set[str] = set()
        self.memories: dict[str, list[dict[str, Any]]] = {}
        self.erasure_polls: list[dict[str, Any]] = []
        self.erasure_request_response: dict[str, Any] | None = None
        self.extraction_polls: list[dict[str, Any]] = []
        self.list_page_size: int = 1000
        self.truncate_keys: set[str] = set()
        self.bulk_get_missing: set[str] = set()
        self.bulk_set_response: dict[str, Any] | None = None
        self.fail_health_status: int | None = None


def _start_fake_loom(state: _FakeLoomState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            auth = self.headers.get("Authorization", "")
            if auth != f"Bearer {state.expected_token}":
                self._send(401, {"error": "unauthorized"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            state.calls.append((self.path, body))

            if self.path == "/v1/me/service_accounts.create":
                namespaces = body.get("namespaces") or []
                ns = namespaces[0] if namespaces else ""
                self._send(
                    200,
                    {
                        "token": f"minted-{ns}",
                        "saves_to": body.get("saves_to") or ns,
                        "namespaces": namespaces,
                    },
                )
                return

            if self.path == "/v1/namespace.register":
                ns = body["namespace"]
                if ns in state.namespaces:
                    self._send(409, {"status": "exists"})
                    return
                state.namespaces.add(ns)
                self._send(200, {"namespace": ns, "status": "registered"})
                return

            if self.path == "/v1/memory.health":
                if state.fail_health_status is not None:
                    self._send(state.fail_health_status, {"error": "unhealthy"})
                    return
                ns = body["namespace"]
                live = len(state.memories.get(ns, []))
                self._send(200, {"live": live, "recalled_ever": 0})
                return

            if self.path == "/v1/erasure.request":
                ns = body["scope_value"]
                if state.erasure_request_response is not None:
                    self._send(200, dict(state.erasure_request_response))
                    return
                state.memories[ns] = []
                state.namespaces.discard(ns)
                if state.erasure_polls:
                    self._send(200, {"erasure_id": "er-1", "status": "in_progress"})
                else:
                    self._send(200, {"erasure_id": "er-1", "status": "completed"})
                return

            if self.path == "/v1/erasure.status":
                if state.erasure_polls:
                    resp = state.erasure_polls.pop(0)
                else:
                    resp = {"erasure_id": body["erasure_id"], "status": "completed"}
                self._send(200, resp)
                return

            if self.path == "/v1/memory.extraction_status":
                if state.extraction_polls:
                    resp = state.extraction_polls.pop(0)
                else:
                    resp = {"batches": [], "pending": 0, "failed": 0}
                self._send(200, resp)
                return

            if self.path == "/v1/memory.list":
                ns = body["namespace"]
                rows = state.memories.get(ns, [])
                offset = int(body.get("offset", 0))
                limit = min(int(body.get("limit", 1000)), state.list_page_size)
                page = rows[offset : offset + limit]
                out_entries = []
                for row in page:
                    item = dict(row)
                    if item["memory_key"] in state.truncate_keys:
                        item["value"] = str(item["value"])[:5]
                        item["value_truncated"] = True
                    else:
                        item["value_truncated"] = False
                    out_entries.append(item)
                truncated = (offset + len(page)) < len(rows)
                self._send(
                    200,
                    {
                        "entries": out_entries,
                        "truncated": truncated,
                        "rows_read": len(page),
                        "total": len(rows),
                    },
                )
                return

            if self.path == "/v1/memory.bulk_get":
                ns = body["namespace"]
                rows = state.memories.get(ns, [])
                by_key = {
                    r["memory_key"]: r
                    for r in rows
                    if r.get("agent") == body.get("agent")
                    and r.get("user_id") == body.get("user_id")
                    and r.get("session_id") == body.get("session_id")
                }
                results = {}
                missing = []
                for key in body.get("memory_keys", []):
                    if key in state.bulk_get_missing or key not in by_key:
                        missing.append(key)
                    else:
                        results[key] = {"found": True, "value": by_key[key]["value"]}
                self._send(200, {"results": results, "missing": missing})
                return

            if self.path == "/v1/memory.bulk_set":
                if state.bulk_set_response is not None:
                    self._send(200, state.bulk_set_response)
                    return
                ns = body["namespace"]
                bucket = state.memories.setdefault(ns, [])
                written = []
                for entry in body.get("entries", []):
                    stored = dict(entry)
                    stored["agent"] = body["agent"]
                    stored["user_id"] = body["user_id"]
                    stored["session_id"] = body["session_id"]
                    bucket.append(stored)
                    written.append(
                        {
                            "memory_key": entry.get("memory_key"),
                            "version": 1,
                            "conflict_verdict": "clear",
                        }
                    )
                self._send(200, {"written": written})
                return

            self._send(404, {"error": f"unknown path {self.path}"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def _write_openclaw(tmp_path: Path, data: dict[str, Any] | None = None) -> Path:
    cfg_path = tmp_path / ".openclaw" / "openclaw.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(data or {}, indent=2) + "\n", encoding="utf-8")
    return cfg_path


def test_namespace_isolation_and_sanitization():
    ns_a = ll.namespace_for_domain("omnimemeval-agentbench", "reasoning")
    ns_b = ll.namespace_for_domain("omnimemeval-agentbench", "software_engineering")
    ns_c = ll.namespace_for_domain("omnimemeval-agentbench", "code_implementation")
    ns_d = ll.namespace_for_domain("omnimemeval-agentbench", "code-implementation")

    assert ns_a != ns_b
    assert ns_c != ns_d
    for ns in (ns_a, ns_b, ns_c, ns_d):
        assert len(ns) <= 128
        assert ns[0].isalnum()

    explicit = ll.namespace_for_domain("ignored", "reasoning", explicit_namespace="Custom_NS/1")
    assert explicit == "custom-ns-1"


def test_build_mcp_url():
    assert ll.build_mcp_url("http://localhost:8000/", "core") == "http://localhost:8000/mcp?toolset=core"
    assert ll.build_mcp_url("http://localhost:8000", "readonly") == "http://localhost:8000/mcp?toolset=readonly"
    assert ll.build_mcp_url("http://localhost:8000", "") == "http://localhost:8000/mcp"


def test_resolve_settings_requires_api_key(monkeypatch):
    monkeypatch.delenv("LOOM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="LOOM_API_KEY"):
        ll.resolve_settings("reasoning")


def test_configure_openclaw_train_and_test_modes(tmp_path, monkeypatch):
    cfg_path = _write_openclaw(
        tmp_path,
        {
            "plugins": {"allow": ["brave"]},
            "mcp": {"servers": {"other": {"command": "other-mcp"}}},
        },
    )
    monkeypatch.setenv("LOOM_API_KEY", "writer-key")
    monkeypatch.setenv("LOOM_TEST_API_KEY", "viewer-key")
    monkeypatch.setenv("LOOM_BASE_URL", "http://127.0.0.1:8123/")
    monkeypatch.setenv("OPENCLAW_CONFIG", str(cfg_path))
    monkeypatch.setenv("OMNIMEMEVAL_MEMORY_DOMAIN", "reasoning")

    settings = ll.resolve_settings()
    scope = ll.mcp_scope_value(settings["org"], settings["namespace"])
    ll.configure_openclaw(settings, mode="train")
    written = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert written["plugins"]["allow"] == ["brave"]
    assert written["mcp"]["servers"]["other"] == {"command": "other-mcp"}
    assert written["mcp"]["servers"]["loom"] == {
        "url": "http://127.0.0.1:8123/mcp?toolset=core",
        "transport": "streamable-http",
        "headers": {
            "Authorization": "Bearer writer-key",
            "X-Loom-Code-Scope": scope,
        },
    }

    ll.configure_openclaw(settings, mode="test")
    written_test = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert written_test["mcp"]["servers"]["loom"] == {
        "url": "http://127.0.0.1:8123/mcp?toolset=readonly",
        "transport": "streamable-http",
        "headers": {
            "Authorization": "Bearer viewer-key",
            "X-Loom-Code-Scope": scope,
        },
    }

    monkeypatch.setenv("LOOM_TEST_ALLOW_WRITES", "true")
    settings_rw = ll.resolve_settings()
    ll.configure_openclaw(settings_rw, mode="test")
    written_rw = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert written_rw["mcp"]["servers"]["loom"]["url"] == "http://127.0.0.1:8123/mcp?toolset=core"
    assert written_rw["mcp"]["servers"]["loom"]["headers"]["X-Loom-Code-Scope"] == scope


def test_configure_openclaw_binds_each_domain_namespace(tmp_path, monkeypatch):
    monkeypatch.setenv("LOOM_API_KEY", "writer-key")
    monkeypatch.setenv("LOOM_BASE_URL", "http://127.0.0.1:8123")
    monkeypatch.delenv("LOOM_NAMESPACE", raising=False)
    scopes = {}
    for domain in ("reasoning", "software_engineering"):
        cfg_path = _write_openclaw(tmp_path / domain)
        monkeypatch.setenv("OPENCLAW_CONFIG", str(cfg_path))
        monkeypatch.setenv("OMNIMEMEVAL_MEMORY_DOMAIN", domain)
        settings = ll.resolve_settings(domain)
        ll.configure_openclaw(settings, mode="train")
        entry = json.loads(cfg_path.read_text(encoding="utf-8"))["mcp"]["servers"]["loom"]
        expected_ns = ll.namespace_for_domain("omnimemeval-agentbench", domain)
        scope = entry["headers"]["X-Loom-Code-Scope"]
        assert settings["namespace"] == expected_ns
        assert scope == f"{settings['org']}/{expected_ns}"
        assert entry["url"] == "http://127.0.0.1:8123/mcp?toolset=core"
        scopes[domain] = scope
    assert scopes["reasoning"] != scopes["software_engineering"]


def test_cli_configure_mints_a_token_for_each_domain_namespace(tmp_path, monkeypatch):
    state = _FakeLoomState(expected_token="secret-tok")
    server = _start_fake_loom(state)
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        monkeypatch.setenv("LOOM_API_KEY", "secret-tok")
        monkeypatch.setenv("LOOM_BASE_URL", base_url)
        monkeypatch.delenv("LOOM_NAMESPACE", raising=False)
        tokens = {}
        for domain in ("reasoning", "software_engineering"):
            cfg_path = _write_openclaw(tmp_path / domain)
            monkeypatch.setenv("OPENCLAW_CONFIG", str(cfg_path))
            monkeypatch.setenv("OMNIMEMEVAL_MEMORY_DOMAIN", domain)
            assert ll.main(["configure"]) == 0
            entry = json.loads(cfg_path.read_text(encoding="utf-8"))["mcp"]["servers"]["loom"]
            namespace = ll.namespace_for_domain("omnimemeval-agentbench", domain)
            assert entry["headers"]["X-Loom-Code-Scope"] == f"default/{namespace}"
            assert entry["headers"]["Authorization"] == f"Bearer minted-{namespace}"
            tokens[domain] = entry["headers"]["Authorization"]
        assert tokens["reasoning"] != tokens["software_engineering"]
        registered = [body for path, body in state.calls if path == "/v1/namespace.register"]
        assert registered
        assert {body["kind"] for body in registered} == {"memory"}
        assert {body["traffic_class"] for body in registered} == {"bench"}
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("args", [["configure"], ["mode", "test"]])
@pytest.mark.parametrize("failure", ["http_error", "missing_token", "wrong_namespace"])
def test_cli_stops_when_domain_token_mint_fails(tmp_path, monkeypatch, args, failure):
    cfg_path = _write_openclaw(tmp_path, {"plugins": {"allow": ["brave"]}})
    original = cfg_path.read_text()
    monkeypatch.setenv("LOOM_API_KEY", "lifecycle-key")
    monkeypatch.setenv("OPENCLAW_CONFIG", str(cfg_path))
    monkeypatch.setenv("OMNIMEMEVAL_MEMORY_DOMAIN", "reasoning")
    settings = ll.resolve_settings()

    def fake_post(base_url, api_key, path, payload, **kwargs):
        if path == "/v1/namespace.register":
            return {"registered": True}
        assert path == "/v1/me/service_accounts.create"
        if failure == "http_error":
            raise RuntimeError("Loom token mint refused with HTTP 403")
        response = {"token": "scoped-token", "namespaces": [settings["namespace"]]}
        if failure == "missing_token":
            response.pop("token")
        else:
            response["namespaces"] = ["other-domain"]
        return response

    monkeypatch.setattr(ll, "_post_json", fake_post)
    with pytest.raises(RuntimeError):
        ll.main(args)
    assert cfg_path.read_text() == original


def test_cli_stops_when_writer_token_saves_to_another_namespace(tmp_path, monkeypatch):
    cfg_path = _write_openclaw(tmp_path)
    original = cfg_path.read_text()
    monkeypatch.setenv("LOOM_API_KEY", "lifecycle-key")
    monkeypatch.setenv("OPENCLAW_CONFIG", str(cfg_path))

    def fake_post(base_url, api_key, path, payload, **kwargs):
        if path == "/v1/namespace.register":
            return {"registered": True}
        assert path == "/v1/me/service_accounts.create"
        return {"token": "scoped-token", "saves_to": "other-domain",
                "namespaces": payload["namespaces"]}

    monkeypatch.setattr(ll, "_post_json", fake_post)
    with pytest.raises(RuntimeError, match="saves_to"):
        ll.main(["configure"])
    assert cfg_path.read_text() == original


def test_configure_openclaw_missing_config_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("LOOM_API_KEY", "writer-key")
    monkeypatch.setenv("OPENCLAW_CONFIG", str(tmp_path / "missing" / "openclaw.json"))
    settings = ll.resolve_settings("reasoning")
    with pytest.raises(FileNotFoundError, match="OpenClaw config not found"):
        ll.configure_openclaw(settings, mode="train")


def test_health_clear_settle_export_import_against_fake_server(tmp_path, monkeypatch):
    state = _FakeLoomState(expected_token="secret-tok")
    server = _start_fake_loom(state)
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        cfg_path = _write_openclaw(tmp_path)
        monkeypatch.setenv("LOOM_API_KEY", "secret-tok")
        monkeypatch.setenv("LOOM_BASE_URL", base_url)
        monkeypatch.setenv("OPENCLAW_CONFIG", str(cfg_path))
        monkeypatch.setenv("LOOM_ERASURE_POLL_INTERVAL", "0")
        monkeypatch.setenv("LOOM_SETTLE_POLL_INTERVAL", "0")
        monkeypatch.setenv("LOOM_BATCH_SIZE", "2")

        settings = ll.resolve_settings("reasoning")
        ns = settings["namespace"]

        # Seed 3 memories across 2 identities, with pagination (page_size=2) and 1 truncated value
        state.list_page_size = 2
        state.truncate_keys = {"k2"}
        state.memories[ns] = [
            {
                "memory_key": "k1",
                "memory_type": "semantic",
                "value": "Fact one",
                "confidence": 0.9,
                "source_trace": "train:1",
                "tags": ["reasoning"],
                "entities": ["euler"],
                "pinned": False,
                "agent": "openclaw",
                "user_id": "u1",
                "session_id": "s1",
            },
            {
                "memory_key": "k2",
                "memory_type": "procedural",
                "value": "Full untruncated procedure for modular arithmetic",
                "confidence": 1.0,
                "source_trace": "train:2",
                "tags": ["math"],
                "entities": [],
                "pinned": True,
                "agent": "openclaw",
                "user_id": "u1",
                "session_id": "s1",
            },
            {
                "memory_key": "k3",
                "memory_type": "episodic",
                "value": {"note": "Edge case"},
                "confidence": 0.8,
                "source_trace": "train:3",
                "tags": [],
                "entities": [],
                "pinned": False,
                "agent": "openclaw",
                "user_id": "-",
                "session_id": "-",
            },
        ]

        health = ll.check_health(settings)
        assert health == {"namespace": ns, "live": 3, "recalled_ever": 0}

        # wait_settle polls pending -> 0
        state.extraction_polls = [
            {"batches": [], "pending": 2, "failed": 0},
            {"batches": [], "pending": 0, "failed": 0},
        ]
        settled = ll.wait_settle(settings)
        assert settled["settled"] is True
        assert settled["pending"] == 0

        # export paginates and hydrates k2 via memory.bulk_get
        jsonl_path = tmp_path / "export.jsonl"
        exp = ll.export_memories(settings, jsonl_path)
        assert exp["exported"] == 3
        lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
        by_key = {row["memory_key"]: row for row in lines}
        assert by_key["k2"]["value"] == "Full untruncated procedure for modular arithmetic"
        assert by_key["k3"]["value"] == {"note": "Edge case"}
        assert any(path == "/v1/memory.bulk_get" for path, _ in state.calls)

        # clear polls erasure.status in_progress -> completed and re-registers namespace
        state.erasure_polls = [
            {"erasure_id": "er-1", "status": "in_progress"},
            {"erasure_id": "er-1", "status": "completed"},
        ]
        cleared = ll.clear_namespace(settings)
        assert cleared["status"] == "completed"
        assert state.memories[ns] == []
        assert ns in state.namespaces

        # import restores all 3 memories in replace mode
        imp = ll.import_memories(settings, jsonl_path, mode="replace")
        assert imp["imported"] == 3
        assert len(state.memories[ns]) == 3
        restored_keys = {row["memory_key"] for row in state.memories[ns]}
        assert restored_keys == {"k1", "k2", "k3"}
    finally:
        server.shutdown()
        server.server_close()


def test_clear_failure_and_settle_strict_timeout(tmp_path, monkeypatch):
    state = _FakeLoomState(expected_token="secret-tok")
    server = _start_fake_loom(state)
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        monkeypatch.setenv("LOOM_API_KEY", "secret-tok")
        monkeypatch.setenv("LOOM_BASE_URL", base_url)
        monkeypatch.setenv("LOOM_ERASURE_POLL_INTERVAL", "0")
        monkeypatch.setenv("LOOM_SETTLE_TIMEOUT", "0")
        monkeypatch.setenv("LOOM_SETTLE_POLL_INTERVAL", "0")

        settings = ll.resolve_settings("reasoning")

        state.erasure_request_response = {
            "erasure_id": "er-fail",
            "status": "failed",
            "failure_reason": "clickhouse mutation rejected",
        }
        with pytest.raises(RuntimeError, match="clickhouse mutation rejected"):
            ll.clear_namespace(settings)

        state.erasure_request_response = {"erasure_id": "er-missing", "status": "in_progress"}
        state.erasure_polls = [{"found": False}]
        with pytest.raises(RuntimeError, match="was not found"):
            ll.clear_namespace(settings)

        state.extraction_polls = [{"batches": [], "pending": 4, "failed": 1}]
        warn_res = ll.wait_settle(settings)
        assert warn_res["settled"] is False
        assert warn_res["pending"] == 4
        assert "warning" in warn_res

        monkeypatch.setenv("LOOM_SETTLE_STRICT", "true")
        state.extraction_polls = [{"batches": [], "pending": 4, "failed": 1}]
        with pytest.raises(RuntimeError, match="did not settle"):
            ll.wait_settle(ll.resolve_settings("reasoning"))
    finally:
        server.shutdown()
        server.server_close()


def test_loom_yaml_end_to_end_with_command_memory_lifecycle(tmp_path, monkeypatch):
    state = _FakeLoomState(expected_token="e2e-token")
    server = _start_fake_loom(state)
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        cfg_path = _write_openclaw(tmp_path, {"plugins": {"allow": ["brave"]}})
        monkeypatch.setenv("PYTHON", sys.executable)
        monkeypatch.setenv("LOOM_API_KEY", "e2e-token")
        monkeypatch.setenv("LOOM_BASE_URL", base_url)
        monkeypatch.setenv("OPENCLAW_CONFIG", str(cfg_path))
        monkeypatch.setenv("LOOM_ERASURE_POLL_INTERVAL", "0")
        monkeypatch.setenv("LOOM_SETTLE_POLL_INTERVAL", "0")

        loom_cfg = load_yaml(ROOT / "configs" / "agentbench" / "memory_plugins" / "loom.yaml")
        loom_cfg["backup_dir"] = str(tmp_path / "backups")

        prepared_agent = _agent_config_for_memory_protocol(
            {"runtime": {"disabled_plugin_names": ["loom"], "disabled_tool_prefixes": ["loom_"]}},
            loom_cfg,
        )
        assert prepared_agent["runtime"]["disabled_plugin_names"] == []
        assert prepared_agent["runtime"]["disabled_tool_prefixes"] == []

        lifecycle = CommandMemoryLifecycle(
            config=loom_cfg,
            project_dir=ROOT,
            run_dir=tmp_path / "run",
            run_id="test_run",
            version="v1",
        )

        lifecycle.validate("reasoning")
        lifecycle.set_mode("train", "reasoning")
        lifecycle.clear("reasoning")

        ns = ll.namespace_for_domain("omnimemeval-agentbench", "reasoning")
        state.memories[ns] = [
            {
                "memory_key": "learned-1",
                "memory_type": "semantic",
                "value": "Remember base case n=0",
                "confidence": 1.0,
                "source_trace": "openclaw:train",
                "tags": ["reasoning"],
                "entities": [],
                "pinned": False,
                "agent": "openclaw",
                "user_id": "-",
                "session_id": "-",
            }
        ]

        lifecycle.wait_settle("reasoning")
        backup_file = lifecycle.backup("reasoning")
        assert backup_file.exists()
        with tarfile.open(backup_file, "r:gz") as archive:
            names = set(archive.getnames())
            assert {"manifest.json", "loom-memories.jsonl"} <= names
            manifest = json.loads(archive.extractfile("manifest.json").read().decode("utf-8"))
            assert manifest["plugin"] == "loom"
            assert manifest["domain"] == "reasoning"
            assert manifest["memory_count"] == 1

        # Simulate test-time pollution and verify restore recovers exact trained state
        state.memories[ns].append({
            "memory_key": "polluted",
            "memory_type": "semantic",
            "value": "Should be wiped by restore",
            "confidence": 1.0,
            "source_trace": "test",
            "tags": [],
            "entities": [],
            "pinned": False,
            "agent": "openclaw",
            "user_id": "-",
            "session_id": "-",
        })
        lifecycle.set_mode("test", "reasoning")
        oc_test = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert oc_test["mcp"]["servers"]["loom"]["url"].endswith("/mcp?toolset=readonly")
        assert oc_test["mcp"]["servers"]["loom"]["headers"]["X-Loom-Code-Scope"] == f"default/{ns}"

        lifecycle.restore("reasoning", backup_file)
        assert [row["memory_key"] for row in state.memories[ns]] == ["learned-1"]
    finally:
        server.shutdown()
        server.server_close()


def _loom_settings(monkeypatch, tmp_path: Path, base_url: str, domain: str = "reasoning"):
    monkeypatch.setenv("LOOM_API_KEY", "secret-tok")
    monkeypatch.setenv("LOOM_BASE_URL", base_url)
    monkeypatch.setenv("OPENCLAW_CONFIG", str(_write_openclaw(tmp_path)))
    return ll.resolve_settings(domain)


def test_export_fails_when_truncated_value_is_missing_from_bulk_get(tmp_path, monkeypatch):
    state = _FakeLoomState(expected_token="secret-tok")
    server = _start_fake_loom(state)
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        settings = _loom_settings(monkeypatch, tmp_path, base_url)
        ns = settings["namespace"]
        state.truncate_keys = {"k-missing"}
        state.bulk_get_missing = {"k-missing"}
        state.memories[ns] = [
            {
                "memory_key": "k-missing",
                "memory_type": "semantic",
                "value": "Full value that must not be replaced by a preview",
                "confidence": 1.0,
                "source_trace": "train",
                "tags": [],
                "entities": [],
                "pinned": False,
                "agent": "openclaw",
                "user_id": "-",
                "session_id": "-",
            }
        ]
        jsonl_path = tmp_path / "incomplete.jsonl"
        with pytest.raises(RuntimeError, match="incomplete"):
            ll.export_memories(settings, jsonl_path)
        assert not jsonl_path.exists()
    finally:
        server.shutdown()
        server.server_close()


def test_import_fails_when_bulk_set_rejects_or_partially_writes(tmp_path, monkeypatch):
    state = _FakeLoomState(expected_token="secret-tok")
    server = _start_fake_loom(state)
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        settings = _loom_settings(monkeypatch, tmp_path, base_url)
        jsonl_path = tmp_path / "restore.jsonl"
        jsonl_path.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "memory_key": "kept",
                            "memory_type": "semantic",
                            "value": "kept value",
                        }
                    ),
                    json.dumps(
                        {
                            "memory_key": "blocked",
                            "memory_type": "semantic",
                            "value": "blocked value",
                        }
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        state.bulk_set_response = {
            "written": [
                {"memory_key": "blocked", "version": 0, "conflict_verdict": "blacklisted"}
            ],
            "skipped_blacklisted": ["blocked"],
        }
        single = tmp_path / "single.jsonl"
        single.write_text(
            json.dumps(
                {"memory_key": "blocked", "memory_type": "semantic", "value": "blocked value"}
            )
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="skipped_blacklisted|version 0|rejected"):
            ll.import_memories(settings, single, mode="append")

        state.bulk_set_response = {
            "written": [
                {"memory_key": "kept", "version": 1, "conflict_verdict": "clear"},
                {"memory_key": "blocked", "version": 0, "conflict_verdict": "blacklisted"},
            ],
            "skipped_blacklisted": ["blocked"],
        }
        with pytest.raises(RuntimeError, match="rejected or incomplete"):
            ll.import_memories(settings, jsonl_path, mode="append")
    finally:
        server.shutdown()
        server.server_close()

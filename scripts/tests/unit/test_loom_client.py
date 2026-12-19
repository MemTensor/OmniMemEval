"""Offline unit tests for ClickHouse Loom User Memory adapter."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import requests

from scripts.client_factory.loom_client import LoomClient, _namespace_for_user
from scripts.client_factory.registry import SUPPORTED_LIBS, create_client
from scripts.locomo.locomo_search import search_query
from scripts.utils.ingest_helpers import _CHAT_TIME_LIBS, _SESSION_KEY_LIBS
from scripts.utils.search_helpers import DEFAULT_SEARCH_DISPATCH


def _make_response(status_code: int = 200, payload: dict | None = None) -> MagicMock:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.content = b"{}" if payload is not None else b""
    resp.json.return_value = payload if payload is not None else {}
    if status_code >= 400:
        err = requests.HTTPError(f"{status_code} Error", response=resp)
        resp.raise_for_status.side_effect = err
    else:
        resp.raise_for_status.return_value = None
    return resp


def test_registration_and_dispatch_wiring(monkeypatch):
    assert "loom" in SUPPORTED_LIBS
    assert "loom" in DEFAULT_SEARCH_DISPATCH
    assert "loom" in _CHAT_TIME_LIBS
    assert "loom" in _SESSION_KEY_LIBS

    monkeypatch.setenv("LOOM_API_KEY", "test-token")
    monkeypatch.setenv("LOOM_BASE_URL", "http://loom.local:8000/")
    client = create_client("loom")
    assert isinstance(client, LoomClient)
    assert client.base_url == "http://loom.local:8000"


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("LOOM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="LOOM_API_KEY"):
        LoomClient()


def test_namespace_isolation_and_collision_resistance():
    ns_a = _namespace_for_user("omnimemeval", "conv_0_alice")
    ns_b = _namespace_for_user("omnimemeval", "conv_0_bob")
    ns_upper = _namespace_for_user("omnimemeval", "Conv_0_Alice")
    assert ns_a != ns_b
    assert ns_a != ns_upper
    assert ns_a == _namespace_for_user("omnimemeval", "conv_0_alice")


def test_add_registers_namespace_and_sends_observation_date(monkeypatch):
    monkeypatch.setenv("LOOM_API_KEY", "test-token")
    monkeypatch.setenv("LOOM_BASE_URL", "http://loom.local:8000")
    monkeypatch.setenv("LOOM_ORG", "bench-org")
    client = LoomClient()

    calls: list[tuple[str, dict]] = []

    def fake_post(path, **kwargs):
        calls.append((path, kwargs["json"]))
        return _make_response(200, {"written": ["k1"]})

    monkeypatch.setattr(client, "_post", fake_post)

    res = client.add(
        messages=[
            {"role": "user", "content": "Alice moved to Tokyo", "chat_time": "2026-05-01T10:00:00Z"},
            {"role": "assistant", "content": "Noted."},
        ],
        user_id="user_a",
        session_key="session_1",
    )
    assert res == {"written": ["k1"]}
    assert [c[0] for c in calls] == ["/v1/namespace.register", "/v1/memory.set_from_messages"]
    add_body = calls[1][1]
    assert add_body["org"] == "bench-org"
    assert add_body["namespace"] == "omnimemeval-user_a"
    assert add_body["user_id"] == "user_a"
    assert add_body["session_id"] == "omnimemeval-user_a:session_1"
    assert add_body["observation_date"] == "2026-05-01T10:00:00Z"
    assert len(add_body["messages"]) == 2

    # Second add for the same user skips duplicate namespace.register
    client.add(
        messages=[{"role": "user", "content": "Second session"}],
        user_id="user_a",
        session_key="session_2",
    )
    assert [c[0] for c in calls] == [
        "/v1/namespace.register",
        "/v1/memory.set_from_messages",
        "/v1/memory.set_from_messages",
    ]


def test_search_scopes_to_user_namespace_and_formats_hits(monkeypatch):
    monkeypatch.setenv("LOOM_API_KEY", "test-token")
    monkeypatch.setenv("LOOM_SEARCH_MODE", "rrf")
    client = LoomClient()

    seen: list[tuple[str, dict]] = []

    def fake_post(path, **kwargs):
        seen.append((path, kwargs["json"]))
        return _make_response(
            200,
            {
                "results": [
                    {"content": "Alice lives in Tokyo", "observation_date": "2026-05-01"},
                    {"text": "Alice prefers dark roast coffee"},
                    {"content": ""},
                ]
            },
        )

    monkeypatch.setattr(client, "_post", fake_post)
    hits = client.search("Where does Alice live?", user_id="user_a", top_k=5)
    assert hits == [
        "[2026-05-01] Alice lives in Tokyo",
        "Alice prefers dark roast coffee",
    ]
    assert seen[0][0] == "/v1/memory.search"
    body = seen[0][1]
    assert body["namespace"] == "omnimemeval-user_a"
    assert body["namespace_scope"] == "this"
    assert body["top_k"] == 5
    assert body["search_mode"] == "rrf"


def test_delete_erases_only_target_user_namespace(monkeypatch):
    monkeypatch.setenv("LOOM_API_KEY", "test-token")
    client = LoomClient()
    client._registered_namespaces.update({"omnimemeval-user_a", "omnimemeval-user_b"})

    seen: list[tuple[str, dict]] = []

    def fake_post(path, **kwargs):
        seen.append((path, kwargs["json"]))
        return _make_response(200, {"status": "accepted"})

    monkeypatch.setattr(client, "_post", fake_post)
    client.delete("user_a")

    assert seen == [
        (
            "/v1/erasure.request",
            {
                "org": "default",
                "scope_type": "namespace",
                "scope_value": "omnimemeval-user_a",
                "requester": "omnimemeval@loom.local",
            },
        )
    ]
    assert "omnimemeval-user_a" not in client._registered_namespaces
    assert "omnimemeval-user_b" in client._registered_namespaces


def test_validation_and_http_errors(monkeypatch):
    monkeypatch.setenv("LOOM_API_KEY", "test-token")
    monkeypatch.setenv("OMNIMEMEVAL_MEMORY_MAX_RETRIES", "1")
    client = LoomClient()

    with pytest.raises(ValueError, match="user_id"):
        client.add([{"role": "user", "content": "hi"}], user_id="")
    with pytest.raises(ValueError, match="messages"):
        client.add([], user_id="user_a")
    with pytest.raises(ValueError, match="top_k"):
        client.search("q", user_id="user_a", top_k=0)

    monkeypatch.setattr(client, "_post", lambda path, **kw: _make_response(401, {"error": "unauthorized"}))
    with pytest.raises(requests.HTTPError):
        client.search("q", user_id="user_a", top_k=5)


def test_locomo_dispatch_uses_shared_conv_search(monkeypatch):
    monkeypatch.setenv("LOOM_API_KEY", "test-token")
    client = LoomClient()
    monkeypatch.setattr(client, "search", lambda query, user_id, top_k=20: [f"hit for {user_id}"])

    result = search_query(
        client,
        "Where does Alice live?",
        metadata={
            "speaker_a": "Alice",
            "speaker_b": "Bob",
            "speaker_a_user_id": "conv_0_alice",
            "speaker_b_user_id": "conv_0_bob",
        },
        frame="loom",
        top_k=5,
    )
    assert "hit for conv_0_alice" in str(result)

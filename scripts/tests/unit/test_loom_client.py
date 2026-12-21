"""Offline unit tests for ClickHouse Loom User Memory adapter."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from dotenv import dotenv_values
import pytest
import requests

from scripts.client_factory.loom_client import (
    SUPPORTED_LOOM_VERSION,
    LoomClient,
    _extract_hit_text,
    _namespace_for_user,
)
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
    assert SUPPORTED_LOOM_VERSION == "1.4.2"

    monkeypatch.setenv("LOOM_API_KEY", "test-token")
    monkeypatch.setenv("LOOM_BASE_URL", "http://loom.local:8000/")
    client = create_client("loom")
    assert isinstance(client, LoomClient)
    assert client.base_url == "http://loom.local:8000"
    assert client.agent == "omnimemeval"


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("LOOM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="LOOM_API_KEY"):
        LoomClient()


def test_namespace_isolation_and_unambiguous_mapping():
    ns_a = _namespace_for_user("omnimemeval", "conv_0_alice")
    ns_b = _namespace_for_user("omnimemeval", "conv_0_bob")
    ns_upper = _namespace_for_user("omnimemeval", "Conv_0_Alice")
    assert ns_a != ns_b
    assert ns_a != ns_upper
    assert ns_a == _namespace_for_user("omnimemeval", "conv_0_alice")

    # Regression: mixed-case ID and a literal ID matching the old hashed branch must never collide.
    ns_user_cap = _namespace_for_user("omnimemeval", "User")
    ns_user_literal = _namespace_for_user("omnimemeval", "user-b512d97e7cbf")
    assert ns_user_cap != ns_user_literal

    # Even feeding the generated suffix back as a new user_id cannot collide.
    suffix = ns_user_cap.removeprefix("omnimemeval-")
    assert _namespace_for_user("omnimemeval", suffix) != ns_user_cap

    # Punctuation variants and long IDs sharing a prefix stay distinct and under Loom's 128-char cap.
    assert _namespace_for_user("omnimemeval", "alice_1") != _namespace_for_user("omnimemeval", "alice-1")
    long_a = "u" * 100 + "-a"
    long_b = "u" * 100 + "-b"
    ns_long_a = _namespace_for_user("omnimemeval", long_a)
    ns_long_b = _namespace_for_user("omnimemeval", long_b)
    assert ns_long_a != ns_long_b
    assert len(ns_long_a) <= 128
    assert len(ns_long_b) <= 128


def test_add_matches_loom_set_from_messages_schema(monkeypatch):
    monkeypatch.setenv("LOOM_API_KEY", "test-token")
    monkeypatch.setenv("LOOM_BASE_URL", "http://loom.local:8000")
    monkeypatch.setenv("LOOM_ORG", "bench-org")
    monkeypatch.setenv("LOOM_AGENT", "bench-agent")
    client = LoomClient()

    calls: list[tuple[str, dict]] = []

    def fake_post(path, **kwargs):
        calls.append((path, kwargs["json"]))
        if path == "/v1/namespace.register":
            return _make_response(200, {"org": "bench-org", "namespace": kwargs["json"]["namespace"]})
        return _make_response(
            200,
            {
                "written": [{"memory_key": "alice-city", "version": 1, "status": "active"}],
                "refused": [],
            },
        )

    monkeypatch.setattr(client, "_post", fake_post)

    expected_ns = _namespace_for_user("omnimemeval", "user_a")
    res = client.add(
        messages=[
            {
                "role": "user",
                "name": "Alice",
                "content": "Alice moved to Tokyo",
                "chat_time": "2026-05-01T10:00:00Z",
            },
            {"role": "assistant", "content": "Noted."},
        ],
        user_id="user_a",
        session_key="session_1",
    )
    assert res["written"][0]["memory_key"] == "alice-city"
    assert [c[0] for c in calls] == ["/v1/namespace.register", "/v1/memory.set_from_messages"]
    add_body = calls[1][1]
    assert add_body["org"] == "bench-org"
    assert add_body["namespace"] == expected_ns
    assert add_body["agent"] == "bench-agent"
    assert add_body["user_id"] == "user_a"
    assert add_body["session_id"] == f"{expected_ns}:session_1"
    assert add_body["observation_date"] == "2026-05-01T10:00:00Z"
    assert add_body["messages"] == [
        {"role": "user", "name": "Alice", "content": "Alice moved to Tokyo"},
        {"role": "assistant", "content": "Noted."},
    ]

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


def test_search_extracts_loom_content_excerpt_hits(monkeypatch):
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
                    {
                        "memory_key": "alice-location",
                        "memory_type": "semantic",
                        "content_excerpt": "Alice lives in Tokyo",
                        "distance": 0.12,
                        "similarity": 0.88,
                        "temporal_anchor": "2026-05-01",
                    },
                    {
                        "memory_key": "alice-coffee",
                        "memory_type": "preference",
                        "content_excerpt": "Alice prefers dark roast coffee",
                        "distance": 0.2,
                        "similarity": 0.8,
                    },
                    {
                        "memory_key": "empty-hit",
                        "memory_type": "semantic",
                        "content_excerpt": "",
                        "distance": 0.9,
                        "similarity": 0.1,
                    },
                ],
                "taken_up_results": [],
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
    assert body["namespace"] == _namespace_for_user("omnimemeval", "user_a")
    assert body["namespace_scope"] == "this"
    assert body["top_k"] == 5
    assert body["search_mode"] == "rrf"

    # Legacy fallback keys still work if content_excerpt is absent.
    assert _extract_hit_text({"content": "fallback text"}) == "fallback text"


def test_delete_completed_erases_only_target_user_namespace(monkeypatch):
    monkeypatch.setenv("LOOM_API_KEY", "test-token")
    client = LoomClient()
    ns_a = _namespace_for_user("omnimemeval", "user_a")
    ns_b = _namespace_for_user("omnimemeval", "user_b")
    client._registered_namespaces.update({ns_a, ns_b})

    seen: list[tuple[str, dict]] = []

    def fake_post(path, **kwargs):
        seen.append((path, kwargs["json"]))
        return _make_response(
            200,
            {
                "erasure_id": "er-123",
                "status": "completed",
                "steps": [],
                "residue_count": 0,
                "failure_reason": "",
            },
        )

    monkeypatch.setattr(client, "_post", fake_post)
    result = client.delete("user_a")
    assert result["status"] == "completed"

    assert seen == [
        (
            "/v1/erasure.request",
            {
                "org": "default",
                "scope_type": "namespace",
                "scope_value": ns_a,
                "requester": "omnimemeval@loom.local",
            },
        )
    ]
    assert ns_a not in client._registered_namespaces
    assert ns_b in client._registered_namespaces


def test_delete_raises_on_failed_erasure_and_keeps_cache(monkeypatch):
    monkeypatch.setenv("LOOM_API_KEY", "test-token")
    client = LoomClient()
    ns_a = _namespace_for_user("omnimemeval", "user_a")
    client._registered_namespaces.add(ns_a)

    monkeypatch.setattr(
        client,
        "_post",
        lambda path, **kw: _make_response(
            200,
            {
                "erasure_id": "er-fail",
                "status": "failed",
                "failure_reason": "clickhouse mutation timed out",
                "residue_count": 4,
            },
        ),
    )

    with pytest.raises(RuntimeError, match="clickhouse mutation timed out"):
        client.delete("user_a")

    assert ns_a in client._registered_namespaces


def test_delete_polls_in_progress_until_completed(monkeypatch):
    monkeypatch.setenv("LOOM_API_KEY", "test-token")
    monkeypatch.setenv("LOOM_ERASURE_POLL_TIMEOUT", "5")
    monkeypatch.setenv("LOOM_ERASURE_POLL_INTERVAL", "0")
    client = LoomClient()
    ns_a = _namespace_for_user("omnimemeval", "user_a")
    client._registered_namespaces.add(ns_a)

    responses = iter(
        [
            _make_response(200, {"erasure_id": "er-poll", "status": "in_progress"}),
            _make_response(200, {"found": True, "erasure_id": "er-poll", "status": "in_progress"}),
            _make_response(200, {"found": True, "erasure_id": "er-poll", "status": "completed"}),
        ]
    )
    calls: list[tuple[str, dict]] = []

    def fake_post(path, **kwargs):
        calls.append((path, kwargs["json"]))
        return next(responses)

    monkeypatch.setattr(client, "_post", fake_post)
    result = client.delete("user_a")
    assert result["status"] == "completed"
    assert [c[0] for c in calls] == [
        "/v1/erasure.request",
        "/v1/erasure.status",
        "/v1/erasure.status",
    ]
    assert calls[1][1] == {"erasure_id": "er-poll"}
    assert ns_a not in client._registered_namespaces


def test_delete_raises_when_in_progress_does_not_finish(monkeypatch):
    monkeypatch.setenv("LOOM_API_KEY", "test-token")
    monkeypatch.setenv("LOOM_ERASURE_POLL_TIMEOUT", "0")
    client = LoomClient()
    ns_a = _namespace_for_user("omnimemeval", "user_a")
    client._registered_namespaces.add(ns_a)

    monkeypatch.setattr(
        client,
        "_post",
        lambda path, **kw: _make_response(200, {"erasure_id": "er-slow", "status": "in_progress"}),
    )

    with pytest.raises(RuntimeError, match="did not complete"):
        client.delete("user_a")

    assert ns_a in client._registered_namespaces


def test_env_template_uses_harness_llm_keys():
    template = Path(__file__).resolve().parents[3] / "env_examples/.env.loom"
    values = dict(dotenv_values(template, interpolate=False))

    assert values["LOOM_API_KEY"].startswith("<")
    assert values["LOOM_AGENT"] == "omnimemeval"
    assert values["TOPK"] == "20"

    for key in (
        "ANSWER_MODEL",
        "ANSWER_BASE_URL",
        "ANSWER_API_KEY",
        "EVAL_MODEL",
        "EVAL_BASE_URL",
        "EVAL_API_KEY",
    ):
        assert key in values and values[key], f"Missing {key} in env_examples/.env.loom"

    assert values["ANSWER_API_KEY"].startswith("<")
    assert values["EVAL_API_KEY"].startswith("<")
    assert "OPENAI_API_KEY" not in values
    assert "MODEL" not in values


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

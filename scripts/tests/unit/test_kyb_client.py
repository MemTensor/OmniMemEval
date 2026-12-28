"""Offline KYB adapter contracts; all stores and credentials are synthetic."""

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock

from dotenv import dotenv_values
import pytest
import requests

from scripts.client_factory.kyb_client import KybClient, SUPPORTED_KYB_VERSION, _tag
from scripts.client_factory.registry import SUPPORTED_LIBS, create_client
from scripts.locomo.locomo_search import search_query
from scripts.utils.ingest_helpers import inject_time, session_id_kwargs
from scripts.utils.search_helpers import DEFAULT_SEARCH_DISPATCH
from scripts.utils.streaming import delete_user_data


def response(data=None, status=200):
    result = Mock(spec=requests.Response)
    result.status_code = status
    result.json.return_value = {} if data is None else data
    result.text = "synthetic-sensitive-response"
    return result


@pytest.fixture
def client(monkeypatch):
    for name in ("BASE_URL", "API_TOKEN", "CHUNK_CHARS", "QPS", "TIMEOUT",
                 "ALLOW_DELETE", "DELETE_MAX_PAGES"):
        monkeypatch.delenv("KYB_" + name, raising=False)
    monkeypatch.setenv("KYB_BASE_URL", "http://kyb.invalid/")
    result = KybClient()
    # Any accidental real request fails immediately, including in validation tests.
    result._session.request = Mock(side_effect=AssertionError("unexpected network request"))
    return result


@pytest.fixture
def store(client, monkeypatch):
    entries = {}

    def post(path, **kwargs):
        assert path == "/knowledge"
        entry = kwargs["json"]
        entries[entry["key"]] = entry.copy()
        return response()

    def get(path, **kwargs):
        assert path == "/search"
        params = kwargs["params"]
        assert params["deadlines"] == "false"
        hits = [e for e in entries.values() if params["tag"] in e["tags"]]
        if params["q"]:
            hits = [e for e in hits if params["q"] in e["body"]]
        return response({"hits": hits[:params["limit"]]})

    def delete(path, **kwargs):
        del entries[path.removeprefix("/knowledge/")]
        return response()

    monkeypatch.setattr(client, "_post", post)
    monkeypatch.setattr(client, "_get", get)
    monkeypatch.setattr(client, "_delete", delete)
    return entries


def test_registration_configuration_and_template(client, monkeypatch):
    assert SUPPORTED_KYB_VERSION == "0.10.10"
    assert "kyb" in SUPPORTED_LIBS
    assert isinstance(create_client("kyb"), KybClient)
    assert client.base_url == "http://kyb.invalid"
    assert client.chunk_chars == 1500
    assert client._timeout == 60
    assert client._limiter is None
    assert "Authorization" not in client.headers
    assert not client.allow_delete
    monkeypatch.setenv("KYB_API_TOKEN", "synthetic-token")
    monkeypatch.setenv("KYB_QPS", "2")
    assert KybClient().headers["Authorization"] == "Bearer synthetic-token"
    assert KybClient()._limiter.qps == 2
    values = dotenv_values(Path(__file__).resolve().parents[3] / "env_examples/.env.kyb")
    assert values["KYB_BASE_URL"] == values["KYB_API_TOKEN"] == ""
    assert values["KYB_ALLOW_DELETE"] == "false"
    assert values["TOPK"] == "20"
    for prefix in ("ANSWER", "EVAL"):
        assert values[f"{prefix}_MODEL"]
        assert values[f"{prefix}_BASE_URL"]
        assert values[f"{prefix}_API_KEY"].startswith("<")


@pytest.mark.parametrize("name,value", [
    ("KYB_BASE_URL", ""), ("KYB_BASE_URL", "file:///tmp/test"),
    ("KYB_BASE_URL", "http://user:secret@kyb.invalid"),
    ("KYB_BASE_URL", "http://kyb.invalid?token=secret"),
    ("KYB_CHUNK_CHARS", "199"), ("KYB_QPS", "-1"),
    ("KYB_TIMEOUT", "0"), ("KYB_DELETE_MAX_PAGES", "0"),
    ("KYB_ALLOW_DELETE", "maybe"),
])
def test_invalid_configuration(client, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        KybClient()


def test_ingestion_time_session_idempotency_and_long_turns(client, store):
    client.chunk_chars = 200
    messages = [{"role": "user", "content": "kite " * 150}]
    inject_time(messages, datetime(2026, 1, 2, tzinfo=timezone.utc), "kyb")
    kwargs = session_id_kwargs("kyb", "session-a")
    assert kwargs == {"session_key": "session-a"}
    keys = client.add(messages, "a", **kwargs)
    assert keys == client.add(messages, "a", **kwargs)
    assert len(store) == len(keys) > 1
    assert "".join(store[k]["body"] for k in keys) == "user: " + messages[0]["content"]
    assert all(len(e["body"]) <= 200 for e in store.values())
    assert all(e["event_date"] == "2026-01-02" for e in store.values())
    assert set(keys).isdisjoint(client.add(messages, "a", session_key="session-b"))


def test_turn_packing_boundary(client, store):
    client.chunk_chars = 200
    client.add([{"content": "a" * 94}, {"content": "b" * 93}], "a")
    assert len(store) == 1
    assert len(next(iter(store.values()))["body"]) == 200


def test_independent_users_search_dispatch_and_cleanup(client, store):
    client.allow_delete = True
    for uid in ("a", "A", " a ", "b"):
        client.add([{"content": "synthetic kite " + uid}], uid)
    assert len({_tag(uid) for uid in ("a", "A", " a ", "b")}) == 4
    assert client.search("kite", "a", 1) == ["Conversation\nuser: synthetic kite a"]
    context, _, _, _ = DEFAULT_SEARCH_DISPATCH["kyb"](client, "kite", "a", 1)
    assert "synthetic kite a" in context
    result = search_query(client, "kite", {
        "speaker_a": "A", "speaker_b": "B",
        "speaker_a_user_id": "a", "speaker_b_user_id": "b",
    }, "kyb", top_k=1)
    assert "synthetic kite a" in str(result)
    assert delete_user_data("kyb", client, "a") == (True, None)
    assert client.search("kite", "a") == []
    assert client.search("kite", "b")
    assert len(store) == 3


def test_cleanup_disabled_and_multi_page(client, store):
    with pytest.raises(RuntimeError, match="KYB_ALLOW_DELETE"):
        client.delete("a")
    client.allow_delete = True
    for n in range(201):
        client.add([{"content": f"synthetic fact {n}"}], "a")
    client.add([{"content": "surviving fact"}], "b")
    client.delete("a")
    assert len(store) == 1
    assert client.search("surviving", "b")


@pytest.mark.parametrize("kind", ["foreign", "conflicting-tag", "unsafe", "repeated", "bounded"])
def test_cleanup_fails_closed(client, monkeypatch, kind):
    client.allow_delete = True
    hit = {"key": _tag("a") + "-batch-0", "tags": [_tag("a")]}
    if kind == "foreign":
        hit["key"] = _tag("b") + "-batch-0"
    if kind == "conflicting-tag":
        hit["tags"] = [_tag("b")]
    if kind == "unsafe":
        hit["key"] += "/../other"
    client.delete_max_pages = 1 if kind == "bounded" else 100
    monkeypatch.setattr(client, "_get", lambda *a, **kw: response({"hits": [hit]}))
    deleted = Mock(return_value=response())
    monkeypatch.setattr(client, "_delete", deleted)
    with pytest.raises(RuntimeError):
        client.delete("a")
    assert deleted.call_count == (1 if kind in {"repeated", "bounded"} else 0)


@pytest.mark.parametrize("messages", [None, [], ["bad"], [{}], [{"content": " "}],
    [{"content": "ok"}, {"content": 123}], [{"content": "ok", "chat_time": "bad"}]])
def test_add_validates_entire_batch_before_writing(client, messages):
    with pytest.raises(ValueError):
        client.add(messages, "a")


@pytest.mark.parametrize("user", [None, "", " ", 1])
def test_invalid_user(client, user):
    with pytest.raises(ValueError):
        client.add([{"content": "synthetic"}], user)
    with pytest.raises(ValueError):
        client.search("kite", user)
    with pytest.raises(ValueError):
        client.delete(user)


@pytest.mark.parametrize("query,top_k", [("", 1), (None, 1), ("kite", 0), ("kite", True)])
def test_invalid_search(client, query, top_k):
    with pytest.raises(ValueError):
        client.search(query, "a", top_k)


@pytest.mark.parametrize("payload", [{}, {"hits": {}}, {"hits": [None]},
    {"hits": [{"key": "foreign", "title": "synthetic", "body": "synthetic"}]},
    {"hits": [{"key": _tag("a") + "-0", "title": 4, "body": "synthetic"}]}])
def test_invalid_search_response(client, monkeypatch, payload):
    monkeypatch.setattr(client, "_get", lambda *a, **kw: response(payload))
    with pytest.raises(RuntimeError):
        client.search("kite", "a")


@pytest.mark.parametrize("method", ["add", "search", "delete"])
@pytest.mark.parametrize("status", [401, 429, 500])
def test_http_failures_redacted(client, monkeypatch, capsys, method, status):
    client.allow_delete = True
    monkeypatch.setattr(client, "_post", lambda *a, **kw: response(status=status))
    monkeypatch.setattr(client, "_get", lambda *a, **kw: response(status=status))
    with pytest.raises(RuntimeError, match=f"KYB HTTP {status}") as exc:
        if method == "add":
            client.add([{"content": "synthetic"}], "a")
        elif method == "search":
            client.search("kite", "a")
        else:
            client.delete("a")
    assert "synthetic-sensitive" not in str(exc.value)
    assert capsys.readouterr() == ("", "")


def test_transport_json_partial_write_and_delete_failures(client, monkeypatch, store):
    client.chunk_chars = 200
    original = client._post
    calls = 0

    def partial(path, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise requests.Timeout("synthetic-sensitive-token")
        return original(path, **kwargs)

    monkeypatch.setattr(client, "_post", partial)
    with pytest.raises(RuntimeError, match="^KYB transport failed$"):
        client.add([{"content": "x" * 400}], "a")
    assert len(store) == 1
    monkeypatch.setattr(client, "_post", original)
    client.add([{"content": "x" * 400}], "a")
    assert len(store) == 3
    client.allow_delete = True
    monkeypatch.setattr(client, "_delete", lambda *a, **kw: response(status=503))
    with pytest.raises(RuntimeError, match="503"):
        client.delete("a")
    assert len(store) == 3
    bad = response()
    bad.json.side_effect = ValueError("synthetic-sensitive-response")
    monkeypatch.setattr(client, "_get", lambda *a, **kw: bad)
    with pytest.raises(RuntimeError, match="^KYB returned invalid JSON$"):
        client.search("kite", "a")


def test_indexing_completion_and_timeout(client, monkeypatch):
    monkeypatch.setattr(client, "_get", Mock(side_effect=[
        response({"vectors_pending": 1}), response({"vectors_pending": 0}),
    ]))
    monkeypatch.setattr("scripts.client_factory.kyb_client.time.sleep", lambda _: None)
    client.await_indexing()
    monkeypatch.setattr(client, "_get", lambda *a, **kw: response({"vectors_pending": 1}))
    with pytest.raises(TimeoutError):
        client.await_indexing(timeout=0)


LOCOMO_META = {
    "session_date": "1:56 pm on 8 May, 2023", "conv_idx": 0, "session_key": "session_1",
    "speaker_a": "Caroline", "speaker_b": "Melanie",
    "speaker_a_user_id": "u_a", "speaker_b_user_id": "u_b",
}
LOCOMO_TURNS = [
    {"speaker": "Melanie", "text": "Look at this!", "blip_caption": "a sunset with a palm tree"},
    {"speaker": "Caroline", "text": "Lovely."},
]


def test_locomo_ingestion_keeps_captions_roles_and_session_keys(client, store):
    from scripts.locomo.locomo_ingestion import ingest_session

    ingest_session(client, LOCOMO_TURNS, "kyb", dict(LOCOMO_META))
    assert len(store) == 2
    for user, first in (("u_a", "assistant"), ("u_b", "user")):
        (entry,) = [e for e in store.values() if e["tags"] == [_tag(user)]]
        second = "user" if first == "assistant" else "assistant"
        assert entry["body"] == (
            f"{first}: Melanie: Look at this! (description of attached image: a sunset with a palm tree)\n"
            f"{second}: Caroline: Lovely."
        )
        assert entry["event_date"] == "2023-05-08"
    # A turn without a caption is stored unchanged.
    ingest_session(client, LOCOMO_TURNS[1:], "kyb", dict(LOCOMO_META, session_key="plain"))
    assert any(e["body"] == "assistant: Caroline: Lovely." for e in store.values())


def test_locomo_same_day_sessions_get_distinct_keys_and_retry_is_stable(client, store):
    from scripts.locomo.locomo_ingestion import ingest_session

    for key in ("session_1", "session_2"):
        ingest_session(client, LOCOMO_TURNS, "kyb", dict(LOCOMO_META, session_key=key))
    assert len(store) == 4
    ingest_session(client, LOCOMO_TURNS, "kyb", dict(LOCOMO_META, session_key="session_2"))
    assert len(store) == 4

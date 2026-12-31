"""Offline tests for Basira's User Memory entry points."""

from unittest.mock import Mock, call

import pytest

from client_factory import registry
from locomo.locomo_ingestion import ingest_session as ingest_locomo
from locomo.locomo_search import search_query
from longmemeval.lme_ingestion import ingest_session as ingest_lme
from utils.search_helpers import dispatch_search
from utils.streaming import delete_user_data
from utils.time import parse_lme_time


def test_basira_registration(monkeypatch):
    load = Mock()
    monkeypatch.setattr(registry, "import_module", load)
    assert "basira" in registry.SUPPORTED_LIBS
    assert registry.create_client("basira") is load.return_value.BasiraClient.return_value
    load.assert_called_once_with(".basira_client", package="client_factory")
    load.return_value.BasiraClient.assert_called_once_with()


def test_longmemeval_preserves_session_and_retrieval_order():
    client = Mock()
    session = [{"role": "user", "content": "Let's meet on Friday."}]
    date = parse_lme_time("2023/05/20 (Sat) 02:21")
    ingest_lme(session, date, "alice", "s1", "basira", client)
    client.add.assert_called_once_with(
        [{**session[0], "chat_time": "2023-05-20T02:21:00+00:00"}],
        "alice", session_key="s1",
    )

    client.search.return_value = ["Friday", "Thursday"]
    context, _, answer, raw = dispatch_search("basira", client, "When?", "alice", 2)
    client.search.assert_called_once_with("When?", "alice", 2)
    assert raw == "Friday\nThursday"
    assert raw in context
    assert answer is None


def test_locomo_keeps_speaker_views_separate():
    client = Mock()
    metadata = {
        "conv_idx": 1, "session_key": "session_2",
        "session_date": "1:56 pm on 8 May, 2023 UTC",
        "speaker_a": "A", "speaker_b": "B",
        "speaker_a_user_id": "alice", "speaker_b_user_id": "bob",
    }
    session = [
        {"speaker": "A", "text": "My photo", "blip_caption": "a red bike"},
        {"speaker": "B", "text": "Nice!"},
    ]
    ingest_locomo(client, session, "basira", metadata)
    first, second = client.add.call_args_list
    assert (first.args[1], second.args[1]) == ("alice", "bob")
    assert [m["role"] for m in first.args[0]] == ["user", "assistant"]
    assert [m["role"] for m in second.args[0]] == ["assistant", "user"]
    for request in (first, second):
        assert request.kwargs == {"session_key": "session_2"}
        assert "a red bike" in request.args[0][0]["content"]
        assert all(m["chat_time"] == "2023-05-08T13:56:00+00:00" for m in request.args[0])

    client.search.side_effect = [["A's view"], ["B's view"]]
    context, _, answer, raw = search_query(client, "What?", metadata, "basira", top_k=1)
    assert client.search.call_args_list == [call("What?", "alice", 1), call("What?", "bob", 1)]
    assert raw == "A's view\nB's view"
    assert context.index("A's view") < context.index("B's view")
    assert answer is None


def test_scoped_cleanup_surfaces_failures():
    client = Mock(spec=["delete"])
    assert delete_user_data("basira", client, "alice") == (True, None)
    client.delete.assert_called_once_with("alice")
    client.delete.side_effect = RuntimeError("cleanup failed")
    with pytest.raises(RuntimeError, match="cleanup failed"):
        delete_user_data("basira", client, "bob")

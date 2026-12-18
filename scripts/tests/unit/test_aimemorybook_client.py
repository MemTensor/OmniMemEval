"""Offline contract tests. Only the external retriever and optional reader are fakes."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from client_factory import SUPPORTED_LIBS, create_client
from locomo.locomo_ingestion import ingest_session as add_dialogue
from locomo.locomo_search import search_query
from longmemeval.lme_ingestion import ingest_session
from utils.search_helpers import dispatch_search
from utils.streaming import delete_user_data
from utils.time import parse_lme_time

FRAME = "aimemorybook"
DATE = "2023/05/20 (Sat) 02:21"


@pytest.fixture
def builder(monkeypatch, tmp_path):
    monkeypatch.setenv("AIMEMORYBOOK_DIR", str(tmp_path))
    monkeypatch.setenv("AIMEMORYBOOK_READER", "0")

    def context(question, sessions, dates, max_bytes):
        return [{"date": d, "turns": s} for s, d in zip(sessions, dates)]

    build = Mock(side_effect=context)
    monkeypatch.setitem(sys.modules, "benchmarks.thread_context", SimpleNamespace(build_context=build))
    return build


def test_configuration(builder, monkeypatch):
    assert FRAME in SUPPORTED_LIBS
    monkeypatch.setenv("AIMEMORYBOOK_READER", "yes")
    with pytest.raises(ValueError, match="READER"):
        create_client(FRAME)
    monkeypatch.setenv("AIMEMORYBOOK_READER", "0")
    monkeypatch.delenv("AIMEMORYBOOK_DIR")
    with pytest.raises(ValueError, match="DIR"):
        create_client(FRAME)


def test_lme_isolation_and_retry(builder):
    client = create_client(FRAME)
    user = "../scoped"
    question = "What is the title?"
    turns = [{"role": "user", "content": "A title in 中文"}]
    for _ in range(2):
        ingest_session([dict(turns[0], has_answer=True)], parse_lme_time(DATE), user, "s", FRAME, client)
    other = [{"role": "assistant", "content": "different"}]
    client.add(other, "other", session_key="s")
    client.add(other, user, session_key="s2")
    with pytest.raises(ValueError, match="conflicting"):
        client.add(other, user, session_key="s")
    client = create_client(FRAME)
    context, _, answer, raw = dispatch_search(FRAME, client, question, user, 1, question_date=DATE)
    builder.assert_called_once_with(question, [turns, other], [DATE, ""], max_bytes=58000)
    assert answer is None and raw in context and "中文" in raw
    assert json.loads(raw) == {"date": DATE, "turns": turns}
    assert delete_user_data(FRAME, client, user) == (True, None)
    assert client.search(question, user, 1) == []
    assert json.loads(client.search(question, "other", 1)[0])["turns"] == other


def test_optional_reader(builder, monkeypatch):
    monkeypatch.setenv("AIMEMORYBOOK_READER", "1")
    reader = Mock(return_value="green")
    monkeypatch.setitem(sys.modules, "benchmarks.omni22.reflect", SimpleNamespace(answer=reader))
    client = create_client(FRAME)
    turns = [{"role": "user", "content": "A green door"}]
    client.add(turns, "u")
    _, _, response, raw = dispatch_search(FRAME, client, "Color?", "u", 2, question_date=DATE)
    assert response == "green"
    reader.assert_called_once_with("Color?", DATE, [json.loads(raw)])
    reader.return_value = " "
    with pytest.raises(ValueError, match="empty response"):
        dispatch_search(FRAME, client, "Color?", "u", 2, question_date=DATE)


def test_locomo_shared_dialogue(builder):
    client = create_client(FRAME)
    session = [{"speaker": "Iris", "text": "Look!", "blip_caption": "gold ring"},
               {"speaker": "Jules", "text": "Nice."}]
    metadata = dict(conv_idx=0, session_key="s1", session_date="1:56 pm on 8 May, 2023",
                    speaker_a="Iris", speaker_b="Jules", speaker_a_user_id="a", speaker_b_user_id="b")
    add_dialogue(client, session, FRAME, metadata)
    _, _, answer, raw = search_query(client, "What object?", metadata, FRAME, top_k=1)
    assert answer is None
    assert json.loads(raw)["turns"] == [
        {"role": "user", "content": "Iris: Look! [image: gold ring]"},
        {"role": "user", "content": "Jules: Nice."},
    ]
    builder.assert_called_once()
    assert not client.search("What object?", "b", 1)


def test_fail_closed(builder):
    client = create_client(FRAME)
    turns = [{"role": "user", "content": "sample"}]
    with pytest.raises(ValueError, match="role"):
        client.add([{"role": "system", "content": "secret"}], "u")
    with pytest.raises(ValueError, match="empty session"):
        client.add([], "u")
    with pytest.raises(ValueError, match="timestamps"):
        client.add([*turns, dict(turns[0], chat_time="2025-01-01")], "u")
    with pytest.raises(ValueError, match="user_id"):
        client.delete(" ")
    with pytest.raises(ValueError, match="top_k"):
        client.search("query", "u", 0)
    client.add(turns, "u")
    builder.side_effect = RuntimeError("index failed")
    with pytest.raises(RuntimeError, match="index failed"):
        client.search("query", "u", 1)


def test_locomo_compact_dialogue_opt_in(builder, monkeypatch):
    """Verify the compact path sees attributed speech, dates and captions only."""
    monkeypatch.setenv("AIMEMORYBOOK_DIALOGUE", "1")
    compact = Mock(return_value=["2023/05/08 (Mon) 13:56\nIris: Look! [image: gold ring]"])
    monkeypatch.setitem(sys.modules, "benchmarks.omni_locomo.dialogue",
                        SimpleNamespace(build_dialogue=compact))
    client = create_client(FRAME)
    data = [{"speaker": "Iris", "text": "Look!", "blip_caption": "gold ring", "dia_id": "private"},
            {"speaker": "Jay", "text": "Nice.", "evidence": "private"}]
    info = dict(conv_idx=0, session_key="s1", session_date="1:56 pm on 8 May, 2023 UTC",
                speaker_a="Iris", speaker_b="Jay", speaker_a_user_id="a", speaker_b_user_id="b")
    add_dialogue(client, data, FRAME, info)
    _, _, answer, raw = search_query(client, "What object?", info, FRAME, top_k=2000)
    assert answer is None and raw == compact.return_value[0]
    assert not client.search("What object?", "b", 2000)
    compact.assert_called_once_with("What object?", [[
        {"role": "user", "content": "Iris: Look! [image: gold ring]"},
        {"role": "user", "content": "Jay: Nice."},
    ]], ["2023/05/08 (Mon) 13:56"], 2000)
    builder.assert_not_called()


def test_paired_archive_opt_in(builder, monkeypatch):
    monkeypatch.setenv("AIMEMORYBOOK_PAIRED", "1")
    chosen = Mock(return_value=[{"date": DATE, "turns": []}])
    monkeypatch.setitem(sys.modules, "benchmarks.omni_beam.paired",
                        SimpleNamespace(build_context=chosen))
    client = create_client(FRAME)
    client.add([{"role": "user", "content": "Teal", "question_type": "private",
                 "chat_time": "2023-05-20T02:21:00+00:00"}], "user1", session_key="opaque")
    assert len(client.search("colour", "user1", 200)) == 1
    chosen.assert_called_once_with("colour", [[{"role": "user", "content": "Teal"}]],
                                   [DATE], max_bytes=58000)
    builder.assert_not_called()


def test_ten_cache_tracks_snapshot_and_owner(builder, monkeypatch):
    monkeypatch.setenv("AIMEMORYBOOK_TEN", "1")
    selectors = []

    class Selector:
        def __init__(self, sessions, dates):
            self.rows = [x[0]["content"] for x in sessions]
            self.closed = False
            selectors.append(self)

        def close(self):
            self.closed = True

        def search(self, query):
            assert not self.closed
            return self.rows

    monkeypatch.setitem(sys.modules, "benchmarks.omni_beam10.selector", SimpleNamespace(Selector=Selector))
    client, writer = create_client(FRAME), create_client(FRAME)
    writer.add([dict(role="user", content="one")], "owner")
    assert client.search("first", "owner", 2) == ["one"]
    assert client.search("second", "owner", 2) == ["one"]
    assert len(selectors) == 1
    writer.add([dict(role="user", content="two")], "owner")
    assert client.search("third", "owner", 1) == ["one"]
    assert client.search("third", "owner", 2) == ["one", "two"]
    assert selectors[0].closed
    writer.add([dict(role="user", content="other")], "second")
    assert client.search("fourth", "second", 2) == ["other"]
    assert selectors[1].closed
    client.delete("second")
    assert selectors[2].closed
    assert client.search("missing", "second", 2) == []
    assert client.search("fifth", "owner", 2) == ["one", "two"]
    writer.delete("owner")
    assert client.search("stale", "owner", 2) == []
    assert selectors[3].closed
    builder.assert_not_called()


def test_cached_mode_switch_and_isolation(builder, monkeypatch):
    closed = []

    def selector(mode):
        class Selector:
            def __init__(self, sessions, dates):
                self.values = [mode + item[0]["content"] for item in sessions]

            def close(self):
                closed.append(mode)

            def search(self, query):
                return self.values

        return SimpleNamespace(Selector=Selector)

    monkeypatch.setitem(sys.modules, "benchmarks.omni_halu.selector", selector("h"))
    monkeypatch.setitem(sys.modules, "benchmarks.omni_beam10.selector", selector("b"))
    monkeypatch.setenv("AIMEMORYBOOK_HALU", "1")
    monkeypatch.setenv("AIMEMORYBOOK_TEN", "0")
    client, writer = create_client(FRAME), create_client(FRAME)
    writer.add([dict(role="user", content="one")], "current")
    assert client.search("read", "current", 1) == ["hone"]
    writer.add([dict(role="user", content="two")], "current")
    assert client.search("read", "current", 2) == ["hone", "htwo"]
    assert closed == ["h"]
    monkeypatch.setenv("AIMEMORYBOOK_TEN", "1")
    with pytest.raises(ValueError, match="cached retrieval"):
        client.search("read", "current", 1)
    monkeypatch.setenv("AIMEMORYBOOK_HALU", "0")
    assert client.search("read", "current", 1) == ["bone"]
    assert closed == ["h", "h"]
    client.delete("current")
    assert client.search("empty", "current", 1) == []
    assert closed == ["h", "h", "b"]
    builder.assert_not_called()


def test_archive_uses_only_owner_and_respects_group_limit(builder, monkeypatch):
    monkeypatch.setenv("AIMEMORYBOOK_ARCHIVE", "1")
    chosen = Mock(return_value=[{"date": DATE, "turns": [[1, "user", "Green"]]},
                                {"date": DATE, "turns": [[1, "user", "Old"]]}])
    monkeypatch.setitem(sys.modules, "benchmarks.omni_beam.archive", SimpleNamespace(build_context=chosen))
    client = create_client(FRAME)
    messages = [dict(role="user", content="Green", chat_time="2023-05-20T02:21:00+00:00")]
    client.add(messages, "first")
    client.add([dict(role="user", content="other")], "second")
    assert [json.loads(s) for s in client.search("colour", "first", 1)] == [
        {"date": DATE, "turns": [[1, "user", "Green"]]}]
    chosen.assert_called_once_with("colour", [[{"role": "user", "content": "Green"}]], [DATE])
    builder.assert_not_called()

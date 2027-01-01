"""Use the real adapter and a temporary SQLite registry with an in-memory SDK."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from client_factory import create_client


@pytest.fixture
def sdk(monkeypatch, tmp_path):
    monkeypatch.setenv("BASIRA_API_KEY", "synthetic")
    monkeypatch.setenv("BASIRA_SPACE_ID", "space")
    monkeypatch.setenv("BASIRA_RUN_ID", "run")
    monkeypatch.setenv("BASIRA_STATE_DIR", str(tmp_path))
    store = {}

    def create(kind, name):
        eid = "entity-" + name
        store[eid] = {}
        return dict(entity_id=eid, name=name, entity_type=kind, memory_space_id="space")

    def add(events, *, entity_id, batch_size):
        store[entity_id].update((e["event_id"], e) for e in events)
        return [dict(entity_id=entity_id, job_id=str(i), accepted_count=len(events[i:i + batch_size]))
                for i in range(0, len(events), batch_size)]

    def wait(receipts, *, timeout):
        return [dict(entity_id=r["entity_id"], job_id=r["job_id"], status="completed",
                     completed_count=r["accepted_count"]) for r in receipts]

    def recall(query, *, entity_id, limit=None, depth=None):
        hits = [dict(excerpt=e["content"], integrity_verified=True)
                for e in store[entity_id].values()][:limit or depth]
        return dict(entity_id=entity_id, memory_space_id="space", flashback=False,
                    count=len(hits), evidence=hits)

    def delete(eid):
        del store[eid]
        return dict(entity_id=eid, status="deleted", purge_receipt="edp_test")

    def connect(space, key, **kwargs):
        assert (space, key) == ("space", "synthetic")
        api = Mock()
        api.create_entity.side_effect = create
        api.prepare_document.side_effect = lambda event: [event]
        api.events_batch.side_effect = add
        api.wait_jobs.side_effect = wait
        api.recall.side_effect = recall
        api.delete_entity.side_effect = delete
        return api

    monkeypatch.setitem(sys.modules, "basira_client", SimpleNamespace(BasiraClient=connect))
    return store


@pytest.mark.parametrize("name", ["BASIRA_SPACE_ID", "BASIRA_API_KEY", "BASIRA_RUN_ID"])
def test_required_configuration(sdk, monkeypatch, name):
    monkeypatch.delenv(name)
    with pytest.raises(ValueError, match=name):
        create_client("basira")


def test_missing_optional_sdk(sdk, monkeypatch):
    monkeypatch.setitem(sys.modules, "basira_client", None)
    with pytest.raises(ImportError, match="Basira Python SDK"):
        create_client("basira")


def test_two_clients_share_mappings_and_cleanup_only_one_user(sdk, monkeypatch):
    writer, reader = create_client("basira"), create_client("basira")
    for user, value in [("alice", "green"), ("bob", "blue")]:
        writer.add([{"content": value}], user, session_key="same")
        assert reader.search("color", user, 1) == [f"user: {value}"]
    alice = writer.entity_id("alice")
    bob = reader.entity_id("bob")
    assert alice != bob
    monkeypatch.setenv("BASIRA_RUN_ID", "another-run")
    other = create_client("basira")
    other.delete("alice")
    other.api.delete_entity.assert_not_called()
    reader.delete("alice")
    reader.delete("alice")
    reader.api.delete_entity.assert_called_once_with(alice)
    with pytest.raises(KeyError):
        writer.search("color", "alice", 1)
    assert writer.search("color", "bob", 1) == ["user: blue"]
    assert set(sdk) == {bob}
    writer.close()
    writer.api.close.assert_called_once_with()


def test_turns_keep_source_time_session_and_order(sdk):
    client = create_client("basira")
    stamp = "2024-01-03T00:00:00+00:00"
    messages = [{"name": "Jane", "content": "Jane: café", "chat_time": stamp},
                {"role": "assistant", "content": "OK", "timestamp": stamp}]
    for key in ("first", "first", "second"):
        client.add(messages, "alice", session_key=key, batch_size=1)
    turns = list(sdk[client.entity_id("alice")].values())
    assert len(turns) == 4  # Retry stable, distinct sessions preserved.
    assert all(t["occurred_at"] == stamp for t in turns)
    assert len(client.api.wait_jobs.call_args.args[0]) == 2
    assert client.search("test", "alice", 2) == ["Jane: café", "assistant: OK"]


@pytest.mark.parametrize("sizes, accepted", [
    ([1, 1], [1]), ([1, 1], [3]), ([3], [2]), ([3, 1], [2, 1]),
])
def test_mismatched_event_total_fails_before_polling(sdk, sizes, accepted):
    client = create_client("basira")
    eid = client.entity_id("alice", create=True)
    client.api.prepare_document.side_effect = [[{}] * size for size in sizes]
    client.api.events_batch.side_effect = None
    client.api.events_batch.return_value = [
        dict(entity_id=eid, job_id=str(i), accepted_count=n) for i, n in enumerate(accepted)
    ]
    with pytest.raises(RuntimeError, match="batch count mismatch"):
        client.add([{"content": "x"} for _ in sizes], "alice")
    client.api.wait_jobs.assert_not_called()


def test_long_document_split_across_requests(sdk):
    client = create_client("basira")
    eid = client.entity_id("alice", create=True)
    # With the speaker prefix this is 65,537 characters. Model the SDK's
    # manifest and two fragments, sent in batches of two and one.
    content = "x" * 65_531
    client.api.prepare_document.side_effect = [[{}, {}, {}]]
    client.api.events_batch.side_effect = None
    receipts = [
        dict(entity_id=eid, job_id="a", accepted_count=2),
        dict(entity_id=eid, job_id="b", accepted_count=1),
    ]
    client.api.events_batch.return_value = receipts
    client.add([{"content": content}], "alice", batch_size=2)
    events = client.api.events_batch.call_args.args[0]
    assert len(events) == 1 and events[0]["content"] == "user: " + content
    client.api.prepare_document.assert_called_once_with(events[0])
    client.api.events_batch.assert_called_once_with(events, entity_id=eid, batch_size=2)
    client.api.wait_jobs.assert_called_once_with(receipts, timeout=300)


def test_paged_recall_checks_every_page(sdk):
    client = create_client("basira")
    eid = client.entity_id("alice", create=True)
    first, last = [
        dict(entity_id=eid, memory_space_id="space", flashback=False, count=1,
             evidence=[dict(excerpt=word, integrity_verified=True)], has_more=more)
        for word, more in [("first", True), ("last", False)]
    ]
    client.api.recall_pages.return_value = [first, last]
    assert client.search("test", "alice", 320) == ["first", "last"]
    client.api.recall_pages.assert_called_with("test", entity_id=eid, depth=320)
    for pages in ([first], [dict(first, entity_id="other"), last]):
        client.api.recall_pages.return_value = pages
        with pytest.raises(RuntimeError):
            client.search("test", "alice", 320)


def test_adaptive_recall_keeps_all_pages_without_a_fixed_limit(sdk):
    client = create_client("basira")
    eid = client.entity_id("alice", create=True)
    hits = [dict(excerpt=str(i), integrity_verified=True) for i in range(7)]
    first, last = [
        dict(entity_id=eid, memory_space_id="space", flashback=False, depth_mode="adaptive",
             count=len(page), evidence=page, has_more=more)
        for page, more in [(hits[:5], True), (hits[5:], False)]
    ]
    client.api.recall_pages.return_value = iter([first, last])
    assert client.search("test", "alice", top_k="adaptive") == [str(i) for i in range(7)]
    client.api.recall_pages.assert_called_once_with("test", entity_id=eid, depth="adaptive")
    client.api.recall.assert_not_called()
    for invalid in (
        dict(last, depth_mode="fixed"), {k: v for k, v in last.items() if k != "depth_mode"},
        dict(last, has_more=True), dict(last, entity_id="other"), dict(last, count=1),
        dict(last, evidence=[hits[5], dict(hits[6], integrity_verified=False)]),
    ):
        client.api.recall_pages.return_value = [first, invalid]
        with pytest.raises(RuntimeError):
            client.search("test", "alice", top_k="adaptive")


def test_same_speaker_different_perspectives(sdk):
    client = create_client("basira")
    for role in ("user", "assistant"):
        client.add([dict(name="Jane", role=role, content="Jane: hello")], role, session_key="s")
        assert client.search("greeting", role, 1) == [f"{role}: Jane: hello"]


def test_invalid_input_never_writes(sdk):
    client = create_client("basira")
    with pytest.raises(ValueError):
        client.add([{"content": "valid"}, {"content": " "}], "alice")
    with pytest.raises(ValueError):
        client.delete(" ")
    for invalid in [True, 0, 321, "auto"]:
        with pytest.raises(ValueError):
            client.search("test", "alice", invalid)
    assert not client.api.mock_calls


def test_bad_creation_receipt_is_not_registered(sdk):
    client = create_client("basira")
    client.api.create_entity.side_effect = lambda kind, name: dict(
        name=name, entity_type=kind, entity_id="external", memory_space_id="wrong"
    )
    with pytest.raises(RuntimeError):
        client.add([{"content": "sample"}], "alice")
    client.delete("alice")
    client.api.events_batch.assert_not_called()
    client.api.delete_entity.assert_not_called()


@pytest.mark.parametrize("receipt, job", [
    ({"entity_id": "wrong"}, {}), ({"job_id": None}, {"job_id": None}),
    ({"accepted_count": 0}, {"accepted_count": 0, "completed_count": 0}),
    ({"accepted_count": None}, {"accepted_count": None, "completed_count": None}),
    ({"accepted_count": True}, {}), ({}, {"accepted_count": 2}),
    ({}, {"entity_id": "wrong"}), ({}, {"job_id": "wrong"}),
    ({}, {"status": "failed"}), ({}, {"completed_count": 0}),
])
def test_unconfirmed_ingest_is_an_error(sdk, receipt, job):
    client = create_client("basira")
    eid = client.entity_id("alice", create=True)
    expected = dict(entity_id=eid, job_id="job", accepted_count=1)
    client.api.events_batch.side_effect = None
    client.api.events_batch.return_value = [dict(expected, **receipt)]
    client.api.wait_jobs.side_effect = None
    client.api.wait_jobs.return_value = [{**expected, "status": "completed", "completed_count": 1, **job}]
    with pytest.raises(RuntimeError):
        client.add([{"content": "sample"}], "alice")


@pytest.mark.parametrize("changes", [
    {"entity_id": "other"}, {"memory_space_id": "other"}, {"flashback": True},
    {"count": 0}, {"evidence": [{"integrity_verified": False, "excerpt": "x"}]},
    {"evidence": [{"integrity_verified": True, "excerpt": "  "}]},
    {"evidence": [{"integrity_verified": True, "excerpt": 1}]},
])
def test_recall_rejects_wrong_scope_or_unverified_data(sdk, changes):
    client = create_client("basira")
    eid = client.entity_id("alice", create=True)
    client.api.recall.side_effect = None
    client.api.recall.return_value = {
        "entity_id": eid, "memory_space_id": "space", "flashback": False,
        "count": 1, "evidence": [{"integrity_verified": True, "excerpt": "x"}], **changes,
    }
    with pytest.raises(RuntimeError):
        client.search("test", "alice", 1)


def test_failed_cleanup_keeps_mapping_for_retry(sdk):
    client = create_client("basira")
    eid = client.entity_id("alice", create=True)
    client.api.delete_entity.side_effect = None
    client.api.delete_entity.return_value = dict(status="deleted", entity_id=eid)
    with pytest.raises(RuntimeError):
        client.delete("alice")
    retry = create_client("basira")
    retry.delete("alice")
    retry.api.delete_entity.assert_called_once_with(eid)
    assert not sdk


@pytest.mark.parametrize("top_k", [5, "adaptive"])
@pytest.mark.parametrize("behavior", ["normal", "keep_stale", "omit_assertions"])
def test_two_user_smoke_and_retired_value_control(sdk, monkeypatch, behavior, top_k):
    from basira_smoke import run

    sleep = Mock()
    monkeypatch.setattr("basira_smoke.time.sleep", sleep)

    class Denied(Exception):
        status = 403

    monkeypatch.setattr(sys.modules["basira_client"], "BasiraError", Denied, raising=False)
    client = create_client("basira")
    read = client.api.recall.side_effect

    def recall(query, *, entity_id, **options):
        assert options == ({"depth": "adaptive"} if top_k == "adaptive" else {"limit": top_k})
        if entity_id not in sdk:
            raise Denied()
        return read(query, entity_id=entity_id, **options)

    def recall_pages(query, *, entity_id, depth):
        assert depth == top_k == "adaptive"
        yield dict(read(query, entity_id=entity_id), depth_mode=depth, has_more=False)

    def write(claim, *, entity_id):
        revision = 2 if claim.get("declared_revision") else 1
        key = claim["candidate_id"] if behavior == "keep_stale" else claim["claim_key"]
        if behavior != "omit_assertions":
            sdk[entity_id][key] = claim
        return dict(status="completed", entity_id=entity_id, memory_space_id="space",
                    revision=revision, claim_key=claim["claim_key"], candidate_id=claim["candidate_id"])

    client.api.recall.side_effect = recall
    client.api.recall_pages.side_effect = recall_pages
    client.api.write_assertion.side_effect = write
    if behavior == "omit_assertions":
        with pytest.raises(RuntimeError, match="Missing expected values.*AMBER17.*JADE42.*A_recall_status"):
            run(client, top_k=top_k)
        assert client.api.write_assertion.call_count == 3
    elif behavior == "keep_stale":
        with pytest.raises(RuntimeError, match="stale value"):
            run(client, top_k=top_k)
    else:
        delay = 15 if top_k == "adaptive" else 0
        report = run(client, top_k=top_k, settle_seconds=delay)
        assert report["settle_seconds"] == delay
        assert [c.args for c in sleep.call_args_list] == ([(15,), (15,)] if delay else [])
        assert report["after_update"] == {"A": "JADE42", "B": "COBALT86"}
        assert report["after_delete_A"]["A_recall_status"] == 403
        assert report["after_delete_A"]["B"] == "COBALT86"
    assert client.api.delete_entity.call_count == 2
    assert not sdk

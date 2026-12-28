"""Exercise the User Memory runners offline, without reader or judge calls."""

from datetime import datetime, timezone
from unittest.mock import Mock

import pandas as pd
import pytest

import cleanup_eval_memory
import client_factory
from beam import beam_ingestion
from halumem import hm_ingestion
from locomo import locomo_ingestion, locomo_search
from longmemeval import lme_search, lme_streaming
from personamem_v2 import pm_ingestion


def test_lme_resumes_per_session_without_indexing_gold_annotations(tmp_path):
    row = {
        "haystack_sessions": [
            [{"role": "user", "content": "Already indexed."}],
            [{"role": "assistant", "content": "It is blue.", "has_answer": True}],
        ],
        "haystack_dates": ["2023/05/20 (Sat) 02:21", "2023/05/21 (Sun) 02:22"],
        "haystack_session_ids": ["other", "gold"],
        "answer_session_ids": ["gold"],
    }
    client = Mock(spec=["add"])
    add = client.add  # AddCallTimer wraps the method on the instance.
    added = {"0_0"}
    lme_streaming.add_conversation(
        pd.DataFrame([row]), 0, "cortex", "v1", client, "per-session",
        added_parts_path=tmp_path / "added", added_parts=added,
    )
    assert added == {"0_0", "0_1"}
    add.assert_called_once_with(
        [{"role": "assistant", "content": "It is blue."}], "lme_exper_user_v1_0",
        session_id="lme_exper_user_v1_0_lme_exper_session_1",
        timestamp="2023-05-21T02:22:00+00:00",
    )


@pytest.mark.parametrize("status", ["success", "success_empty", "failed"])
def test_lme_retrieval_never_supplies_a_direct_answer(monkeypatch, tmp_path, status):
    monkeypatch.chdir(tmp_path)
    client = Mock(spec=["search"])
    monkeypatch.setattr(client_factory, "create_client", lambda _: client)
    if status == "failed":
        client.search.side_effect = RuntimeError("bad context pack")
    else:
        client.search.return_value = ["blue"] if status == "success" else []
    row = {
        "question": "What colour?", "question_type": "single-session",
        "question_date": "2023-05-22", "answer": "gold label",
        "answer_session_ids": [], "haystack_session_ids": [], "haystack_sessions": [],
    }
    results, blocked = lme_search.process_user(pd.DataFrame([row]), 0, "cortex", "v1", top_k=3)
    user = "lme_exper_user_v1_0"
    client.search.assert_called_once_with("What colour?", user, 3)
    record = results[user][0]
    assert record["status"] == status
    assert bool(blocked) == (status == "failed")
    assert "reflect_answer" not in record
    assert "gold label" not in record["search_context"]
    assert ("blue" in record["search_context"]) == (status == "success")


def test_other_runners_forward_session_and_only_available_time():
    client = Mock(spec=["add"])
    messages = [{"role": "user", "content": "I like pears."}]
    date = datetime(2024, 1, 2, tzinfo=timezone.utc)
    beam_ingestion.ingest_session(client, messages, "cortex", "u", "s1", date)
    client.add.assert_called_once_with(messages, "u", session_id="s1", timestamp=date.isoformat())
    hm_ingestion.ingest_session(messages, date, "u", "s2", "cortex", client)
    client.add.assert_called_with(messages, "u", session_id="s2", timestamp=date.isoformat())
    pm_ingestion.ingest_session(messages, "u", "s3", "cortex", client)
    client.add.assert_called_with(messages, "u", session_id="s3")


def test_locomo_uses_one_store_for_ingest_search_and_cleanup(monkeypatch, tmp_path):
    metadata = {
        "speaker_a": "Ana", "speaker_b": "Bo", "conv_idx": 0,
        "speaker_a_user_id": "locomo_exp_user_0_speaker_a_v1",
        "speaker_b_user_id": "locomo_exp_user_0_speaker_b_v1",
        "session_date": "1:56 pm on 8 May, 2023", "session_key": "session_3",
    }
    session = [
        {"speaker": "Ana", "text": "This is mine."},
        {"speaker": "Bo", "text": "And mine.", "blip_caption": "a red kite"},
    ]
    client = Mock(spec=["add", "search", "delete"])
    user = metadata["speaker_a_user_id"]
    locomo_ingestion.ingest_session(client, session, "cortex", metadata)
    client.add.assert_called_once_with([
        {"role": "user", "name": "Ana", "content": "Ana: This is mine."},
        {"role": "assistant", "name": "Bo", "content": "Bo: And mine. [image: a red kite]"},
    ], user, session_id="session_3", timestamp="2023-05-08T13:56:00+00:00")
    client.search.return_value = ["Bo: a red kite"]
    context, _, direct, raw = locomo_search.search_query(client, "What?", metadata, "cortex", top_k=4)
    client.search.assert_called_once_with("What?", user, 4)
    assert direct is None and raw == "Bo: a red kite" and raw in context
    fixture = tmp_path / "locomo.json"
    fixture.write_text("[{}]", encoding="utf-8")
    monkeypatch.setattr(cleanup_eval_memory, "LOCOMO_JSON", fixture)
    cleanup_eval_memory.cleanup_locomo(client, "cortex", "v1", dry_run=True)
    client.delete.assert_not_called()
    cleanup_eval_memory.cleanup_locomo(client, "cortex", "v1", dry_run=False)
    client.delete.assert_called_once_with(user)

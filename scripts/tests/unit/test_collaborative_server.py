"""Check provider evidence without a model, a database or a MemOS installation."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from collaborative_memory import sample_server as server


@pytest.fixture
def endpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    usage = SimpleNamespace(CHAT="chat", EMBEDDING="embedding", record_usage=Mock())
    monkeypatch.setitem(sys.modules, "memos.llms.usage", usage)
    client = server.Endpoint(server.MODEL, "http://localhost/v1", "secret")
    body = dict(model=server.MODEL, usage={"prompt_tokens": 16, "completion_tokens": 2},
                choices=[{"message": {"content": "answer"}}])
    client.client.post = Mock(return_value=Mock(status_code=200, json=lambda: body))
    try:
        yield client, body, usage.record_usage
    finally:
        client.client.close()


def test_uses_provider_receipt_without_logging_contents(endpoint, tmp_path):
    client, body, record = endpoint
    assert client.generate([{"role": "user", "content": "question"}]) == "answer"
    record.assert_called_once_with("chat", server.MODEL, body["usage"])
    log = (tmp_path / "providers.jsonl").read_text()
    assert server.MODEL in log and "16" in log
    assert all(t not in log for t in ("secret", "question", "answer"))


@pytest.mark.parametrize("change", [{"model": "other"}, {"usage": {}}])
def test_rejects_unverified_provider(endpoint, change):
    client, body, record = endpoint
    body.update(change)
    with pytest.raises(ValueError):
        client.generate([])
    record.assert_not_called()


def test_embedding_batch_validation(endpoint):
    client, body, _ = endpoint
    body["data"] = [{"index": 0, "embedding": [1.0] * server.DIM}]
    assert client.embed(["text"]) == [[1.0] * server.DIM]
    with pytest.raises(ValueError):
        client.embed(["x", "y"])
    body["data"][0]["embedding"][0] = float("nan")
    with pytest.raises(ValueError):
        client.embed(["x"])


def test_rejects_remote_plaintext():
    with pytest.raises(ValueError):
        server.Endpoint(server.MODEL, "http://example.org/v1")

"""Offline checks for the CL sample, using scripts/clbench/requirements.txt."""

import json
import sqlite3
from types import SimpleNamespace

import cl_sample as sample
import httpx
import pytest
from openai import OpenAI
from src.tasks.database_exploration.task import DatabaseAction


class Memory:
    space_id = "offline"

    def __init__(self):
        self.searches = []
        self.messages = []

    def search(self, text):
        self.searches.append(text)
        return self.messages[0]["content"] if self.messages else ""

    def add(self, session_id, messages):
        assert session_id == "offline-q1"
        self.messages = messages


def test_one_official_question(tmp_path, monkeypatch):
    db = tmp_path / "products.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE sample (value INTEGER)")
    conn.execute("INSERT INTO sample VALUES (17)")
    conn.commit()
    conn.close()
    digest = sample.sha(db)
    monkeypatch.setitem(sample.DB, "products.db", digest)
    memory = Memory()
    requests = []

    def respond(request):
        body = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert body["model"] == sample.MODEL and body["enable_thinking"] is False
        assert "Question 1/40" in body["messages"][-1]["content"]
        requests.append(body)
        if len(requests) == 1:
            action = {"action": "QUERY", "content": "SELECT value FROM sample"}
        else:
            assert len(requests) == 2
            assert "17" in body["messages"][-2]["content"]
            action = {"action": "ANSWER", "content": "17"}
        return httpx.Response(
            200,
            json={
                "id": "offline",
                "model": sample.MODEL,
                "object": "chat.completion",
                "created": 1,
                "choices": [
                    {
                        "message": {"role": "assistant", "content": json.dumps(action)},
                        "index": 0,
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 6,
                    "total_tokens": 16,
                },
            },
        )

    with OpenAI(
        base_url="https://offline.invalid/v1",
        api_key="offline",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        max_retries=0,
    ) as client:
        result = sample.run_sample(db, tmp_path, client, memory)
    assert sample.sha(db) == digest
    assert len(memory.searches) == 2 and memory.searches[0] == memory.searches[1]
    assert result["requests"] == 2 and result["tokens"] == 32 and result["queries"] == 1
    assert result["qid"] == "1" and result["recalled_chars"] > 0
    assert result["correct"] is False and result["reward"] == 0
    assert [m["role"] for m in memory.messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]
    assert memory.messages[1]["tool_calls"][0]["function"]["name"] == "query_database"
    assert memory.messages[3]["tool_calls"][0]["function"]["name"] == "submit_answer"
    assert json.loads((tmp_path / "cl_result.json").read_text()) == result


@pytest.mark.parametrize("model, usage", [("other", None), (sample.MODEL, None)])
def test_invalid_receipts_rejected(tmp_path, model, usage):
    response = SimpleNamespace(model=model, usage=usage)
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: response))
    )
    with pytest.raises(ValueError):
        sample.QwenChat(client, tmp_path).respond_structured(
            messages=[{"role": "user", "content": "prompt"}],
            response_schema=DatabaseAction,
        )


def test_reject_wrong_snapshot(tmp_path):
    db = tmp_path / "products.db"
    db.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="SHA-256"):
        sample.run_sample(db, tmp_path, None, None)

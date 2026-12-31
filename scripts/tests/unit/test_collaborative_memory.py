"""Offline checks of the sample clients' project-only read/write boundary."""

from unittest.mock import Mock

import pytest

from collaborative_memory import project_memory as pm


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMOS_PRODUCT_URL", "http://127.0.0.1:1/product")
    monkeypatch.setattr(pm.time, "sleep", lambda _: None)
    reply = Mock()
    post = Mock(return_value=reply)
    monkeypatch.setattr(pm.requests.Session, "post", post)
    monkeypatch.setattr(pm.requests.Session, "get", Mock(return_value=reply))
    data = {key: [] for key in pm.GROUPS}
    results = {"create_space": {"space_id": "isolated"}, "search": {"project_mem": data}}
    reply.json.side_effect = lambda: {"code": 200, "data": results["create_space"]}
    mem = pm.ProjectMemory("sample", tmp_path)
    state = {"episode_id": "episode", "stage": 5, "stage_name": "DONE"}
    view = {"open_episode_messages": 0, "metrics": {
        "completed_at": "today", "episodes": [dict(state, space_id=mem.space_id)],
        "usage": {"models": [{"kind": "chat", "model": pm.MODEL}]},
    }}
    flush = {"pending_episode_ids": [], "staged_remaining": 0, "space_id": mem.space_id,
             "formation": {"ran": False, "reason": "NO_STAGED"}}
    results.update({
        "flush_project_memory": flush,
        "eval_status": [{"status": "completed", "episodes": [state]}],
        "status": [{"status": "completed", "memory_views": {"project": view}}],
        "add": [{"success": True}],
    })
    def response(url, **kwargs):
        route = url.split("?")[0].split("/")[-1]
        body = results[route]
        if isinstance(body, list):
            body = [dict(body[0], task_id=mem.tasks["session"])]
        reply.json.side_effect = lambda: {"code": 200, "data": body}
        return reply

    post.side_effect = mem.http.get.side_effect = response
    return mem, data, state, view, flush


def test_project_only_round_trip(sample):
    mem, data, _, _, _ = sample
    assert mem.search("q") == ""
    mem.add("session", [{"role": "user", "content": "private prompt"}])
    add = mem.http.post.call_args_list[2].kwargs["json"]
    assert add["allow_memory_view"] == ["project"] and add["space_ids"] == ["isolated"]
    data["messages"].append({"message_id": add["messages"][0]["message_id"], "content": "x"})
    assert mem.search("q") == "messages: x"
    assert mem.http.post.call_args.kwargs["json"]["include_memory_view"] == ["project"]
    assert "private prompt" not in mem.log.read_text()
    with pytest.raises(ValueError):
        mem.add("session", [{"role": "user", "content": "duplicate"}])


@pytest.mark.parametrize("failure", ["stage", "receipt", "open", "formation", "model", "space"])
def test_refuses_incomplete_or_unrelated_results(sample, failure):
    mem, data, state, view, flush = sample
    mem.add("session", [{"role": "user", "content": "x"}])
    if failure == "stage":
        state["stage"] = 4
    if failure == "receipt":
        view["metrics"]["episodes"][0]["space_id"] = "foreign"
    if failure == "open":
        view["open_episode_messages"] = 1
    if failure == "formation":
        flush["staged_remaining"] = 1
    if failure == "model":
        view["metrics"]["usage"]["models"][0]["model"] = "wrong"
    if failure == "space":
        data["topics"].append({"space_id": "foreign", "content": "bad"})
    with pytest.raises(RuntimeError):
        mem.search("q")

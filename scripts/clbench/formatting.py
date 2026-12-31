"""Encode CL-Bench actions and observations for the native project memory service."""

import json


def as_tools(messages):
    """Keep question as the only human message. Pair every environment output with an action."""
    assert len(messages) >= 3 and len(messages) % 2 == 1
    assert messages[0]["role"] == "user" and messages[0]["content"]
    result = [dict(messages[0])]
    for i in range(1, len(messages), 2):
        action = messages[i]
        feedback = messages[i + 1]
        assert action["role"] == "assistant" and feedback["role"] == "user"
        op, sep, value = action["content"].partition(": ")
        assert sep and op in ("QUERY", "ANSWER")
        assert op == "QUERY" or i == len(messages) - 2
        name, key = (
            ("query_database", "sql") if op == "QUERY" else ("submit_answer", "answer")
        )
        call_id = "call_" + str((i + 1) // 2)
        args = json.dumps({key: value}, ensure_ascii=False, separators=(",", ":"))
        invocation = dict(
            id=call_id, type="function", function=dict(name=name, arguments=args)
        )
        # extract/common.py::_input_rows includes the tool names and message content.
        # Preserve the original action text so SQL and submitted answers remain visible.
        result.append(dict(action, tool_calls=[invocation]))
        result.append(dict(feedback, role="tool", tool_call_id=call_id))
    validate(result)
    return result


def validate(messages):
    assert len(messages) >= 3 and len(messages) % 2 == 1
    assert messages[0]["role"] == "user" and "tool_calls" not in messages[0]
    ids = set()
    for i in range(1, len(messages), 2):
        a, r = messages[i : i + 2]
        assert a["role"] == "assistant" and r["role"] == "tool"
        (item,) = a["tool_calls"]
        assert (
            item["type"] == "function"
            and item["id"] == r["tool_call_id"]
            and item["id"] not in ids
        )
        ids.add(item["id"])
        f = item["function"]
        assert f["name"] in ("query_database", "submit_answer")
        args = json.loads(f["arguments"])
        assert list(args) == ["answer" if f["name"] == "submit_answer" else "sql"]
        assert f["name"] == "query_database" or i == len(messages) - 2
        assert a["content"] == (
            "QUERY: " if f["name"] == "query_database" else "ANSWER: "
        ) + next(iter(args.values()))
        assert r["content"]
    return len(ids)

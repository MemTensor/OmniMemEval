"""Standard encoding except for actions explicitly rejected by the official DB task."""

from formatting import as_tools as standard, validate as strict
import json


def as_tools(messages):
    rejected = []
    for i in range(1, len(messages), 2):
        op, sep, value = messages[i]["content"].partition(": ")
        if op in ("QUERY", "ANSWER"):
            continue
        assert sep and messages[i + 1]["content"].startswith("Unknown action '")
        raw = (
            messages[i + 1]["content"]
            .split("Unknown action '", 1)[1]
            .split("'. Use QUERY", 1)[0]
        )
        assert raw.strip().upper() == op
        rejected.append((i, raw, value))
    if not rejected:
        return standard(messages)
    cloned = [dict(x) for x in messages]
    for idx, op, value in rejected:
        cloned[idx]["content"] = "QUERY: " + value
    encoded = standard(cloned)
    for idx, op, value in rejected:
        fn = encoded[idx]["tool_calls"][0]["function"]
        fn["name"] = "invalid_action"
        fn["arguments"] = json.dumps(
            dict(action=op, content=value), ensure_ascii=False, separators=(",", ":")
        )
        encoded[idx]["content"] = messages[idx]["content"]
    validate(encoded)
    return encoded


def validate(messages):
    if not any(
        a["tool_calls"][0]["function"]["name"] == "invalid_action"
        for a in messages[1::2]
    ):
        return strict(messages)
    for i in range(1, len(messages), 2):
        a, r = messages[i : i + 2]
        (item,) = a["tool_calls"]
        f = item["function"]
        assert (
            a["role"] == "assistant"
            and r["role"] == "tool"
            and item["id"] == r["tool_call_id"] == "call_" + str((i + 1) // 2)
        )
        assert item["type"] == "function" and r["content"]
        if f["name"] != "invalid_action":
            assert f["name"] == "query_database" or i == len(messages) - 2
            strict([messages[0], a, r])
        else:
            args = json.loads(f["arguments"])
            assert args["action"].upper() not in ("QUERY", "ANSWER")
            assert (
                a["content"] == args["action"].strip().upper() + ": " + args["content"]
            )
            assert r["content"].startswith(
                "Unknown action '" + args["action"] + "'. Use QUERY"
            )
    return (len(messages) - 1) // 2

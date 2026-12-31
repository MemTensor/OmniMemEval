"""Native tool-round safeguard for runaway file operations in a single CLI -p invocation."""

import json
import time


def maybe_close_tools(h, payload, adapt):
    if not h.native:
        return
    rid = (h.question, h.action)
    if getattr(h, "tool_rid", None) != rid:
        h.tool_rid = rid
        h.tool_steps = 0
    h.tool_steps += 1
    if h.tool_steps <= 32:
        return
    line = "Memory tools have reached the limit for this step. Return exactly one QUERY or ANSWER as JSON."
    if adapt:
        payload["tools"] = []
        payload["input"].append(dict(role="user", content=line))
    else:
        payload.pop("tools", None)
        payload.pop("tool_choice", None)
        if payload["messages"][-1]["role"] == "user" and isinstance(
            payload["messages"][-1]["content"], list
        ):
            payload["messages"][-1]["content"].append(dict(type="text", text=line))
        else:
            payload["messages"].append(dict(role="user", content=line))
    with (h.out / "tool-cap.jsonl").open("a") as f:
        print(
            json.dumps(
                dict(
                    ts=time.time(),
                    j=h.question,
                    action=h.action,
                    request=h.tool_steps,
                    adapter=adapt,
                )
            ),
            file=f,
        )

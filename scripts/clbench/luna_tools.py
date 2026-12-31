"""Adapt Claude Code's native memory tools to Luna's supported Responses wire format."""

import json


def flatten(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(flatten(v) for v in value)
    if isinstance(value, dict):
        return value.get("text") or json.dumps(value, ensure_ascii=False)
    return str(value)


def request(payload):
    turns = []
    for item in payload["messages"]:
        role = item["role"]
        if isinstance(item["content"], str):
            turns.append(dict(role=role, content=item["content"]))
            continue
        for block in item["content"]:
            kind = block["type"]
            if kind == "text":
                turns.append(dict(role=role, content=block["text"]))
            elif kind == "tool_use":
                turns.append(
                    dict(
                        type="function_call",
                        call_id=block["id"],
                        name=block["name"],
                        arguments=json.dumps(block["input"]),
                    )
                )
            elif kind == "tool_result":
                turns.append(
                    dict(
                        type="function_call_output",
                        call_id=block["tool_use_id"],
                        output=flatten(block.get("content", "")),
                    )
                )
            elif kind not in ("thinking", "redacted_thinking"):
                raise ValueError("Unsupported content " + kind)
    tools = [
        dict(
            type="function",
            name=t["name"],
            description=t.get("description", ""),
            parameters=t["input_schema"],
            strict=False,
        )
        for t in payload["tools"]
    ]
    return dict(
        model=payload["model"],
        instructions=flatten(payload.get("system", "")),
        input=turns,
        tools=tools,
        reasoning=dict(effort="low"),
        store=False,
        stream=True,
    )


def response(raw):
    chunk = None
    for line in raw.splitlines():
        if line.startswith(b"data: {"):
            d = json.loads(line[6:])
            if d.get("type") == "response.completed":
                chunk = d["response"]
    if not chunk:
        raise ValueError("Missing response.completed")
    blocks = []
    finish = "end_turn"
    for item in chunk["output"]:
        if item["type"] == "function_call":
            blocks.append(
                dict(
                    type="tool_use",
                    id=item["call_id"],
                    name=item["name"],
                    input=json.loads(item["arguments"]),
                )
            )
            finish = "tool_use"
        elif item["type"] == "message":
            for part in item["content"]:
                if part["type"] == "output_text":
                    blocks.append(dict(type="text", text=part["text"]))
    if not blocks:
        raise ValueError("Missing message and tool use")
    u = chunk["usage"]
    cached = (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
    return json.dumps(
        dict(
            id=chunk["id"],
            model=chunk["model"],
            type="message",
            role="assistant",
            content=blocks,
            stop_reason=finish,
            stop_sequence=None,
            usage=dict(
                input_tokens=u["input_tokens"] - cached,
                output_tokens=u["output_tokens"],
                cache_creation_input_tokens=0,
                cache_read_input_tokens=cached,
            ),
        )
    ).encode()

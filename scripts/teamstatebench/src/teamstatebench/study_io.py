"""Run receipts and completion validation from the benchmark study driver."""
from __future__ import annotations

import hashlib
import os
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def turn_evidence(path, timed_out):
    """Guard against exhausted gateway retries returning a fake empty submission."""
    terminal, actions, errors, completions = None, 0, 0, 0
    usage = {"in": None, "cached": None, "out": None}
    with Path(path).open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if not isinstance(ev, dict):
                continue
            kind = ev.get("type")
            if kind == "turn.completed":
                terminal = kind
                completions += 1
                u = ev.get("usage") or {}
                for name, key in (("in", "input_tokens"), ("cached", "cached_input_tokens"),
                                  ("out", "output_tokens")):
                    value = u.get(key)
                    if isinstance(value, int) and value >= 0:
                        usage[name] = value
            elif kind in ("turn.failed", "error"):
                terminal = kind
                errors += 1
            elif kind == "turn.started":
                terminal = kind
            elif kind == "item.completed":
                it = ev.get("item") or {}
                if it.get("type") in ("command_execution", "file_change", "mcp_tool_call") or (
                        it.get("type") == "agent_message" and (it.get("text") or "").strip()):
                    actions += 1
    require(completions <= 1, f"multiple completed turns in {path}")
    active = actions or ((usage["in"] or 0) > 0 and (usage["out"] or 0) > 0)
    valid = terminal == "turn.completed" or (timed_out and actions and not errors)
    require(valid and active, f"missing model completion evidence in {path} "
            f"(terminal={terminal}, actions={actions}, errors={errors}, timeout={timed_out})")
    if usage["in"] == 0 and usage["out"] == 0:
        usage = dict.fromkeys(usage)
    return {"completed": terminal == "turn.completed", "actions": actions,
            "error_events": errors, "usage": usage}


def prompt_record(folder, prompt):
    """Check the user input actually recorded by Codex, including stdin-sized prompts."""
    expected = hashlib.sha256(prompt.encode()).hexdigest()
    base = Path(folder).resolve()
    for path in (base / "home" / "sessions").glob("*/*/*/rollout-*.jsonl"):
        if path.is_symlink() or not path.resolve().is_relative_to(base):
            continue
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if not line.endswith("\n") or '"user"' not in line:
                    continue
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                payload = item.get("payload", {})
                if item.get("type") != "response_item" or payload.get("role") != "user":
                    continue
                if any(hashlib.sha256(part.get("text", "").encode()).hexdigest() == expected
                       for part in payload.get("content", [])):
                    return {"sha256": expected, "observed_cli": True, "bytes": len(prompt.encode())}
    raise ValueError(f"No matching Codex user input recorded in {folder}")


def reviewed_timeout(path, budget):
    """Recheck a separately audited timeout in a study archive.

    Never admit an interruption just because a trace contains tool calls.
    The ordinary runner uses strict turn_evidence and cannot create a review.
    """
    folder = Path(path).parent

    def read(name):
        return json.loads((folder / name).read_bytes())

    review = read("timeout-review.json")
    receipt = read("receipt.json")
    failure = read("failure.json")
    require(review["case"] == list(folder.parts[-4:]) and review["strict_validation"] == "rejected"
            and receipt["audit"] == "timeout_after_recovered_gateway"
            and receipt["review_sha256"] == checksum(folder / "timeout-review.json")
            and review["budget"] == budget and failure["exception"] == "ValueError"
            and budget <= failure["seconds"] < budget + 100
            and review["original_failure_seconds"] == failure["seconds"], "Unverified timeout")
    require(review["after_restart_usage_records"] > 0 and review["post_reconnect_api_replies"] > 0
            and review["task_prompt_sha256"] == read("input-sha.json")["sha256"]
            and review["injection_sha256"] == hashlib.sha256(read("result.json")["inject"].encode()).hexdigest(),
            "No verified post-reconnect usage")
    for name in ("failure.json", "query.json", "turn.jsonl"):
        require(review["original_sha256"][name] == checksum(folder / name), "Changed pre-review evidence")
    events = [json.loads(line) for line in Path(path).read_bytes().splitlines() if line.strip()]
    types = [e["type"] for e in events]
    errors = [i for i, ev in enumerate(events) if ev["type"] == "error"]
    require(types.count("turn.started") == types.count("thread.started") == 1
            and not {"turn.failed", "turn.completed"}.intersection(types) and 0 < len(errors) < 8,
            "Invalid interrupted trace")
    for i in errors:
        msg = events[i]["message"]
        require(msg.startswith("Reconnecting... ") and
                ("stream disconnected" in msg or "502 Bad Gateway" in msg), "Non-recoverable error")

    def actions(trace):
        return [ev["item"] for ev in trace if ev["type"] == "item.completed" and (
            ev["item"]["type"] in {"command_execution", "file_change", "mcp_tool_call"}
            or ev["item"]["type"] == "agent_message" and ev["item"].get("text", "").strip())]

    later = actions(events[errors[-1] + 1:])
    commands = [it for it in later if it["type"] == "command_execution"]
    require(actions(events[:errors[0]]) and len(later) >= 2 and any(it.get("exit_code") == 0 for it in commands),
            "No successful post-reconnect command")
    evidence = dict(completed=False, actions=len(actions(events)), error_events=len(errors),
                    usage={"in": None, "cached": None, "out": None}, audit=receipt["audit"],
                    subsequent_actions=len(later), subsequent_commands=len(commands))
    require(review["evidence"] == evidence, "Review no longer matches trace")
    return evidence

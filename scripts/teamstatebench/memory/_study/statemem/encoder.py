from __future__ import annotations

import json
from typing import Any, Callable, Optional

from .prompts import (ACTION_WATCHING, NO_ACTION_WATCHING, POLICY_ENCODER_PROMPT,
                      TURN_ENCODER_PROMPT)
from .state import StateStore, StateUnit, TriggerCondition

_TRIGGER_KINDS = {"date_passed", "entity_closed", "supersession_announced", "cascade", "manual"}


def _parse_json(response: str, opener: str, closer: str, default: Any) -> Any:
    text = (response or "").strip()
    if "```" in text:
        for part in text.split("```")[1:]:
            cleaned = part.strip()
            if cleaned.startswith("json"):
                cleaned = cleaned[4:].strip()
            if cleaned.startswith(opener):
                try:
                    return json.loads(cleaned)
                except json.JSONDecodeError:
                    continue
    try:
        parsed = json.loads(text)
        if isinstance(parsed, type(default)):
            return parsed
    except json.JSONDecodeError:
        pass
    start, end = text.find(opener), text.rfind(closer) + 1
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError:
            pass
    return default


def _parse_triggers(raw: Any) -> list[TriggerCondition]:
    if not isinstance(raw, list):
        return []
    out = []
    for t in raw:
        if not isinstance(t, dict) or t.get("kind") not in _TRIGGER_KINDS:
            continue
        payload = t.get("payload", {})
        out.append(TriggerCondition(
            kind=t["kind"],
            payload=payload if isinstance(payload, dict) else {},
            description=t.get("description", "") or "",
        ))
    return out


def _render_state(store: StateStore) -> str:
    active = [u for u in store.active_units() if u.source_type != "policy"]
    if not active:
        return "(no conversation state yet)"
    lines = []
    for u in active:
        priority = "HARD" if u.priority == "hard" else "soft"
        type_tag = f"[{u.type}]" if u.type else ""
        scope = f" (scope: {u.scope})" if u.scope else ""
        lines.append(f"  {u.id} [{priority}] {type_tag} {u.content}{scope}")
    return "\n".join(lines)


def _render_turn(messages: list[dict[str, Any]]) -> str:
    lines = []
    for msg in messages:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        for tc in msg.get("tool_calls") or []:
            if isinstance(tc, dict):
                name = tc.get("name", tc.get("function", {}).get("name", "?"))
                args = tc.get("arguments", tc.get("function", {}).get("arguments", "{}"))
                if isinstance(args, dict):
                    args = json.dumps(args)
                args = str(args)
                if len(args) > 300:
                    args = args[:300] + "..."
                lines.append(f"{role}: TOOL_CALL {name}({args})")
        if content:
            text = str(content)
            lines.append(f"{role}: {text[:500]}{'...' if len(text) > 500 else ''}")
    return "\n".join(lines) if lines else "(empty turn)"


class TurnEncoder:
    def __init__(self, llm: Callable[[str], str], task_context: str = "",
                 watch_actions: bool = True, enable_supersession: bool = True) -> None:
        self.llm = llm
        self.task_context = task_context
        self.watch_actions = watch_actions
        self.enable_supersession = enable_supersession

    def update(self, store: StateStore, turn_messages: list[dict[str, Any]],
               turn_number: int, turn_source: Optional[str] = None) -> dict[str, int]:
        prompt = TURN_ENCODER_PROMPT.format(
            current_state=_render_state(store),
            latest_turn=_render_turn(turn_messages),
            turn_number=turn_number,
            task_context=self.task_context,
            action_watching_instructions=ACTION_WATCHING if self.watch_actions else NO_ACTION_WATCHING,
        )
        updates = _parse_json(self.llm(prompt), "{", "}", {"add": [], "supersede": []})
        added = superseded = 0

        for sup in (updates.get("supersede", []) if self.enable_supersession else []):
            unit_id = sup.get("unit_id", "")
            if not (unit_id and store.get(unit_id)):
                continue
            store.supersede(unit_id, sup.get("reason", ""))
            superseded += 1
            repl = sup.get("replacement")
            if repl and repl.get("content"):
                store.add(StateUnit(
                    id="",
                    content=repl["content"],
                    priority=repl.get("priority", "soft"),
                    source_turn=turn_number,
                    source_type=turn_source or repl.get("source_type", "user"),
                    type=repl.get("type", ""),
                    scope=repl.get("scope"),
                    depends_on=[unit_id],
                    coupled_with=repl.get("coupled_with", []) or [],
                    derived_from=repl.get("derived_from", []) or [],
                    triggers=_parse_triggers(repl.get("triggers", [])),
                ))
                added += 1

        existing = {u.content.lower().strip() for u in store.active_units()}
        for item in updates.get("add", []):
            if not item.get("content"):
                continue
            content = item["content"].strip()
            if content.lower() in existing:
                continue
            priority = item.get("priority", "soft")
            store.add(StateUnit(
                id="",
                content=content,
                priority=priority if priority in ("hard", "soft") else "soft",
                source_turn=turn_number,
                source_type=turn_source or item.get("source_type", "user"),
                type=item.get("type", ""),
                scope=item.get("scope"),
                coupled_with=item.get("coupled_with", []) or [],
                derived_from=item.get("derived_from", []) or [],
                triggers=_parse_triggers(item.get("triggers", [])),
            ))
            existing.add(content.lower())
            added += 1
        return {"added": added, "superseded": superseded}


class PolicyEncoder:
    def __init__(self, llm: Callable[[str], str], task_context: str = "") -> None:
        self.llm = llm
        self.task_context = task_context

    def encode(self, policy_text: str) -> list[StateUnit]:
        prompt = POLICY_ENCODER_PROMPT.format(policy=policy_text, task_context=self.task_context)
        units = []
        for item in _parse_json(self.llm(prompt), "[", "]", []):
            priority = item.get("priority", "soft")
            if priority not in ("hard", "soft"):
                priority = "hard" if "must" in item.get("content", "").lower() else "soft"
            units.append(StateUnit(
                id="",
                content=item.get("content", ""),
                priority=priority,
                source_turn=0,
                source_type="policy",
                type=item.get("type", ""),
                scope=item.get("scope", "global"),
            ))
        return units

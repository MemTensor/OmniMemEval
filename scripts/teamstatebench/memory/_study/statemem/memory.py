from __future__ import annotations

import dataclasses
import re
import sys
from typing import Callable, Optional

from .encoder import PolicyEncoder, TurnEncoder
from .prompts import ANSWER_SYSTEM_PROMPT, RECOMPUTE_GUIDANCE, TASK_CONTEXT
from .rechecker import Rechecker
from .state import StateStore

_ASSISTANT = ("agent", "assistant", "bot")


def flatten(system: str, user: str) -> str:
    return f"[system]\n{system}\n\n[user]\n{user}"


class StateMem:
    """State-first memory: one encoder call per turn, one answer call per question.

    ``llm`` is any ``prompt -> str`` callable. ``answer_llm`` defaults to ``llm``.
    The three ``enable_*`` flags are the paper's ablation switches.
    """

    def __init__(
        self,
        llm: Callable[[str], str],
        answer_llm: Optional[Callable[[str], str]] = None,
        system_prompt: str = ANSWER_SYSTEM_PROMPT,
        task_context: str = TASK_CONTEXT,
        watch_actions: bool = True,
        enable_supersession: bool = True,
        enable_dependency_propagation: bool = True,
        enable_recompute_guidance: bool = True,
    ) -> None:
        self.llm = llm
        self.answer_llm = answer_llm or llm
        self.system_prompt = system_prompt
        self.task_context = task_context
        self.watch_actions = watch_actions
        self.enable_supersession = enable_supersession
        self.enable_dependency_propagation = enable_dependency_propagation
        self.enable_recompute_guidance = enable_recompute_guidance
        self.reset()

    def reset(self, session_id: str = "default") -> None:
        self.session_id = session_id
        self.store = StateStore(enable_dependency_propagation=self.enable_dependency_propagation)
        self._encoder = TurnEncoder(self.llm, task_context=self.task_context,
                                    watch_actions=self.watch_actions,
                                    enable_supersession=self.enable_supersession)
        self._rechecker = Rechecker(enable_supersession=self.enable_supersession)
        self._turn_idx = 0
        self._pending: list[dict] = []

    def load_policy(self, policy_text: str) -> int:
        units = PolicyEncoder(self.llm, task_context=self.task_context).encode(policy_text)
        for unit in units:
            self.store.add(unit)
        return len(units)

    def ingest(self, content: str, speaker: str = "user", date: Optional[str] = None) -> None:
        """Buffer one utterance. A user message is encoded together with the
        assistant reply that follows it; any other named speaker is encoded as
        its own turn. Call ``flush()`` to encode whatever is buffered."""
        if not speaker:
            return
        s = str(speaker).lower()
        if s == "user" or s == "system" or s in _ASSISTANT:
            is_assistant = s in _ASSISTANT
            self._pending.append({"role": "assistant" if is_assistant else "user",
                                  "content": content, "source": speaker, "date": date})
            if is_assistant:
                self.flush()
        else:
            self.flush()
            self._pending.append({"role": speaker, "content": content,
                                  "source": speaker, "date": date})
            self.flush()

    def flush(self) -> None:
        if not self._pending:
            return
        messages = self._pending
        text = "\n".join(m["content"] for m in messages)
        sources = {m["source"] for m in messages if m.get("source")}
        turn_source = next(iter(sources)) if len(sources) == 1 else None
        try:
            self._encoder.update(self.store, messages, self._turn_idx, turn_source=turn_source)
            self._rechecker.step(self.store, self._turn_idx, text)
            date = next((m["date"] for m in messages if m.get("date")), None)
            if date:
                for u in self.store.all_units():
                    if u.source_turn == self._turn_idx and "date" not in u.metadata:
                        u.metadata["date"] = date
        except Exception as e:
            print(f"[statemem] turn {self._turn_idx} encoder error: {e}", file=sys.stderr)
        self._turn_idx += 1
        self._pending = []

    def respond(self, question: str, today: Optional[str] = None) -> str:
        self.flush()
        answer = self._answer(self.store.render(), question, today)
        if not (answer and answer.strip()):
            answer = self._answer(self._top_units(question), question, today)
        return answer

    def _answer(self, state_block: str, question: str, today: Optional[str]) -> str:
        dated = any(u.metadata.get("date") for u in self.store.active_units())
        date_note = ("(Each state item is annotated with the session date it "
                     "was stated on.)\n") if dated else ""
        system = (
            f"{self.system_prompt}\n\n"
            "## Tracked state from this conversation:\n"
            f"{date_note}"
            f"{state_block if state_block else '(no state)'}\n\n"
            f"{RECOMPUTE_GUIDANCE if self.enable_recompute_guidance else ''}"
        )
        prompt = flatten(system, question)
        if today:
            prompt += f"\n(Today's date: {today}.)"
        return self.answer_llm(prompt)

    def _top_units(self, question: str, k: int = 30) -> str:
        def toks(s: str) -> set:
            return set(re.findall(r"[a-z0-9]{3,}", s.lower()))

        q = toks(question)
        units = [u for u in self.store.active_units() if u.source_type != "policy"]
        units.sort(key=lambda u: len(q & toks(u.content)) + (0.5 if u.priority == "hard" else 0.0),
                   reverse=True)
        lines = []
        for u in units[:k]:
            tag = "HARD" if u.priority == "hard" else "soft"
            lines.append(f"- [{tag}]{f' [{u.type}]' if u.type else ''} {u.content}")
        return "\n".join(lines)

    def snapshot(self) -> dict:
        units = self.store.all_units()
        out: dict = {"session_id": self.session_id, "turns": self._turn_idx}
        for status in ("active", "needs_recheck", "superseded", "expired"):
            out[status] = [dataclasses.asdict(u) for u in units if u.status == status]
        return out

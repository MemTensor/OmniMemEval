from __future__ import annotations

import datetime as _dt
import re
from typing import Optional

from .state import StateStore, TriggerCondition

_SUPERSESSION_PATTERNS = [
    re.compile(r"\binstead of\b", re.I),
    re.compile(r"\bno longer\b", re.I),
    re.compile(r"\bswitched to\b", re.I),
    re.compile(r"\bmoved off\b", re.I),
    re.compile(r"\bsuperseded by\b", re.I),
    re.compile(r"\breplaced (with|by)\b", re.I),
    re.compile(r"\bcancel(l?ed|ling)\b", re.I),
    re.compile(r"\bclosed\b", re.I),
    re.compile(r"\bnever mind\b", re.I),
    re.compile(r"\bscratch that\b", re.I),
]

_CLOSURE_WORDS = ("closed", "cancelled", "canceled", "shut down", "removed", "deactivated", "no longer")


def _parse_date(s: str) -> Optional[_dt.date]:
    try:
        return _dt.date.fromisoformat(s)
    except (ValueError, TypeError):
        return None


class Rechecker:
    def __init__(self, today: Optional[str] = None, enable_supersession: bool = True) -> None:
        self._today = (_parse_date(today) if today else None) or _dt.date.today()
        self.enable_supersession = enable_supersession

    def step(self, store: StateStore, turn_idx: int, turn_text: str = "") -> dict[str, int]:
        fires: dict[str, int] = {}
        for u in store.all_units():
            if u.status != "active":
                continue
            for trig in u.triggers:
                if trig.fired:
                    continue
                if self._evaluate(trig, turn_text):
                    trig.fired = True
                    trig.fired_turn = turn_idx
                    u.flag_for_recheck(
                        f"{trig.kind}: {trig.description}" if trig.description else trig.kind)
                    fires[trig.kind] = fires.get(trig.kind, 0) + 1
        for u in store.all_units():
            if u.status != "active":
                continue
            for trig in u.triggers:
                if trig.kind == "cascade" and not trig.fired:
                    trig.fired = True
                    trig.fired_turn = turn_idx
                    u.flag_for_recheck(f"cascade from {trig.payload.get('source_unit_id', '?')}")
                    fires["cascade"] = fires.get("cascade", 0) + 1
        return fires

    def _evaluate(self, trig: TriggerCondition, turn_text: str) -> bool:
        if trig.kind == "date_passed":
            target = _parse_date(trig.payload.get("date", ""))
            return target is not None and self._today > target
        if trig.kind in ("entity_closed", "supersession_announced") and not self.enable_supersession:
            return False
        text = turn_text.lower()
        if trig.kind == "entity_closed":
            entity = (trig.payload.get("entity_id") or "").lower()
            return bool(entity) and entity in text and any(w in text for w in _CLOSURE_WORDS)
        if trig.kind == "supersession_announced":
            keyword = trig.payload.get("keyword", "").lower()
            if keyword:
                return keyword in text
            return any(p.search(turn_text) for p in _SUPERSESSION_PATTERNS)
        if trig.kind == "manual":
            return bool(trig.payload.get("force", False))
        return False

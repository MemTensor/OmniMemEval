from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional


@dataclass
class TriggerCondition:
    kind: Literal["date_passed", "entity_closed", "cascade", "supersession_announced", "manual"]
    payload: dict = field(default_factory=dict)
    description: str = ""
    fired: bool = False
    fired_turn: Optional[int] = None


@dataclass
class StateUnit:
    id: str
    content: str
    priority: Literal["hard", "soft"]
    status: Literal["active", "superseded", "expired", "needs_recheck"] = "active"
    source_turn: int = 0
    source_type: str = "policy"
    type: str = ""
    scope: Optional[str] = None
    depends_on: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    coupled_with: list[str] = field(default_factory=list)
    derived_from: list[str] = field(default_factory=list)
    triggers: list[TriggerCondition] = field(default_factory=list)

    def is_active(self) -> bool:
        return self.status == "active"

    def supersede(self, reason: str = "") -> None:
        self.status = "superseded"
        if reason:
            self.metadata["superseded_reason"] = reason

    def expire(self, reason: str = "") -> None:
        self.status = "expired"
        if reason:
            self.metadata["expired_reason"] = reason

    def flag_for_recheck(self, reason: str = "") -> None:
        if self.status == "active":
            self.status = "needs_recheck"
        if reason:
            self.metadata.setdefault("recheck_reasons", []).append(reason)


class StateStore:
    def __init__(self, enable_dependency_propagation: bool = True) -> None:
        self._units: dict[str, StateUnit] = {}
        self._counter: int = 0
        self.enable_dependency_propagation = enable_dependency_propagation

    def add(self, unit: StateUnit) -> str:
        if not unit.id:
            self._counter += 1
            unit.id = f"u_{self._counter:04d}"
        self._units[unit.id] = unit
        for old_id in unit.depends_on:
            old = self.get(old_id)
            if old is not None and old.status == "superseded" and old_id != unit.id:
                self._redirect_derivations(old_id, unit.id)
        return unit.id

    def get(self, unit_id: str) -> Optional[StateUnit]:
        return self._units.get(unit_id)

    def all_units(self) -> list[StateUnit]:
        return list(self._units.values())

    def active_units(self) -> list[StateUnit]:
        return [u for u in self._units.values() if u.is_active()]

    def needs_recheck_units(self) -> list[StateUnit]:
        return [u for u in self._units.values() if u.status == "needs_recheck"]

    def supersede(self, unit_id: str, reason: str = "") -> None:
        unit = self._units.get(unit_id)
        if unit:
            unit.supersede(reason)
            self._propagate(unit_id, via="supersession_announced")

    def expire(self, unit_id: str, reason: str = "") -> None:
        unit = self._units.get(unit_id)
        if unit:
            unit.expire(reason)
            self._propagate(unit_id, via="cascade")

    def _propagate(self, source_id: str, via: str) -> None:
        if not self.enable_dependency_propagation:
            return
        seen = {source_id}
        frontier = [source_id]
        level = 0
        while frontier:
            nxt: list[str] = []
            for parent in frontier:
                for u in self._units.values():
                    if u.id in seen:
                        continue
                    if level == 0:
                        hit = parent in u.coupled_with or parent in u.derived_from
                    else:
                        hit = parent in u.derived_from
                    if hit:
                        u.triggers.append(TriggerCondition(
                            kind="cascade",
                            payload={"source_unit_id": parent, "via": via},
                            description=f"upstream unit {parent} changed status",
                        ))
                        seen.add(u.id)
                        nxt.append(u.id)
            frontier = nxt
            level += 1

    def _redirect_derivations(self, old_id: str, new_id: str) -> None:
        for u in self._units.values():
            if u.id in (old_id, new_id):
                continue
            if old_id in u.derived_from:
                u.derived_from = [new_id if x == old_id else x for x in u.derived_from]

    @staticmethod
    def _line(u: StateUnit) -> str:
        prefix = f"[{u.type}]" if u.type else ""
        line = f"- {prefix} {u.content}"
        date = (u.metadata or {}).get("date")
        if date:
            line = line.replace("- ", f"- [{date}] ", 1)
        return line

    def render(self, include_needs_recheck: bool = True) -> str:
        active = self.active_units()
        hard = [u for u in active if u.priority == "hard"]
        soft = [u for u in active if u.priority == "soft"]
        hard_conv = [u for u in hard if u.source_type != "policy"]
        hard_policy = [u for u in hard if u.source_type == "policy"]
        soft_conv = [u for u in soft if u.source_type != "policy"]
        soft_policy = [u for u in soft if u.source_type == "policy"]

        lines: list[str] = []
        if hard_conv:
            lines.append("## BINDING — THIS CONVERSATION")
            lines.extend(self._line(u) for u in hard_conv)
        if hard_policy:
            lines.append("\n## BINDING — POLICY RULES")
            for u in sorted(hard_policy, key=lambda x: x.type or "general"):
                lines.append(self._line(u))
        if soft_conv or soft_policy:
            lines.append("\n## PREFERENCES (yield if necessary)")
            lines.extend(self._line(u) for u in soft_conv + soft_policy)
        if include_needs_recheck:
            recheck = self.needs_recheck_units()
            if recheck:
                lines.append("\n## ⚠ NEEDS RECHECK — may be stale due to recent events")
                for u in recheck:
                    lines.append(self._line(u))
                    reasons = u.metadata.get("recheck_reasons", [])
                    if reasons:
                        lines.append(f"  ↳ trigger: {reasons[-1]}")
        return "\n".join(lines)

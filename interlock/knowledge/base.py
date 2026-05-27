"""Knowledge base storing and filtering rules."""

from __future__ import annotations

from ..domain import InterlockEvent
from ..equipment import EquipmentSpec
from .rules import Rule


class KnowledgeBase:
    def __init__(self):
        self._rules: list = []

    def add(self, rule: Rule) -> None:
        self._rules.append(rule)

    def all(self) -> list:
        return list(self._rules)

    def applicable(self, event: InterlockEvent, equipment: EquipmentSpec) -> list:
        out = []
        for r in self._rules:
            if r.applies_to_tool and equipment.tool_type != r.applies_to_tool:
                continue
            if r.interlock_codes and event.interlock_code not in r.interlock_codes:
                continue
            out.append(r)
        return out

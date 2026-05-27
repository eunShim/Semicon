"""Rule abstractions for the knowledge base."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional

from ..domain import InterlockEvent
from ..equipment import EquipmentSpec


@dataclass
class Rule:
    rule_id: str
    description: str
    applies_to_tool: Optional[str] = None
    interlock_codes: tuple = ()

    def evaluate(self, event: InterlockEvent, equipment: EquipmentSpec):
        raise NotImplementedError


@dataclass
class CallableRule(Rule):
    rule_func: Optional[Callable] = None

    def evaluate(self, event: InterlockEvent, equipment: EquipmentSpec):
        return self.rule_func(event, equipment) if self.rule_func else (None, "")

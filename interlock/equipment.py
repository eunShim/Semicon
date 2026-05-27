"""Equipment registry — supports runtime registration of new tools."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SensorSpec:
    name: str
    nominal: float
    sigma: float
    hard_min: float
    hard_max: float


@dataclass
class EquipmentSpec:
    equipment_id: str
    tool_type: str
    sensor_specs: dict = field(default_factory=dict)

    def spec_for(self, sensor_name: str) -> Optional[SensorSpec]:
        return self.sensor_specs.get(sensor_name)


class EquipmentRegistry:
    def __init__(self):
        self._equipment: dict = {}

    def register(self, spec: EquipmentSpec) -> None:
        self._equipment[spec.equipment_id] = spec

    def get(self, equipment_id: str) -> Optional[EquipmentSpec]:
        return self._equipment.get(equipment_id)

    def all(self) -> list:
        return list(self._equipment.values())

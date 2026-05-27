"""Equipment similarity matrix — basis for cross-equipment knowledge transfer.

Similarity score in [0, 1] combines:
    - Tool type match (etcher vs etcher = 1.0, etcher vs cvd = 0.5)
    - Shared sensor names (Jaccard)
    - Sensor spec proximity (when names match, how close are nominal values?)
"""

from __future__ import annotations
import math

from ...equipment import EquipmentRegistry, EquipmentSpec


class EquipmentSimilarity:
    def __init__(self, registry: EquipmentRegistry):
        self.registry = registry

    @staticmethod
    def _tool_type_score(a_type: str, b_type: str) -> float:
        return 1.0 if a_type == b_type else 0.3

    @staticmethod
    def _sensor_jaccard(a: EquipmentSpec, b: EquipmentSpec) -> float:
        sa = set(a.sensor_specs)
        sb = set(b.sensor_specs)
        if not sa and not sb:
            return 1.0
        return len(sa & sb) / max(len(sa | sb), 1)

    @staticmethod
    def _sensor_spec_proximity(a: EquipmentSpec, b: EquipmentSpec) -> float:
        common = set(a.sensor_specs) & set(b.sensor_specs)
        if not common:
            return 0.0
        scores = []
        for name in common:
            sa = a.sensor_specs[name]
            sb = b.sensor_specs[name]
            scale = max(abs(sa.nominal), abs(sb.nominal), 1e-6)
            diff = abs(sa.nominal - sb.nominal) / scale
            scores.append(math.exp(-diff))
        return sum(scores) / len(scores)

    def score(self, a: EquipmentSpec, b: EquipmentSpec) -> float:
        if a.equipment_id == b.equipment_id:
            return 1.0
        tt = self._tool_type_score(a.tool_type, b.tool_type)
        jacc = self._sensor_jaccard(a, b)
        prox = self._sensor_spec_proximity(a, b)
        return 0.4 * tt + 0.3 * jacc + 0.3 * prox

    def matrix(self) -> dict:
        eqs = self.registry.all()
        out = {}
        for i, a in enumerate(eqs):
            for b in eqs[i:]:
                s = self.score(a, b)
                out[(a.equipment_id, b.equipment_id)] = round(s, 3)
                out[(b.equipment_id, a.equipment_id)] = round(s, 3)
        return out

    def most_similar(self, target: EquipmentSpec, exclude_self: bool = True, top_k: int = 3) -> list:
        scored = []
        for other in self.registry.all():
            if exclude_self and other.equipment_id == target.equipment_id:
                continue
            scored.append((self.score(target, other), other))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(round(s, 3), o) for s, o in scored[:top_k]]

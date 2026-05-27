"""Meta-learner — orchestrates similarity + transfer + tracks transfer history.

Hook this into the agent so that whenever new equipment is registered, it
auto-bootstraps from similar equipment.
"""

from __future__ import annotations
from dataclasses import dataclass, field

from ...agent import InterlockAgent
from ...equipment import EquipmentSpec
from .similarity import EquipmentSimilarity
from .transfer import TransferAdapter


@dataclass
class TransferRecord:
    target_equipment_id: str
    donors: list
    stat_keys_added: int


class MetaLearner:
    def __init__(self, agent: InterlockAgent):
        self.agent = agent
        self.sim = EquipmentSimilarity(agent.registry)
        self.adapter = TransferAdapter(agent)
        self.transfers: list = []

    def register_with_transfer(self, spec: EquipmentSpec, top_k: int = 1, scale: float = 0.5) -> TransferRecord:
        """Register equipment AND auto-transfer knowledge from similar peers."""
        self.agent.register_equipment(spec)
        result = self.adapter.transfer_for(spec, top_k=top_k, scale=scale)
        record = TransferRecord(
            target_equipment_id=spec.equipment_id,
            donors=result.get("donors", []),
            stat_keys_added=result.get("stat_keys_added", 0),
        )
        self.transfers.append(record)
        return record

    def similarity_matrix(self) -> dict:
        return self.sim.matrix()

    def transfer_history(self) -> list:
        return list(self.transfers)

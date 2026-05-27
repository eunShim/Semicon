"""Cross-equipment knowledge transfer.

When a new piece of equipment is registered with little/no local data, copy
relevant statistics from the most similar existing equipment so the
StatisticalClassifier has a warm start.

Sensor stats are rekeyed: stored as (source_tool_type, code, sensor),
rewritten with the target's tool_type. Sensor names must match exactly for
a transfer (we don't attempt cross-sensor mapping).
"""

from __future__ import annotations
from copy import deepcopy

from ...agent import InterlockAgent
from ...classifiers.statistical import StatisticalClassifier
from ...classifiers.ensemble import EnsembleClassifier
from ...equipment import EquipmentSpec
from .similarity import EquipmentSimilarity


def _find_statistical(classifier) -> StatisticalClassifier:
    members = getattr(classifier, "members", [(classifier, 1.0)])
    for c, _ in members:
        if isinstance(c, StatisticalClassifier):
            return c
    return None


class TransferAdapter:
    """Bootstraps a new equipment's stats from the most-similar known equipment."""

    def __init__(self, agent: InterlockAgent):
        self.agent = agent
        self.sim = EquipmentSimilarity(agent.registry)

    def transfer_for(self, target: EquipmentSpec, top_k: int = 1, scale: float = 0.5) -> dict:
        """Find the K most similar equipment and merge their stats into the
        target's tool_type namespace. `scale` shrinks transferred counts so
        new local observations weigh more.
        """
        stat_clf = _find_statistical(self.agent.classifier)
        if stat_clf is None:
            return {"transferred": False, "reason": "no StatisticalClassifier in ensemble"}

        donors = self.sim.most_similar(target, exclude_self=True, top_k=top_k)
        if not donors:
            return {"transferred": False, "reason": "no other equipment registered"}

        transferred_keys = 0
        target_sensors = set(target.sensor_specs.keys())
        for sim_score, donor in donors:
            donor_sensors = set(donor.sensor_specs.keys())
            shared = target_sensors & donor_sensors
            if not shared:
                continue

            # Walk donor's stats, rewrite keys, merge into target namespace
            for (donor_tool, code, sname), labels in stat_clf.stats.items():
                if donor_tool != donor.tool_type or sname not in shared:
                    continue
                target_key = (target.tool_type, code, sname)
                existing = stat_clf.stats.get(target_key)
                scaled = {
                    label: [
                        v[0],
                        v[1],
                        max(1, int(v[2] * scale * sim_score)),
                    ]
                    for label, v in labels.items()
                }
                if existing is None:
                    stat_clf.stats[target_key] = deepcopy(scaled)
                else:
                    for label in scaled:
                        existing[label] = self._merge(existing[label], scaled[label])
                transferred_keys += 1

        return {
            "transferred": transferred_keys > 0,
            "stat_keys_added": transferred_keys,
            "donors": [(s, d.equipment_id) for s, d in donors],
        }

    @staticmethod
    def _merge(a, b):
        m_a, v_a, n_a = a
        m_b, v_b, n_b = b
        n = n_a + n_b
        if n == 0:
            return [0.0, 1.0, 0]
        delta = m_b - m_a
        mean = m_a + delta * n_b / n
        M2 = v_a * n_a + v_b * n_b + (delta ** 2) * n_a * n_b / n
        return [mean, max(M2 / n, 0.01), n]

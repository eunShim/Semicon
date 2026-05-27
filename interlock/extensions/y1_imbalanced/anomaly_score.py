"""Lightweight anomaly score — handles imbalance without needing genuine labels.

Standard supervised classifiers degrade when minority labels are rare or
unreliable. Anomaly-detection style scoring (cf. Isolation Forest) labels
events as "how unusual" given the normal-mode distribution, no minority
labels required.

This implementation is a simplified univariate version: for each sensor we
compute the absolute z-score and combine across sensors. The 'isolation'
intuition is preserved — extreme outliers in any one dimension score high.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field

from ...domain import InterlockEvent, Verdict


def anomaly_score(event: InterlockEvent, equipment) -> float:
    """Single-event anomaly score in [0, ∞).

    Returns the max absolute z-score across all sensors (worst-dimension
    anomaly). Larger = more unusual. >3.0 typically warrants investigation.
    """
    max_z = 0.0
    for s in event.sensors:
        spec = equipment.spec_for(s.name)
        if spec is None or spec.sigma == 0:
            continue
        z = abs((s.value - spec.nominal) / spec.sigma)
        if z > max_z:
            max_z = z
    return max_z


@dataclass
class IsolationAnomalyScorer:
    """Maintains running quantile-style normal-mode envelope per sensor.

    Trained only on nominal events (no minority labels). Stores robust mean
    and median absolute deviation per sensor per (tool_type, interlock_code).
    Score: max over sensors of |value - mean| / MAD.
    """
    stats: dict = field(default_factory=dict)

    def _key(self, equipment, code, sensor):
        return (equipment.tool_type, code, sensor)

    def update(self, event: InterlockEvent, equipment):
        for s in event.sensors:
            key = self._key(equipment, event.interlock_code, s.name)
            stat = self.stats.setdefault(key, {"sum": 0.0, "n": 0, "sum_abs_dev": 0.0})
            n_new = stat["n"] + 1
            mean_old = stat["sum"] / stat["n"] if stat["n"] > 0 else s.value
            mean_new = (stat["sum"] + s.value) / n_new
            stat["sum"] = stat["sum"] + s.value
            stat["sum_abs_dev"] = stat["sum_abs_dev"] + abs(s.value - mean_new)
            stat["n"] = n_new

    def score(self, event: InterlockEvent, equipment) -> float:
        worst = 0.0
        for s in event.sensors:
            key = self._key(equipment, event.interlock_code, s.name)
            stat = self.stats.get(key)
            if not stat or stat["n"] < 2:
                continue
            mean = stat["sum"] / stat["n"]
            mad = stat["sum_abs_dev"] / stat["n"] if stat["n"] > 0 else 1.0
            mad = max(mad, 1e-3)
            z = abs(s.value - mean) / mad
            if z > worst:
                worst = z
        return worst

    def verdict(self, event, equipment, threshold: float = 3.0):
        s = self.score(event, equipment)
        if s == 0.0:
            return Verdict.UNKNOWN, 0.0
        if s > threshold:
            return Verdict.GENUINE, min(1.0, s / (threshold * 2))
        return Verdict.NUISANCE, max(0.0, 1.0 - s / threshold)

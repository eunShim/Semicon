"""연관성 불일치 분석 (sensor correlation drift detector).

Each tool has expected joint patterns: e.g. when chamber_pressure goes up,
gas_flow usually compensates down. If an incoming event breaks the expected
correlation, it signals an unusual condition even when individual sensor
values are within nominal range.

We track pairwise sensor covariance online (Welford-style) and at inference
compute a Mahalanobis-like score of the deviation from expected covariance.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field

from ...domain import InterlockEvent


@dataclass
class CorrelationMonitor:
    """Online pairwise covariance per (tool_type, interlock_code, sensor_a, sensor_b)."""
    stats: dict = field(default_factory=dict)

    def _key(self, equipment, code, a, b):
        a, b = sorted([a, b])
        return (equipment.tool_type, code, a, b)

    def update(self, event: InterlockEvent, equipment):
        sensors = list(event.sensors)
        for i, sa in enumerate(sensors):
            for sb in sensors[i + 1:]:
                key = self._key(equipment, event.interlock_code, sa.name, sb.name)
                stat = self.stats.setdefault(key, {
                    "n": 0, "mean_a": 0.0, "mean_b": 0.0,
                    "co": 0.0, "var_a": 0.0, "var_b": 0.0,
                })
                n = stat["n"]
                n_new = n + 1
                d_a = sa.value - stat["mean_a"]
                d_b = sb.value - stat["mean_b"]
                stat["mean_a"] += d_a / n_new
                stat["mean_b"] += d_b / n_new
                if n > 0:
                    stat["co"] += (n * d_a * (sb.value - stat["mean_b"])) / n_new
                    stat["var_a"] += (n * d_a * (sa.value - stat["mean_a"])) / n_new
                    stat["var_b"] += (n * d_b * (sb.value - stat["mean_b"])) / n_new
                stat["n"] = n_new

    def expected_b(self, equipment, code: str, sensor_a: str, sensor_b: str, value_a: float) -> float:
        """Given value of sensor_a, predict expected value of sensor_b via linear regression."""
        key = self._key(equipment, code, sensor_a, sensor_b)
        stat = self.stats.get(key)
        if not stat or stat["n"] < 5:
            return None
        var_a = stat["var_a"] / stat["n"]
        if var_a == 0:
            return None
        slope = (stat["co"] / stat["n"]) / var_a
        # Whether a or b is the "first" name (alphabetical) determines orientation
        a_name, b_name = sorted([sensor_a, sensor_b])
        if a_name == sensor_a:
            return stat["mean_b"] + slope * (value_a - stat["mean_a"])
        return stat["mean_a"] + slope * (value_a - stat["mean_b"])

    def deviation_score(self, event: InterlockEvent, equipment) -> dict:
        """Per-pair deviation: |observed_b - expected_b| / sqrt(var_b). High → broken correlation."""
        out = {}
        sensors = list(event.sensors)
        readings = {s.name: s.value for s in sensors}
        for i, sa in enumerate(sensors):
            for sb in sensors[i + 1:]:
                key = self._key(equipment, event.interlock_code, sa.name, sb.name)
                stat = self.stats.get(key)
                if not stat or stat["n"] < 5:
                    continue
                expected = self.expected_b(equipment, event.interlock_code, sa.name, sb.name, sa.value)
                if expected is None:
                    continue
                var_b = max(stat["var_b"] / stat["n"], 1e-6)
                z = abs(sb.value - expected) / math.sqrt(var_b)
                out[(sa.name, sb.name)] = round(z, 3)
        return out

    def overall_score(self, event: InterlockEvent, equipment) -> float:
        scores = self.deviation_score(event, equipment).values()
        return max(scores, default=0.0)

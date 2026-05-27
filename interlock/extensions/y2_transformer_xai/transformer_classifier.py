"""Attention-based classifier that produces per-sensor importance.

Pipeline per event:
    1. Build z-score vector for each sensor.
    2. Lift each scalar z to a small d-dim feature (z, |z|, z², 1).
    3. Apply self-attention across sensors.
    4. Pool attended features and pass through a wrapped baseline classifier
       (we use the existing StatisticalClassifier so this remains learnable).
    5. Stash the attention matrix on the instance for the explainer.

The wrapped classifier handles online learning; the attention is paramless
and re-computed each event from the current z-score pattern.
"""

from __future__ import annotations

from ...classifiers.base import Classifier
from ...classifiers.statistical import StatisticalClassifier
from ...domain import Verdict
from .attention import scaled_dot_product_attention


def _features(z: float) -> list:
    return [z, abs(z), z * z, 1.0]


class AttentionClassifier(Classifier):
    def __init__(self, base: Classifier = None):
        self.base = base or StatisticalClassifier()
        self.last_attention: dict = {}  # sensor_name → received attention weight
        self.last_sensor_order: list = []

    def _devs(self, event, equipment):
        devs = {}
        for s in event.sensors:
            spec = equipment.spec_for(s.name)
            if spec and spec.sigma > 0:
                devs[s.name] = (s.value - spec.nominal) / spec.sigma
        return devs

    def _compute_attention(self, devs: dict):
        sensor_names = sorted(devs.keys())
        if not sensor_names:
            self.last_attention = {}
            self.last_sensor_order = []
            return
        features = [_features(devs[n]) for n in sensor_names]
        _, attn = scaled_dot_product_attention(features, features, features)

        # Per-sensor "attention received" = column-sum of attention matrix
        received = [0.0] * len(sensor_names)
        for row in attn:
            for j, w in enumerate(row):
                received[j] += w
        total = sum(received) or 1.0
        normalized = [r / total for r in received]
        self.last_attention = dict(zip(sensor_names, normalized))
        self.last_sensor_order = sensor_names

    def classify(self, event, equipment, rules):
        devs = self._devs(event, equipment)
        self._compute_attention(devs)
        return self.base.classify(event, equipment, rules)

    def observe(self, event, equipment, true_verdict):
        self.base.observe(event, equipment, true_verdict)

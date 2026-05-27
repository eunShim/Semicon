"""In-context-learning style sliding window of recent labeled events.

Idea: rather than retraining the model, keep the last N (event, verdict)
pairs and at inference time look up "k most similar examples" to bias the
classification — like few-shot prompting in LLMs but for tabular.
"""

from __future__ import annotations
import math
from collections import deque

from ...domain import Verdict


def _sensor_vec(event):
    return {s.name: s.value for s in event.sensors}


def _distance(a_event, b_event) -> float:
    a, b = _sensor_vec(a_event), _sensor_vec(b_event)
    common = set(a) & set(b)
    if not common:
        return float("inf")
    return math.sqrt(sum((a[k] - b[k]) ** 2 for k in common))


class ContextWindow:
    """Ring buffer of (event, true_verdict). Supports k-NN ICL voting."""

    def __init__(self, size: int = 200):
        self.buffer: deque = deque(maxlen=size)

    def observe(self, event, verdict):
        if verdict in (Verdict.GENUINE, Verdict.NUISANCE):
            self.buffer.append((event, verdict))

    def __len__(self) -> int:
        return len(self.buffer)

    def k_shot_predict(self, query_event, k: int = 5):
        """k-NN over context. Returns (verdict, confidence) or (UNKNOWN, 0)."""
        candidates = [
            (_distance(query_event, ev), ev, v)
            for ev, v in self.buffer
            if ev.equipment_id == query_event.equipment_id
            and ev.interlock_code == query_event.interlock_code
        ]
        if not candidates:
            return Verdict.UNKNOWN, 0.0
        candidates.sort(key=lambda x: x[0])
        top = candidates[:k]
        votes = {Verdict.GENUINE: 0, Verdict.NUISANCE: 0}
        for _, _, v in top:
            votes[v] += 1
        best = max(votes, key=votes.get)
        conf = votes[best] / len(top)
        return best, conf

    def snapshot(self) -> list:
        return list(self.buffer)

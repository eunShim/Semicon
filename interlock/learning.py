"""Continual-learning support — drift monitor over rolling accuracy."""

from __future__ import annotations
from collections import deque

from .domain import Verdict


class DriftMonitor:
    def __init__(self, window: int = 100, threshold: float = 0.7):
        self.window = window
        self.threshold = threshold
        self.recent: deque = deque(maxlen=window)

    def record(self, predicted: Verdict, actual: Verdict) -> None:
        self.recent.append(predicted == actual)

    def accuracy(self) -> float:
        return sum(self.recent) / len(self.recent) if self.recent else 1.0

    def drift_detected(self) -> bool:
        return len(self.recent) >= self.window // 2 and self.accuracy() < self.threshold

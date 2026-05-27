"""Abstract classifier contract."""

from __future__ import annotations
import math
from abc import ABC, abstractmethod


class Classifier(ABC):
    @abstractmethod
    def classify(self, event, equipment, rules):
        """Return (verdict, confidence, contributing_rule_ids, sensor_deviations)."""

    def observe(self, event, equipment, true_verdict) -> None:
        """Optional online learning hook. Default: no-op."""


def gauss_logpdf(x: float, mu: float, sigma: float) -> float:
    return -0.5 * math.log(2 * math.pi * sigma * sigma) - (x - mu) ** 2 / (2 * sigma * sigma)

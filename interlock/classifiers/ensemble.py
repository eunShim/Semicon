"""Ensemble classifier — weighted vote across member classifiers."""

from __future__ import annotations
from collections import defaultdict

from ..domain import Verdict
from .base import Classifier


class EnsembleClassifier(Classifier):
    def __init__(self, members):
        total_w = sum(w for _, w in members)
        if total_w <= 0:
            raise ValueError("ensemble weights must sum to a positive value")
        self.members = [(c, w / total_w) for c, w in members]

    def classify(self, event, equipment, rules):
        scores: dict = defaultdict(float)
        all_rules: list = []
        all_devs: dict = {}
        for c, w in self.members:
            v, conf, rs, devs = c.classify(event, equipment, rules)
            all_rules.extend(rs)
            all_devs.update(devs)
            if v == Verdict.UNKNOWN:
                continue
            scores[v] += w * conf
        if not scores:
            return Verdict.UNKNOWN, 0.0, all_rules, all_devs
        best = max(scores, key=scores.get)
        total = sum(scores.values())
        conf = scores[best] / total if total > 0 else 0.0
        return best, conf, all_rules, all_devs

    def observe(self, event, equipment, true_verdict) -> None:
        for c, _ in self.members:
            c.observe(event, equipment, true_verdict)

"""Rule-based classifier — majority vote over fired KB rules."""

from __future__ import annotations
from collections import defaultdict

from ..domain import Verdict
from .base import Classifier


class RuleBasedClassifier(Classifier):
    def classify(self, event, equipment, rules):
        votes: dict = defaultdict(float)
        fired: list = []
        for r in rules:
            verdict, _ = r.evaluate(event, equipment)
            if verdict is not None:
                votes[verdict] += 1.0
                fired.append(r.rule_id)
        if not votes:
            return Verdict.UNKNOWN, 0.0, [], {}
        best = max(votes, key=votes.get)
        conf = votes[best] / sum(votes.values())
        return best, conf, fired, {}

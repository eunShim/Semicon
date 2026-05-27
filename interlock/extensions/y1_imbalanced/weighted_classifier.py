"""Class-weighted variant of the StatisticalClassifier.

Standard Naive Bayes assumes balanced priors. When genuine events are <5%
of the population, the classifier becomes biased toward predicting nuisance.
We adjust the log-priors at classify-time using user-supplied class weights,
boosting minority sensitivity at the cost of some precision.
"""

from __future__ import annotations
import math

from ...domain import Verdict
from ...classifiers.statistical import StatisticalClassifier
from ...classifiers.base import gauss_logpdf


class WeightedStatisticalClassifier(StatisticalClassifier):
    """Same online learner; classify-time prior is replaced with user weight.

    Args:
        genuine_weight: log-prior boost for GENUINE. >1.0 increases recall.
        nuisance_weight: log-prior boost for NUISANCE.
    """

    def __init__(self, genuine_weight: float = 1.0, nuisance_weight: float = 1.0, prior_genuine: float = 0.5):
        super().__init__(prior_genuine=prior_genuine)
        if genuine_weight <= 0 or nuisance_weight <= 0:
            raise ValueError("weights must be positive")
        self.genuine_weight = genuine_weight
        self.nuisance_weight = nuisance_weight

    def classify(self, event, equipment, rules):
        devs = self._devs(event, equipment)
        if not devs:
            return Verdict.UNKNOWN, 0.0, [], {}

        log_g = math.log(self.genuine_weight) + math.log(max(self.prior_genuine, 1e-9))
        log_n = math.log(self.nuisance_weight) + math.log(max(1 - self.prior_genuine, 1e-9))

        for sname, d in devs.items():
            key = (equipment.tool_type, event.interlock_code, sname)
            st = self.stats[key]
            mg, vg, _ = st["genuine"]
            mn, vn, _ = st["nuisance"]
            log_g += gauss_logpdf(d, mg, math.sqrt(max(vg, 0.01)))
            log_n += gauss_logpdf(d, mn, math.sqrt(max(vn, 0.01)))

        m = max(log_g, log_n)
        eg = math.exp(log_g - m)
        en = math.exp(log_n - m)
        total = eg + en
        p_g = eg / total if total > 0 else 0.5

        if abs(p_g - 0.5) < 0.05:
            return Verdict.UNKNOWN, max(p_g, 1 - p_g), [], devs
        if p_g > 0.5:
            return Verdict.GENUINE, p_g, [], devs
        return Verdict.NUISANCE, 1 - p_g, [], devs

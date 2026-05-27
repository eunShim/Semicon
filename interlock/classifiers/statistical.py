"""Statistical classifier — online Naive-Bayes over per-sensor z-scores."""

from __future__ import annotations
import math
from collections import defaultdict

from ..domain import Verdict
from .base import Classifier, gauss_logpdf


class StatisticalClassifier(Classifier):
    """
    Per-(tool_type, interlock_code, sensor) running mean/variance of the
    z-score, separately for genuine and nuisance verdicts.

    Welford-style online updates → O(1) memory per stat key.
    """

    def __init__(self, prior_genuine: float = 0.5):
        self.prior_genuine = prior_genuine
        self.stats: dict = defaultdict(lambda: {
            "genuine": [0.0, 1.0, 0],
            "nuisance": [0.0, 1.0, 0],
        })

    def _devs(self, event, equipment) -> dict:
        devs = {}
        for s in event.sensors:
            spec = equipment.spec_for(s.name)
            if spec is None or spec.sigma == 0:
                continue
            devs[s.name] = (s.value - spec.nominal) / spec.sigma
        return devs

    def classify(self, event, equipment, rules):
        devs = self._devs(event, equipment)
        if not devs:
            return Verdict.UNKNOWN, 0.0, [], {}

        log_g = math.log(max(self.prior_genuine, 1e-9))
        log_n = math.log(max(1 - self.prior_genuine, 1e-9))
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

        if abs(p_g - 0.5) < 0.1:
            return Verdict.UNKNOWN, max(p_g, 1 - p_g), [], devs
        if p_g > 0.5:
            return Verdict.GENUINE, p_g, [], devs
        return Verdict.NUISANCE, 1 - p_g, [], devs

    def observe(self, event, equipment, true_verdict) -> None:
        if true_verdict == Verdict.UNKNOWN:
            return
        devs = self._devs(event, equipment)
        label = "genuine" if true_verdict == Verdict.GENUINE else "nuisance"
        for sname, d in devs.items():
            key = (equipment.tool_type, event.interlock_code, sname)
            mean, var, n = self.stats[key][label]
            n_new = n + 1
            mean_new = mean + (d - mean) / n_new
            var_new = ((n * var + (d - mean) * (d - mean_new)) / n_new) if n > 0 else 1.0
            self.stats[key][label] = [mean_new, max(var_new, 0.01), n_new]

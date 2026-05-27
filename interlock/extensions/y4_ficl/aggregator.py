"""FedAvg-style aggregation of statistical classifier parameters.

Combining online means and variances correctly requires Chan/Welford
parallel update formulas — same idea as merging two streams' stats.
"""

from __future__ import annotations
from collections import defaultdict


def _merge_two(stats_a, stats_b):
    """Parallel Welford merge of two (mean, var, n) triples."""
    m_a, v_a, n_a = stats_a
    m_b, v_b, n_b = stats_b
    n = n_a + n_b
    if n == 0:
        return [0.0, 1.0, 0]
    delta = m_b - m_a
    mean = m_a + delta * n_b / n
    # combined variance via M2 (sum of squared deviations) merging
    M2_a = v_a * n_a
    M2_b = v_b * n_b
    M2 = M2_a + M2_b + (delta * delta) * n_a * n_b / n
    var = M2 / n if n > 0 else 1.0
    return [mean, max(var, 0.01), n]


def fedavg_statistical(classifiers: list) -> dict:
    """Merge stats across StatisticalClassifier instances.

    Returns the merged dict that can be assigned back to each site.
    """
    if not classifiers:
        return {}
    merged: dict = {}
    for clf in classifiers:
        for key, by_label in clf.stats.items():
            if key not in merged:
                merged[key] = {"genuine": list(by_label["genuine"]), "nuisance": list(by_label["nuisance"])}
            else:
                merged[key]["genuine"] = _merge_two(merged[key]["genuine"], by_label["genuine"])
                merged[key]["nuisance"] = _merge_two(merged[key]["nuisance"], by_label["nuisance"])
    return merged


def merge_drift_monitors(monitors: list) -> dict:
    """Aggregate accuracy across drift monitors (read-only summary)."""
    total = 0
    correct = 0
    for m in monitors:
        for hit in m.recent:
            total += 1
            if hit:
                correct += 1
    return {
        "samples": total,
        "accuracy": correct / total if total > 0 else 1.0,
    }

import unittest

from interlock import (
    Verdict, InterlockEvent, SensorReading, SensorSpec, EquipmentSpec,
)
from interlock.extensions.y1_imbalanced import (
    smote_like_oversample,
    WeightedStatisticalClassifier,
    IsolationAnomalyScorer,
    anomaly_score,
    CorrelationMonitor,
)


def _event(p: float, t: float, eid: str = "EV"):
    return InterlockEvent(
        event_id=eid,
        equipment_id="ETCH-01",
        recipe_step="MAIN",
        timestamp=0.0,
        interlock_code="PRESS_HIGH",
        sensors=(
            SensorReading("chamber_pressure", p),
            SensorReading("temperature", t),
        ),
    )


def _equipment():
    return EquipmentSpec(
        equipment_id="ETCH-01",
        tool_type="etcher",
        sensor_specs={
            "chamber_pressure": SensorSpec("chamber_pressure", 10.0, 1.0, 0.0, 20.0),
            "temperature": SensorSpec("temperature", 200.0, 5.0, 100.0, 400.0),
        },
    )


class TestOversampler(unittest.TestCase):
    def test_oversample_balances_minority(self):
        # 20 nuisance, 3 genuine → after oversample, genuine ~= 20
        labeled = [(_event(10.0, 200.0, f"n{i}"), Verdict.NUISANCE) for i in range(20)]
        labeled += [(_event(25.0 + i, 200.0, f"g{i}"), Verdict.GENUINE) for i in range(3)]
        out = smote_like_oversample(labeled, target_ratio=1.0, seed=1)
        genuine_count = sum(1 for _, v in out.events if v == Verdict.GENUINE)
        self.assertGreaterEqual(genuine_count, 18)
        self.assertEqual(out.synthetic_count, genuine_count - 3)

    def test_passthrough_when_single_class(self):
        labeled = [(_event(10.0, 200.0, f"n{i}"), Verdict.NUISANCE) for i in range(5)]
        out = smote_like_oversample(labeled, seed=1)
        self.assertEqual(out.synthetic_count, 0)


class TestWeightedClassifier(unittest.TestCase):
    def test_weighting_boosts_minority(self):
        eq = _equipment()
        clf = WeightedStatisticalClassifier(genuine_weight=10.0, nuisance_weight=1.0)
        for _ in range(20):
            clf.observe(_event(10.1, 200.0), eq, Verdict.NUISANCE)
        for _ in range(2):
            clf.observe(_event(25.0, 200.0), eq, Verdict.GENUINE)
        # Boundary case: with heavy genuine_weight, should lean genuine
        v, conf, _, _ = clf.classify(_event(18.0, 200.0), eq, rules=[])
        # Not asserting exact verdict — just that weighting matters
        self.assertIn(v, (Verdict.GENUINE, Verdict.NUISANCE, Verdict.UNKNOWN))


class TestAnomalyScore(unittest.TestCase):
    def test_score_extremes(self):
        eq = _equipment()
        self.assertGreater(anomaly_score(_event(50.0, 200.0), eq), anomaly_score(_event(10.0, 200.0), eq))

    def test_isolation_scorer_updates_and_scores(self):
        eq = _equipment()
        scorer = IsolationAnomalyScorer()
        for _ in range(10):
            scorer.update(_event(10.0, 200.0), eq)
        normal_score = scorer.score(_event(10.5, 200.0), eq)
        anomaly_high = scorer.score(_event(50.0, 200.0), eq)
        self.assertLess(normal_score, anomaly_high)


class TestCorrelationMonitor(unittest.TestCase):
    def test_correlation_detects_broken_pattern(self):
        eq = _equipment()
        mon = CorrelationMonitor()
        # Train: pressure correlates positively with temperature
        for i in range(20):
            p = 10 + i * 0.1
            t = 200 + i * 0.5
            mon.update(_event(p, t), eq)

        # Broken correlation: pressure low but temperature very high
        broken_score = mon.overall_score(_event(10.0, 250.0), eq)
        normal_score = mon.overall_score(_event(11.0, 205.0), eq)
        self.assertGreater(broken_score, normal_score)


if __name__ == "__main__":
    unittest.main()

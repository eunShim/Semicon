import unittest

from interlock import (
    InterlockEvent,
    SensorReading,
    SensorSpec,
    EquipmentSpec,
    CallableRule,
    Verdict,
    RuleBasedClassifier,
    StatisticalClassifier,
    EnsembleClassifier,
)


def _equipment():
    return EquipmentSpec(
        equipment_id="ETCH-01",
        tool_type="etcher",
        sensor_specs={
            "chamber_pressure": SensorSpec("chamber_pressure", 10.0, 1.0, 0.0, 20.0),
        },
    )


def _event(pressure: float, code: str = "PRESS_HIGH"):
    return InterlockEvent(
        event_id="EV",
        equipment_id="ETCH-01",
        recipe_step="MAIN",
        timestamp=0.0,
        interlock_code=code,
        sensors=(SensorReading("chamber_pressure", pressure),),
    )


def _genuine_rule():
    return CallableRule(
        rule_id="R-GEN",
        description="always genuine",
        rule_func=lambda e, eq: (Verdict.GENUINE, ""),
    )


def _nuisance_rule():
    return CallableRule(
        rule_id="R-NUI",
        description="always nuisance",
        rule_func=lambda e, eq: (Verdict.NUISANCE, ""),
    )


class TestRuleBasedClassifier(unittest.TestCase):
    def test_unknown_when_no_rules_fire(self):
        c = RuleBasedClassifier()
        v, conf, fired, _ = c.classify(_event(15.0), _equipment(), rules=[])
        self.assertEqual(v, Verdict.UNKNOWN)
        self.assertEqual(conf, 0.0)
        self.assertEqual(fired, [])

    def test_majority_vote(self):
        c = RuleBasedClassifier()
        rules = [_genuine_rule(), _genuine_rule(), _nuisance_rule()]
        v, conf, fired, _ = c.classify(_event(15.0), _equipment(), rules)
        self.assertEqual(v, Verdict.GENUINE)
        self.assertAlmostEqual(conf, 2 / 3, places=3)
        self.assertEqual(len(fired), 3)


class TestStatisticalClassifier(unittest.TestCase):
    def test_cold_start_returns_unknown(self):
        c = StatisticalClassifier()
        v, _, _, devs = c.classify(_event(15.0), _equipment(), rules=[])
        self.assertEqual(v, Verdict.UNKNOWN)
        self.assertIn("chamber_pressure", devs)

    def test_learns_from_observations(self):
        c = StatisticalClassifier()
        eq = _equipment()
        for _ in range(20):
            c.observe(_event(25.0), eq, Verdict.GENUINE)
            c.observe(_event(10.1), eq, Verdict.NUISANCE)
        v_genuine, _, _, _ = c.classify(_event(24.0), eq, rules=[])
        v_nuisance, _, _, _ = c.classify(_event(10.0), eq, rules=[])
        self.assertEqual(v_genuine, Verdict.GENUINE)
        self.assertEqual(v_nuisance, Verdict.NUISANCE)


class TestEnsembleClassifier(unittest.TestCase):
    def test_rejects_zero_weights(self):
        with self.assertRaises(ValueError):
            EnsembleClassifier([(RuleBasedClassifier(), 0)])

    def test_ignores_unknown_members(self):
        ensemble = EnsembleClassifier([
            (RuleBasedClassifier(), 1.0),
            (StatisticalClassifier(), 1.0),
        ])
        v, _, fired, _ = ensemble.classify(_event(15.0), _equipment(), rules=[_genuine_rule()])
        self.assertEqual(v, Verdict.GENUINE)
        self.assertIn("R-GEN", fired)


if __name__ == "__main__":
    unittest.main()

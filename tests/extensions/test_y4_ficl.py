import unittest

from interlock import (
    Verdict, InterlockEvent, SensorReading, SensorSpec, EquipmentSpec,
    EquipmentRegistry, KnowledgeBase, CallableRule, Feedback,
    RuleBasedClassifier, StatisticalClassifier, EnsembleClassifier,
    InterlockAgent,
)
from interlock.extensions.y4_ficl import (
    FederatedAgent, FederatedNetwork, ContextWindow, fedavg_statistical,
)


def _build_agent():
    reg = EquipmentRegistry()
    reg.register(EquipmentSpec(
        equipment_id="ETCH-01",
        tool_type="etcher",
        sensor_specs={
            "chamber_pressure": SensorSpec("chamber_pressure", 10.0, 1.0, 0.0, 20.0),
        },
    ))
    kb = KnowledgeBase()
    def _press_rule(e, eq):
        p = e.sensor("chamber_pressure")
        if p is not None and p > 20:
            return Verdict.GENUINE, "over 20"
        return None, ""

    kb.add(CallableRule(
        rule_id="R", description="d", interlock_codes=("PRESS_HIGH",),
        rule_func=_press_rule,
    ))
    return InterlockAgent(
        reg, kb,
        EnsembleClassifier([
            (RuleBasedClassifier(), 1.0),
            (StatisticalClassifier(), 1.0),
        ]),
    )


def _event(pressure: float, eid: str = "EV"):
    return InterlockEvent(
        event_id=eid, equipment_id="ETCH-01", recipe_step="MAIN",
        timestamp=0.0, interlock_code="PRESS_HIGH",
        sensors=(SensorReading("chamber_pressure", pressure),),
    )


class TestContextWindow(unittest.TestCase):
    def test_respects_size(self):
        cw = ContextWindow(size=3)
        for i in range(5):
            cw.observe(_event(10.0, f"e{i}"), Verdict.NUISANCE)
        self.assertEqual(len(cw), 3)

    def test_k_shot_predict(self):
        cw = ContextWindow(size=10)
        for i in range(5):
            cw.observe(_event(25.0, f"g{i}"), Verdict.GENUINE)
        for i in range(5):
            cw.observe(_event(10.0, f"n{i}"), Verdict.NUISANCE)
        v, conf = cw.k_shot_predict(_event(24.0), k=3)
        self.assertEqual(v, Verdict.GENUINE)
        self.assertGreater(conf, 0.5)


class TestFederatedNetwork(unittest.TestCase):
    def test_sync_round_aggregates(self):
        net = FederatedNetwork()
        for i in range(3):
            a = _build_agent()
            site = FederatedAgent(site_id=f"SITE-{i}", agent=a)
            # Each site sees different data
            for _ in range(5):
                ev = _event(25.0 + i, f"e{i}_{_}")
                site.handle_event(ev)
                site.receive_feedback(Feedback(ev.event_id, Verdict.GENUINE), event=ev)
            net.register_site(site)

        result = net.sync_round()
        self.assertTrue(result["synced"])
        self.assertGreater(result["stat_keys"], 0)

    def test_sync_skipped_for_single_site(self):
        net = FederatedNetwork()
        net.register_site(FederatedAgent(site_id="ONLY", agent=_build_agent()))
        self.assertFalse(net.sync_round()["synced"])


class TestFedAvg(unittest.TestCase):
    def test_merge_two_classifiers(self):
        eq = EquipmentSpec(equipment_id="X", tool_type="t", sensor_specs={
            "a": SensorSpec("a", 0.0, 1.0, -10.0, 10.0)
        })
        e = InterlockEvent("e", "X", "S", 0.0, "C", (SensorReading("a", 5.0),))
        c1 = StatisticalClassifier()
        c2 = StatisticalClassifier()
        for _ in range(10):
            c1.observe(e, eq, Verdict.GENUINE)
        for _ in range(10):
            c2.observe(e, eq, Verdict.GENUINE)
        merged = fedavg_statistical([c1, c2])
        # Should now have 20 observations total in the genuine bucket
        for key, labels in merged.items():
            self.assertEqual(labels["genuine"][2], 20)


if __name__ == "__main__":
    unittest.main()

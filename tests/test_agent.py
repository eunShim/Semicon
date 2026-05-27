import unittest

from interlock import (
    InterlockEvent,
    SensorReading,
    SensorSpec,
    EquipmentSpec,
    EquipmentRegistry,
    KnowledgeBase,
    CallableRule,
    Verdict,
    Feedback,
    RuleBasedClassifier,
    InterlockAgent,
)


def _build_agent():
    registry = EquipmentRegistry()
    registry.register(EquipmentSpec(
        equipment_id="ETCH-01",
        tool_type="etcher",
        sensor_specs={
            "chamber_pressure": SensorSpec("chamber_pressure", 10.0, 1.0, 0.0, 20.0),
        },
    ))
    kb = KnowledgeBase()
    kb.add(CallableRule(
        rule_id="R-PRESS",
        description="high pressure = genuine",
        interlock_codes=("PRESS_HIGH",),
        rule_func=lambda e, eq: (
            (Verdict.GENUINE, "over limit") if (e.sensor("chamber_pressure") or 0) > 20 else (None, "")
        ),
    ))
    return InterlockAgent(registry, kb, RuleBasedClassifier())


def _event(pressure: float, equipment_id: str = "ETCH-01"):
    return InterlockEvent(
        event_id=f"EV-{pressure}",
        equipment_id=equipment_id,
        recipe_step="MAIN",
        timestamp=0.0,
        interlock_code="PRESS_HIGH",
        sensors=(SensorReading("chamber_pressure", pressure),),
    )


class TestAgent(unittest.TestCase):
    def test_unknown_equipment_returns_unknown_without_crash(self):
        agent = _build_agent()
        diag = agent.diagnose(_event(25.0, equipment_id="NOPE"))
        self.assertEqual(diag.verdict, Verdict.UNKNOWN)
        self.assertIn("Unknown equipment", diag.explanation.summary)

    def test_diagnose_returns_explanation_with_rule(self):
        agent = _build_agent()
        diag = agent.diagnose(_event(25.0))
        self.assertEqual(diag.verdict, Verdict.GENUINE)
        self.assertIn("R-PRESS", diag.explanation.contributing_rules)
        self.assertIn("Rules fired", diag.explanation.summary)

    def test_feedback_updates_drift_monitor(self):
        agent = _build_agent()
        diag = agent.diagnose(_event(25.0))
        agent.observe_feedback(Feedback(diag.event_id, Verdict.NUISANCE))
        health = agent.health()
        self.assertLess(health["rolling_accuracy"], 1.0)

    def test_diagnose_serializes_to_dict(self):
        agent = _build_agent()
        d = agent.diagnose(_event(25.0)).to_dict()
        for k in ("event_id", "verdict", "summary", "rules", "confidence"):
            self.assertIn(k, d)


if __name__ == "__main__":
    unittest.main()

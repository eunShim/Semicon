import unittest

from interlock import (
    InterlockEvent,
    SensorReading,
    SensorSpec,
    EquipmentSpec,
    KnowledgeBase,
    CallableRule,
    Verdict,
)


def _event(code="PRESS_HIGH", equipment_id="ETCH-01"):
    return InterlockEvent(
        event_id="EV-T",
        equipment_id=equipment_id,
        recipe_step="MAIN",
        timestamp=0.0,
        interlock_code=code,
        sensors=(SensorReading("chamber_pressure", 25.0),),
    )


def _equipment(tool_type="etcher"):
    return EquipmentSpec(
        equipment_id="ETCH-01",
        tool_type=tool_type,
        sensor_specs={
            "chamber_pressure": SensorSpec("chamber_pressure", 10.0, 1.0, 0.0, 20.0),
        },
    )


class TestKnowledgeBaseFiltering(unittest.TestCase):
    def setUp(self):
        self.kb = KnowledgeBase()
        self.always_rule = CallableRule(
            rule_id="R-ALL",
            description="any tool, any code",
            rule_func=lambda e, eq: (Verdict.GENUINE, ""),
        )
        self.etcher_only = CallableRule(
            rule_id="R-ETCH",
            description="etcher only",
            applies_to_tool="etcher",
            rule_func=lambda e, eq: (Verdict.GENUINE, ""),
        )
        self.press_only = CallableRule(
            rule_id="R-PRESS",
            description="PRESS_HIGH only",
            interlock_codes=("PRESS_HIGH",),
            rule_func=lambda e, eq: (Verdict.GENUINE, ""),
        )
        for r in (self.always_rule, self.etcher_only, self.press_only):
            self.kb.add(r)

    def test_wildcard_rule_always_applies(self):
        applicable = self.kb.applicable(_event(), _equipment())
        self.assertIn(self.always_rule, applicable)

    def test_tool_filter_excludes_other_tools(self):
        applicable = self.kb.applicable(_event(), _equipment(tool_type="cvd"))
        self.assertNotIn(self.etcher_only, applicable)
        self.assertIn(self.always_rule, applicable)

    def test_interlock_code_filter(self):
        applicable = self.kb.applicable(_event(code="TEMP_OOR"), _equipment())
        self.assertNotIn(self.press_only, applicable)


if __name__ == "__main__":
    unittest.main()

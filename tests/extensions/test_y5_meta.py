import unittest

from interlock import (
    Verdict, InterlockEvent, SensorReading, SensorSpec, EquipmentSpec,
    EquipmentRegistry, KnowledgeBase, Feedback,
    RuleBasedClassifier, StatisticalClassifier, EnsembleClassifier,
    InterlockAgent,
)
from interlock.extensions.y5_meta import (
    EquipmentSimilarity, TransferAdapter, MetaLearner,
)


def _build_agent_with_etch():
    reg = EquipmentRegistry()
    reg.register(EquipmentSpec(
        equipment_id="ETCH-01", tool_type="etcher",
        sensor_specs={
            "chamber_pressure": SensorSpec("chamber_pressure", 10.0, 1.0, 0.0, 20.0),
            "temperature": SensorSpec("temperature", 200.0, 5.0, 100.0, 400.0),
        },
    ))
    return InterlockAgent(
        reg, KnowledgeBase(),
        EnsembleClassifier([
            (RuleBasedClassifier(), 1.0),
            (StatisticalClassifier(), 1.0),
        ]),
    )


class TestEquipmentSimilarity(unittest.TestCase):
    def test_same_equipment_is_one(self):
        agent = _build_agent_with_etch()
        sim = EquipmentSimilarity(agent.registry)
        eq = agent.registry.get("ETCH-01")
        self.assertEqual(sim.score(eq, eq), 1.0)

    def test_etcher_to_etcher_higher_than_to_cvd(self):
        agent = _build_agent_with_etch()
        agent.registry.register(EquipmentSpec(
            equipment_id="ETCH-02", tool_type="etcher",
            sensor_specs={
                "chamber_pressure": SensorSpec("chamber_pressure", 11.0, 1.0, 0.0, 20.0),
                "temperature": SensorSpec("temperature", 210.0, 5.0, 100.0, 400.0),
            },
        ))
        agent.registry.register(EquipmentSpec(
            equipment_id="CVD-07", tool_type="cvd",
            sensor_specs={
                "chamber_pressure": SensorSpec("chamber_pressure", 2.0, 0.2, 0.0, 5.0),
            },
        ))
        sim = EquipmentSimilarity(agent.registry)
        etch1 = agent.registry.get("ETCH-01")
        etch2 = agent.registry.get("ETCH-02")
        cvd = agent.registry.get("CVD-07")
        self.assertGreater(sim.score(etch1, etch2), sim.score(etch1, cvd))


class TestTransferAdapter(unittest.TestCase):
    def test_transfer_adds_stats_to_new_equipment(self):
        agent = _build_agent_with_etch()
        # Train on ETCH-01
        for _ in range(20):
            ev = InterlockEvent("e", "ETCH-01", "S", 0.0, "PRESS_HIGH",
                                (SensorReading("chamber_pressure", 25.0),
                                 SensorReading("temperature", 200.0)))
            agent.diagnose(ev)
            agent.observe_feedback(Feedback("e", Verdict.GENUINE))

        # Register a new similar equipment
        new_eq = EquipmentSpec(
            equipment_id="ETCH-02", tool_type="etcher",
            sensor_specs={
                "chamber_pressure": SensorSpec("chamber_pressure", 11.0, 1.0, 0.0, 22.0),
                "temperature": SensorSpec("temperature", 210.0, 5.0, 100.0, 400.0),
            },
        )
        agent.register_equipment(new_eq)
        adapter = TransferAdapter(agent)
        result = adapter.transfer_for(new_eq, top_k=1)
        self.assertTrue(result["transferred"])
        self.assertGreater(result["stat_keys_added"], 0)


class TestMetaLearner(unittest.TestCase):
    def test_register_with_transfer_runs(self):
        agent = _build_agent_with_etch()
        for _ in range(10):
            ev = InterlockEvent("e", "ETCH-01", "S", 0.0, "PRESS_HIGH",
                                (SensorReading("chamber_pressure", 25.0),
                                 SensorReading("temperature", 200.0)))
            agent.diagnose(ev)
            agent.observe_feedback(Feedback("e", Verdict.GENUINE))

        meta = MetaLearner(agent)
        new_eq = EquipmentSpec(
            equipment_id="ETCH-03", tool_type="etcher",
            sensor_specs={
                "chamber_pressure": SensorSpec("chamber_pressure", 10.5, 1.0, 0.0, 21.0),
                "temperature": SensorSpec("temperature", 205.0, 5.0, 100.0, 400.0),
            },
        )
        record = meta.register_with_transfer(new_eq)
        self.assertEqual(record.target_equipment_id, "ETCH-03")
        self.assertEqual(len(meta.transfer_history()), 1)


if __name__ == "__main__":
    unittest.main()

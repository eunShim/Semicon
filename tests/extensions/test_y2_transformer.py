import unittest

from interlock import (
    Verdict, InterlockEvent, SensorReading, SensorSpec, EquipmentSpec,
)
from interlock.extensions.y2_transformer_xai import (
    scaled_dot_product_attention,
    AttentionClassifier,
    AttentionExplainer,
)


def _event_3sensor(values):
    return InterlockEvent(
        event_id="EV",
        equipment_id="ETCH-01",
        recipe_step="MAIN",
        timestamp=0.0,
        interlock_code="PRESS_HIGH",
        sensors=tuple(SensorReading(n, v) for n, v in values.items()),
    )


def _equipment_3sensor():
    return EquipmentSpec(
        equipment_id="ETCH-01",
        tool_type="etcher",
        sensor_specs={
            "chamber_pressure": SensorSpec("chamber_pressure", 10.0, 1.0, 0.0, 20.0),
            "temperature": SensorSpec("temperature", 200.0, 5.0, 100.0, 400.0),
            "humidity": SensorSpec("humidity", 35.0, 5.0, 0.0, 60.0),
        },
    )


class TestAttention(unittest.TestCase):
    def test_output_shape(self):
        Q = [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]
        out, attn = scaled_dot_product_attention(Q, Q, Q)
        self.assertEqual(len(out), 3)
        self.assertEqual(len(out[0]), 2)
        self.assertEqual(len(attn), 3)
        self.assertEqual(len(attn[0]), 3)

    def test_attention_rows_sum_to_one(self):
        Q = [[1.0, 2.0], [3.0, 1.0], [0.5, 0.5]]
        _, attn = scaled_dot_product_attention(Q, Q, Q)
        for row in attn:
            self.assertAlmostEqual(sum(row), 1.0, places=5)


class TestAttentionClassifier(unittest.TestCase):
    def test_classifies_and_records_attention(self):
        eq = _equipment_3sensor()
        clf = AttentionClassifier()
        # Cold start should produce attention dict over the 3 sensors
        clf.classify(_event_3sensor({"chamber_pressure": 25, "temperature": 200, "humidity": 35}), eq, rules=[])
        self.assertEqual(set(clf.last_attention.keys()), {"chamber_pressure", "temperature", "humidity"})
        self.assertAlmostEqual(sum(clf.last_attention.values()), 1.0, places=4)

    def test_extreme_sensor_attracts_more_attention(self):
        eq = _equipment_3sensor()
        clf = AttentionClassifier()
        clf.classify(_event_3sensor({"chamber_pressure": 50.0, "temperature": 200.0, "humidity": 35.0}), eq, rules=[])
        # chamber_pressure has z=+40, others ~0 → it should dominate
        attn = clf.last_attention
        self.assertGreater(attn["chamber_pressure"], attn["temperature"])
        self.assertGreater(attn["chamber_pressure"], attn["humidity"])


class TestAttentionExplainer(unittest.TestCase):
    def test_top_contributors_ranked(self):
        eq = _equipment_3sensor()
        clf = AttentionClassifier()
        clf.classify(_event_3sensor({"chamber_pressure": 50.0, "temperature": 200.0, "humidity": 35.0}), eq, rules=[])
        explainer = AttentionExplainer(clf)
        top = explainer.top_contributors(k=2)
        self.assertEqual(top[0][0], "chamber_pressure")
        self.assertEqual(len(top), 2)


if __name__ == "__main__":
    unittest.main()

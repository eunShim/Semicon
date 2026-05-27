import unittest

from interlock import DriftMonitor, Verdict


class TestDriftMonitor(unittest.TestCase):
    def test_perfect_accuracy_when_empty(self):
        d = DriftMonitor()
        self.assertEqual(d.accuracy(), 1.0)
        self.assertFalse(d.drift_detected())

    def test_accuracy_after_records(self):
        d = DriftMonitor(window=10, threshold=0.7)
        for _ in range(6):
            d.record(Verdict.GENUINE, Verdict.GENUINE)
        for _ in range(4):
            d.record(Verdict.GENUINE, Verdict.NUISANCE)
        self.assertAlmostEqual(d.accuracy(), 0.6, places=3)
        self.assertTrue(d.drift_detected())

    def test_rolling_window_evicts_old(self):
        d = DriftMonitor(window=3, threshold=0.5)
        d.record(Verdict.GENUINE, Verdict.NUISANCE)
        d.record(Verdict.GENUINE, Verdict.GENUINE)
        d.record(Verdict.GENUINE, Verdict.GENUINE)
        d.record(Verdict.GENUINE, Verdict.GENUINE)
        self.assertEqual(d.accuracy(), 1.0)

    def test_drift_requires_half_window(self):
        d = DriftMonitor(window=10, threshold=0.9)
        d.record(Verdict.GENUINE, Verdict.NUISANCE)
        self.assertFalse(d.drift_detected())


if __name__ == "__main__":
    unittest.main()

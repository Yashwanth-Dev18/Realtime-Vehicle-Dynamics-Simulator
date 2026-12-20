"""Regression checks for the verification experiments."""
import unittest
import numpy as np

from vehicle_sim.benchmark import summarize
from vehicle_sim.convergence import errors
from vehicle_sim.verification import amplification, bicycle_check


class TestVerification(unittest.TestCase):
    def test_linear_equivalence(self):
        _, force, matrix = bicycle_check()
        self.assertGreater(force[:, 1].max(), .1)
        np.testing.assert_allclose(force, matrix, atol=1e-12, rtol=0)

    def test_stability_boundaries(self):
        self.assertEqual(amplification(-2, "Euler"), -1)
        self.assertGreater(abs(amplification(-2.5, "Euler")), 1)
        self.assertLess(abs(amplification(-2.5, "RK4")), 1)
        self.assertGreater(abs(amplification(-3, "RK4")), 1)

    def test_shared_time_error(self):
        ref = np.zeros((3, 6))
        ref[1] = 100
        ref[2, :2] = [3, 4]
        metrics, xy = errors(np.array([0, 1]), np.zeros((2, 6)), np.array([0, .5, 1]), ref)
        np.testing.assert_array_equal(xy, [0, 5])
        self.assertAlmostEqual(metrics["rms_xy_m"], np.sqrt(12.5))

    def test_timing_statistics(self):
        data = dict(real_time_execution=True, frequency_hz=100, steps=3, elapsed_s=.03,
                    rtf=1, deadline_misses=1, execution_ms=np.array([1, 2, 3]),
                    jitter_ms=np.array([-2, 1]), lateness_ms=np.array([0, 2, 9]))
        row = summarize(data, 1)
        self.assertAlmostEqual(row["miss_pct"], 100/3)
        self.assertEqual(row["abs_jitter_max_ms"], 2)
        self.assertEqual(row["execution_p50_ms"], 2)

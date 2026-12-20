import unittest

import numpy as np

from vehicle_sim.comparisons import comparison_runs, peak_summary


class TestComparisons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = comparison_runs()

    def test_matched_inputs(self):
        base = self.runs["Dry baseline"]
        for label, d in self.runs.items():
            for key in ("time_s", "steer_rad", "throttle"):
                np.testing.assert_array_equal(d[key], base[key])
            expected = 0.6 * (d["time_s"] >= 2) if label == "With braking" else 0
            np.testing.assert_allclose(d["brake"], expected)
            self.assertEqual(d["vx_mps"][0], 20)

    def test_grip_limits(self):
        for label, data in self.runs.items():
            for axle in ("front", "rear"):
                peak = max(data[axle + "_utilization"])
                if label == "Linear demand":
                    self.assertGreater(peak, 1)
                else:
                    self.assertLessEqual(peak, 1 + 1e-12)

    def test_braking_window(self):
        peaks = peak_summary(self.runs, start=2)
        for label, peak in zip(peaks["case"], peaks["peak_abs_ay_mps2"]):
            self.assertAlmostEqual(peak, max(abs(self.runs[label]["lateral_accel_mps2"][200:])))
        base, braking = self.runs["Dry baseline"], self.runs["With braking"]
        np.testing.assert_array_equal(base["vx_mps"][:201], braking["vx_mps"][:201])
        self.assertLess(braking["vx_mps"][-1], base["vx_mps"][-1])

"""Verification tests for vehicle parameters."""

import unittest

from vehicle_sim.parameters import VehicleParameters


class TestVehicleParameters(unittest.TestCase):

    def setUp(self):
        self.p = VehicleParameters()

    def test_wheelbase(self):
        self.assertAlmostEqual(self.p.wheelbase, 2.8)

    def test_front_axle_load(self):
        self.assertAlmostEqual(self.p.Fzf, 8408.57142857, places=5)

    def test_rear_axle_load(self):
        self.assertAlmostEqual(self.p.Fzr, 6306.42857143, places=5)

    def test_vertical_force_balance(self):
        total_load = self.p.Fzf + self.p.Fzr
        weight = self.p.mass * self.p.g

        self.assertAlmostEqual(total_load, weight)

    def test_invalid_mass(self):
        with self.assertRaises(ValueError):
            VehicleParameters(mass=-100.0)

    def test_invalid_friction(self):
        with self.assertRaises(ValueError):
            VehicleParameters(mu=-0.5)

    def test_nonfinite_parameter(self):
        with self.assertRaises(ValueError):
            VehicleParameters(Iz=float("nan"))


if __name__ == "__main__":
    unittest.main()
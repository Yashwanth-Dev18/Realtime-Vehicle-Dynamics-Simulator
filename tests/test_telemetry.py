"""Driver maneuver and telemetry checks."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from vehicle_sim.inputs import (
    acceleration_coast_brake, braking_cornering, double_lane_change, step_steering,
)
from vehicle_sim.parameters import VehicleParameters
from vehicle_sim.simulation import simulate
from vehicle_sim.telemetry import build_telemetry, export_csv


class TestProfilesAndTelemetry(unittest.TestCase):
    def test_command_transitions(self):
        for t, expected in [(0, [0.8, 0, 0]), (10, [0, 0, 0]), (20, [0, 0.6, 0])]:
            np.testing.assert_allclose(acceleration_coast_brake(t), expected)
        self.assertEqual(step_steering(0.99)[2], 0)
        self.assertAlmostEqual(step_steering(1)[2], np.pi / 90)
        np.testing.assert_allclose(braking_cornering(1), [0, 0, np.pi / 30])
        np.testing.assert_allclose(braking_cornering(2), [0, 0.6, np.pi / 30])

    def test_lane_change(self):
        times = [1, 1.5, 2.5, 3, 4.5, 5.5, 6]
        angles = [np.rad2deg(double_lane_change(t)[2]) for t in times]
        np.testing.assert_allclose(angles, [0, 3, -3, 0, -3, 3, 0])

    def test_body_acceleration_and_slip(self):
        p = VehicleParameters(Cd=0, Crr=0, Cf=80000, Cr=80000)
        data = build_telemetry([0], [[0, 0, 0, 20, 1, 0.2]], [[0, 0, 0]], p)
        self.assertAlmostEqual(data["slip_angle_rad"][0], np.arctan(0.05))
        self.assertAlmostEqual(data["longitudinal_accel_mps2"][0], 0)
        expected = -80000 * (np.arctan(1.24/20) + np.arctan(0.68/20)) / 1500
        self.assertAlmostEqual(data["lateral_accel_mps2"][0], expected)

    def test_grip_modes(self):
        args = ([0], [[0, 0, 0, 20, 0, 0]], [step_steering(1, 6)])
        p = VehicleParameters()
        self.assertAlmostEqual(build_telemetry(*args, p)["front_utilization"][0], 1)
        self.assertGreater(build_telemetry(*args, p, False)["front_utilization"][0], 1)
        self.assertEqual(build_telemetry(*args, VehicleParameters(mu=0))["front_utilization"][0], 0)

    def test_alignment_and_export(self):
        p = VehicleParameters()
        t, x, u, _ = simulate(np.zeros(6), acceleration_coast_brake, p, duration=10)
        data = build_telemetry(t, x, u, p)
        self.assertEqual(data["throttle"][-2], 0.8)
        self.assertEqual(data["throttle"][-1], 0)
        self.assertLess(data["longitudinal_accel_mps2"][-1], 0)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.csv"
            export_csv(path, data)
            with path.open(newline="") as stream:
                reader = csv.reader(stream)
                self.assertEqual(next(reader), list(data))
                np.testing.assert_array_equal(np.array(list(reader), float), np.column_stack(list(data.values())))

    def test_invalid_history(self):
        with self.assertRaises(ValueError):
            build_telemetry([0, 1], np.zeros((1, 6)), np.zeros((2, 3)), VehicleParameters())

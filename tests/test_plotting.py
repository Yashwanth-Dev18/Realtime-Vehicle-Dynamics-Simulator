"""Check plot scales and signal conversions independently of rendering."""
import unittest

import numpy as np

from vehicle_sim.parameters import VehicleParameters
from vehicle_sim.plotting import maneuver_figure
from vehicle_sim.telemetry import build_telemetry


class TestPlots(unittest.TestCase):
    def setUp(self):
        self.data = build_telemetry(
            [0, 1], [[0, 0, 0, 10, 0, 0], [8, 2, np.pi / 2, 9, 0, 0]],
            [[0, 0, 0], [0.5, 0, np.pi / 60]], VehicleParameters()
        )
        fig = maneuver_figure(self.data, "Test")
        self.axes = {ax.get_title(loc="left"): ax for ax in fig.axes}

    def test_equal_scale_path(self):
        ax = next(iter(self.axes.values()))
        self.assertEqual(ax.get_aspect(), 1)
        np.testing.assert_array_equal(ax.lines[0].get_xydata(), [[0, 0], [8, 2]])

    def test_display_units(self):
        for label, expected in [("Heading", 90), ("Steering", 3), ("Pedal commands", 50)]:
            line = self.axes[label].lines[0]
            np.testing.assert_allclose(line.get_ydata(), [0, expected])
        self.assertEqual(self.axes["Steering"].lines[0].get_drawstyle(), "steps-post")
        self.assertAlmostEqual(self.data["yaw_rad"][-1], np.pi / 2)

"""Automated verification of the six-state vehicle plant."""

import unittest
import numpy as np

from vehicle_sim.parameters import VehicleParameters

from vehicle_sim.plant import (
    low_speed_weight,
    resistive_forces,
    state_derivatives,
    apply_state_constraints,
)


class TestVehiclePlant(unittest.TestCase):

    def setUp(self):
        self.p = VehicleParameters()



    # RESISTANCE AND LOW-SPEED WEIGHT TESTS
    def test_resistive_forces(self):
        drag, rolling = resistive_forces(20.0, self.p)

        self.assertAlmostEqual(drag, 161.7)
        self.assertAlmostEqual(rolling, 220.725)

    def test_zero_speed_resistance(self):
        drag, rolling = resistive_forces(0.0, self.p)

        self.assertAlmostEqual(drag, 0.0)
        self.assertAlmostEqual(rolling, 0.0)

    def test_low_speed_resistance(self):
        drag, rolling = resistive_forces(0.5, self.p)

        self.assertAlmostEqual(drag, 0.1010625)
        self.assertAlmostEqual(rolling, 110.3625)

    def test_low_speed_weight(self):
        cases = [
            (-1.0, 0.0),
            (0.0, 0.0),
            (0.5, 0.5),
            (1.0, 1.0),
            (20.0, 1.0),
        ]

        for vx, expected in cases:
            with self.subTest(vx=vx):
                self.assertAlmostEqual(
                    low_speed_weight(vx, self.p),
                    expected,
                )



    # GLOBAL KINEMATICS TESTS
    def test_straight_motion(self):
        state = np.array([0., 0., 0., 20., 0., 0.])

        dx = state_derivatives(state, 0., 0., 0., self.p)

        self.assertAlmostEqual(dx[0], 20.0)
        self.assertAlmostEqual(dx[1], 0.0)
        self.assertAlmostEqual(dx[2], 0.0)

    def test_heading_90_degrees(self):
        state = np.array([0., 0., np.pi / 2, 20., 0., 0.])

        dx = state_derivatives(state, 0., 0., 0., self.p)

        self.assertAlmostEqual(dx[0], 0.0)
        self.assertAlmostEqual(dx[1], 20.0)

    def test_combined_body_velocity(self):
        state = np.array([0., 0., np.pi / 2, 20., 2., 0.2])

        dx = state_derivatives(state, 0., 0., 0., self.p)

        self.assertAlmostEqual(dx[0], -2.0)
        self.assertAlmostEqual(dx[1], 20.0)
        self.assertAlmostEqual(dx[2], 0.2)




    # BODY-FRAME LONGITUDINAL, LATERAL & YAW DYNAMICS TESTS
    def test_coasting_deceleration(self):
        state = np.array([0., 0., 0., 20., 0., 0.])

        dx = state_derivatives(state, 0., 0., 0., self.p)

        self.assertAlmostEqual(dx[3], -0.25495)

    def test_driving_acceleration(self):
        state = np.array([0., 0., 0., 20., 0., 0.])

        dx = state_derivatives(state, 4000., 0., 0., self.p)

        self.assertAlmostEqual(dx[3], 2.41171667, places=6)

    def test_lateral_dynamics(self):
        state = np.array([0., 0., 0., 20., 0., 0.2])

        dx = state_derivatives(state, 0., 6000., 0., self.p)

        self.assertAlmostEqual(dx[4], 0.0)

    def test_yaw_acceleration(self):
        state = np.array([0., 0., 0., 20., 0., 0.])

        dx = state_derivatives(state, 0., 0., 500., self.p)

        self.assertAlmostEqual(dx[5], 0.2)

    def test_rotating_frame_coupling(self):
        p = VehicleParameters(Cd=0.0, Crr=0.0)

        state = np.array([0., 0., 0., 10., 2., 0.5])

        dx = state_derivatives(state, 0., 0., 0., p)

        self.assertAlmostEqual(dx[3], 1.0)
        self.assertAlmostEqual(dx[4], -5.0)

        speed_squared_rate = 2 * (
            state[3] * dx[3] + state[4] * dx[4]
        )

        self.assertAlmostEqual(speed_squared_rate, 0.0)



    # LOW-SPEED DAMPING TESTS
    def test_full_low_speed_damping(self):
        state = np.array([0., 0., 0., 0., 1., 0.2])

        dx = state_derivatives(state, 0., 0., 0., self.p)

        self.assertAlmostEqual(dx[4], -5.0)
        self.assertAlmostEqual(dx[5], -1.0)

    def test_partial_low_speed_damping(self):
        state = np.array([0., 0., 0., 0.5, 1., 0.2])

        dx = state_derivatives(state, 0., 0., 0., self.p)

        self.assertAlmostEqual(dx[4], -2.6)
        self.assertAlmostEqual(dx[5], -0.5)

    def test_negative_motion_damping(self):
        state = np.array([0., 0., 0., 0., -1., -0.2])

        dx = state_derivatives(state, 0., 0., 0., self.p)

        self.assertAlmostEqual(dx[4], 5.0)
        self.assertAlmostEqual(dx[5], 1.0)

    def test_braking_at_rest(self):
        state = np.zeros(6)

        dx = state_derivatives(state, -8000., 0., 0., self.p)

        np.testing.assert_allclose(dx, np.zeros(6), atol=1e-12)



    # STANDSTILL AND STATE CONSTRAINTS TESTS
    # we need state constraints because we want to prevent the vehicle from moving when it's supposed to be stationary.
    def test_reverse_motion_prevention(self):
        state = np.array([5., 2., 0.3, -0.03, 0., 0.])

        result = apply_state_constraints(state, self.p, False)

        self.assertAlmostEqual(result[3], 0.0)

    def test_standstill(self):
        state = np.array([5., 2., 0.3, 0.005, 0.002, 0.003])

        result = apply_state_constraints(state, self.p, False)

        expected = np.array([5., 2., 0.3, 0., 0., 0.])

        np.testing.assert_array_equal(result, expected)

    def test_drive_from_standstill(self):
        state = np.array([0., 0., 0., 0.005, 0., 0.])

        result = apply_state_constraints(state, self.p, True)

        np.testing.assert_array_equal(result, state)

    def test_preserve_lateral_motion(self):
        state = np.array([0., 0., 0., 0., 1., 0.2])

        result = apply_state_constraints(state, self.p, False)

        np.testing.assert_array_equal(result, state)

    def test_total_speed_threshold(self):
        state = np.array([0., 0., 0., 0.008, 0.008, 0.])

        result = apply_state_constraints(state, self.p, False)

        np.testing.assert_array_equal(result, state)

    def test_preserve_rotation(self):
        state = np.array([0., 0., 0., 0., 0., 0.5])

        result = apply_state_constraints(state, self.p, False)

        np.testing.assert_array_equal(result, state)

    def test_original_state_unchanged(self):
        state = np.array([1., 2., 0.3, -0.02, 0., 0.])
        original = state.copy()

        result = apply_state_constraints(state, self.p, False)

        np.testing.assert_array_equal(state, original)
        self.assertFalse(np.shares_memory(state, result))



if __name__ == "__main__":
    unittest.main()
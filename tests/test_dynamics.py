"""Verification of driver inputs, tire forces and vehicle dynamics."""

import unittest
import numpy as np

from vehicle_sim.parameters import VehicleParameters

from vehicle_sim.inputs import (
    validate_inputs,
    longitudinal_force_requests,
)

from vehicle_sim.tires import (
    slip_angles,
    linear_lateral_forces,
    friction_circle,
    axle_forces,
)

from vehicle_sim.dynamics import (
    body_forces,
    vehicle_dynamics,
)


class TestVehicleDynamics(unittest.TestCase):

    def setUp(self):
        self.p = VehicleParameters()

        self.state = np.array([
            0., 0., 0., 20., 0., 0.
        ])




    # DRIVER INPUTS AND FORCE ALLOCATION TESTS
    def test_full_throttle_rwd(self):
        u = np.array([1., 0., 0.])

        forces = longitudinal_force_requests(u, self.p)

        np.testing.assert_allclose(forces, [0., 4000.])

    def test_brake_distribution(self):
        u = np.array([0., 0.6, 0.])

        forces = longitudinal_force_requests(u, self.p)

        np.testing.assert_allclose(forces, [-2880., -1920.])

    def test_awd_distribution(self):
        p = VehicleParameters(front_drive_fraction=0.5)

        forces = longitudinal_force_requests([1., 0., 0.], p)

        np.testing.assert_allclose(forces, [2000., 2000.])

    def test_invalid_inputs(self):
        cases = [
            [-0.1, 0., 0.],
            [1.1, 0., 0.],
            [0., -0.5, 0.],
            [0., 1.5, 0.],
            [0., 0., np.nan],
            [0., 0., np.inf],
            [0., 0.],
        ]

        for u in cases:
            with self.subTest(inputs=u):
                with self.assertRaises(ValueError):
                    validate_inputs(u)

    def test_invalid_force_distribution(self):
        with self.assertRaises(ValueError):
            VehicleParameters(front_drive_fraction=1.5)

        with self.assertRaises(ValueError):
            VehicleParameters(front_brake_fraction=-0.1)



    # SLIP ANGLES AND LINEAR TIRE MODEL TESTS
    def test_zero_slip_angles(self):
        angles = slip_angles(self.state, 0., self.p)

        np.testing.assert_allclose(angles, [0., 0.])

    def test_initial_steering_slip(self):
        delta = np.deg2rad(2)

        angles = slip_angles(self.state, delta, self.p)

        np.testing.assert_allclose(angles, [delta, 0.])

    def test_linear_lateral_force(self):
        delta = np.deg2rad(2)

        Fyf, Fyr = linear_lateral_forces(
            self.state, delta, self.p
        )

        self.assertAlmostEqual(Fyf, 2792.526803, places=5)
        self.assertAlmostEqual(Fyr, 0.0)

    def test_yaw_rate_slip_signs(self):
        state = self.state.copy()
        state[5] = 0.2

        alpha_f, alpha_r = slip_angles(state, 0., self.p)

        self.assertLess(alpha_f, 0.0)
        self.assertGreater(alpha_r, 0.0)

    def test_zero_speed_tire_demand(self):
        state = np.array([0., 0., 0., 0., 1., 0.2])

        forces = linear_lateral_forces(
            state, np.deg2rad(5), self.p
        )

        np.testing.assert_allclose(forces, [0., 0.])



    # FRICTION-CIRCLE VERIFICATION TESTS
    def test_zero_force_demand(self):
        forces = friction_circle(0., 0., 5000., 1.)

        np.testing.assert_allclose(forces, [0., 0.])

    def test_unsaturated_force(self):
        forces = friction_circle(1000., 2000., 5000., 1.)

        np.testing.assert_allclose(forces, [1000., 2000.])

    def test_combined_force_saturation(self):
        Fx, Fy = friction_circle(4000., 4000., 5000., 1.)

        self.assertAlmostEqual(np.hypot(Fx, Fy), 5000.)

        self.assertAlmostEqual(
            Fx, 3535.533906, places=5
        )

        self.assertAlmostEqual(
            Fy, 3535.533906, places=5
        )

    def test_zero_friction(self):
        forces = friction_circle(4000., 3000., 5000., 0.)

        np.testing.assert_allclose(forces, [0., 0.])

    def test_axle_grip_limits(self):
        u = np.array([0., 0.6, np.deg2rad(6)])

        for mu in [0.9, 0.3, 0.0]:

            p = VehicleParameters(mu=mu)

            Fxf, Fyf, Fxr, Fyr = axle_forces(
                self.state, u, p
            )

            with self.subTest(mu=mu):
                self.assertLessEqual(
                    np.hypot(Fxf, Fyf),
                    mu * p.Fzf + 1e-9,
                )

                self.assertLessEqual(
                    np.hypot(Fxr, Fyr),
                    mu * p.Fzr + 1e-9,
                )

    def test_linear_vs_saturated(self):
        u = np.array([0., 0., np.deg2rad(6)])

        linear = axle_forces(
            self.state, u, self.p, saturated=False
        )

        saturated = axle_forces(
            self.state, u, self.p, saturated=True
        )

        self.assertGreater(linear[1], saturated[1])

        self.assertAlmostEqual(
            saturated[1], self.p.mu * self.p.Fzf
        )



    # FORCE TRANSFORMATION TESTS
    def test_zero_steering_transformation(self):
        result = body_forces(
            1000., 2000., 500., 1000., 0., self.p
        )

        expected = [1500., 3000., 800.]

        np.testing.assert_allclose(result, expected)

    def test_90_degree_transformation(self):
        result = body_forces(
            1000., 2000., 0., 0., np.pi / 2, self.p
        )

        expected = [-2000., 1000., 1200.]

        np.testing.assert_allclose(
            result, expected, atol=1e-10
        )




    # COMPLETE VEHICLE DYNAMICS TESTS
    def test_stationary_vehicle(self):
        dx = vehicle_dynamics(
            np.zeros(6), np.zeros(3), self.p
        )

        np.testing.assert_allclose(dx, np.zeros(6))

    def test_full_vehicle_acceleration(self):
        u = np.array([1., 0., 0.])

        dx = vehicle_dynamics(self.state, u, self.p)

        expected = [
            20., 0., 0., 2.41171667, 0., 0.
        ]

        np.testing.assert_allclose(
            dx, expected, atol=1e-7
        )

    def test_full_vehicle_braking(self):
        u = np.array([0., 1., 0.])

        dx = vehicle_dynamics(self.state, u, self.p)

        self.assertAlmostEqual(
            dx[3], -5.58828333, places=6
        )

    def test_positive_steering_response(self):
        u = np.array([0., 0., np.deg2rad(2)])

        dx = vehicle_dynamics(self.state, u, self.p)

        self.assertGreater(dx[4], 0.)
        self.assertGreater(dx[5], 0.)
        self.assertLess(dx[3], 0.)

    def test_steering_symmetry(self):
        delta = np.deg2rad(6)

        left = vehicle_dynamics(
            self.state, [0., 0., delta], self.p
        )

        right = vehicle_dynamics(
            self.state, [0., 0., -delta], self.p
        )

        self.assertAlmostEqual(left[3], right[3])
        self.assertAlmostEqual(left[4], -right[4])
        self.assertAlmostEqual(left[5], -right[5])

    def test_invalid_state(self):
        with self.assertRaises(ValueError):
            vehicle_dynamics(
                np.zeros(5), np.zeros(3), self.p
            )

        with self.assertRaises(ValueError):
            vehicle_dynamics(
                np.full(6, np.nan), np.zeros(3), self.p
            )



if __name__ == "__main__":
    unittest.main()
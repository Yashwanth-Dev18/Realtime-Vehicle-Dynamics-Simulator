"""Verification of numerical integrators and simulation execution."""

import unittest
import numpy as np

from vehicle_sim.parameters import VehicleParameters
from vehicle_sim.integrators import euler_step, rk4_step
from vehicle_sim.simulation import simulate


# REFERENCE MODELS AND INPUT PROFILES
def decay_model(state):
    """First-order exponential decay reference model."""
    return -0.5 * state


def straight_profile(t):
    """Acceleration, coasting and braking maneuver."""

    if t < 10.0:
        return [0.8, 0.0, 0.0]

    if t < 20.0:
        return [0.0, 0.0, 0.0]

    return [0.0, 0.6, 0.0]


def steering_profile(t):
    """Simple step steering reference maneuver."""

    delta = np.deg2rad(2.0) if t >= 0.05 else 0.0

    return [0.3, 0.0, delta]




# NUMERICAL INTEGRATOR TESTS
class TestIntegrators(unittest.TestCase):

    def test_euler_single_step(self):
        state = np.array([20.0])

        result = euler_step(decay_model, state, 0.1)

        self.assertAlmostEqual(result[0], 19.0)

    def test_rk4_single_step(self):
        state = np.array([20.0])

        result = rk4_step(decay_model, state, 0.1)

        expected = 20.0 * np.exp(-0.05)

        self.assertAlmostEqual(result[0], expected, places=6)

    def test_analytical_decay(self):
        dt = 0.01
        state = np.array([20.0])

        for _ in range(500):
            state = rk4_step(decay_model, state, dt)

        expected = 20.0 * np.exp(-2.5)

        self.assertAlmostEqual(state[0], expected, places=9)

    def test_rk4_vs_euler_accuracy(self):
        dt = 0.05

        euler_state = np.array([20.0])
        rk4_state = np.array([20.0])

        for _ in range(100):
            euler_state = euler_step(
                decay_model, euler_state, dt
            )

            rk4_state = rk4_step(
                decay_model, rk4_state, dt
            )

        exact = 20.0 * np.exp(-2.5)

        euler_error = abs(euler_state[0] - exact)
        rk4_error = abs(rk4_state[0] - exact)

        self.assertLess(rk4_error, euler_error)

    def test_integrator_state_preservation(self):
        state = np.array([20.0])
        original = state.copy()

        for integrator in [euler_step, rk4_step]:

            with self.subTest(integrator=integrator.__name__):

                result = integrator(
                    decay_model, state, 0.01
                )

                np.testing.assert_array_equal(state, original)

                self.assertFalse(
                    np.shares_memory(state, result)
                )






# SIMULATION EXECUTION TESTS - TIME GRID, DIMENSIONS AND INITIAL CONDITIONS
class TestSimulation(unittest.TestCase):

    def setUp(self):
        self.p = VehicleParameters()
        self.initial_state = np.zeros(6)

    def test_time_grid(self):
        t, states, inputs, timing = simulate(
            self.initial_state,
            straight_profile,
            self.p,
            dt=0.01,
            duration=1.0,
        )

        self.assertEqual(len(t), 101)

        self.assertAlmostEqual(t[0], 0.0)
        self.assertAlmostEqual(t[-1], 1.0)

        np.testing.assert_allclose(
            np.diff(t), 0.01, rtol=0, atol=1e-12
        )

    def test_history_dimensions(self):
        t, states, inputs, timing = simulate(
            self.initial_state,
            straight_profile,
            self.p,
            dt=0.01,
            duration=1.0,
        )

        self.assertEqual(states.shape, (101, 6))
        self.assertEqual(inputs.shape, (101, 3))

    def test_initial_condition(self):
        initial = np.array([5., 2., 0.3, 10., 0., 0.])

        t, states, inputs, timing = simulate(
            initial,
            straight_profile,
            self.p,
            duration=0.1,
        )

        np.testing.assert_array_equal(states[0], initial)





# COMPLETE LONGITUDINAL MANEUVERS
    def test_longitudinal_maneuver(self):
        t, states, inputs, timing = simulate(
            self.initial_state,
            straight_profile,
            self.p,
            dt=0.01,
            duration=30.0,
        )

        X = states[:, 0]
        vx = states[:, 3]

        # All states must remain finite
        self.assertTrue(np.all(np.isfinite(states)))

        # Forward-only motion
        self.assertTrue(np.all(vx >= 0.0))

        # Position must never decrease
        self.assertTrue(np.all(np.diff(X) >= -1e-12))

        # Acceleration phase
        self.assertTrue(
            np.all(np.diff(vx[:1001]) > 0.0)
        )

        # Coasting phase
        self.assertTrue(
            np.all(np.diff(vx[1000:2001]) < 0.0)
        )

        # Braking phase
        self.assertTrue(
            np.all(np.diff(vx[2000:]) <= 0.0)
        )

        # Vehicle must reach standstill
        self.assertAlmostEqual(vx[-1], 0.0)

        # No lateral motion under symmetric conditions
        np.testing.assert_allclose(
            states[:, [1, 2, 4, 5]],
            0.0,
            atol=1e-12,
        )

        # Position remains fixed after stopping
        stop = np.flatnonzero(
            (t >= 20.0) & (vx == 0.0)
        )[0]

        np.testing.assert_allclose(
            X[stop:], X[stop], rtol=0, atol=1e-12
        )





# INPUT SAMPLING AND STEERING RESPONSE TESTS
    def test_input_sampling(self):
        t, states, inputs, timing = simulate(
            self.initial_state,
            straight_profile,
            self.p,
            dt=0.01,
            duration=20.0,
        )

        np.testing.assert_array_equal(
            inputs[999], [0.8, 0.0, 0.0]
        )

        np.testing.assert_array_equal(
            inputs[1000], [0.0, 0.0, 0.0]
        )

        np.testing.assert_array_equal(
            inputs[1999], [0.0, 0.0, 0.0]
        )

        np.testing.assert_array_equal(
            inputs[2000], [0.0, 0.6, 0.0]
        )

    def test_steering_response(self):
        initial = np.array([0., 0., 0., 20., 0., 0.])

        t, states, inputs, timing = simulate(
            initial,
            steering_profile,
            self.p,
            duration=0.5,
        )

        # Positive steering produces a left turn
        self.assertGreater(states[-1, 1], 0.0)
        self.assertGreater(states[-1, 2], 0.0)
        self.assertGreater(states[-1, 5], 0.0)





# INVALID CONFIGURATION TESTS
    def test_invalid_timestep(self):
        for dt in [0.0, -0.01, np.nan, np.inf]:

            with self.subTest(dt=dt):
                with self.assertRaises(ValueError):

                    simulate(
                        self.initial_state,
                        straight_profile,
                        self.p,
                        dt=dt,
                    )

    def test_invalid_duration(self):
        for duration in [0.0, -1.0, np.nan, np.inf]:

            with self.subTest(duration=duration):
                with self.assertRaises(ValueError):

                    simulate(
                        self.initial_state,
                        straight_profile,
                        self.p,
                        duration=duration,
                    )

    def test_non_integer_time_grid(self):
        with self.assertRaises(ValueError):
            simulate(
                self.initial_state,
                straight_profile,
                self.p,
                dt=0.03,
                duration=1.0,
            )

    def test_negative_initial_speed(self):
        initial = np.array([0., 0., 0., -5., 0., 0.])

        with self.assertRaises(ValueError):
            simulate(
                initial,
                straight_profile,
                self.p,
            )






# TIME-CRITICAL OFFLINE & REAL-TIME EXECUTION TESTS
    def test_offline_timing(self):
        t, states, inputs, timing = simulate(
            self.initial_state,
            straight_profile,
            self.p,
            dt=0.01,
            duration=0.1,
            real_time_execution=False,
        )

        self.assertEqual(timing["steps"], 10)

        self.assertEqual(
            len(timing["execution_ms"]), 10
        )

        self.assertGreater(timing["elapsed_s"], 0.0)
        self.assertGreater(timing["rtf"], 0.0)

        self.assertIsNone(timing["jitter_ms"])
        self.assertIsNone(timing["deadline_misses"])
        self.assertIsNone(timing["lateness_ms"])

    def test_paced_timing(self):
        t, states, inputs, timing = simulate(
            self.initial_state,
            straight_profile,
            self.p,
            dt=0.01,
            duration=0.1,
            real_time_execution=True,
        )

        self.assertEqual(timing["steps"], 10)

        self.assertEqual(
            len(timing["execution_ms"]), 10
        )

        self.assertEqual(
            len(timing["lateness_ms"]), 10
        )

        self.assertEqual(
            len(timing["jitter_ms"]), 9
        )

        self.assertGreaterEqual(
            timing["deadline_misses"], 0
        )

        self.assertLessEqual(
            timing["deadline_misses"], 10
        )

        self.assertTrue(
            np.all(timing["execution_ms"] >= 0.0)
        )





# OFFLINE VERSUS REAL-TIME NUMERICAL EQUIVALENCE TESTS
    def test_offline_paced_equivalence(self):
        initial = np.array([0., 0., 0., 20., 0., 0.])

        offline = simulate(
            initial,
            steering_profile,
            self.p,
            dt=0.01,
            duration=0.2,
            real_time_execution=False,
        )

        paced = simulate(
            initial,
            steering_profile,
            self.p,
            dt=0.01,
            duration=0.2,
            real_time_execution=True,
        )

        # Identical simulation timestamps
        np.testing.assert_array_equal(
            offline[0], paced[0]
        )

        # Identical vehicle state histories
        np.testing.assert_array_equal(
            offline[1], paced[1]
        )

        # Identical driver commands
        np.testing.assert_array_equal(
            offline[2], paced[2]
        )




if __name__ == "__main__":
    unittest.main()
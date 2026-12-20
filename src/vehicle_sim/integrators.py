"""Generic fixed-step numerical integration methods."""

import numpy as np


def euler_step(f, state: np.ndarray, dt: float, *args) -> np.ndarray:
    """Advance the state by one explicit Euler step."""

    derivative = f(state, *args)

    return state + dt * derivative



def rk4_step(f, state: np.ndarray, dt: float, *args) -> np.ndarray:
    """Advance the state by one classical fourth-order RK step."""

    k1 = f(state, *args)

    k2 = f(state + 0.5 * dt * k1, *args)

    k3 = f(state + 0.5 * dt * k2, *args)

    k4 = f(state + dt * k3, *args)

    return state + (dt / 6.0) * (
        k1 + 2.0 * k2 + 2.0 * k3 + k4
    )
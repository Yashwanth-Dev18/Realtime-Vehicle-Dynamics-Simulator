"""Unified vehicle dynamics and body-frame force calculations."""

import numpy as np

from vehicle_sim.parameters import VehicleParameters
from vehicle_sim.plant import state_derivatives
from vehicle_sim.tires import axle_forces


def body_forces(
    Fx_front: float,
    Fy_front: float,
    Fx_rear: float,
    Fy_rear: float,
    delta: float,
    p: VehicleParameters,
) -> tuple[float, float, float]:
    """Transform wheel-frame forces and calculate yaw moment."""

    cos_delta = np.cos(delta)
    sin_delta = np.sin(delta)

    # Rotate front axle forces into the body frame
    Fx_front_body = (
        Fx_front * cos_delta - Fy_front * sin_delta
    )

    Fy_front_body = (
        Fx_front * sin_delta + Fy_front * cos_delta
    )

    # Total body-frame tire forces
    Fx_tires = Fx_front_body + Fx_rear
    Fy = Fy_front_body + Fy_rear

    # Yaw moment about the center of gravity
    Mz = p.lf * Fy_front_body - p.lr * Fy_rear

    return Fx_tires, Fy, Mz




def vehicle_dynamics(
    state: np.ndarray,
    inputs: np.ndarray,
    p: VehicleParameters,
    saturated: bool = True,
) -> np.ndarray:
    """Calculate six-state derivatives from driver inputs.

    State: [X, Y, psi, vx, vy, r]
    Inputs: [throttle, brake, delta]

    Steering angle is expressed in radians.
    """

    state = np.asarray(state, dtype=float)
    inputs = np.asarray(inputs, dtype=float)

    # Validate vehicle state
    if state.shape != (6,):
        raise ValueError("State must contain six elements")

    if not np.all(np.isfinite(state)):
        raise ValueError("State must contain finite values")

    # Calculate wheel-frame tire forces
    Fx_front, Fy_front, Fx_rear, Fy_rear = axle_forces(
        state, inputs, p, saturated
    )

    # Extract steering angle
    delta = inputs[2]

    # Transform forces into the vehicle body frame
    Fx_tires, Fy, Mz = body_forces(
        Fx_front,
        Fy_front,
        Fx_rear,
        Fy_rear,
        delta,
        p,
    )

    # Calculate vehicle state derivatives
    return state_derivatives(
        state,
        Fx_tires,
        Fy,
        Mz,
        p,
    )
"""Axle slip angles and tire force models."""

import numpy as np

from vehicle_sim.parameters import VehicleParameters
from vehicle_sim.plant import low_speed_weight
from vehicle_sim.inputs import longitudinal_force_requests


# SLIP-ANGLE CALCULATION
def slip_angles(
    state: np.ndarray,
    delta: float, # Front wheel steering angle (rad)
    p: VehicleParameters,
) -> tuple[float, float]:
    """Calculate front and rear axle slip angles in radians.

    Longitudinal speed is regularized below the low-speed
    threshold for numerical robustness.
    """

    _, _, _, vx, vy, r = state

    # Regularized longitudinal speed
    vx_effective = max(vx, p.low_speed_threshold)

    # Lateral velocities at the axles
    vy_front = vy + p.lf * r
    vy_rear = vy - p.lr * r

    # Tire slip angles
    alpha_front = delta - np.arctan2(vy_front, vx_effective)
    alpha_rear = -np.arctan2(vy_rear, vx_effective)

    return alpha_front, alpha_rear


# LINEAR TIRE MODEL - LATERAL FORCE DEMAND
def linear_lateral_forces(
    state: np.ndarray,
    delta: float,
    p: VehicleParameters,
) -> tuple[float, float]:
    """Calculate unsaturated lateral force demands in N."""

    vx = state[3]

    # Calculate tire slip angles
    alpha_front, alpha_rear = slip_angles(state, delta, p)

    # Reduce tire demand near standstill
    weight = low_speed_weight(vx, p)

    # Linear cornering stiffness model
    Fy_front = weight * p.Cf * alpha_front
    Fy_rear = weight * p.Cr * alpha_rear

    return Fy_front, Fy_rear


# FRICTION CIRCLE LIMITING
def friction_circle(
    Fx: float,
    Fy: float,
    Fz: float,
    mu: float,
) -> tuple[float, float]:
    """Limit combined axle forces using a friction circle.

    All forces are expressed in the wheel frame.
    """

    # Available tire grip
    force_limit = mu * Fz

    # Magnitude of requested force
    force_norm = np.hypot(Fx, Fy)

    # Avoid division by zero
    if force_norm == 0.0:
        return 0.0, 0.0

    # Proportional force scaling
    scale = min(1.0, force_limit / force_norm)

    Fx_actual = scale * Fx
    Fy_actual = scale * Fy

    return Fx_actual, Fy_actual


# AXLE FORCE CALCULATION
def axle_forces(
    state: np.ndarray,
    inputs: np.ndarray,
    p: VehicleParameters,
    saturated: bool = True,
) -> tuple[float, float, float, float]:
    """Calculate front and rear wheel-frame axle forces.

    Returns:
        Fx_front, Fy_front, Fx_rear, Fy_rear
    """

    # Longitudinal force requests
    Fx_front, Fx_rear = longitudinal_force_requests(inputs, p)

    # Steering angle
    delta = inputs[2]

    # Linear lateral force requests
    Fy_front, Fy_rear = linear_lateral_forces(
        state, delta, p
    )

    # Apply independent axle friction limits
    if saturated:
        Fx_front, Fy_front = friction_circle(
            Fx_front, Fy_front, p.Fzf, p.mu
        )

        Fx_rear, Fy_rear = friction_circle(
            Fx_rear, Fy_rear, p.Fzr, p.mu
        )

    return Fx_front, Fy_front, Fx_rear, Fy_rear
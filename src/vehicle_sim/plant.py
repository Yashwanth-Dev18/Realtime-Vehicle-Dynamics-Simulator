"""Six-state planar vehicle equations of motion."""

import numpy as np
from vehicle_sim.parameters import VehicleParameters


def low_speed_weight(
    vx: float,
    p: VehicleParameters,
) -> float:
    """Return the normal-driving model weight between 0 and 1."""
    # The weight is 0 at standstill and 1 at or above the low-speed threshold.
    # So, when weight is 0, we switch to the low-speed model, and when weight is 1, we use the normal model.

    return float(np.clip(vx / p.low_speed_threshold, 0.0, 1.0)) # Using clipping method



def resistive_forces(
    vx: float,
    p: VehicleParameters,
) -> tuple[float, float]:
    """Return aerodynamic drag and rolling resistance in N."""

    speed = max(vx, 0.0)

    drag = 0.5 * p.rho * p.Cd * p.area * speed**2

    weight = low_speed_weight(speed, p)

    rolling = p.Crr * p.mass * p.g * weight
    # Multiplying the weight helps us transition smoothly between the 
    # low-speed and normal speed models.

    # Basically the weight weakens the rolling resistance at low speeds, 
    # allowing for a more realistic simulation of vehicle dynamics. 
    # So that the vehicle doesn't predict going backward at low speeds or at halt, which is not physically accurate.

    return drag, rolling



def state_derivatives(
    state: np.ndarray,
    Fx_tires: float,
    Fy: float,
    Mz: float,
    p: VehicleParameters,
) -> np.ndarray:
    """Calculate vehicle state derivatives.

    State: [X, Y, psi, vx, vy, r]

    Fx_tires: Total body-frame longitudinal tire force [N].
    Fy: Total body-frame lateral tire force [N].
    Mz: Total yaw moment about the CG [N m].

    Returns:
        [X_dot, Y_dot, psi_dot, vx_dot, vy_dot, r_dot]
    """

    X, Y, psi, vx, vy, r = state

    # Forward-motion constraint
    vx_forward = max(vx, 0.0)

    # Longitudinal resistance
    drag, rolling = resistive_forces(vx_forward, p)

    Fx = Fx_tires - drag - rolling

    # Global kinematics
    cos_psi = np.cos(psi)
    sin_psi = np.sin(psi)

    X_dot = vx_forward * cos_psi - vy * sin_psi
    Y_dot = vx_forward * sin_psi + vy * cos_psi
    psi_dot = r

    # Body-frame dynamics
    vx_dot = Fx / p.mass + r * vy
    vy_dot = Fy / p.mass - r * vx_forward
    r_dot = Mz / p.Iz

    # Low-speed damping of residual lateral and yaw motion
    weight = low_speed_weight(vx_forward, p)
    damping_weight = 1.0 - weight

    vy_dot = vy_dot - damping_weight * vy / p.low_speed_tau
    r_dot = r_dot - damping_weight * r / p.low_speed_tau


    # Prevent backward acceleration at standstill
    if vx <= 0.0:
        vx_dot = max(0.0, vx_dot)

    return np.array([
        X_dot,
        Y_dot,
        psi_dot,
        vx_dot,
        vy_dot,
        r_dot,
    ])



def apply_state_constraints(
    state: np.ndarray,
    p: VehicleParameters,
    drive_requested: bool,
) -> np.ndarray:
    """Enforce forward-only motion and numerical standstill."""

    constrained = state.copy()

    # Prevent unintended reverse motion
    constrained[3] = max(0.0, constrained[3])

    vx, vy, r = constrained[3:6]

    # Total translational speed (resultant velocity of vx and vy)
    speed = np.hypot(vx, vy)

    # Remove negligible residual motion
    if (
        speed < p.stop_speed
        and abs(r) < p.stop_yaw_rate
        and not drive_requested
    ):
        constrained[3:6] = 0.0

    return constrained
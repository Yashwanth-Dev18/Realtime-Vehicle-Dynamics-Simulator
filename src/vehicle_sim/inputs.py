"""Driver input validation and longitudinal force allocation."""

import numpy as np

from vehicle_sim.parameters import VehicleParameters


def validate_inputs(inputs: np.ndarray) -> np.ndarray:
    """Validate throttle, brake and steering commands."""

    u = np.asarray(inputs, dtype=float)

    if u.shape != (3,):
        raise ValueError("Inputs must contain [throttle, brake, delta]")

    if not np.all(np.isfinite(u)):
        raise ValueError("Inputs must contain finite values")

    throttle, brake, delta = u

    if not 0.0 <= throttle <= 1.0:
        raise ValueError("Throttle must be between 0 and 1")

    if not 0.0 <= brake <= 1.0:
        raise ValueError("Brake must be between 0 and 1")

    return u



def longitudinal_force_requests(
    inputs: np.ndarray,
    p: VehicleParameters,
) -> tuple[float, float]:
    """Return requested front and rear longitudinal forces in N."""

    throttle, brake, _ = validate_inputs(inputs)

    # Total requested forces
    drive = throttle * p.max_drive
    braking = brake * p.max_brake

    # Front axle
    Fx_front = (
        p.front_drive_fraction * drive
        - p.front_brake_fraction * braking
    )

    # Rear axle
    Fx_rear = (
        (1.0 - p.front_drive_fraction) * drive
        - (1.0 - p.front_brake_fraction) * braking
    )

    return Fx_front, Fx_rear
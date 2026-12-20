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





# INPUT PROFILES

def acceleration_coast_brake(t: float) -> np.ndarray:
    """Accelerate for 10 s, coast for 10 s, then brake."""
    if t < 10.0:
        return np.array([0.8, 0.0, 0.0])
    if t < 20.0:
        return np.zeros(3)
    return np.array([0.0, 0.6, 0.0])


def step_steering(t: float, steering_deg: float = 2.0) -> np.ndarray:
    """Step the front wheel angle at 1 s."""
    delta = np.deg2rad(steering_deg) if t >= 1.0 else 0.0
    return np.array([0.0, 0.0, delta])


def double_lane_change(t: float, steering_deg: float = 3.0) -> np.ndarray:
    """Open-loop lane-change-style steering with two opposing cycles."""
    amplitude = np.deg2rad(steering_deg)
    if 1.0 <= t < 3.0:
        delta = amplitude * np.sin(np.pi * (t - 1.0))
    elif 4.0 <= t < 6.0:
        delta = -amplitude * np.sin(np.pi * (t - 4.0))
    else:
        delta = 0.0
    return np.array([0.0, 0.0, delta])


def braking_cornering(
    t: float, steering_deg: float = 6.0, brake: float = 0.6
) -> np.ndarray:
    """Steer from 1 s and add braking from 2 s."""
    u = step_steering(t, steering_deg)
    if t >= 2.0:
        u[1] = brake
    return u

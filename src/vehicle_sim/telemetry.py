"""Build sample-aligned vehicle telemetry outside the timed simulation loop."""

import csv
from pathlib import Path

import numpy as np

from vehicle_sim.dynamics import body_forces
from vehicle_sim.parameters import VehicleParameters
from vehicle_sim.plant import state_derivatives
from vehicle_sim.tires import axle_forces, slip_angles


def _utilization(fx, fy, limit):
    """Fraction of available grip. Zero capacity with nonzero demand is infinite."""
    force = np.hypot(fx, fy)
    if limit == 0:
        return 0.0 if force == 0 else np.inf
    return force / limit


def build_telemetry(t, states, inputs, p: VehicleParameters, saturated=True):
    """Return named NumPy columns. Use the same parameters and mode as simulate()."""
    t, states, inputs = (np.asarray(a, dtype=float) for a in (t, states, inputs))
    if t.ndim != 1 or not t.size or states.shape != (t.size, 6) or inputs.shape != (t.size, 3):
        raise ValueError("Expected timestamps (N,), states (N, 6) and inputs (N, 3)")
    if not all(np.isfinite(a).all() for a in (t, states, inputs)) or np.any(np.diff(t) <= 0):
        raise ValueError("Expected finite samples and strictly increasing time")

    X, Y, psi, vx, vy, r = states.T
    throttle, brake, delta = inputs.T
    columns = {
        "time_s": t, "X_m": X, "Y_m": Y, "yaw_rad": psi,
        "vx_mps": vx, "vy_mps": vy, "yaw_rate_radps": r,
        "slip_angle_rad": np.arctan2(vy, vx),
        "throttle": throttle, "brake": brake, "steer_rad": delta,
        "mu": np.full(t.size, p.mu), "saturated": np.full(t.size, int(saturated)),
    }
    names = (
        "alpha_f_rad", "alpha_r_rad", "Fx_front_N", "Fy_front_N",
        "Fx_rear_N", "Fy_rear_N", "front_utilization", "rear_utilization",
        "longitudinal_accel_mps2", "lateral_accel_mps2",
    )
    derived = np.empty((t.size, len(names)))
    for i, (state, u) in enumerate(zip(states, inputs)):
        forces = axle_forces(state, u, p, saturated)
        loads = body_forces(*forces, u[2], p)
        dx = state_derivatives(state, *loads, p)
        # Undo rotating-frame coupling while retaining low-speed damping.
        ax = dx[3] - r[i] * vy[i]
        ay = dx[4] + r[i] * vx[i]
        derived[i] = (
            *slip_angles(state, u[2], p), *forces,
            _utilization(*forces[:2], p.mu * p.Fzf),
            _utilization(*forces[2:], p.mu * p.Fzr),
            ax, ay,
        )
    columns.update(zip(names, derived.T))
    return columns


def export_csv(path, columns):
    """Write a telemetry table, including its final sample, to a UTF-8 CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns.keys())
        writer.writerows(zip(*columns.values(), strict=True))

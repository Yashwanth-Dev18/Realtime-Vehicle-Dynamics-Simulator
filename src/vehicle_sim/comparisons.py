"""Controlled six-second steering experiments and peak response metrics."""

from functools import partial
from pathlib import Path

import numpy as np

from vehicle_sim.integrators import rk4_step
from vehicle_sim.inputs import braking_cornering
from vehicle_sim.parameters import VehicleParameters
from vehicle_sim.plotting import comparison_figure
from vehicle_sim.simulation import simulate
from vehicle_sim.telemetry import build_telemetry, export_csv


def comparison_runs(*, dt=0.01, integrator=rk4_step, real_time_execution=False, on_run=None):
    """Vary one condition per run relative to dry, grip-limited steering."""
    runs = {}
    for label, mu, limited, brake in [
        ("Dry baseline", 0.9, True, 0.0),
        ("Linear demand", 0.9, False, 0.0),
        ("Low grip", 0.3, True, 0.0),
        ("With braking", 0.9, True, 0.6),
    ]:
        p = VehicleParameters(mu=mu)
        profile = partial(braking_cornering, steering_deg=6.0, brake=brake)
        t, x, u, timing = simulate(
            [0, 0, 0, 20, 0, 0], profile, p, duration=6.0, dt=dt,
            saturated=limited, integrator=integrator, real_time_execution=real_time_execution,
        )
        if on_run:
            on_run(label, timing)
        runs[label] = build_telemetry(t, x, u, p, saturated=limited)
    return runs


def peak_summary(runs, start=0.0):
    """Absolute sample maxima from start (inclusive) to the end of each run."""
    rows = []
    for label, d in runs.items():
        mask = d["time_s"] >= start

        def peak(key):
            return np.max(np.abs(d[key][mask]))

        rows.append({
            "case": label, "start_s": start, "end_s": d["time_s"][-1],
            "mu": d["mu"][0], "saturated": d["saturated"][0],
            "peak_abs_ay_mps2": peak("lateral_accel_mps2"),
            "peak_abs_yaw_rate_degps": np.rad2deg(peak("yaw_rate_radps")),
            "peak_abs_sideslip_deg": np.rad2deg(peak("slip_angle_rad")),
            "peak_front_pct": 100 * peak("front_utilization"),
            "peak_rear_pct": 100 * peak("rear_utilization"),
            "final_vx_mps": d["vx_mps"][-1],
        })
    return {key: [row[key] for row in rows] for key in rows[0]}


def save_comparisons(folder="outputs", *, dt=0.01, integrator=rk4_step,
                     real_time_execution=False, on_run=None):
    """Save matched histories, peak tables and a three-panel comparison."""
    folder = Path(folder)
    runs = comparison_runs(dt=dt, integrator=integrator,
                           real_time_execution=real_time_execution, on_run=on_run)
    for label, data in runs.items():
        export_csv(folder / ("compare_" + label.lower().replace(" ", "_") + ".csv"), data)
    export_csv(folder / "comparison_peaks.csv", peak_summary(runs))
    export_csv(folder / "comparison_from_2s.csv", peak_summary(runs, start=2.0))
    method = integrator.__name__.removesuffix("_step").upper()
    comparison_figure(runs, method=method, dt=dt).savefig(folder / "comparisons.png", dpi=150)

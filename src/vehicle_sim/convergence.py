"""Compare vehicle histories at shared timestamps against finer RK4 samples."""

import csv
from functools import partial
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .inputs import acceleration_coast_brake, step_steering, double_lane_change, braking_cornering
from .integrators import euler_step, rk4_step
from .parameters import VehicleParameters
from .simulation import simulate


CASES = [
    ("Straight", acceleration_coast_brake, 0, 30, .9),
    ("Step 2 deg", step_steering, 20, 6, .9),
    ("Lane change", double_lane_change, 20, 8, .9),
    ("Brake + turn", braking_cornering, 20, 8, .9),
    ("Dry 6 deg", partial(step_steering, steering_deg=6), 20, 6, .9),
    ("Low grip 6 deg", partial(step_steering, steering_deg=6), 20, 6, .3),
]


def errors(t, states, reference_t, reference):
    indices = np.rint(t / reference_t[1]).astype(int)
    np.testing.assert_allclose(reference_t[indices], t, atol=1e-10, rtol=0)
    diff = states - reference[indices]
    xy = np.hypot(diff[:, 0], diff[:, 1])
    metrics = dict(max_xy_m=xy.max(), rms_xy_m=np.sqrt(np.mean(xy**2)))
    for key, values in zip(("X_m", "Y_m", "yaw_rad", "vx_mps", "vy_mps", "r_radps"), diff.T):
        metrics["max_abs_" + key] = np.abs(values).max()
    return metrics, xy


def lane_hold_check(folder):
    """Separate steering sampling error from RK4 step error."""
    def held(t):
        # Repeat each 1 ms command on two consecutive half-millisecond ticks.
        return double_lane_change((round(t / .0005) // 2) * .001)

    initial = [0, 0, 0, 20, 0, 0]
    p = VehicleParameters()
    t, x, u, _ = simulate(initial, double_lane_change, p, duration=8, dt=.001)
    rt, ref, ru, _ = simulate(initial, held, p, duration=8, dt=.0005)
    np.testing.assert_array_equal(ru[::2], u)
    np.testing.assert_array_equal(ru[1::2], u[:-1])
    metrics, _ = errors(t, x, rt, ref)
    with (folder / "lane_fixed_hold.csv").open("w", newline="", encoding="utf8") as file:
        csv.writer(file).writerows([metrics.keys(), metrics.values()])
    return metrics


def convergence(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(13, 10), layout="constrained")
    axes = fig.subplots(3, 2).flat
    fig.suptitle("Position error against RK4 at 0.5 ms | shared timestamps", fontsize=16)
    rows = []
    for ax, (case, profile, speed, duration, mu) in zip(axes, CASES):
        print("Checking", case, flush=True)
        args = ([0, 0, 0, speed, 0, 0], profile, VehicleParameters(mu=mu))
        rt, ref, ru, _ = simulate(*args, dt=.0005, duration=duration)
        for solver, name, color in [(euler_step, "Euler", "#c55218"), (rk4_step, "RK4", "#00796f")]:
            for dt, style in [(.05, "-"), (.001, "--")]:
                t, x, u, _ = simulate(*args, dt=dt, duration=duration, integrator=solver)
                np.testing.assert_allclose(u, ru[::round(dt/.0005)], rtol=0, atol=1e-12)
                metrics, xy = errors(t, x, rt, ref)
                rows.append(dict(case=case, solver=name, dt_ms=1000*dt, reference_ms=.5,
                                 **metrics, vy_below_1e_4=metrics["max_abs_vy_mps"] < 1e-4))
                ax.semilogy(t, np.maximum(xy, 1e-13), style, color=color,
                            label=f"{name} {dt*1000:g} ms")
        ax.set(title=case, xlabel="Time (s)", ylabel="XY error (m, floor 1e-13)")
        ax.grid(alpha=.22)
        ax.legend(ncol=2, fontsize=8)
    with (folder / "convergence.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig.savefig(folder / "convergence.png", dpi=150)
    lane_hold_check(folder)


if __name__ == "__main__":
    convergence("outputs/verification")

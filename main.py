"""Run vehicle maneuvers and generate telemetry and figures."""

import argparse
from functools import partial
from pathlib import Path

from vehicle_sim.comparisons import save_comparisons
from vehicle_sim.inputs import (
    acceleration_coast_brake, braking_cornering, double_lane_change, step_steering,
)
from vehicle_sim.integrators import euler_step, rk4_step
from vehicle_sim.parameters import VehicleParameters
from vehicle_sim.plotting import save_maneuver_plot
from vehicle_sim.simulation import simulate
from vehicle_sim.telemetry import build_telemetry, export_csv


# Output stem, title, commands, initial speed (m/s), duration (s), friction.
SCENARIOS = {
    "straight": ("straight", "Acceleration, coast and braking",
                 acceleration_coast_brake, 0, 30, 0.9),
    "step": ("step_2deg", "Step steering (2 deg)", step_steering, 20, 6, 0.9),
    "lane-change": ("double_lane_change", "Double lane change",
                    double_lane_change, 20, 8, 0.9),
    "cornering": ("braking_cornering", "Braking while cornering",
                  braking_cornering, 20, 8, 0.9),
    "dry": ("step_6deg_dry", "Step steering (6 deg)",
            partial(step_steering, steering_deg=6), 20, 6, 0.9),
    "low-grip": ("step_6deg_low_grip", "Step steering (6 deg)",
                 partial(step_steering, steering_deg=6), 20, 6, 0.3),
}
SOLVERS = {"rk4": rk4_step, "euler": euler_step}


def report(name, timing):
    print(f"{name}: {timing['steps']} steps, {timing['elapsed_s']:.3f} s wall, "
          f"RTF {timing['rtf']:.3f}", end="")
    if timing["real_time_execution"]:
        print(f", {timing['deadline_misses']} missed deadlines", end="")
    print(flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["all", *SCENARIOS, "comparison"], default="all")
    parser.add_argument("--solver", choices=SOLVERS, default="rk4")
    parser.add_argument("--dt", type=float, default=0.01, help="Step in seconds (default 0.01)")
    parser.add_argument("--real-time", action="store_true", help="Pace steps against wall time")
    parser.add_argument("--output", type=Path, default=Path("outputs"), help="Report directory")
    args = parser.parse_args(argv)
    options = dict(dt=args.dt, integrator=SOLVERS[args.solver], real_time_execution=args.real_time)
    print(f"{args.solver.upper()}, dt={args.dt:g} s, output: {args.output}")
    try:
        for name, (stem, title, profile, speed, duration, mu) in SCENARIOS.items():
            if args.scenario not in ("all", name):
                continue
            p = VehicleParameters(mu=mu)
            t, x, u, timing = simulate([0, 0, 0, speed, 0, 0], profile, p,
                                        duration=duration, **options)
            report(name, timing)
            data = build_telemetry(t, x, u, p)
            export_csv(args.output / f"{stem}.csv", data)
            save_maneuver_plot(data, title, args.output / f"{stem}.png",
                               low_speed_threshold=p.low_speed_threshold)
        if args.scenario in ("all", "comparison"):
            save_comparisons(args.output, on_run=report, **options)
    except (ValueError, FloatingPointError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

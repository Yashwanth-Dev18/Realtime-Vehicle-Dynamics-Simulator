"""Run numerical verification and soft real-time experiments independently or together."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .benchmark import benchmark
from .convergence import convergence
from .integrators import euler_step, rk4_step
from .parameters import VehicleParameters
from .plant import state_derivatives


def bicycle_check(dt=.01):
    """Match the Day 6 small-angle, constant-speed, unsaturated assumptions."""
    p = VehicleParameters(Cd=0, Crr=0)
    v = 20.
    m, iz, a, b, cf, cr = p.mass, p.Iz, p.lf, p.lr, p.Cf, p.Cr
    A = np.array([[-(cf+cr)/(m*v), (b*cr-a*cf)/(m*v)-v],
                  [(b*cr-a*cf)/(iz*v), -(a*a*cf+b*b*cr)/(iz*v)]])
    B = np.array([cf/m, a*cf/iz])

    def matrix(x, delta):
        return A @ x + B * delta

    def forces(x, delta):
        vy, r = x
        front = cf * (delta - (vy+a*r)/v)
        rear = -cr * (vy-b*r)/v
        state = np.array([0, 0, 0, v, vy, r])
        return state_derivatives(state, 0, front+rear, a*front-b*rear, p)[4:]

    t = np.arange(round(6/dt)+1)*dt
    histories = []
    for model in (forces, matrix):
        x = np.zeros((len(t), 2))
        for i, time in enumerate(t[:-1]):
            x[i+1] = rk4_step(model, x[i], dt, np.deg2rad(2) if time >= 1 else 0.)
        histories.append(x)
    return t, *histories


def amplification(z, method):
    """One-step multiplier for x' = lambda*x, with z = lambda*dt."""
    if method == "Euler":
        return 1 + z
    if method == "RK4":
        return 1 + z + z**2/2 + z**3/6 + z**4/24
    raise ValueError(method)


def analytical(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    p = VehicleParameters(Cd=0, Crr=0)
    rows = []
    fig = Figure(figsize=(13, 10), layout="constrained")
    decay, path, circle, stability, lateral, yaw = fig.subplots(3, 2).flat
    fig.suptitle("Equation checks | five-second analytical runs and six-second bicycle test")
    for step, name, color in [(euler_step, "Euler", "#c55218"), (rk4_step, "RK4", "#00796f")]:
        for h, style in [(.05, "-"), (.001, "--")]:
            t = np.arange(round(5/h)+1)*h
            label = f"{name} {1000*h:g} ms"
            x = np.zeros((len(t), 2))
            x[0, 1] = 20
            for i in range(len(t)-1):
                x[i+1] = step(lambda s: np.array([s[1], -.5*s[1]]), x[i], h)
            exact = np.exp(-.5*t)
            error = abs(x[:, 1]-20*exact)
            rows.extend([(label, "decay_position", "m", max(abs(x[:, 0]-40*(1-exact)))),
                         (label, "decay_speed", "m/s", max(error))])
            decay.semilogy(t, np.maximum(error, 1e-15), style, color=color, label=label)
            for r in (0., .5):
                psi = 0 if r else np.pi/6
                y = np.zeros((len(t), 6))
                y[0] = [0, 0, psi, 10, 0, r]
                for i in range(len(t)-1):
                    y[i+1] = step(state_derivatives, y[i], h, 0, p.mass*10*r, 0, p)
                if r:
                    xy = np.column_stack((20*np.sin(r*t), 20*(1-np.cos(r*t))))
                    radius = np.hypot(y[:, 0], y[:, 1]-20)
                    rows.append((label, "radius", "m", max(abs(radius-20))))
                else:
                    xy = np.outer(t, [10*np.cos(psi), 10*np.sin(psi)])
                err = np.linalg.norm(y[:, :2]-xy, axis=1)
                rows.append((label, "circle" if r else "straight", "m", max(err)))
                if r:
                    circle.semilogy(t, np.maximum(err, 1e-15), style, color=color)
                if h == .05:
                    path.plot(*y[:, :2].T, color=color)
                    if name == "RK4":
                        path.plot(*xy.T, "k:", lw=1.5)
        dt = np.linspace(0, 6, 301)
        stability.plot(dt, abs(amplification(-.5*dt, name)), color=color, label=name)
    stability.axhline(1, color="black", ls=":", label="Decay boundary")
    stability.plot(dt, np.exp(-.5*dt), "k--", label="Exact decay")
    stability.legend(fontsize=8)
    decay.legend(fontsize=8, ncol=2)
    path.set_aspect("equal", adjustable="datalim")
    t, f, ab = bicycle_check()
    for i, ax in enumerate((lateral, yaw)):
        ax.plot(t, f[:, i], label="Force", color="#00796f", lw=3)
        ax.plot(t, ab[:, i], "--", label="Matrix", color="#c55218")
        ax.legend()
        rows.append(("RK4 10 ms", ("bicycle_vy", "bicycle_yaw_rate")[i],
                     ("m/s", "rad/s")[i], max(abs(f[:, i]-ab[:, i]))))
    for ax, title, xlabel, ylabel in [
        (decay, "Decay speed error (floor 1e-15)", "Time (s)", "Absolute error (m/s)"),
        (path, "50 ms trajectories | dotted exact", "X (m)", "Y (m)"),
        (circle, "Circular position error (same legend as decay)", "Time (s)", "XY error (m)"),
        (stability, "Scalar stability at lambda = -0.5 /s", "Step (s)", "Multiplier magnitude"),
        (lateral, "Linear bicycle at 20 m/s", "Time (s)", "Lateral speed (m/s)"),
        (yaw, "Linear bicycle at 20 m/s", "Time (s)", "Yaw rate (rad/s)")]:
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=.22)
    with (folder / "analytical_errors.csv").open("w", newline="", encoding="utf8") as file:
        csv.writer(file).writerows([("method", "check", "unit", "max_abs_error"), *rows])
    with (folder / "stability.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.writer(file)
        writer.writerow(["solver", "step_s", "multiplier", "exact", "asymptotically_stable"])
        for method in ("Euler", "RK4"):
            for h in (.001, .05, 1., 4., 5., 6.):
                value = amplification(-.5*h, method)
                writer.writerow([method, h, value, np.exp(-.5*h), abs(value)<1])
    fig.savefig(folder / "analytical.png", dpi=150)
    np.testing.assert_allclose(f, ab, atol=1e-12, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["analytical", "convergence", "timing"])
    parser.add_argument("--output", type=Path, default=Path("outputs/verification"))
    args = parser.parse_args()
    for name, run in [("analytical", analytical), ("convergence", convergence), ("timing", benchmark)]:
        if args.only in (None, name):
            print("Running", name, flush=True)
            run(args.output)
    print("Reports:", args.output.resolve())


if __name__ == "__main__":
    main()

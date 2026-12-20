"""Static engineering reports for one simulation run at a time."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


INK = "#162e46"
TEAL = "#00796f"
ORANGE = "#c55218"
BLUE = "#375ec1"


def maneuver_figure(data, title, *, low_speed_threshold=1.0):
    """Plot build_telemetry() columns. Display angles in degrees and time in seconds."""
    t = data["time_s"]
    fig = Figure(figsize=(14, 17), facecolor="#f4f7fa")
    fig.text(.07, .965, title, size=23, weight="bold", color=INK)
    mode = "Grip limited" if data["saturated"][0] else "Unlimited demand"
    fig.text(.07, .943, f'{mode}    /    μ = {data["mu"][0]:g}    /    '
             f'{t[-1] - t[0]:g} s    /    {len(t):,} samples', color=INK, size=12)
    speed = np.hypot(data["vx_mps"], data["vy_mps"])
    fig.text(.97, .963, f"{speed.max():.2f} m/s", ha="right", size=19, color=TEAL)
    fig.text(.97, .943, "Peak speed", ha="right", color=INK)
    axes = fig.subplots(6, 2).ravel()
    fig.subplots_adjust(left=.07, right=.97, top=.902, bottom=.05,
                        hspace=.65, wspace=.21)

    def panel(ax, label, unit):
        ax.set_title(label, loc="left", color=INK, fontsize=12, weight="bold", pad=10)
        ax.set_ylabel(unit, color=INK)
        ax.spines[:].set_visible(False)
        ax.grid(color="#dde6ed", linewidth=.8)
        ax.tick_params(length=0, pad=5, colors=INK, labelsize=9)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.margins(y=.12)

    path = axes[0]
    panel(path, "Trajectory  ·  equal scale", "Y (m)")
    x, y = data["X_m"], data["Y_m"]
    path.plot(x, y, color=TEAL, lw=2)
    for i, marker, label, color in [(0, "o", "Start", BLUE), (-1, "s", "End", ORANGE)]:
        path.plot(x[i], y[i], marker, color=color, label=label)
    path.set_aspect("equal", adjustable="datalim")
    path.set_xlabel("X (m)", color=INK)
    path.legend(loc="lower right", fontsize=8, ncol=2)

    # Keep lateral displacement visible on long, nearly straight paths.
    degrees = 180 / np.pi
    panels = [
        ("Global lateral position", "Y (m)", 1, [("Y_m", "")]),
        ("Pedal commands", "%", 100, [("throttle", "Throttle"), ("brake", "Brake")]),
        ("Steering", "deg", degrees, [("steer_rad", "")]),
        ("Longitudinal velocity", "m/s", 1, [("vx_mps", "")]),
        ("Lateral velocity", "m/s", 1, [("vy_mps", "")]),
        ("Heading", "deg", degrees, [("yaw_rad", "")]),
        ("Yaw rate", "deg/s", degrees, [("yaw_rate_radps", "")]),
        ("Body acceleration", "m/s²", 1, [("longitudinal_accel_mps2", "Longitudinal"),
                                          ("lateral_accel_mps2", "Lateral")]),
        ("Body sideslip", "deg", degrees, [("slip_angle_rad", "")]),
        ("Axle slip angles", "deg", degrees, [("alpha_f_rad", "Front"), ("alpha_r_rad", "Rear")]),
        ("Grip utilization", "%", 100, [("front_utilization", "Front"), ("rear_utilization", "Rear")]),
    ]
    for ax, (label, unit, factor, signals) in zip(axes[1:], panels, strict=True):
        panel(ax, label, unit)
        ax.set_xlim(t[0], t[-1])
        for (key, name), color, style in zip(signals, [TEAL, ORANGE], ["-", "--"]):
            values = data[key] * factor
            if not np.isfinite(values).all():
                raise ValueError(f"Cannot plot nonfinite {key}")
            draw = "steps-post" if key in ("throttle", "brake", "steer_rad") else "default"
            ax.plot(t, values, color=color, ls=style, lw=1.8, label=name, drawstyle=draw)
        if len(signals) > 1:
            ax.legend(loc="lower right", bbox_to_anchor=(1, 1.01), ncol=2,
                      frameon=False, fontsize=9, borderaxespad=0)
    if np.any(data["vx_mps"] < low_speed_threshold):
        ax = axes[9]
        ax.fill_between(t, 0, 1, where=data["vx_mps"] < low_speed_threshold,
                        transform=ax.get_xaxis_transform(), color="#f5d490", alpha=.55)
        ax.text(1, 1.07, f"Shaded: vx < {low_speed_threshold:g} m/s",
                transform=ax.transAxes, ha="right", fontsize=9, color=INK)
    axes[2].set_ylim(-5, 105)
    axes[-1].axhline(100, color=INK, ls=":", lw=1.4)
    axes[-1].set_ylim(-5, max(110, axes[-1].get_ylim()[1]))
    for ax in axes[-2:]:
        ax.set_xlabel("Simulation time (s)", color=INK)
    axes[1].set_xlabel("Simulation time (s)", color=INK)
    return fig


def save_maneuver_plot(data, title, path, *, low_speed_threshold=1.0):
    """Save a single report after the simulation has finished."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = maneuver_figure(data, title, low_speed_threshold=low_speed_threshold)
    fig.savefig(path, dpi=150)
    return path


def comparison_figure(runs, *, method="RK4", dt=0.01):
    """Overlay the same baseline in each column with shared scales by row."""
    fig = Figure(figsize=(16, 16), facecolor="#f4f7fa")
    axes = fig.subplots(6, 3, sharex=True, sharey="row")
    fig.subplots_adjust(left=.075, right=.97, top=.86, bottom=.075,
                        hspace=.42, wspace=.12)
    fig.text(.075, .955, "Steering response at 20 m/s initial speed",
             color=INK, fontsize=23, weight="bold")
    fig.text(.075, .925, f"6 deg step at 1 s   /   {method}, {1000 * dt:g} ms   /   "
             "Dry baseline: grip limited, friction 0.9, no pedals", color=INK, fontsize=13)
    rows = [
        ("Longitudinal speed (m/s)", "vx_mps", 1),
        ("Lateral acceleration (m/s²)", "lateral_accel_mps2", 1),
        ("Yaw rate (deg/s)", "yaw_rate_radps", 180 / np.pi),
        ("Body sideslip (deg)", "slip_angle_rad", 180 / np.pi),
        ("Front grip (%)", "front_utilization", 100),
        ("Rear grip (%)", "rear_utilization", 100),
    ]
    cases = [("Tire model", "Linear demand"), ("Road friction", "Low grip"),
             ("Braking in a turn", "With braking")]
    for col, (title, case) in enumerate(cases):
        top = axes[0, col]
        top.set_title(title, fontsize=15, color=INK, weight="bold", pad=36)
        for row, (name, key, scale) in enumerate(rows):
            ax = axes[row, col]
            ax.spines[:].set_visible(False)
            ax.grid(color="#dde6ed")
            ax.tick_params(length=0, pad=5, colors=INK)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.axvline(2 if col == 2 else 1, color="#8998a9", ls=":", lw=1.5)
            if row >= 4:
                ax.axhline(100, color=INK, ls=":", lw=1.5)
            for label, color, style in [("Dry baseline", TEAL, "-"), (case, ORANGE, "--")]:
                data = runs[label]
                ax.plot(data["time_s"], data[key] * scale, color=color, ls=style,
                        lw=2, label=label)
            if col == 0:
                ax.set_ylabel(name, color=INK, fontsize=11)
        top.legend(loc="lower center", bbox_to_anchor=(.5, 1), frameon=False, ncol=2)
        axes[-1, col].set_xlabel("Simulation time (s)")
    axes[0, 0].set_xlim(0, 6)
    fig.text(.075, .022, "Low grip: friction 0.3    /    Braking: 60% from 2 s    /    "
             "Above 100%: requested force exceeds available grip", color=INK, fontsize=12)
    return fig

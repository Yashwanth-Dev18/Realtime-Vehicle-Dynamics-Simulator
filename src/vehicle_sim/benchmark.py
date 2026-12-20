"""Repeated soft real-time measurements of the six-state RK4 loop."""

import csv
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .parameters import VehicleParameters
from .simulation import simulate


def driver(t):
    return [0.3, 0.0, np.deg2rad(2.0) if t >= 1.0 else 0.0]


def stats(values, name):
    """Report magnitudes for jitter, and elapsed times for execution."""
    return {f"{name}_{key}_ms": value for key, value in zip(
        ("mean", "p50", "p95", "p99", "max"),
        [np.mean(values), *np.percentile(values, [50, 95, 99, 100])]
    )}


def summarize(m, repeat):
    paced = m["real_time_execution"]
    row = dict(hz=m["frequency_hz"], mode="paced" if paced else "offline",
               repeat=repeat, steps=m["steps"], elapsed_s=m["elapsed_s"],
               rtf=m["rtf"], misses=m["deadline_misses"])
    row.update(stats(m["execution_ms"], "execution"))
    if paced:
        row["miss_pct"] = 100 * row["misses"] / row["steps"]
        row.update(stats(abs(m["jitter_ms"]), "abs_jitter"))
        row.update(stats(m["lateness_ms"], "lateness"))
    return row


def benchmark(folder, repeats=3):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    env = dict(utc=datetime.now(timezone.utc).isoformat(), system=platform.platform(),
               cpu=platform.processor(), logical_cpus=os.cpu_count(),
               python=platform.python_version(), numpy=np.__version__, repeats=repeats,
               duration_s=5, solver="RK4", initial_vx_mps=20, throttle=0.3,
               steering_step_deg=2, step_time_s=1, brake=0)
    (folder / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf8")
    rows = []
    fig = Figure(figsize=(12, 8), layout="constrained")
    axes = fig.subplots(2, 2)
    fig.suptitle("Paced RK4 loop | pooled samples across repeats", fontsize=16)
    for i, hz in enumerate((100, 1000)):
        samples = []
        for trial in range(1, repeats + 1):
            for paced in (False, True):
                result = simulate([0, 0, 0, 20, 0, 0], driver, VehicleParameters(),
                                  dt=1/hz, duration=5, real_time_execution=paced)
                m = result[-1]
                rows.append(summarize(m, trial))
                if not paced:
                    baseline = result[:3]
                    continue
                for a, b in zip(baseline, result[:3]):
                    np.testing.assert_array_equal(a, b)
                samples.append(m)
                print(f"{hz} Hz run {trial}: {m['deadline_misses']}/{m['steps']} missed", flush=True)
        for ax, key, label, boundary in zip(axes[i], ["execution_ms", "jitter_ms"],
                                           ["Execution", "Signed period jitter"], [1000/hz, 0]):
            values = np.concatenate([s[key] for s in samples])
            ax.hist(values, bins=80, log=True, color="#00796f")
            ax.axvline(boundary, color="#c55218", ls="--", label=f"{boundary:g} ms")
            ax.set(title=f"{hz} Hz | {label}", xlabel="Time (ms)", ylabel="Steps (log count)")
            ax.legend()
    with (folder / "timing.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)
    fig.savefig(folder / "timing.png", dpi=150)


if __name__ == "__main__":
    benchmark("outputs/verification")

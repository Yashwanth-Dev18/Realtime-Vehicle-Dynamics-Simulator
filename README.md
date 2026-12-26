# Real-Time Vehicle Dynamics Simulator

How much cornering response remains when braking uses part of the available
tire grip? This Python simulator combines a six-state planar vehicle model,
a two-DOF lateral bicycle model and independent axle friction limits.
Run six maneuvers, inspect 23 telemetry channels and compare Euler with
RK4 in offline or soft real-time operation.

**Cycle 1** | [Measured results](#measured-results) | [Architecture](#architecture) | [Equations](#vehicle-model)

![Equal-scale trajectory, driver commands and measured responses for a double lane-change-style input](docs/results/double_lane_change.png)

## Installation

Tested with Python 3.11.5 on Windows. From the repository root in PowerShell,
create an environment and install the package with NumPy and Matplotlib.
The [version snapshot](docs/requirements-tested.txt) records the runtime
packages used for the archived experiments.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

## Run the simulator

From the repository root with the virtual environment active, generate
the six maneuver reports and the matched comparison in one command.

```powershell
python main.py
```

The default run uses offline RK4 at 10 ms and writes 12 CSV files and
seven PNG reports to `outputs/`. Repeated runs replace files of the same
name. Use a separate output directory to keep experiments.

```powershell
python main.py --scenario straight
python main.py --scenario cornering
python main.py --scenario lane-change
python main.py --scenario comparison --solver euler --dt 0.005 --output outputs/euler
python main.py --scenario step --real-time
python main.py --help
```

Other scenario choices are `dry`, `low-grip` and `all` (default).
`cornering` includes braking. The solver options are `rk4` and `euler`.
Use a positive step in seconds that divides the chosen duration and
aligns with input transitions. The console reports loop time and RTF
for each run, plus missed deadlines when pacing is enabled. Export and
plotting happen after each timed run.

## Measured results

The [archived tables and plots](docs/results/) accompany the implementation
at `e06540f`. They describe this educational model and one Windows machine.

| Experiment | Observation | Interpretation |
|---|---|---|
| 6° steering at 20 m/s | Peak lateral acceleration fell from 8.80 to 2.93 m/s² as friction dropped from 0.9 to 0.3 | Available grip limited the response |
| Dry 6° turn, 50 ms steps | Maximum XY difference from 0.5 ms RK4 was 3.337 m for Euler and 0.0367 m for RK4 | A finite trajectory can still have large position error |
| Three 5 s paced trials per rate | 9/1,500 missed deadlines at 100 Hz and 2,021/15,000 at 1,000 Hz | Average pacing alone cannot establish deadline compliance |

[Steering comparison](docs/results/comparisons.png) | [Analytical checks](docs/results/analytical.png) | [Trajectory errors](docs/results/convergence.png) | [Timing histograms](docs/results/timing.png)

## Architecture

```mermaid
flowchart TD
    A["Scenario and parameters"] --> B["Sample driver at tick k"]
    B --> C["Euler or RK4"]
    C -->|"1 or 4 evaluations with held input"| D["Axle slip and tire demands"]
    D --> E["Grip limits and body-frame forces"]
    E --> F["Six state derivatives"]
    F --> G["Weighted state update"]
    G --> H["Apply constraints and store state"]
    H -->|"Next tick"| B
    H -->|"After final tick"| I["Telemetry and timing summaries"]
    I --> J["CSV and PNG reports"]
```

[main.py](main.py) selects runs. In [src/vehicle_sim](src/vehicle_sim/),
`simulation.py` schedules ticks and `integrators.py` advances the state.
`dynamics.py` joins `inputs.py`, `tires.py` and `plant.py` using
`parameters.py`. Telemetry, plots and comparisons run outside the timed
loop. [Tests](tests/) cover components and complete runs.

### Scope and limits

The model assumes level roads, static axle loads, direct force requests,
instantaneous tire response and forward motion. Low-speed damping is a
numerical approximation. It omits load transfer, drivetrain dynamics,
reverse driving and detailed contact physics. Parameters have not been
calibrated against measured vehicle data. Deadline results are specific
to the recorded workload and operating system.

## Vehicle Model

The vehicle plant uses six states representing global
position, heading, body-frame velocities and yaw rate.

### State vector

```math
\mathbf{x} = [X, Y, \psi, v_x, v_y, r]^T
```

### Driver input vector

```math
\mathbf{u} = [\mathrm{throttle}, \mathrm{brake}, \delta]^T
```

Throttle and brake are independent commands in $[0,1]$. Both may be
active at once. Steering is the front wheel angle in radians. All three
inputs must be finite.

### Coordinate conventions

- Body x-axis points forward.
- Body y-axis points left.
- Body z-axis points upward.
- Positive yaw and steering are counterclockwise.
- SI units and radians are used internally.

## Driver Inputs and Tire Forces

### Longitudinal force allocation

The default configuration uses rear-wheel drive and a 60% front, 40% rear
brake split. Both fractions are configurable. Let $d$ be the front drive
fraction and $b$ the front brake fraction. For requested drive force $D$
and braking magnitude $B$, the wheel-frame demands in newtons are

```math
\begin{aligned}
D &= 4000\,\mathrm{throttle}, & B &= 8000\,\mathrm{brake} \\
F_{xf}^{\ast} &= dD-bB, & F_{xr}^{\ast} &= (1-d)D-(1-b)B.
\end{aligned}
```

The coefficients above are the nominal force limits. At 60% braking
with zero throttle, the axles request -2880 N front and -1920 N rear.

### Slip angles and linear lateral demand

The model uses the axle velocities at the front and rear contact points.
Below the low-speed threshold, it bounds the denominator and fades lateral
demand with the weight $w$ defined under longitudinal resistance.

```math
\begin{aligned}
v_e &= \max(v_x,v_{\mathrm{threshold}}) \\
\alpha_f &= \delta-\mathrm{atan2}(v_y+l_f r,v_e) \\
\alpha_r &= -\mathrm{atan2}(v_y-l_r r,v_e) \\
F_{yf}^{\ast} &= w C_f\alpha_f,\qquad F_{yr}^{\ast} = w C_r\alpha_r.
\end{aligned}
```

### Combined grip limit

Each axle has its own friction circle in the wheel frame. Static loads
are $F_{zf}=mgl_r/(l_f+l_r)$ and $F_{zr}=mgl_f/(l_f+l_r)$.
For each axle, the model scales both requested components together
to preserve the force direction.

```math
\begin{aligned}
q &= \sqrt{(F_x^{\ast})^2+(F_y^{\ast})^2} \\
s &= \min(1,\mu F_z/q) \quad (q>0) \\
(F_x,F_y) &= s(F_x^{\ast},F_y^{\ast}).
\end{aligned}
```

Zero demand returns zero force. At 20 m/s with no lateral velocity or
yaw rate, 6 deg steering and no pedal input, the front lateral demand is
8377.58 N. The default grip limit reduces it to 7567.71 N at $\mu=0.9$.

### Wheel-to-body transformation

The rear wheels align with the body. Rotating the delivered front forces
by the steering angle gives the total tire forces and yaw moment about
the center of gravity.

```math
\begin{aligned}
F_{xf,b} &= F_{xf}\cos\delta-F_{yf}\sin\delta \\
F_{yf,b} &= F_{xf}\sin\delta+F_{yf}\cos\delta \\
F_{x,\mathrm{tires}} &= F_{xf,b}+F_{xr} \\
F_y &= F_{yf,b}+F_{yr} \\
M_z &= l_f F_{yf,b}-l_r F_{yr}.
\end{aligned}
```

## Vehicle Equations of Motion

The plant accepts the current state, the total body-frame tire forces
and the yaw moment about the center of gravity. It returns derivatives
in state-vector order. The unified function maps driver commands to these
loads before evaluating the equations. Set `saturated=False` to bypass
the friction circles for comparison. Low-speed attenuation still applies.

```python
import numpy as np
from vehicle_sim.dynamics import vehicle_dynamics
from vehicle_sim.parameters import VehicleParameters

state = np.array([0., 0., 0., 20., 0., 0.])
inputs = np.array([0., 0.6, np.deg2rad(6)])
dx = vehicle_dynamics(state, inputs, VehicleParameters())
```

### Global kinematics

The plant uses forward speed $v = \max(v_x, 0)$ throughout the equations.

```math
\begin{aligned}
\dot X &= v\cos\psi - v_y\sin\psi \\
\dot Y &= v\sin\psi + v_y\cos\psi \\
\dot\psi &= r
\end{aligned}
```

### Longitudinal resistance

The weight $w$ increases linearly from zero at rest to one at the
low-speed threshold. This reduces rolling resistance near zero speed.

```math
\begin{aligned}
w &= \min(1, v/v_{\mathrm{threshold}}) \\
F_{\mathrm{drag}} &= \frac{1}{2} \rho C_d A v^2 \\
F_{\mathrm{roll}} &= C_{rr}mgw \\
F_x &= F_{x,\mathrm{tires}} - F_{\mathrm{drag}} - F_{\mathrm{roll}}
\end{aligned}
```

### Body-frame dynamics

The terms containing $1-w$ damp lateral motion and yaw below the
threshold. At and above the threshold, both damping terms vanish.

```math
\begin{aligned}
\dot v_x &= F_x/m + rv_y \\
\dot v_y &= F_y/m - rv - (1-w)v_y/\tau \\
\dot r &= M_z/I_z - (1-w)r/\tau
\end{aligned}
```

The body axes rotate with the vehicle. Physical lateral acceleration
is $a_y = \dot v_y + rv$, which includes the low-speed damping contribution.

### Forward motion and standstill

| Parameter | Value |
|---|---:|
| Low-speed threshold | 1.0 m/s |
| Damping time constant | 0.2 s |
| Standstill speed tolerance | 0.01 m/s |
| Standstill yaw-rate tolerance | 0.01 rad/s |

When $v_x \le 0$, the plant clamps negative longitudinal acceleration
in the state derivative to zero. A separate function, `apply_state_constraints`,
runs after each complete integration step. It clamps
negative forward speed to zero, then clears all three motion states
only when all three conditions hold.

- Translational speed $\sqrt{v_x^2+v_y^2}$ is below 0.01 m/s.
- Absolute yaw rate is below 0.01 rad/s.
- The driver requests no propulsion.

Position and heading remain unchanged. These low-speed rules approximate
settling and exclude reverse driving, static friction and detailed tire
contact physics.

## Fixed-step simulation

For a step size $h$ and duration $T$, the runner requires an integer
number of steps $N=T/h$. It samples the driver at $t_k=kh$ and holds
that command fixed throughout the step, including every RK4 stage.
Write $f_k(x)$ for the plant derivatives with that command and the
chosen vehicle parameters.

**Explicit Euler** evaluates the plant once per step.

```math
x_{k+1}=x_k+h f_k(x_k)
```

**Classical RK4** is the default. It evaluates the plant at four states.

```math
\begin{aligned}
k_1 &= f_k(x_k) \\
k_2 &= f_k(x_k+h k_1/2) \\
k_3 &= f_k(x_k+h k_2/2) \\
k_4 &= f_k(x_k+h k_3) \\
x_{k+1} &= x_k+\frac{h}{6}(k_1+2k_2+2k_3+k_4)
\end{aligned}
```

After each full step, the runner checks for nonfinite values, applies
the state constraints and stores the result for the next step. The
time, state and input histories each contain $N+1$ samples. The last
input records the command at $T$ without advancing the state again.

### Execution modes and timing

Offline mode advances as fast as possible. Paced mode schedules each
step against an absolute start time using `time.perf_counter()`. A late
step starts immediately. Both modes use the same fixed simulation grid.

| Field in `timing` | Meaning |
|---|---|
| `execution_ms` | Time per step from input sampling through state storage, excluding the pacing wait |
| `elapsed_s` | Wall time for the loop, including the final wait in paced mode |
| `rtf` | Simulated duration divided by elapsed wall time |
| `lateness_ms` | Actual start minus scheduled start |
| `jitter_ms` | Time between consecutive starts minus the target period, in milliseconds |
| `deadline_misses` | Number of steps finishing after their scheduled end |

The last three fields are `None` offline. Paced execution is best-effort
soft real time. An RTF near one can coexist with missed deadlines.

## Nominal Vehicle Parameters

| Parameter | Value | Unit |
|---|---:|---|
| Vehicle mass | 1500 | kg |
| Yaw moment of inertia | 2500 | kg·m² |
| Front CG distance | 1.2 | m |
| Rear CG distance | 1.6 | m |
| Wheelbase | 2.8 | m |
| Front cornering stiffness | 80000 | N/rad |
| Rear cornering stiffness | 80000 | N/rad |
| Maximum drive force | 4000 | N |
| Maximum brake force | 8000 | N |
| Friction coefficient | 0.9 | — |

Parameters represent an educational vehicle model and have
not been experimentally calibrated.

## Run a 30-second maneuver

After installation, run this example in Python. It starts from rest,
accelerates for 10 seconds, coasts for 10 seconds and then brakes.

```python
import numpy as np
from vehicle_sim.parameters import VehicleParameters
from vehicle_sim.simulation import simulate


def driver(t):
    if t < 10:
        return [0.8, 0.0, 0.0]
    if t < 20:
        return [0.0, 0.0, 0.0]
    return [0.0, 0.6, 0.0]


t, states, inputs, timing = simulate(
    np.zeros(6), driver, VehicleParameters(), dt=0.01, duration=30.0
)
print(f"Peak speed {states[:, 3].max():.2f} m/s")
print(f"Final position {states[-1, 0]:.2f} m")
```

For paced execution, pass `real_time_execution=True` to `simulate`.
To use Euler, import `euler_step` from `vehicle_sim.integrators`
and pass `integrator=euler_step`.

## Driver profiles and CSV telemetry

The baseline runs use offline RK4 at 10 ms with grip limits enabled.
Start at the origin with zero heading, lateral velocity and yaw rate.

| Profile in `vehicle_sim.inputs` | Initial speed | Duration | Commands |
|---|---:|---:|---|
| `acceleration_coast_brake` | 0 m/s | 30 s | 80% throttle until 10 s, coast until 20 s, then 60% braking |
| `step_steering` | 20 m/s | 6 s | 2 deg from 1 s, or 6 deg for the friction comparison |
| `double_lane_change` | 20 m/s | 8 s | Opposing 3 deg sine cycles at 1-3 s and 4-6 s |
| `braking_cornering` | 20 m/s | 8 s | 6 deg from 1 s, add 60% braking at 2 s |

The open-loop lane change is illustrative and has no ISO certification.
Use the same parameters and saturation mode for simulation and export.

```python
import numpy as np
from vehicle_sim.inputs import acceleration_coast_brake
from vehicle_sim.parameters import VehicleParameters
from vehicle_sim.simulation import simulate
from vehicle_sim.telemetry import build_telemetry, export_csv

p = VehicleParameters()
t, states, inputs, timing = simulate(np.zeros(6), acceleration_coast_brake, p)
export_csv("outputs/straight.csv", build_telemetry(t, states, inputs, p))
```

Each row pairs the state at simulation time `time_s` with the command
sampled then. The last row has no following interval. Wall-clock timing
stays separate. Column suffixes identify SI units. `slip_angle_rad` is
body sideslip atan2(vy, vx). The two alpha columns contain regularized
axle slip angles. Forces use wheel axes and accelerations use body axes.
Throttle, brake and grip utilization are fractions. Utilization is force
magnitude divided by available axle grip. At zero capacity it is zero
for zero force and infinite for nonzero unsaturated demand.
`saturated` records whether limiting is enabled (1) or disabled (0).

## Plot a maneuver

After the CSV example above, reuse the same histories to save a PNG.

```python
from vehicle_sim.plotting import save_maneuver_plot

data = build_telemetry(t, states, inputs, p)
save_maneuver_plot(data, "Acceleration, coast and braking", "outputs/straight.png",
                   low_speed_threshold=p.low_speed_threshold)
```

The XY panel uses equal distance scales. The adjacent panel magnifies
lateral displacement over time. Angles appear in degrees and the dotted
line marks 100% axle grip. Shading on the sideslip plot indicates low
forward speed, where even small residual lateral motion can produce a
large angle. The report retains the original samples.

## Matched steering comparisons

Run from the repository root after installation.

```powershell
python -c "from vehicle_sim.comparisons import save_comparisons; save_comparisons()"
```

All four runs start at 20 m/s and apply a 6 degree step at 1 s using
RK4 at 10 ms. The dry baseline uses friction 0.9 and no pedals. Each
variant changes one setting. The linear case disables the friction
circles, the low-grip case uses friction 0.3, and the braking case
adds 60% braking at 2 s. The common six-second window ends before
standstill so near-zero speed does not dominate the sideslip peaks.

The outputs folder contains four compare_*.csv histories and
`comparisons.png`. The table `comparison_peaks.csv` reports absolute
sample maxima over 0-6 s. Use `comparison_from_2s.csv` for 2-6 s
because the initial yaw-rate peak precedes braking. Values above
100% in the linear case represent demand beyond available grip.

## Running Tests

```powershell
python -m unittest discover -s tests -v
```

## Verification Results

All 90 automated tests passed. The suite covers parameters (7), the
force-based plant (23), inputs and tire dynamics (24), integrators (5),
the simulation runner (13), profiles and telemetry (6), plotting (2), comparisons (3),
command-line execution (3), and verification utilities (4). Checks include analytical decay, the
30-second maneuver, input transitions and exact agreement of offline
and paced histories for a deterministic steering profile.

### Segment 6 experiments

Run in the activated environment from the repository root. The first
command runs all studies. The others rerun individual parts.

```powershell
python -m vehicle_sim.verification
python -m vehicle_sim.verification --only analytical
python -m vehicle_sim.verification --only convergence
python -m vehicle_sim.verification --only timing
```

Open `outputs/verification/` for the PNG plots, CSV measurements and
`environment.json`. Use `--output outputs/repeat` to preserve earlier runs.
Output files are generated locally and ignored by Git.

- **analytical.png** shows decay, straight and circular motion, scalar
  stability and linear bicycle equivalence. The trajectory checks disable
  resistance and prescribe the loads. The bicycle check uses 20 m/s,
  small angles and no saturation or front force rotation. The force and
  matrix histories agreed within 1e-12. This check applies only under those
  matched assumptions. The scalar decay test uses lambda = -0.5/s.
  Absolute amplification below one predicts decay. At 4 s Euler has
  multiplier -1 and oscillates without decaying.
- **convergence.png** shows XY error for six maneuvers against RK4 at
  0.5 ms, a numerical reference. The CSV gives maximum absolute differences
  per state and RMS position error at shared times. Euler at 50 ms
  remained finite but reached 3.337 m position error in the dry 6 degree
  turn. RK4 at 50 ms reached 0.0367 m in that turn. Tire saturation,
  input changes and stop constraints can reduce observed accuracy.
- **lane_fixed_hold.csv** isolates the command sampling effect. With a
  separate zero-order hold on each grid, 1 ms RK4 missed the illustrative
  1e-4 m/s lateral velocity target on the lane change (2.91e-4 m/s).
  Holding the same steering command for 1 ms on both grids reduced this
  difference to 1.22e-11 m/s. The original result remains in convergence.csv.
- **timing.png** shows pooled paced execution and signed jitter histograms.
  The CSV reports three five-second trials per mode and frequency,
  including p50, p95 and p99 execution, absolute jitter and start lateness.
  Each run starts at 20 m/s with 30% throttle and a 2 degree step at 1 s.
  Offline and paced histories matched exactly. The initial local RK4 run
  missed 9/1500 deadlines at 100 Hz and 2021/15000 at 1000 Hz. Timing is
  machine and workload dependent. These results establish neither hard
  real-time guarantees nor experimental vehicle validation.

### Static load checks

| Quantity | Verified result |
|---|---:|
| Wheelbase | 2.8 m |
| Front axle normal load | 8408.57 N |
| Rear axle normal load | 6306.43 N |
| Total vehicle weight | 14715 N |
| Front weight distribution | 57.14% |
| Rear weight distribution | 42.86% |

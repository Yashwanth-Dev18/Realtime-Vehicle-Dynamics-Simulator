# Real-Time Vehicle Dynamics Simulator

A modular, fixed-step planar vehicle dynamics simulator developed
in Python for numerical integration, vehicle dynamics analysis,
telemetry generation and soft real-time performance evaluation.

## Project Status

Cycle 1 — Development in progress.

- [x] Project architecture and development environment
- [x] Vehicle parameters and static load verification
- [x] Six-state vehicle dynamics
- [x] Tire models and driver inputs
- [x] Euler and RK4 integration with offline and paced execution
- [ ] Simulation scenarios and telemetry
- [ ] Numerical verification and real-time benchmarking

## Technology Stack

- Python 3.11
- NumPy 2.3.5
- Matplotlib 3.10.9
- unittest

## Vehicle Model

The vehicle plant uses six states representing global
position, heading, body-frame velocities and yaw rate.

### State vector

$$
\mathbf{x} = [X, Y, \psi, v_x, v_y, r]^T
$$

### Driver input vector

$$
\mathbf{u} = [\mathrm{throttle}, \mathrm{brake}, \delta]^T
$$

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

$$
\begin{aligned}
D &= 4000\,\mathrm{throttle}, & B &= 8000\,\mathrm{brake} \\
F_{xf}^{*} &= dD-bB, & F_{xr}^{*} &= (1-d)D-(1-b)B.
\end{aligned}
$$

The coefficients above are the nominal force limits. At 60% braking
with zero throttle, the axles request ?2880 N front and ?1920 N rear.

### Slip angles and linear lateral demand

The model uses the axle velocities at the front and rear contact points.
Below the low-speed threshold, it bounds the denominator and fades lateral
demand with the weight $w$ defined under longitudinal resistance.

$$
\begin{aligned}
v_e &= \max(v_x,v_{\mathrm{threshold}}) \\
\alpha_f &= \delta-\operatorname{atan2}(v_y+l_f r,v_e) \\
\alpha_r &= -\operatorname{atan2}(v_y-l_r r,v_e) \\
F_{yf}^{*} &= w C_f\alpha_f,\qquad F_{yr}^{*} = w C_r\alpha_r.
\end{aligned}
$$

### Combined grip limit

Each axle has its own friction circle in the wheel frame. Static loads
are $F_{zf}=mgl_r/(l_f+l_r)$ and $F_{zr}=mgl_f/(l_f+l_r)$.
For each axle, the model scales both requested components together
to preserve the force direction.

$$
\begin{aligned}
q &= \sqrt{(F_x^{*})^2+(F_y^{*})^2} \\
s &= \min(1,\mu F_z/q) \quad (q>0) \\
(F_x,F_y) &= s(F_x^{*},F_y^{*}).
\end{aligned}
$$

Zero demand returns zero force. At 20 m/s with no lateral velocity or
yaw rate, 6? steering and no pedal input, the front lateral demand is
8377.58 N. The default grip limit reduces it to 7567.71 N at $\mu=0.9$.

### Wheel-to-body transformation

The rear wheels align with the body. Rotating the delivered front forces
by the steering angle gives the total tire forces and yaw moment about
the center of gravity.

$$
\begin{aligned}
F_{xf,b} &= F_{xf}\cos\delta-F_{yf}\sin\delta \\
F_{yf,b} &= F_{xf}\sin\delta+F_{yf}\cos\delta \\
F_{x,\mathrm{tires}} &= F_{xf,b}+F_{xr} \\
F_y &= F_{yf,b}+F_{yr} \\
M_z &= l_f F_{yf,b}-l_r F_{yr}.
\end{aligned}
$$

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

$$
\begin{aligned}
\dot X &= v\cos\psi - v_y\sin\psi \\
\dot Y &= v\sin\psi + v_y\cos\psi \\
\dot\psi &= r
\end{aligned}
$$

### Longitudinal resistance

The weight $w$ increases linearly from zero at rest to one at the
low-speed threshold. This reduces rolling resistance near zero speed.

$$
\begin{aligned}
w &= \min(1, v/v_{\mathrm{threshold}}) \\
F_{\mathrm{drag}} &= \tfrac12 \rho C_d A v^2 \\
F_{\mathrm{roll}} &= C_{rr}mgw \\
F_x &= F_{x,\mathrm{tires}} - F_{\mathrm{drag}} - F_{\mathrm{roll}}
\end{aligned}
$$

### Body-frame dynamics

The terms containing $1-w$ damp lateral motion and yaw below the
threshold. At and above the threshold, both damping terms vanish.

$$
\begin{aligned}
\dot v_x &= F_x/m + rv_y \\
\dot v_y &= F_y/m - rv - (1-w)v_y/\tau \\
\dot r &= M_z/I_z - (1-w)r/\tau
\end{aligned}
$$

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

$$
x_{k+1}=x_k+h f_k(x_k)
$$

**Classical RK4** is the default. It evaluates the plant at four states.

$$
\begin{aligned}
k_1 &= f_k(x_k) \\
k_2 &= f_k(x_k+h k_1/2) \\
k_3 &= f_k(x_k+h k_2/2) \\
k_4 &= f_k(x_k+h k_3) \\
x_{k+1} &= x_k+\frac{h}{6}(k_1+2k_2+2k_3+k_4)
\end{aligned}
$$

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

## Installation

From the repository root using Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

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

## Running Tests

```powershell
python -m unittest discover -s tests -v
```

## Verification Results

All 72 automated tests passed. The suite covers parameters (7), the
force-based plant (23), inputs and tire dynamics (24), integrators (5)
and the simulation runner (13). Checks include analytical decay, the
30-second maneuver, input transitions and exact agreement of offline
and paced histories for a deterministic steering profile.

Vehicle convergence studies and repeated timing benchmarks are pending.

| Quantity | Verified result |
|---|---:|
| Wheelbase | 2.8 m |
| Front axle normal load | 8408.57 N |
| Rear axle normal load | 6306.43 N |
| Total vehicle weight | 14715 N |
| Front weight distribution | 57.14% |
| Rear weight distribution | 42.86% |

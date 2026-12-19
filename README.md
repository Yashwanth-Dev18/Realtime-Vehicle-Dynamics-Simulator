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
- [ ] Euler and RK4 integration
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
is designed to run after each complete integration step. It clamps
negative forward speed to zero, then clears all three motion states
only when all three conditions hold.

- Translational speed $\sqrt{v_x^2+v_y^2}$ is below 0.01 m/s.
- Absolute yaw rate is below 0.01 rad/s.
- The driver requests no propulsion.

Position and heading remain unchanged. These low-speed rules approximate
settling and exclude reverse driving, static friction and detailed tire
contact physics.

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

## Running Tests

```powershell
python -m unittest discover -s tests -v
```

## Verification Results

All 54 automated tests passed. Seven cover vehicle parameters, 23 cover
the force-based plant and 24 cover driver inputs, tire forces, coordinate
transformations and unified dynamics. These checks cover instantaneous
responses and state constraints.
Full-trajectory and timestep comparisons are pending.

| Quantity | Verified result |
|---|---:|
| Wheelbase | 2.8 m |
| Front axle normal load | 8408.57 N |
| Rear axle normal load | 6306.43 N |
| Total vehicle weight | 14715 N |
| Front weight distribution | 57.14% |
| Rear weight distribution | 42.86% |

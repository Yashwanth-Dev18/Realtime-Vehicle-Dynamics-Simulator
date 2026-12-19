# Real-Time Vehicle Dynamics Simulator

A modular, fixed-step planar vehicle dynamics simulator developed
in Python for numerical integration, vehicle dynamics analysis,
telemetry generation and soft real-time performance evaluation.

## Project Status

Cycle 1 — Development in progress.

- [x] Project architecture and development environment
- [x] Vehicle parameters and static load verification
- [x] Six-state vehicle dynamics
- [ ] Tire models and driver inputs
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

### Planned driver input vector

$$
\mathbf{u} = [\mathrm{throttle}, \mathrm{brake}, \delta]^T
$$

### Coordinate conventions

- Body x-axis points forward.
- Body y-axis points left.
- Body z-axis points upward.
- Positive yaw and steering are counterclockwise.
- SI units and radians are used internally.

## Vehicle Equations of Motion

The plant accepts the current state, the total body-frame tire forces
and the yaw moment about the center of gravity. It returns derivatives
in state-vector order. Segment 3 will map driver inputs to these loads.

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

All 30 automated tests passed. Seven cover vehicle parameters and 23
cover resistance, kinematics, force-based dynamics, low-speed damping
and state constraints. These checks verify individual components.
Full-trajectory and timestep comparisons are pending.

| Quantity | Verified result |
|---|---:|
| Wheelbase | 2.8 m |
| Front axle normal load | 8408.57 N |
| Rear axle normal load | 6306.43 N |
| Total vehicle weight | 14715 N |
| Front weight distribution | 57.14% |
| Rear weight distribution | 42.86% |

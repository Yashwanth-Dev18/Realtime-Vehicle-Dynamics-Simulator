# Real-Time Vehicle Dynamics Simulator

A modular, fixed-step planar vehicle dynamics simulator developed
in Python for numerical integration, vehicle dynamics analysis,
telemetry generation and soft real-time performance evaluation.

## Project Status

Cycle 1 — Development in progress.

- [x] Project architecture and development environment
- [x] Vehicle parameters and static load verification
- [ ] Six-state vehicle dynamics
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

The planned vehicle model uses six states representing global
position, heading, body-frame velocities and yaw rate.

### State vector

$$
\mathbf{x} = [X, Y, \psi, v_x, v_y, r]^T
$$

### Input vector

$$
\mathbf{u} = [throttle, brake, \delta]^T
$$

### Coordinate conventions

- Body x-axis points forward.
- Body y-axis points left.
- Body z-axis points upward.
- Positive yaw and steering are counterclockwise.
- SI units and radians are used internally.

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

Seven parameter tests passed.

| Quantity | Verified result |
|---|---:|
| Wheelbase | 2.8 m |
| Front axle normal load | 8408.57 N |
| Rear axle normal load | 6306.43 N |
| Total vehicle weight | 14715 N |
| Front weight distribution | 57.14% |
| Rear weight distribution | 42.86% |
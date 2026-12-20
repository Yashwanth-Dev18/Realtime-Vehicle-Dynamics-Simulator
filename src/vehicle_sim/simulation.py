"""Fixed-step vehicle simulation runner."""

import numpy as np
import time

from vehicle_sim.parameters import VehicleParameters
from vehicle_sim.dynamics import vehicle_dynamics
from vehicle_sim.integrators import rk4_step
from vehicle_sim.plant import apply_state_constraints
from vehicle_sim.inputs import validate_inputs


def simulate(
    initial_state: np.ndarray,
    input_profile,
    p: VehicleParameters,
    dt: float = 0.01,
    duration: float = 30.0,
    integrator=rk4_step,
    saturated: bool = True,
    real_time_execution: bool = False,  # We can switch b/w offline & real-time execution.
):
    """Run a fixed-step offline or real-time paced vehicle simulation.

    Returns:
        t: Simulation timestamps [s].
        states: State history with shape (N+1, 6).
        inputs: Driver input history with shape (N+1, 3).
        timing: Wall-clock execution and scheduling statistics.
    """


    # VALIDATING SIMULATION CONFIGURATION
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Timestep must be finite and positive")

    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Duration must be finite and positive")

    initial_state = np.asarray(initial_state, dtype=float)

    if initial_state.shape != (6,):
        raise ValueError("Initial state must contain six elements")

    if not np.all(np.isfinite(initial_state)):
        raise ValueError("Initial state must contain finite values")

    if initial_state[3] < 0:
        raise ValueError("Reverse motion is not supported")

    # Number of integration steps
    n_runs = round(duration / dt)

    if n_runs < 1 or not np.isclose(
        n_runs * dt, duration, rtol=0, atol=1e-10
    ):
        raise ValueError("Duration must be a multiple of dt")



    # ALLOCATING MEMORY FOR SIMULATION HISTORY
    # Construct simulation time grid
    t = np.arange(n_runs + 1) * dt

    # Preallocate history arrays
    states = np.empty((n_runs + 1, 6))
    inputs = np.empty((n_runs + 1, 3))

    # Set initial condition
    states[0] = initial_state

    
    
    # ALLOCATING WALL-CLOCK TIMESTAMP ARRAYS FOR PERFORMANCE MEASUREMENT
    starts = np.empty(n_runs)
    finishes = np.empty(n_runs)

    # Reference wall-clock timestamp
    origin = time.perf_counter() 
    # Time taken to execute the simulation loop is measured using wall-clock timestamps. 
    # The origin timestamp is recorded before the simulation loop starts, and 
    # subsequent timestamps are recorded at the start and finish of each integration step.
    # This allows for accurate measurement of the time taken for each step and overall 
    # simulation performance.




    # MAIN FIXED-STEP SIMULATION LOOP
    for k in range(n_runs):

        # Absolute scheduled start time
        scheduled = origin + k * dt

        # Wait until the scheduled start if pacing is enabled
        if real_time_execution:
            remaining = scheduled - time.perf_counter()

            if remaining > 0:
                time.sleep(remaining)

        # Record actual computation start
        starts[k] = time.perf_counter()


        # Sample driver commands
        u = validate_inputs(input_profile(t[k]))

        inputs[k] = u

        # Advance all six vehicle states
        next_state = integrator(
            vehicle_dynamics,
            states[k],
            dt,
            u,
            p,
            saturated,
        )

        # Detect numerical failures before applying constraints
        if not np.all(np.isfinite(next_state)):
            raise FloatingPointError(
                f"Non-finite state at t={t[k + 1]:.6f} s"
            )

        # Apply forward-motion and standstill constraints
        drive_requested = u[0] > 0.0

        states[k + 1] = apply_state_constraints(
            next_state,
            p,
            drive_requested,
        )

        # Record computation finish timestamp
        finishes[k] = time.perf_counter()



    # Completing the final scheduled period
    if real_time_execution:
        remaining = origin + n_runs * dt - time.perf_counter()

        if remaining > 0:
            time.sleep(remaining)

    elapsed = time.perf_counter() - origin

    # Final input sample for telemetry alignment
    inputs[-1] = validate_inputs(input_profile(t[-1]))



    # CALCULATING TIMING STATISTICS / SIMULATION TIMING PERFORMANCE METRICS
    # Step execution time in milliseconds
    execution_ms = (finishes - starts) * 1000.0

    # Real-time factor
    rtf = duration / elapsed

    # Timing metrics for paced execution
    if real_time_execution:

        scheduled_starts = origin + np.arange(n_runs) * dt

        deadlines = origin + (np.arange(n_runs) + 1) * dt

        lateness_ms = (
            starts - scheduled_starts
        ) * 1000.0

        jitter_ms = (
            np.diff(starts) - dt
        ) * 1000.0

        deadline_misses = int(
            np.sum(finishes > deadlines)
        )

    else:
        lateness_ms = None
        jitter_ms = None
        deadline_misses = None


    # RETURNING SIMULATION TIMING RESULTS
    # Collect timing information
    timing = {
        "real_time_execution": real_time_execution,
        "dt": dt,
        "frequency_hz": 1.0 / dt,
        "steps": n_runs,
        "elapsed_s": elapsed,
        "rtf": rtf,
        "execution_ms": execution_ms,
        "lateness_ms": lateness_ms,
        "jitter_ms": jitter_ms,
        "deadline_misses": deadline_misses,
    }

    return t, states, inputs, timing
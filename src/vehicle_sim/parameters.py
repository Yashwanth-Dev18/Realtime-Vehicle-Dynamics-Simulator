"""Vehicle parameters and static load calculations.

State: [X, Y, psi, vx, vy, r]
Input: [throttle, brake, delta]

SI units are used throughout. Angles are in radians.
Body axes: x forward, y left, z upward.
Positive yaw and steering are counterclockwise.
"""

from dataclasses import dataclass
from math import isfinite

# PARAMETERS' DEFINITION FOR VEHICLE MODEL

@dataclass(frozen=True)
class VehicleParameters:
    """Nominal parameters for the planar vehicle model."""

    # Vehicle mass and geometry
    mass: float = 1500.0
    Iz: float = 2500.0
    lf: float = 1.2
    lr: float = 1.6

    # Axle cornering stiffness [N/rad]
    Cf: float = 80000.0
    Cr: float = 80000.0

    # Maximum longitudinal forces [N]
    max_drive: float = 4000.0
    max_brake: float = 8000.0

    # Aerodynamic parameters
    rho: float = 1.225
    Cd: float = 0.30
    area: float = 2.2

    # Road and environmental parameters
    Crr: float = 0.015
    g: float = 9.81
    mu: float = 0.9

    # Low-speed model parameters
    low_speed_threshold: float = 1.0  # m/s
    low_speed_tau: float = 0.2        # s
        # Tau is the time constant that determines how quickly residual 
        # lateral velocity and yaw rate decay near standstill.

        # Smaller tau → Stronger damping strength → faster decay.
        # Larger tau → Weaker damping strength → slower decay.

    # Standstill tolerances
    stop_speed: float = 0.01     # m/s
    stop_yaw_rate: float = 0.01  # rad/s

    # Longitudinal force distribution
    front_drive_fraction: float = 0.0
    front_brake_fraction: float = 0.6
        # The front_drive_fraction and front_brake_fraction parameters determine how 
        # the total longitudinal forces are distributed between the front and rear axles.


    # PARAMETERS VALIDATION THROUGH POST-INIT METHOD
        # Post-init method is automatically executed after the dataclass & its 
        # attributes are initialized.
    
    def __post_init__(self):
        """Validate physical parameter values."""

        positive = (
            "mass", "Iz", "lf", "lr",
            "Cf", "Cr", "g",
            "low_speed_threshold", 
            "low_speed_tau",   
            "stop_speed", "stop_yaw_rate",
        )

        non_negative = (
            "max_drive", "max_brake",
            "rho", "Cd", "area", "Crr", "mu",
        )

        for name in positive:
            value = getattr(self, name)

            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

        for name in non_negative:
            value = getattr(self, name)

            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")

        # Validate axle force distribution
        fractions = (
            "front_drive_fraction",
            "front_brake_fraction",
        )

        for name in fractions:
            value = getattr(self, name)

            if not isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")


    # DERIVED PARAMETERS FROM ORIGINAL PARAMETERS
    @property
    def wheelbase(self) -> float:
        """Distance between front and rear axles [m]."""
        return self.lf + self.lr

    @property
    def Fzf(self) -> float:
        """Static front axle normal load [N]."""
        return self.mass * self.g * self.lr / self.wheelbase

    @property
    def Fzr(self) -> float:
        """Static rear axle normal load [N]."""
        return self.mass * self.g * self.lf / self.wheelbase

from dataclasses import dataclass, field
import math


@dataclass
class MotorConfig:
    """Physical configuration of a brushed DC motor.

    Existing motor fields describe raw rotor values.
    """

    resistance: float = 2.0
    inductance: float = 0.0005
    torque_constant: float = 0.02
    back_emf_constant: float = 0.02
    inertia: float = 0.0001
    friction: float = 0.0001
    gear_ratio: float = 1.0
    gear_efficiency: float = 1.0

    def __post_init__(self):
        if self.resistance <= 0:
            raise ValueError("Resistance must be positive.")

        if self.inductance <= 0:
            raise ValueError("Inductance must be positive.")

        if self.inertia <= 0:
            raise ValueError("Inertia must be positive.")

        if self.torque_constant <= 0 or self.back_emf_constant <= 0:
            raise ValueError("Motor constants must be positive.")

        if self.friction < 0:
            raise ValueError("Friction cannot be negative.")

        if not math.isfinite(self.gear_ratio) or self.gear_ratio <= 0:
            raise ValueError("The gear ratio must be finite and positive.")

        if (
            not math.isfinite(self.gear_efficiency)
            or not 0 < self.gear_efficiency <= 1
        ):
            raise ValueError(
                "The gear efficiency must be finite and in (0, 1]."
            )

    @property
    def output_torque_constant(self) -> float:
        """Wheel-shaft torque constant, in N m/A."""

        return (
            self.gear_efficiency * self.gear_ratio * self.torque_constant
        )

    @property
    def output_back_emf_constant(self) -> float:
        """Wheel-shaft back-EMF constant, in V/(rad/s)."""

        return self.gear_ratio * self.back_emf_constant

    @property
    def output_inertia(self) -> float:
        """Wheel-shaft reflected inertia, in kg m^2."""

        return self.gear_ratio**2 * self.inertia

    @property
    def output_friction(self) -> float:
        """Wheel-shaft reflected viscous friction, in N m/(rad/s)."""

        return self.gear_ratio**2 * self.friction


@dataclass
class RobotConfig:
    """Physical configuration of a differential-drive robot."""

    wheel_radius: float = 0.05
    wheel_base: float = 0.20
    mass: float = 2.0
    moment_of_inertia: float = 0.02
    left_motor: MotorConfig = field(default_factory=MotorConfig)
    right_motor: MotorConfig = field(default_factory=MotorConfig)

    def __post_init__(self):
        if self.wheel_radius <= 0:
            raise ValueError("Wheel radius must be positive.")

        if self.wheel_base <= 0:
            raise ValueError("Wheel base must be positive.")
        if self.mass <= 0:
            raise ValueError("Mass must be positive.")
        if self.moment_of_inertia <= 0:
            raise ValueError("Moment of inertia must be positive.")

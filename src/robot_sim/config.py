
from dataclasses import dataclass, field


@dataclass
class MotorConfig:
    """Physical configuration of a brushed DC motor."""

    resistance: float = 2.0
    inductance: float = 0.0005
    torque_constant: float = 0.02
    back_emf_constant: float = 0.02
    inertia: float = 0.0001
    friction: float = 0.0001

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
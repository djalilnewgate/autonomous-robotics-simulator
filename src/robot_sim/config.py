from dataclasses import dataclass


@dataclass
class RobotConfig:
    """Physical configuration of a differential-drive robot."""

    wheel_radius: float = 0.05
    wheel_base: float = 0.20

    def __post_init__(self):
        if self.wheel_radius <= 0:
            raise ValueError("Wheel radius must be positive.")

        if self.wheel_base <= 0:
            raise ValueError("Wheel base must be positive.")
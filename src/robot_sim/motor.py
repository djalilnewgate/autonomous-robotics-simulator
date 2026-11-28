
from dataclasses import dataclass


@dataclass
class Motor:
    """Simplified first-order DC motor speed model."""

    time_constant: float = 0.2
    angular_velocity: float = 0.0

    def __post_init__(self):
        if self.time_constant <= 0:
            raise ValueError("Time constant must be positive.")

    def update(self, target_velocity: float, dt: float) -> float:
        """Update motor speed using a first-order response."""

        if dt < 0:
            raise ValueError("Time step cannot be negative.")

        self.angular_velocity += (
            (target_velocity - self.angular_velocity)
            * dt / self.time_constant
        )

        return self.angular_velocity


from dataclasses import dataclass
import math


@dataclass
class Robot:
    """Differential-drive mobile robot."""

    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0

    wheel_radius: float = 0.05
    wheel_base: float = 0.20

    def update(self, v_left: float, v_right: float, dt: float) -> None:
        """Update robot pose using exact kinematic integration."""

        if dt < 0:
            raise ValueError("Time step cannot be negative.")

        if self.wheel_radius <= 0 or self.wheel_base <= 0:
            raise ValueError("Robot dimensions must be positive.")

        v = (v_right + v_left) / 2
        omega = (v_right - v_left) / self.wheel_base

        if abs(omega) < 1e-9:
            self.x += v * math.cos(self.theta) * dt
            self.y += v * math.sin(self.theta) * dt

        else:
            radius = v / omega
            new_theta = self.theta + omega * dt

            self.x += radius * (
                math.sin(new_theta) - math.sin(self.theta)
            )

            self.y -= radius * (
                math.cos(new_theta) - math.cos(self.theta)
            )

            self.theta = new_theta

        # Normalize orientation to [-pi, pi].
        self.theta = math.atan2(
            math.sin(self.theta),
            math.cos(self.theta)
        )

    def update_from_wheel_angular_velocity(
        self,
        omega_left: float,
        omega_right: float,
        dt: float
    ) -> None:
        """Update robot pose from wheel angular velocities in rad/s."""

        v_left = self.wheel_radius * omega_left
        v_right = self.wheel_radius * omega_right

        self.update(v_left, v_right, dt)

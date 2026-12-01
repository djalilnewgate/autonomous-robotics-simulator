from dataclasses import dataclass


@dataclass
class DifferentialDriveKinematics:
    """Convert chassis velocities into differential-drive wheel velocities."""

    wheel_radius: float
    wheel_base: float

    def __post_init__(self):
        if self.wheel_radius <= 0:
            raise ValueError("Wheel radius must be positive.")

        if self.wheel_base <= 0:
            raise ValueError("Wheel base must be positive.")

    def inverse_kinematics(
        self,
        linear_velocity: float,
        angular_velocity: float,
    ) -> tuple[float, float]:
        """Return left and right wheel angular velocities in rad/s."""

        left_velocity = (
            linear_velocity - angular_velocity * self.wheel_base / 2
        ) / self.wheel_radius

        right_velocity = (
            linear_velocity + angular_velocity * self.wheel_base / 2
        ) / self.wheel_radius

        return left_velocity, right_velocity
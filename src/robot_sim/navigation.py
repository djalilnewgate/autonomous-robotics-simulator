import math


def calculate_heading_error(
    current_heading: float,
    target_x: float,
    target_y: float,
    current_x: float,
    current_y: float,
) -> float:
    """Calculate the shortest heading error toward a target."""

    desired_heading = math.atan2(
        target_y - current_y,
        target_x - current_x,
    )

    error = desired_heading - current_heading

    return math.atan2(math.sin(error), math.cos(error))


def calculate_distance(
    current_x: float,
    current_y: float,
    target_x: float,
    target_y: float,
) -> float:
    """Calculate Euclidean distance to a target."""

    return math.hypot(
        target_x - current_x,
        target_y - current_y,
    )
class WaypointController:
    """Proportional controller for navigating toward a waypoint."""

    def __init__(
        self,
        linear_gain: float = 1.0,
        angular_gain: float = 2.0,
        max_linear_speed: float = 0.3,
        max_angular_speed: float = 2.0,
        distance_tolerance: float = 0.05,
        heading_tolerance: float = math.radians(5),
    ):
        self.linear_gain = linear_gain
        self.angular_gain = angular_gain
        self.max_linear_speed = max_linear_speed
        self.max_angular_speed = max_angular_speed
        self.distance_tolerance = distance_tolerance
        self.heading_tolerance = heading_tolerance

    def compute_command(
        self,
        current_x: float,
        current_y: float,
        current_heading: float,
        target_x: float,
        target_y: float,
    ) -> tuple[float, float]:
        """Return desired linear and angular chassis velocities."""

        distance = calculate_distance(
            current_x, current_y, target_x, target_y
        )

        if distance <= self.distance_tolerance:
            return 0.0, 0.0

        heading_error = calculate_heading_error(
            current_heading,
            target_x,
            target_y,
            current_x,
            current_y,
        )

        angular_velocity = max(
            -self.max_angular_speed,
            min(
                self.max_angular_speed,
                self.angular_gain * heading_error,
            ),
        )

        if abs(heading_error) > self.heading_tolerance:
            linear_velocity = 0.0
        else:
            linear_velocity = min(
                self.max_linear_speed,
                self.linear_gain * distance,
            )

        return linear_velocity, angular_velocity
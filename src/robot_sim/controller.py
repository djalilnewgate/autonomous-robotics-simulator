
from dataclasses import dataclass


@dataclass
class PIDController:
    """PID controller with output saturation and anti-windup."""

    kp: float
    ki: float
    kd: float

    output_min: float = float("-inf")
    output_max: float = float("inf")

    integral: float = 0.0
    previous_error: float | None = None

    def __post_init__(self):
        if self.kp < 0 or self.ki < 0 or self.kd < 0:
            raise ValueError("PID gains cannot be negative.")

        if self.output_min >= self.output_max:
            raise ValueError("Minimum output must be below maximum output.")

    def update(
        self,
        setpoint: float,
        measurement: float,
        dt: float
    ) -> float:
        """Calculate the control output for the current measurement."""

        if dt <= 0:
            raise ValueError("Time step must be positive.")

        error = setpoint - measurement

        # Derivative term.
        if self.previous_error is None:
            derivative = 0.0
        else:
            derivative = (error - self.previous_error) / dt

        # Candidate integral term.
        candidate_integral = self.integral + error * dt

        # Calculate the candidate output.
        candidate_output = (
            self.kp * error
            + self.ki * candidate_integral
            + self.kd * derivative
        )

        # Anti-windup: do not integrate further into saturation.
        pushing_high = (
            candidate_output > self.output_max and error > 0
        )
        pushing_low = (
            candidate_output < self.output_min and error < 0
        )

        if not pushing_high and not pushing_low:
            self.integral = candidate_integral

        # Calculate and limit the final output.
        output = (
            self.kp * error
            + self.ki * self.integral
            + self.kd * derivative
        )

        output = max(
            self.output_min,
            min(output, self.output_max)
        )

        self.previous_error = error

        return output

    def reset(self) -> None:
        """Reset the controller's internal state."""

        self.integral = 0.0
        self.previous_error = None

@dataclass
class WheelVelocityController:
    """Independent PID controllers for the left and right wheels."""

    left: PIDController
    right: PIDController

    def compute_voltages(
        self,
        target_left: float,
        target_right: float,
        measured_left: float,
        measured_right: float,
        dt: float,
    ) -> tuple[float, float]:
        """Calculate voltage commands for both wheels."""

        voltage_left = self.left.update(
            target_left,
            measured_left,
            dt,
        )

        voltage_right = self.right.update(
            target_right,
            measured_right,
            dt,
        )

        return voltage_left, voltage_right

    def reset(self) -> None:
        """Reset both wheel controllers."""

        self.left.reset()
        self.right.reset()
@dataclass
class WheelPositionController:
    """Independent PID controllers for left and right wheel positions."""

    left: PIDController
    right: PIDController

    def compute_voltages(
        self,
        target_left: float,
        target_right: float,
        measured_left: float,
        measured_right: float,
        dt: float,
    ) -> tuple[float, float]:
        """Calculate voltage commands from wheel-position errors."""

        voltage_left = self.left.update(
            target_left,
            measured_left,
            dt,
        )

        voltage_right = self.right.update(
            target_right,
            measured_right,
            dt,
        )

        return voltage_left, voltage_right

    def reset(self) -> None:
        """Reset both wheel-position controllers."""

        self.left.reset()
        self.right.reset()
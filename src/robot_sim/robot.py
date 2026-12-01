
from dataclasses import dataclass, field
import math

from robot_sim.motor import Motor
from robot_sim.config import RobotConfig
from robot_sim.encoder import Encoder

@dataclass
class Robot:
    """Differential-drive robot with coupled motor and chassis dynamics."""
    
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0

    config: RobotConfig = field(default_factory=RobotConfig)

    left_motor: Motor = field(init=False)
    right_motor: Motor = field(init=False)
    encoder_counts_per_revolution: int = 600
    encoder_noise_std: float = 0.0
    encoder_random_seed: int | None = None

    left_encoder: Encoder = field(init=False)
    right_encoder: Encoder = field(init=False)
    def __post_init__(self):
        """Initialize motors and encoders."""

        self.left_motor = Motor(config=self.config.left_motor)
        self.right_motor = Motor(config=self.config.right_motor)

        self.left_encoder = Encoder(
            counts_per_revolution=self.encoder_counts_per_revolution,
            noise_std=self.encoder_noise_std,
            random_seed=self.encoder_random_seed,
        )

        right_seed = (
            None
            if self.encoder_random_seed is None
            else self.encoder_random_seed + 1
        )

        self.right_encoder = Encoder(
            counts_per_revolution=self.encoder_counts_per_revolution,
            noise_std=self.encoder_noise_std,
            random_seed=right_seed,
        )
    def update(self, v_left: float, v_right: float, dt: float) -> None:
        """Update robot pose using exact differential-drive kinematics."""

        if dt < 0:
            raise ValueError("Time step cannot be negative.")

        wheel_base = self.config.wheel_base

        v = (v_right + v_left) / 2
        omega = (v_right - v_left) / wheel_base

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
        """Update pose from wheel angular velocities in rad/s."""

        radius = self.config.wheel_radius

        self.update(
            radius * omega_left,
            radius * omega_right,
            dt
        )

    def _coupled_derivatives(
        self,
        state: tuple[float, ...],
        voltage_left: float,
        voltage_right: float,
        load_torque_left: float = 0.0,
        load_torque_right: float = 0.0,
    ) -> tuple[float, ...]:
        """Calculate derivatives of the complete coupled system.

        State order:
        x, y, theta, current_left, current_right,
        angular_velocity_left, angular_velocity_right,
        angular_position_left, angular_position_right.
        """

        (
            x, y, theta,
            i_left, i_right,
            w_left, w_right,
            position_left, position_right,
        ) = state

        robot = self.config
        left = robot.left_motor
        right = robot.right_motor

        radius = robot.wheel_radius
        wheel_base = robot.wheel_base

        mass = robot.mass
        inertia = robot.moment_of_inertia

        # Chassis inertia reflected into wheel coordinates.
        translation = mass * radius**2 / 4
        rotation = inertia * radius**2 / wheel_base**2

        a_left = left.output_inertia + translation + rotation
        a_right = right.output_inertia + translation + rotation
        coupling = translation - rotation

        determinant = a_left * a_right - coupling**2

        # Electromagnetic torque minus motor friction.
        torque_left = (
            left.output_torque_constant * i_left
            - left.output_friction * w_left
            - load_torque_left
        )

        torque_right = (
            right.output_torque_constant * i_right
            - right.output_friction * w_right
            - load_torque_right
        )

        # Solve the coupled mechanical equations.
        alpha_left = (
            a_right * torque_left - coupling * torque_right
        ) / determinant

        alpha_right = (
            a_left * torque_right - coupling * torque_left
        ) / determinant

        # Electrical dynamics.
        di_left = (
            voltage_left
            - left.resistance * i_left
            - left.output_back_emf_constant * w_left
        ) / left.inductance

        di_right = (
            voltage_right
            - right.resistance * i_right
            - right.output_back_emf_constant * w_right
        ) / right.inductance

        # Differential-drive chassis velocities.
        linear_velocity = radius * (w_left + w_right) / 2
        angular_velocity = radius * (w_right - w_left) / wheel_base

        dx = linear_velocity * math.cos(theta)
        dy = linear_velocity * math.sin(theta)
        dtheta = angular_velocity

        # Wheel angular-position derivatives.
        dposition_left = w_left
        dposition_right = w_right

        return (
            dx,
            dy,
            dtheta,
            di_left,
            di_right,
            alpha_left,
            alpha_right,
            dposition_left,
            dposition_right,
        )

    def update_from_motor_voltages(
        self,
        voltage_left: float,
        voltage_right: float,
        dt: float,
        load_torque_left: float = 0.0,
        load_torque_right: float = 0.0,
    ) -> None:
        """Advance the coupled motor and chassis system using RK4."""

        if dt < 0:
            raise ValueError("Time step cannot be negative.")

        if dt == 0:
            return

        left = self.config.left_motor
        right = self.config.right_motor

        # Resolve the faster electrical dynamics.
        electrical_time_constant = min(
            left.inductance / left.resistance,
            right.inductance / right.resistance,
        )

        max_step = electrical_time_constant / 10.0
        steps = max(1, math.ceil(dt / max_step))
        h = dt / steps

        state = (
            self.x,
            self.y,
            self.theta,
            self.left_motor.current,
            self.right_motor.current,
            self.left_motor.angular_velocity,
            self.right_motor.angular_velocity,
            self.left_motor.angular_position,
            self.right_motor.angular_position,
        )

        def add_scaled(
            base: tuple[float, ...],
            derivative: tuple[float, ...],
            scale: float,
        ) -> tuple[float, ...]:
            return tuple(
                value + scale * change
                for value, change in zip(base, derivative)
            )

        for _ in range(steps):
            k1 = self._coupled_derivatives(
                state, voltage_left, voltage_right,
                load_torque_left, load_torque_right
            )

            k2 = self._coupled_derivatives(
                add_scaled(state, k1, h / 2),
                voltage_left, voltage_right,
                load_torque_left, load_torque_right
            )

            k3 = self._coupled_derivatives(
                add_scaled(state, k2, h / 2),
                voltage_left, voltage_right,
                load_torque_left, load_torque_right
            )

            k4 = self._coupled_derivatives(
                add_scaled(state, k3, h),
                voltage_left, voltage_right,
                load_torque_left, load_torque_right
            )

            state = tuple(
                value + h / 6 * (
                    d1 + 2 * d2 + 2 * d3 + d4
                )
                for value, d1, d2, d3, d4
                in zip(state, k1, k2, k3, k4)
            )

        (
            self.x,
            self.y,
            self.theta,
            self.left_motor.current,
            self.right_motor.current,
            self.left_motor.angular_velocity,
            self.right_motor.angular_velocity,
            self.left_motor.angular_position,
            self.right_motor.angular_position,
        ) = state

        self.theta = math.atan2(
            math.sin(self.theta),
            math.cos(self.theta)
        )
    @property
    def left_encoder_position(self) -> float:
        """Measured left wheel position from the encoder."""
        return self.left_encoder.measure_angle(
            self.left_motor.angular_position
        )

    @property
    def right_encoder_position(self) -> float:
        """Measured right wheel position from the encoder."""
        return self.right_encoder.measure_angle(
            self.right_motor.angular_position
        )

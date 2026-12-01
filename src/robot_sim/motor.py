
from dataclasses import dataclass, field
import math

from robot_sim.config import MotorConfig


@dataclass
class Motor:
    """Generic brushed DC motor with RK4 numerical integration."""

    config: MotorConfig = field(default_factory=MotorConfig)

    # Dynamic state
    current: float = 0.0
    angular_velocity: float = 0.0
    angular_position: float = 0.0

    def _derivatives(
        self,
        current: float,
        angular_velocity: float,
        voltage: float,
        load_torque: float,
    ) -> tuple[float, float]:
        """Calculate derivatives of current and angular velocity."""

        di_dt = (
            voltage
            - self.config.resistance * current
            - self.config.output_back_emf_constant * angular_velocity
        ) / self.config.inductance

        domega_dt = (
            self.config.output_torque_constant * current
            - self.config.output_friction * angular_velocity
            - load_torque
        ) / self.config.output_inertia

        return di_dt, domega_dt

    def update(
        self,
        voltage: float,
        dt: float,
        load_torque: float = 0.0,
    ) -> float:
        """Advance motor state using RK4 with automatic substepping."""

        if dt < 0:
            raise ValueError("Time step cannot be negative.")

        if dt == 0:
            return self.angular_velocity

        # Resolve the fast electrical dynamics with small internal steps.
        electrical_time_constant = (
            self.config.inductance / self.config.resistance
        )
        max_step = electrical_time_constant / 10.0

        steps = max(1, math.ceil(dt / max_step))
        h = dt / steps

        for _ in range(steps):
            i = self.current
            w = self.angular_velocity

            k1_i, k1_w = self._derivatives(
                i, w, voltage, load_torque
            )

            k2_i, k2_w = self._derivatives(
                i + h * k1_i / 2,
                w + h * k1_w / 2,
                voltage,
                load_torque,
            )

            k3_i, k3_w = self._derivatives(
                i + h * k2_i / 2,
                w + h * k2_w / 2,
                voltage,
                load_torque,
            )

            k4_i, k4_w = self._derivatives(
                i + h * k3_i,
                w + h * k3_w,
                voltage,
                load_torque,
            )

            self.current += h / 6 * (
                k1_i + 2 * k2_i + 2 * k3_i + k4_i
            )

            self.angular_velocity += h / 6 * (
                k1_w + 2 * k2_w + 2 * k3_w + k4_w
            )

        return self.angular_velocity

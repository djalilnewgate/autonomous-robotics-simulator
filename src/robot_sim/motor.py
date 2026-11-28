
from dataclasses import dataclass
import math


@dataclass
class Motor:
    """Generic brushed DC motor with RK4 numerical integration."""

    resistance: float = 2.0
    inductance: float = 0.0005
    torque_constant: float = 0.02
    back_emf_constant: float = 0.02
    inertia: float = 0.0001
    friction: float = 0.0001

    current: float = 0.0
    angular_velocity: float = 0.0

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
            - self.resistance * current
            - self.back_emf_constant * angular_velocity
        ) / self.inductance

        domega_dt = (
            self.torque_constant * current
            - self.friction * angular_velocity
            - load_torque
        ) / self.inertia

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
        electrical_time_constant = self.inductance / self.resistance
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

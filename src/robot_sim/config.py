
from dataclasses import dataclass, field
import math


@dataclass
class MotorConfig:
    """Physical configuration of a brushed DC motor.

    Existing motor fields describe raw rotor values.
    """

    resistance: float = 2.0
    inductance: float = 0.0005
    torque_constant: float = 0.02
    back_emf_constant: float = 0.02
    inertia: float = 0.0001
    friction: float = 0.0001
    gear_ratio: float = 1.0
    gear_efficiency: float = 1.0

    @classmethod
    def from_datasheet(
        cls,
        nominal_voltage: float,
        output_no_load_speed_rpm: float,
        no_load_current: float,
        stall_current: float,
        gear_ratio: float = 1.0,
        gear_efficiency: float = 1.0,
        inductance: float = 0.0005,
        rotor_inertia: float = 1.0e-5,
    ) -> "MotorConfig":
        """Estimate motor parameters from gearmotor datasheet values.

        ``nominal_voltage`` is in volts, output no-load speed is in rpm,
        and no-load and stall currents are in amperes. The quoted no-load
        speed is the OUTPUT-shaft speed from gearmotor datasheets. It is
        converted to rotor speed in rad/s as
        ``output_no_load_speed_rpm * 2*pi/60 * gear_ratio``. Resistance is
        ``nominal_voltage / stall_current`` in ohms. The back-EMF and torque
        constants are both calculated as
        ``(nominal_voltage - resistance * no_load_current) /``
        ``rotor_no_load_speed``
        in V/(rad/s) and N m/A, respectively. Viscous friction is
        ``torque_constant * no_load_current / rotor_no_load_speed`` in
        N m/(rad/s), and ``rotor_inertia`` is stored in kg m^2.

        The no-load current already includes gearbox drag, so keep
        ``gear_efficiency`` at 1.0 unless you know better. Inductance and
        rotor inertia are estimates when the datasheet does not provide them.
        All no-load loss is lumped into viscous friction.
        """

        for name, value in (
            ("nominal_voltage", nominal_voltage),
            ("output_no_load_speed_rpm", output_no_load_speed_rpm),
            ("no_load_current", no_load_current),
            ("stall_current", stall_current),
            ("gear_ratio", gear_ratio),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")

        if stall_current <= no_load_current:
            raise ValueError(
                "stall_current must be greater than no_load_current."
            )

        resistance = nominal_voltage / stall_current
        rotor_no_load_speed = (
            output_no_load_speed_rpm * 2 * math.pi / 60 * gear_ratio
        )
        back_emf_constant = (
            nominal_voltage - resistance * no_load_current
        ) / rotor_no_load_speed
        torque_constant = back_emf_constant
        friction = torque_constant * no_load_current / rotor_no_load_speed

        return cls(
            resistance=resistance,
            inductance=inductance,
            torque_constant=torque_constant,
            back_emf_constant=back_emf_constant,
            inertia=rotor_inertia,
            friction=friction,
            gear_ratio=gear_ratio,
            gear_efficiency=gear_efficiency,
        )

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

        if not math.isfinite(self.gear_ratio) or self.gear_ratio <= 0:
            raise ValueError("The gear ratio must be finite and positive.")

        if (
            not math.isfinite(self.gear_efficiency)
            or not 0 < self.gear_efficiency <= 1
        ):
            raise ValueError(
                "The gear efficiency must be finite and in (0, 1]."
            )

    @property
    def output_torque_constant(self) -> float:
        """Wheel-shaft torque constant, in N m/A."""

        return (
            self.gear_efficiency * self.gear_ratio * self.torque_constant
        )

    @property
    def output_back_emf_constant(self) -> float:
        """Wheel-shaft back-EMF constant, in V/(rad/s)."""

        return self.gear_ratio * self.back_emf_constant

    @property
    def output_inertia(self) -> float:
        """Wheel-shaft reflected inertia, in kg m^2."""

        return self.gear_ratio**2 * self.inertia

    @property
    def output_friction(self) -> float:
        """Wheel-shaft reflected viscous friction, in N m/(rad/s)."""

        return self.gear_ratio**2 * self.friction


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

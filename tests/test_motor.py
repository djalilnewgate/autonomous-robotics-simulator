
import pytest

from robot_sim.motor import Motor
from robot_sim.config import MotorConfig

DT = 0.00001  # 10 microseconds


def test_motor_starts_at_rest():
    motor = Motor()

    assert motor.current == pytest.approx(0.0)
    assert motor.angular_velocity == pytest.approx(0.0)


def test_electrical_current_response():
    motor = Motor()

    motor.update(voltage=6.0, dt=DT)

    # Current rises, while rotation generates back-EMF.
    assert 0.0 < motor.current < 0.12
    assert motor.angular_velocity > 0.0


def test_back_emf_reduces_current():
    motor = Motor(angular_velocity=100.0)

    motor.update(voltage=0.0, dt=DT)

    assert motor.current < 0.0


def test_motor_accelerates_under_voltage():
    motor = Motor()

    for _ in range(1000):
        motor.update(voltage=6.0, dt=DT)

    assert motor.current > 0.0
    assert motor.angular_velocity > 0.0


def test_load_torque_reduces_acceleration():
    unloaded = Motor()
    loaded = Motor()

    for _ in range(1000):
        unloaded.update(voltage=6.0, dt=DT)
        loaded.update(voltage=6.0, dt=DT, load_torque=0.005)

    assert loaded.angular_velocity < unloaded.angular_velocity


def test_zero_voltage_slows_motor():
    motor = Motor(angular_velocity=100.0)

    for _ in range(1000):
        motor.update(voltage=0.0, dt=DT)

    assert motor.angular_velocity < 100.0
    assert motor.angular_velocity > 0.0


def test_zero_time_does_not_change_state():
    motor = Motor(current=1.0, angular_velocity=50.0)

    speed = motor.update(voltage=6.0, dt=0.0)

    assert motor.current == pytest.approx(1.0)
    assert motor.angular_velocity == pytest.approx(50.0)
    assert speed == pytest.approx(50.0)


def test_negative_time_is_rejected():
    motor = Motor()

    with pytest.raises(ValueError):
        motor.update(voltage=6.0, dt=-DT)


def test_invalid_resistance_is_rejected():
    with pytest.raises(ValueError):
        MotorConfig(resistance=0.0)


def test_invalid_inductance_is_rejected():
    with pytest.raises(ValueError):
        MotorConfig(inductance=0.0)


def test_invalid_inertia_is_rejected():
    with pytest.raises(ValueError):
        MotorConfig(inertia=0.0)


def test_motor_config_gear_defaults():
    config = MotorConfig()

    assert config.gear_ratio == 1.0
    assert config.gear_efficiency == 1.0


@pytest.mark.parametrize(
    ("output_field", "raw_field"),
    [
        ("output_torque_constant", "torque_constant"),
        ("output_back_emf_constant", "back_emf_constant"),
        ("output_inertia", "inertia"),
        ("output_friction", "friction"),
    ],
)
def test_motor_config_default_output_values_match_rotor_values(
    output_field, raw_field
):
    config = MotorConfig()

    assert getattr(config, output_field) == getattr(config, raw_field)


def test_motor_config_gear_properties_reflect_values_at_wheel_shaft():
    config = MotorConfig(gear_ratio=10.0, gear_efficiency=0.8)

    assert config.output_torque_constant == pytest.approx(0.16)
    assert config.output_back_emf_constant == pytest.approx(0.2)
    assert config.output_inertia == pytest.approx(0.01)
    assert config.output_friction == pytest.approx(0.01)


@pytest.mark.parametrize(
    "gear_ratio", [0.0, -1.0, float("nan"), float("inf")]
)
def test_motor_config_rejects_invalid_gear_ratio(gear_ratio):
    with pytest.raises(ValueError, match="gear ratio"):
        MotorConfig(gear_ratio=gear_ratio)


@pytest.mark.parametrize(
    "gear_efficiency", [0.0, -0.1, 1.1, float("nan")]
)
def test_motor_config_rejects_invalid_gear_efficiency(gear_efficiency):
    with pytest.raises(ValueError, match="gear efficiency"):
        MotorConfig(gear_efficiency=gear_efficiency)


def test_motor_config_accepts_unit_gear_efficiency():
    assert MotorConfig(gear_efficiency=1.0).gear_efficiency == 1.0


def test_geared_motor_no_load_equilibrium():
    config = MotorConfig(gear_ratio=10.0, friction=0.0)
    motor = Motor(config=config, current=0.0, angular_velocity=60.0)

    motor.update(12.0, 0.01)

    assert motor.angular_velocity == pytest.approx(60.0, abs=1e-6)
    assert motor.current == pytest.approx(0.0, abs=1e-6)


def test_geared_motor_torque_scaling():
    config = MotorConfig(
        gear_ratio=10.0,
        gear_efficiency=0.8,
        friction=0.0,
    )
    motor = Motor(config=config, current=6.0, angular_velocity=0.0)

    motor.update(12.0, 1e-5)

    assert motor.angular_velocity == pytest.approx(
        96.0 * 1e-5,
        rel=1e-3,
    )

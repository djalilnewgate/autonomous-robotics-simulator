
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
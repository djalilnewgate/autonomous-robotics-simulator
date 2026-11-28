
import pytest

from robot_sim.motor import Motor


def test_motor_starts_at_zero():
    motor = Motor()

    assert motor.angular_velocity == pytest.approx(0.0)


def test_motor_accelerates():
    motor = Motor(time_constant=0.2)

    speed = motor.update(10.0, 0.1)

    assert speed == pytest.approx(5.0)


def test_motor_approaches_target():
    motor = Motor(time_constant=0.2)

    for _ in range(20):
        motor.update(10.0, 0.01)

    assert motor.angular_velocity > 6.0
    assert motor.angular_velocity < 10.0


def test_motor_rejects_negative_time():
    motor = Motor()

    with pytest.raises(ValueError):
        motor.update(10.0, -0.1)


def test_motor_rejects_invalid_time_constant():
    with pytest.raises(ValueError):
        Motor(time_constant=0.0)

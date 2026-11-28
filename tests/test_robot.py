
import math
import pytest

from robot_sim.robot import Robot
from robot_sim.config import RobotConfig


def test_straight_motion():
    robot = Robot()
    robot.update(1.0, 1.0, 2.0)

    assert robot.x == pytest.approx(2.0)
    assert robot.y == pytest.approx(0.0)
    assert robot.theta == pytest.approx(0.0)


def test_rotation_in_place():
    robot = Robot()
    robot.update(-1.0, 1.0, 1.0)

    expected_theta = math.atan2(
        math.sin(10.0),
        math.cos(10.0)
    )

    assert robot.x == pytest.approx(0.0)
    assert robot.y == pytest.approx(0.0)
    assert robot.theta == pytest.approx(expected_theta)


def test_circular_motion():
    config = RobotConfig(wheel_base=0.2)
    robot = Robot(config=config)

    robot.update(0.5, 1.0, 0.1)

    v = 0.75
    omega = 2.5
    radius = v / omega
    angle = omega * 0.1

    assert robot.x == pytest.approx(radius * math.sin(angle))
    assert robot.y == pytest.approx(radius * (1 - math.cos(angle)))
    assert robot.theta == pytest.approx(angle)


def test_negative_time():
    robot = Robot()

    with pytest.raises(ValueError):
        robot.update(1.0, 1.0, -1.0)


def test_wheel_angular_velocity_straight_motion():
    config = RobotConfig(wheel_radius=0.05)
    robot = Robot(config=config)

    robot.update_from_wheel_angular_velocity(10.0, 10.0, 2.0)

    assert robot.x == pytest.approx(1.0)
    assert robot.y == pytest.approx(0.0)
    assert robot.theta == pytest.approx(0.0)


def test_wheel_angular_velocity_rotation():
    config = RobotConfig(wheel_radius=0.05, wheel_base=0.2)
    robot = Robot(config=config)

    robot.update_from_wheel_angular_velocity(-10.0, 10.0, 1.0)

    expected_theta = math.atan2(
        math.sin(5.0),
        math.cos(5.0)
    )

    assert robot.x == pytest.approx(0.0)
    assert robot.y == pytest.approx(0.0)
    assert robot.theta == pytest.approx(expected_theta)


def test_robot_accelerates_under_voltage():
    robot = Robot()

    robot.update_from_motor_voltages(10.0, 10.0, 0.1)

    assert robot.left_motor.angular_velocity > 0.0
    assert robot.right_motor.angular_velocity > 0.0

    assert robot.left_motor.angular_velocity == pytest.approx(
        robot.right_motor.angular_velocity
    )

    assert robot.x > 0.0


def test_robot_turns_under_differential_voltage():
    robot = Robot()

    robot.update_from_motor_voltages(-10.0, 10.0, 0.1)

    assert robot.x == pytest.approx(0.0)
    assert robot.y == pytest.approx(0.0)
    assert robot.theta != pytest.approx(0.0)


def test_robot_slows_down_with_zero_voltage():
    robot = Robot()

    robot.update_from_motor_voltages(10.0, 10.0, 0.1)
    previous_speed = robot.left_motor.angular_velocity

    robot.update_from_motor_voltages(0.0, 0.0, 0.1)

    assert robot.left_motor.angular_velocity < previous_speed
    assert robot.left_motor.angular_velocity > 0.0


def test_custom_robot_dimensions():
    config = RobotConfig(wheel_radius=0.03, wheel_base=0.18)
    robot = Robot(config=config)

    assert robot.config.wheel_radius == 0.03
    assert robot.config.wheel_base == 0.18


def test_invalid_wheel_radius():
    with pytest.raises(ValueError):
        RobotConfig(wheel_radius=0)


def test_invalid_wheel_base():
    with pytest.raises(ValueError):
        RobotConfig(wheel_base=-0.1)

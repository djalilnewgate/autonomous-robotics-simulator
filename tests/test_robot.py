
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
def test_independent_motor_configurations():
    from robot_sim.config import MotorConfig

    config = RobotConfig(
        left_motor=MotorConfig(resistance=2.0),
        right_motor=MotorConfig(resistance=3.0),
    )

    robot = Robot(config=config)

    assert robot.left_motor.config.resistance == 2.0
    assert robot.right_motor.config.resistance == 3.0


def test_independent_motor_states():
    robot = Robot()

    robot.left_motor.update(voltage=5.0, dt=0.01)

    assert robot.left_motor.current != 0.0
    assert robot.right_motor.current == 0.0
    assert robot.right_motor.angular_velocity == 0.0

def test_higher_mass_reduces_acceleration():
    from robot_sim.config import RobotConfig

    light_robot = Robot(
        config=RobotConfig(mass=1.0)
    )

    heavy_robot = Robot(
        config=RobotConfig(mass=5.0)
    )

    light_robot.update_from_motor_voltages(5.0, 5.0, 0.01)
    heavy_robot.update_from_motor_voltages(5.0, 5.0, 0.01)

    assert light_robot.left_motor.angular_velocity > (
        heavy_robot.left_motor.angular_velocity
    )
def test_higher_moment_of_inertia_reduces_rotation():
    from robot_sim.config import RobotConfig

    low_inertia_robot = Robot(
        config=RobotConfig(moment_of_inertia=0.01)
    )
    high_inertia_robot = Robot(
        config=RobotConfig(moment_of_inertia=0.10)
    )

    low_inertia_robot.update_from_motor_voltages(3.0, 5.0, 0.01)
    high_inertia_robot.update_from_motor_voltages(3.0, 5.0, 0.01)

    assert abs(low_inertia_robot.theta) > abs(high_inertia_robot.theta)
def test_invalid_mass():
    from robot_sim.config import RobotConfig
    import pytest

    with pytest.raises(ValueError):
        RobotConfig(mass=0)


def test_invalid_moment_of_inertia():
    from robot_sim.config import RobotConfig
    import pytest

    with pytest.raises(ValueError):
        RobotConfig(moment_of_inertia=0)
def test_initial_wheel_positions_are_zero():
    robot = Robot()

    assert robot.left_motor.angular_position == 0.0
    assert robot.right_motor.angular_position == 0.0


def test_wheel_positions_increase_under_positive_voltage():
    robot = Robot()

    robot.update_from_motor_voltages(10.0, 10.0, 0.1)

    assert robot.left_motor.angular_position > 0.0
    assert robot.right_motor.angular_position > 0.0

    assert robot.left_motor.angular_position == pytest.approx(
        robot.right_motor.angular_position
    )


def test_wheel_positions_integrate_angular_velocity():
    robot = Robot()

    robot.update_from_motor_voltages(10.0, 10.0, 0.1)

    average_velocity = (
        robot.left_motor.angular_velocity
        + robot.right_motor.angular_velocity
    ) / 2

    assert robot.left_motor.angular_position > 0.0

    assert robot.left_motor.angular_position < (
        average_velocity * 0.1
    )
import math


def test_robot_has_600_cpr_encoders():
    robot = Robot()

    assert robot.left_encoder.counts_per_revolution == 600
    assert robot.right_encoder.counts_per_revolution == 600


def test_robot_encoders_are_independent():
    robot = Robot()

    assert robot.left_encoder is not robot.right_encoder


def test_left_encoder_measures_wheel_position():
    robot = Robot()

    robot.left_motor.angular_position = math.radians(10.4)

    assert robot.left_encoder_position == pytest.approx(
        math.radians(10.2)
    )


def test_right_encoder_measures_wheel_position():
    robot = Robot()

    robot.right_motor.angular_position = math.radians(20.4)

    assert robot.right_encoder_position == pytest.approx(
        math.radians(20.4)
    )


def test_geared_robot_no_load_cruise():
    from robot_sim.config import MotorConfig

    motor_config = MotorConfig(gear_ratio=10.0, friction=0.0)
    robot = Robot(
        config=RobotConfig(
            left_motor=motor_config,
            right_motor=motor_config,
        )
    )
    robot.left_motor.angular_velocity = 60.0
    robot.right_motor.angular_velocity = 60.0
    robot.left_motor.current = 0.0
    robot.right_motor.current = 0.0

    robot.update_from_motor_voltages(12.0, 12.0, 0.01)

    assert robot.left_motor.angular_velocity == pytest.approx(
        60.0,
        abs=1e-6,
    )
    assert robot.right_motor.angular_velocity == pytest.approx(
        60.0,
        abs=1e-6,
    )
    assert robot.theta == pytest.approx(0.0, abs=1e-9)
    assert robot.x == pytest.approx(0.05 * 60.0 * 0.01, rel=1e-4)


def test_gearing_increases_early_wheel_acceleration():
    from robot_sim.config import MotorConfig

    direct_robot = Robot(
        config=RobotConfig(
            left_motor=MotorConfig(gear_ratio=1.0),
            right_motor=MotorConfig(gear_ratio=1.0),
        )
    )
    geared_robot = Robot(
        config=RobotConfig(
            left_motor=MotorConfig(gear_ratio=10.0),
            right_motor=MotorConfig(gear_ratio=10.0),
        )
    )

    for _ in range(10):
        direct_robot.update_from_motor_voltages(12.0, 12.0, 0.01)
        geared_robot.update_from_motor_voltages(12.0, 12.0, 0.01)

    geared_speed = geared_robot.left_motor.angular_velocity
    direct_speed = direct_robot.left_motor.angular_velocity

    assert geared_speed > direct_speed
    assert geared_speed == pytest.approx(8.5, rel=0.05)
    assert direct_speed == pytest.approx(4.6, rel=0.05)
    assert geared_speed < 12.0 / (10.0 * 0.02)

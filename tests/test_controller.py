
import pytest

from robot_sim.controller import (
    PIDController,
    WheelVelocityController,
    WheelPositionController,
)

def test_proportional_control():
    controller = PIDController(kp=2.0, ki=0.0, kd=0.0)

    output = controller.update(10.0, 7.0, 0.1)

    assert output == pytest.approx(6.0)


def test_integral_control():
    controller = PIDController(kp=0.0, ki=2.0, kd=0.0)

    output = controller.update(5.0, 3.0, 0.5)

    assert output == pytest.approx(2.0)


def test_derivative_control():
    controller = PIDController(kp=0.0, ki=0.0, kd=1.0)

    controller.update(10.0, 8.0, 0.5)
    output = controller.update(10.0, 9.0, 0.5)

    assert output == pytest.approx(-2.0)


def test_output_saturation():
    controller = PIDController(
        kp=10.0,
        ki=0.0,
        kd=0.0,
        output_min=-12.0,
        output_max=12.0,
    )

    output = controller.update(10.0, 0.0, 0.1)

    assert output == pytest.approx(12.0)


def test_integral_anti_windup():
    controller = PIDController(
        kp=10.0,
        ki=1.0,
        kd=0.0,
        output_min=-5.0,
        output_max=5.0,
    )

    controller.update(10.0, 0.0, 1.0)

    assert controller.integral == pytest.approx(0.0)


def test_reset():
    controller = PIDController(kp=1.0, ki=1.0, kd=1.0)

    controller.update(5.0, 2.0, 0.1)
    controller.reset()

    assert controller.integral == 0.0
    assert controller.previous_error is None


def test_negative_gain_rejected():
    with pytest.raises(ValueError):
        PIDController(kp=-1.0, ki=0.0, kd=0.0)


def test_invalid_output_limits_rejected():
    with pytest.raises(ValueError):
        PIDController(
            kp=1.0,
            ki=0.0,
            kd=0.0,
            output_min=10.0,
            output_max=5.0,
        )


def test_nonpositive_time_step_rejected():
    controller = PIDController(kp=1.0, ki=0.0, kd=0.0)

    with pytest.raises(ValueError):
        controller.update(5.0, 2.0, 0.0)

def test_wheel_velocity_controller():
    controller = WheelVelocityController(
        left=PIDController(kp=2.0, ki=0.0, kd=0.0),
        right=PIDController(kp=2.0, ki=0.0, kd=0.0),
    )

    voltage_left, voltage_right = controller.compute_voltages(
        target_left=10.0,
        target_right=8.0,
        measured_left=7.0,
        measured_right=8.0,
        dt=0.1,
    )

    assert voltage_left == pytest.approx(6.0)
    assert voltage_right == pytest.approx(0.0)


def test_wheel_velocity_controller_reset():
    controller = WheelVelocityController(
        left=PIDController(kp=1.0, ki=1.0, kd=1.0),
        right=PIDController(kp=1.0, ki=1.0, kd=1.0),
    )

    controller.compute_voltages(10.0, 10.0, 5.0, 5.0, 0.1)
    controller.reset()

    assert controller.left.integral == 0.0
    assert controller.right.integral == 0.0
    assert controller.left.previous_error is None
    assert controller.right.previous_error is None
def test_wheel_position_controller():
    controller = WheelPositionController(
        left=PIDController(kp=2.0, ki=0.0, kd=0.0),
        right=PIDController(kp=2.0, ki=0.0, kd=0.0),
    )

    voltage_left, voltage_right = controller.compute_voltages(
        target_left=4.0,
        target_right=2.0,
        measured_left=1.0,
        measured_right=2.0,
        dt=0.1,
    )

    assert voltage_left == pytest.approx(6.0)
    assert voltage_right == pytest.approx(0.0)


def test_wheel_position_controller_saturation():
    controller = WheelPositionController(
        left=PIDController(
            kp=10.0,
            ki=0.0,
            kd=0.0,
            output_min=-12.0,
            output_max=12.0,
        ),
        right=PIDController(
            kp=10.0,
            ki=0.0,
            kd=0.0,
            output_min=-12.0,
            output_max=12.0,
        ),
    )

    voltage_left, voltage_right = controller.compute_voltages(
        10.0, 10.0, 0.0, 0.0, 0.1
    )

    assert voltage_left == pytest.approx(12.0)
    assert voltage_right == pytest.approx(12.0)


def test_wheel_position_controller_reset():
    controller = WheelPositionController(
        left=PIDController(kp=1.0, ki=1.0, kd=1.0),
        right=PIDController(kp=1.0, ki=1.0, kd=1.0),
    )

    controller.compute_voltages(5.0, 5.0, 2.0, 2.0, 0.1)
    controller.reset()

    assert controller.left.integral == 0.0
    assert controller.right.integral == 0.0
    assert controller.left.previous_error is None
    assert controller.right.previous_error is None
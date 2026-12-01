
import pytest

from robot_sim.simulation import Simulation
from robot_sim.experiment import Experiment, ExperimentStep
from robot_sim.controller import (
    PIDController,
    WheelVelocityController,
    WheelPositionController,
)

def test_simulation_rejects_zero_time_step():
    simulation = Simulation()

    with pytest.raises(ValueError):
        simulation.step(10.0, 10.0, 0.0)


def test_simulation_rejects_negative_time_step():
    simulation = Simulation()

    with pytest.raises(ValueError):
        simulation.step(10.0, 10.0, -0.1)



def test_simulation_records_initial_step():
    simulation = Simulation()

    simulation.step(10.0, 10.0, 0.1)

    assert simulation.elapsed_time == pytest.approx(0.1)
    assert len(simulation.trajectory.time) == 2
    assert simulation.trajectory.time == pytest.approx([0.0, 0.1])


def test_simulation_records_multiple_steps():
    simulation = Simulation()

    simulation.step(10.0, 10.0, 0.1)
    simulation.step(10.0, 10.0, 0.1)
    simulation.step(10.0, 10.0, 0.1)

    assert simulation.elapsed_time == pytest.approx(0.3)
    assert len(simulation.trajectory.time) == 4
    assert simulation.trajectory.time == pytest.approx(
        [0.0, 0.1, 0.2, 0.3]
    )


def test_simulations_have_independent_state():
    first = Simulation()
    second = Simulation()

    first.step(10.0, 10.0, 0.1)

    assert len(first.trajectory.time) == 2
    assert len(second.trajectory.time) == 1
    assert second.elapsed_time == 0.0

def test_simulation_records_initial_pose():
    simulation = Simulation()

    assert simulation.trajectory.time == [0.0]
    assert simulation.trajectory.x == [0.0]
    assert simulation.trajectory.y == [0.0]
    assert simulation.trajectory.theta == [0.0]
def test_simulation_runs_experiment():
    simulation = Simulation()
    experiment = Experiment()

    experiment.add_step(ExperimentStep(6.0, 6.0, 1.0))
    experiment.add_step(ExperimentStep(2.0, 6.0, 1.0))
    experiment.add_step(ExperimentStep(6.0, 6.0, 1.0))

    simulation.run_experiment(experiment)

    assert simulation.elapsed_time == pytest.approx(3.0)
    assert len(simulation.trajectory.time) == 301
def test_experiment_rejects_zero_time_step():
    simulation = Simulation()
    experiment = Experiment()

    with pytest.raises(ValueError):
        simulation.run_experiment(experiment, dt=0.0)


def test_experiment_rejects_negative_time_step():
    simulation = Simulation()
    experiment = Experiment()

    with pytest.raises(ValueError):
        simulation.run_experiment(experiment, dt=-0.01)

def test_velocity_control_advances_simulation():
    simulation = Simulation()

    controller = WheelVelocityController(
        left=PIDController(
            kp=0.5, ki=0.0, kd=0.0,
            output_min=-12.0, output_max=12.0,
        ),
        right=PIDController(
            kp=0.5, ki=0.0, kd=0.0,
            output_min=-12.0, output_max=12.0,
        ),
    )

    simulation.run_velocity_control(
        controller=controller,
        target_left=10.0,
        target_right=10.0,
        duration=0.1,
        dt=0.01,
    )

    assert simulation.elapsed_time == pytest.approx(0.1)
    assert len(simulation.trajectory.time) == 11
    assert simulation.robot.left_motor.angular_velocity > 0
    assert simulation.robot.right_motor.angular_velocity > 0


def test_velocity_control_handles_different_wheel_targets():
    simulation = Simulation()

    controller = WheelVelocityController(
        left=PIDController(
            kp=0.5, ki=0.0, kd=0.0,
            output_min=-12.0, output_max=12.0,
        ),
        right=PIDController(
            kp=0.5, ki=0.0, kd=0.0,
            output_min=-12.0, output_max=12.0,
        ),
    )

    simulation.run_velocity_control(
        controller,
        target_left=10.0,
        target_right=0.0,
        duration=0.1,
        dt=0.01,
    )

    assert (
        simulation.robot.left_motor.angular_velocity
        > simulation.robot.right_motor.angular_velocity
    )


def test_velocity_control_rejects_zero_duration():
    simulation = Simulation()
    controller = WheelVelocityController(
        PIDController(1.0, 0.0, 0.0),
        PIDController(1.0, 0.0, 0.0),
    )

    with pytest.raises(ValueError):
        simulation.run_velocity_control(
            controller, 10.0, 10.0, duration=0.0
        )


def test_velocity_control_rejects_invalid_time_step():
    simulation = Simulation()
    controller = WheelVelocityController(
        PIDController(1.0, 0.0, 0.0),
        PIDController(1.0, 0.0, 0.0),
    )

    with pytest.raises(ValueError):
        simulation.run_velocity_control(
            controller, 10.0, 10.0, duration=1.0, dt=0.0
        )
def test_position_control_advances_simulation():
    simulation = Simulation()

    controller = WheelPositionController(
        left=PIDController(
            kp=5.0, ki=0.0, kd=0.0,
            output_min=-12.0, output_max=12.0,
        ),
        right=PIDController(
            kp=5.0, ki=0.0, kd=0.0,
            output_min=-12.0, output_max=12.0,
        ),
    )

    simulation.run_position_control(
        controller,
        target_left=1.0,
        target_right=1.0,
        duration=0.5,
        dt=0.01,
    )

    assert simulation.elapsed_time == pytest.approx(0.5)
    assert len(simulation.trajectory.time) == 51

    assert simulation.robot.left_motor.angular_position > 0.0
    assert simulation.robot.right_motor.angular_position > 0.0


def test_position_control_handles_different_wheel_targets():
    simulation = Simulation()

    controller = WheelPositionController(
        left=PIDController(kp=5.0, ki=0.0, kd=0.0),
        right=PIDController(kp=5.0, ki=0.0, kd=0.0),
    )

    simulation.run_position_control(
        controller,
        target_left=2.0,
        target_right=0.5,
        duration=0.5,
        dt=0.01,
    )

    assert (
        simulation.robot.left_motor.angular_position
        > simulation.robot.right_motor.angular_position
    )


def test_position_control_rejects_zero_duration():
    simulation = Simulation()

    controller = WheelPositionController(
        PIDController(1.0, 0.0, 0.0),
        PIDController(1.0, 0.0, 0.0),
    )

    with pytest.raises(ValueError):
        simulation.run_position_control(
            controller, 1.0, 1.0, duration=0.0
        )


def test_position_control_rejects_invalid_time_step():
    simulation = Simulation()

    controller = WheelPositionController(
        PIDController(1.0, 0.0, 0.0),
        PIDController(1.0, 0.0, 0.0),
    )

    with pytest.raises(ValueError):
        simulation.run_position_control(
            controller, 1.0, 1.0, duration=1.0, dt=0.0
        )

def test_position_control_uses_encoder_feedback():
    simulation = Simulation()

    controller = WheelPositionController(
        left=PIDController(5.0, 0.0, 1.0, -12.0, 12.0),
        right=PIDController(5.0, 0.0, 1.0, -12.0, 12.0),
    )

    simulation.run_position_control(
        controller,
        target_left=1.0,
        target_right=1.0,
        duration=3.0,
        dt=0.01,
        use_encoders=True,
    )

    assert simulation.robot.left_motor.angular_position > 0.0
    assert simulation.robot.right_motor.angular_position > 0.0


def test_position_control_ideal_feedback_remains_default():
    simulation = Simulation()

    controller = WheelPositionController(
        left=PIDController(5.0, 0.0, 1.0, -12.0, 12.0),
        right=PIDController(5.0, 0.0, 1.0, -12.0, 12.0),
    )

    simulation.run_position_control(
        controller,
        target_left=1.0,
        target_right=1.0,
        duration=3.0,
        dt=0.01,
    )

    assert simulation.robot.left_motor.angular_position == pytest.approx(
        1.0, abs=0.01
    )


def test_encoder_feedback_uses_quantized_measurements():
    simulation = Simulation()

    simulation.robot.left_motor.angular_position = 0.123

    assert simulation.robot.left_encoder_position != pytest.approx(0.123)
    assert simulation.robot.left_encoder_position == pytest.approx(
        simulation.robot.left_encoder.measure_angle(0.123)
    )
def test_chassis_velocity_control_drives_straight():
    simulation = Simulation()

    controller = WheelVelocityController(
        left=PIDController(0.5, 0.0, 0.0, -12.0, 12.0),
        right=PIDController(0.5, 0.0, 0.0, -12.0, 12.0),
    )

    simulation.run_chassis_velocity_control(
        controller,
        linear_velocity=0.5,
        angular_velocity=0.0,
        duration=0.1,
    )

    left = simulation.robot.left_motor.angular_velocity
    right = simulation.robot.right_motor.angular_velocity

    assert left > 0
    assert right > 0
    assert left == pytest.approx(right, abs=1e-6)


def test_chassis_velocity_control_turns():
    simulation = Simulation()

    controller = WheelVelocityController(
        left=PIDController(0.5, 0.0, 0.0, -12.0, 12.0),
        right=PIDController(0.5, 0.0, 0.0, -12.0, 12.0),
    )

    simulation.run_chassis_velocity_control(
        controller,
        linear_velocity=0.5,
        angular_velocity=1.0,
        duration=0.1,
    )

    left = simulation.robot.left_motor.angular_velocity
    right = simulation.robot.right_motor.angular_velocity

    assert right > left


def test_chassis_velocity_control_rotates_in_place():
    simulation = Simulation()

    controller = WheelVelocityController(
        left=PIDController(0.5, 0.0, 0.0, -12.0, 12.0),
        right=PIDController(0.5, 0.0, 0.0, -12.0, 12.0),
    )

    simulation.run_chassis_velocity_control(
        controller,
        linear_velocity=0.0,
        angular_velocity=1.0,
        duration=0.1,
    )

    left = simulation.robot.left_motor.angular_velocity
    right = simulation.robot.right_motor.angular_velocity

    assert left < 0
    assert right > 0
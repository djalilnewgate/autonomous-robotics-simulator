
import pytest
import math

from robot_sim.simulation import Simulation
from robot_sim.experiment import Experiment, ExperimentStep
from robot_sim.controller import (
    PIDController,
    WheelVelocityController,
    WheelPositionController,
)
from robot_sim.navigation import WaypointController
from robot_sim.metrics import WaypointResult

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


def make_waypoint_simulation():
    simulation = Simulation()
    navigation_controller = WaypointController(
        linear_gain=1.0,
        angular_gain=2.0,
        max_linear_speed=0.3,
        max_angular_speed=2.0,
    )
    velocity_controller = WheelVelocityController(
        left=PIDController(0.5, 0.0, 0.0, -12.0, 12.0),
        right=PIDController(0.5, 0.0, 0.0, -12.0, 12.0),
    )
    return simulation, navigation_controller, velocity_controller


def test_run_waypoint_with_result_reports_segment_metrics():
    simulation, navigation_controller, velocity_controller = (
        make_waypoint_simulation()
    )

    result = simulation.run_waypoint_with_result(
        navigation_controller,
        velocity_controller,
        0.5,
        0.0,
        dt=0.02,
    )

    assert isinstance(result, WaypointResult)
    assert result.reached is True
    assert result.position_error <= navigation_controller.distance_tolerance
    assert result.travel_time == pytest.approx(simulation.elapsed_time, abs=1e-9)
    assert 0.45 <= result.path_length <= 0.6
    assert abs(result.heading_error) < math.radians(10)


def test_run_waypoint_with_result_measures_each_consecutive_segment():
    simulation, navigation_controller, velocity_controller = (
        make_waypoint_simulation()
    )

    simulation.run_waypoint_with_result(
        navigation_controller,
        velocity_controller,
        0.5,
        0.0,
        dt=0.02,
    )
    start_time = simulation.elapsed_time

    second_result = simulation.run_waypoint_with_result(
        navigation_controller,
        velocity_controller,
        0.5,
        0.5,
        dt=0.02,
    )

    assert second_result.travel_time == pytest.approx(
        simulation.elapsed_time - start_time,
        abs=1e-9,
    )
    assert 0.4 <= second_result.path_length <= 0.6
    assert abs(second_result.heading_error) < math.radians(15)


def test_run_waypoint_with_result_reports_timeout_metrics():
    simulation, navigation_controller, velocity_controller = (
        make_waypoint_simulation()
    )

    result = simulation.run_waypoint_with_result(
        navigation_controller,
        velocity_controller,
        0.5,
        0.0,
        max_duration=0.5,
        dt=0.02,
    )

    assert result.reached is False
    assert abs(result.travel_time - 0.5) <= 0.02
    assert result.position_error > navigation_controller.distance_tolerance


def test_run_waypoint_with_result_handles_target_at_start_pose():
    simulation, navigation_controller, velocity_controller = (
        make_waypoint_simulation()
    )

    result = simulation.run_waypoint_with_result(
        navigation_controller,
        velocity_controller,
        simulation.robot.x,
        simulation.robot.y,
        dt=0.02,
    )

    assert result.reached is True
    assert result.travel_time == 0.0
    assert result.path_length == 0.0
    assert result.position_error == 0.0
    assert result.heading_error == 0.0


def test_run_waypoint_with_result_matches_run_waypoint_motion():
    plain_simulation, plain_navigation, plain_velocity = (
        make_waypoint_simulation()
    )
    result_simulation, result_navigation, result_velocity = (
        make_waypoint_simulation()
    )

    reached = plain_simulation.run_waypoint(
        plain_navigation,
        plain_velocity,
        0.5,
        0.0,
        dt=0.02,
    )
    result = result_simulation.run_waypoint_with_result(
        result_navigation,
        result_velocity,
        0.5,
        0.0,
        dt=0.02,
    )

    assert plain_simulation.robot.x == pytest.approx(
        result_simulation.robot.x, abs=1e-12
    )
    assert plain_simulation.robot.y == pytest.approx(
        result_simulation.robot.y, abs=1e-12
    )
    assert plain_simulation.robot.theta == pytest.approx(
        result_simulation.robot.theta, abs=1e-12
    )
    assert plain_simulation.elapsed_time == pytest.approx(
        result_simulation.elapsed_time, abs=1e-12
    )
    assert reached is result.reached


@pytest.mark.parametrize("max_duration", [0.0, -1.0])
def test_run_waypoint_with_result_rejects_invalid_max_duration(max_duration):
    simulation, navigation_controller, velocity_controller = (
        make_waypoint_simulation()
    )

    with pytest.raises(ValueError):
        simulation.run_waypoint_with_result(
            navigation_controller,
            velocity_controller,
            0.5,
            0.0,
            max_duration=max_duration,
            dt=0.02,
        )


def test_run_waypoint_with_result_left_turn_heading_error_sign():
    simulation, navigation_controller, velocity_controller = (
        make_waypoint_simulation()
    )

    result = simulation.run_waypoint_with_result(
        navigation_controller,
        velocity_controller,
        0.0,
        0.5,
        max_duration=0.1,
        dt=0.02,
    )

    assert result.reached is False
    assert result.heading_error < 0
    assert result.heading_error == pytest.approx(
        simulation.robot.theta - math.pi / 2,
        abs=1e-9,
    )


def test_run_waypoint_with_result_right_turn_heading_error_sign():
    simulation, navigation_controller, velocity_controller = (
        make_waypoint_simulation()
    )

    result = simulation.run_waypoint_with_result(
        navigation_controller,
        velocity_controller,
        0.0,
        -0.5,
        max_duration=0.1,
        dt=0.02,
    )

    assert result.heading_error > 0
    assert result.heading_error == pytest.approx(
        simulation.robot.theta + math.pi / 2,
        abs=1e-9,
    )


def test_run_waypoint_with_result_zero_path_length_is_float():
    simulation, navigation_controller, velocity_controller = (
        make_waypoint_simulation()
    )

    result = simulation.run_waypoint_with_result(
        navigation_controller,
        velocity_controller,
        simulation.robot.x,
        simulation.robot.y,
        dt=0.02,
    )

    assert isinstance(result.path_length, float)


def test_run_waypoints_aggregates_full_navigation_run():
    simulation, navigation_controller, velocity_controller = (
        make_waypoint_simulation()
    )
    waypoints = [(0.5, 0.0), (0.5, 0.5), (0.0, 0.5)]

    result = simulation.run_waypoints(
        navigation_controller,
        velocity_controller,
        waypoints,
        dt=0.02,
    )

    assert len(result.segments) == 3
    assert result.all_reached is True
    assert result.waypoints_reached == 3
    assert result.total_time == pytest.approx(
        simulation.elapsed_time,
        abs=1e-9,
    )
    assert [
        (segment.target_x, segment.target_y)
        for segment in result.segments
    ] == waypoints


def test_run_waypoints_matches_sequential_segment_runs():
    batch_simulation, batch_navigation, batch_velocity = (
        make_waypoint_simulation()
    )
    sequential_simulation, sequential_navigation, sequential_velocity = (
        make_waypoint_simulation()
    )
    waypoints = [(0.5, 0.0), (0.5, 0.5), (0.0, 0.5)]

    batch_result = batch_simulation.run_waypoints(
        batch_navigation,
        batch_velocity,
        waypoints,
        dt=0.02,
    )
    sequential_results = [
        sequential_simulation.run_waypoint_with_result(
            sequential_navigation,
            sequential_velocity,
            target_x,
            target_y,
            dt=0.02,
        )
        for target_x, target_y in waypoints
    ]

    assert batch_simulation.robot.x == pytest.approx(
        sequential_simulation.robot.x,
        abs=1e-12,
    )
    assert batch_simulation.robot.y == pytest.approx(
        sequential_simulation.robot.y,
        abs=1e-12,
    )
    assert batch_simulation.robot.theta == pytest.approx(
        sequential_simulation.robot.theta,
        abs=1e-12,
    )
    assert batch_simulation.elapsed_time == pytest.approx(
        sequential_simulation.elapsed_time,
        abs=1e-12,
    )
    assert [segment.travel_time for segment in batch_result.segments] == pytest.approx(
        [segment.travel_time for segment in sequential_results],
        abs=1e-12,
    )
    assert [segment.path_length for segment in batch_result.segments] == pytest.approx(
        [segment.path_length for segment in sequential_results],
        abs=1e-12,
    )


def test_run_waypoints_stops_after_first_timeout():
    simulation, navigation_controller, velocity_controller = (
        make_waypoint_simulation()
    )

    result = simulation.run_waypoints(
        navigation_controller,
        velocity_controller,
        [(0.5, 0.0), (0.5, 0.5)],
        max_duration_per_waypoint=0.5,
        dt=0.02,
    )

    assert len(result.segments) == 1
    assert result.all_reached is False
    assert result.waypoints_reached == 0
    assert abs(simulation.elapsed_time - 0.5) <= 0.02


@pytest.mark.parametrize("waypoints", [[], iter(())])
def test_run_waypoints_rejects_empty_iterable(waypoints):
    simulation, navigation_controller, velocity_controller = (
        make_waypoint_simulation()
    )

    with pytest.raises(ValueError, match="empty"):
        simulation.run_waypoints(
            navigation_controller,
            velocity_controller,
            waypoints,
            dt=0.02,
        )


@pytest.mark.parametrize("max_duration", [0.0, -1.0])
def test_run_waypoints_rejects_invalid_max_duration(max_duration):
    simulation, navigation_controller, velocity_controller = (
        make_waypoint_simulation()
    )

    with pytest.raises(ValueError):
        simulation.run_waypoints(
            navigation_controller,
            velocity_controller,
            [(0.5, 0.0)],
            max_duration_per_waypoint=max_duration,
            dt=0.02,
        )


def test_run_waypoints_accepts_generator():
    simulation, navigation_controller, velocity_controller = (
        make_waypoint_simulation()
    )
    waypoints = ((x, y) for x, y in [(0.5, 0.0), (0.5, 0.5)])

    result = simulation.run_waypoints(
        navigation_controller,
        velocity_controller,
        waypoints,
        dt=0.02,
    )

    assert len(result.segments) == 2


def test_run_waypoint_with_result_zero_settle_matches_default():
    first_simulation, first_navigation, first_velocity = (
        make_waypoint_simulation()
    )
    second_simulation, second_navigation, second_velocity = (
        make_waypoint_simulation()
    )

    default_result = first_simulation.run_waypoint_with_result(
        first_navigation,
        first_velocity,
        0.5,
        0.0,
        dt=0.02,
    )
    zero_settle_result = second_simulation.run_waypoint_with_result(
        second_navigation,
        second_velocity,
        0.5,
        0.0,
        dt=0.02,
        settle_time=0.0,
    )

    assert second_simulation.robot.x == pytest.approx(
        first_simulation.robot.x,
        abs=1e-12,
    )
    assert second_simulation.robot.y == pytest.approx(
        first_simulation.robot.y,
        abs=1e-12,
    )
    assert second_simulation.robot.theta == pytest.approx(
        first_simulation.robot.theta,
        abs=1e-12,
    )
    assert second_simulation.elapsed_time == pytest.approx(
        first_simulation.elapsed_time,
        abs=1e-12,
    )
    assert zero_settle_result.travel_time == pytest.approx(
        default_result.travel_time,
        abs=1e-12,
    )
    assert zero_settle_result.position_error == pytest.approx(
        default_result.position_error,
        abs=1e-12,
    )
    assert zero_settle_result.heading_error == pytest.approx(
        default_result.heading_error,
        abs=1e-12,
    )
    assert zero_settle_result.path_length == pytest.approx(
        default_result.path_length,
        abs=1e-12,
    )


def test_run_waypoint_with_result_settles_after_arrival():
    settled_simulation, settled_navigation, settled_velocity = (
        make_waypoint_simulation()
    )
    moving_simulation, moving_navigation, moving_velocity = (
        make_waypoint_simulation()
    )

    settled_result = settled_simulation.run_waypoint_with_result(
        settled_navigation,
        settled_velocity,
        0.5,
        0.0,
        dt=0.02,
        settle_time=0.5,
    )
    moving_result = moving_simulation.run_waypoint_with_result(
        moving_navigation,
        moving_velocity,
        0.5,
        0.0,
        dt=0.02,
        settle_time=0.0,
    )

    assert settled_result.travel_time == pytest.approx(
        moving_result.travel_time,
        abs=1e-9,
    )
    assert settled_simulation.elapsed_time == pytest.approx(
        settled_result.travel_time + 0.5,
        abs=1e-9,
    )
    assert settled_result.path_length > moving_result.path_length
    assert (
        settled_result.path_length - moving_result.path_length
        == pytest.approx(0.037, abs=0.01)
    )
    assert settled_result.position_error == pytest.approx(0.012, abs=0.005)
    assert settled_result.position_error < moving_result.position_error


def test_run_waypoint_with_result_does_not_settle_after_timeout():
    simulation, navigation_controller, velocity_controller = (
        make_waypoint_simulation()
    )

    result = simulation.run_waypoint_with_result(
        navigation_controller,
        velocity_controller,
        0.5,
        0.0,
        max_duration=0.5,
        dt=0.02,
        settle_time=0.5,
    )

    assert result.reached is False
    assert abs(simulation.elapsed_time - 0.5) <= 0.02


@pytest.mark.parametrize("settle_time", [-1.0, float("nan"), float("inf")])
def test_run_waypoint_with_result_rejects_invalid_settle_time(settle_time):
    simulation, navigation_controller, velocity_controller = (
        make_waypoint_simulation()
    )

    with pytest.raises(ValueError, match="settle_time"):
        simulation.run_waypoint_with_result(
            navigation_controller,
            velocity_controller,
            0.5,
            0.0,
            dt=0.02,
            settle_time=settle_time,
        )


def test_run_waypoints_optionally_resets_controller_per_segment():
    reset_simulation, reset_navigation, reset_velocity = (
        make_waypoint_simulation()
    )
    preserve_simulation, preserve_navigation, preserve_velocity = (
        make_waypoint_simulation()
    )
    reset_count = [0]
    original_reset = reset_velocity.reset

    def count_reset():
        reset_count[0] += 1
        original_reset()

    reset_velocity.reset = count_reset
    reset_simulation.run_waypoints(
        reset_navigation,
        reset_velocity,
        [(0.5, 0.0), (0.5, 0.5)],
        dt=0.02,
        reset_controllers=True,
    )
    assert reset_count[0] == 2

    preserve_count = [0]
    original_preserve_reset = preserve_velocity.reset

    def count_preserve_reset():
        preserve_count[0] += 1
        original_preserve_reset()

    preserve_velocity.reset = count_preserve_reset
    preserve_simulation.run_waypoints(
        preserve_navigation,
        preserve_velocity,
        [(0.5, 0.0), (0.5, 0.5)],
        dt=0.02,
        reset_controllers=False,
    )
    assert preserve_count[0] == 0


def test_run_waypoints_settles_after_each_reached_segment():
    simulation, navigation_controller, velocity_controller = (
        make_waypoint_simulation()
    )

    result = simulation.run_waypoints(
        navigation_controller,
        velocity_controller,
        [(0.5, 0.0), (0.5, 0.5)],
        dt=0.02,
        settle_time=0.3,
    )

    assert result.all_reached is True
    assert simulation.elapsed_time == pytest.approx(
        result.total_time + 2 * 0.3,
        abs=1e-9,
    )

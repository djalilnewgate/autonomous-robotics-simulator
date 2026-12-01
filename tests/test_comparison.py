import pytest

from robot_sim.comparison import TrialResult, run_navigation_trial
from robot_sim.controller import PIDController, WheelVelocityController
from robot_sim.metrics import NavigationResult, WaypointResult
from robot_sim.navigation import WaypointController


def make_controllers(max_linear_speed=0.3):
    navigation_controller = WaypointController(
        linear_gain=1.0,
        angular_gain=2.0,
        max_linear_speed=max_linear_speed,
        max_angular_speed=2.0,
    )
    velocity_controller = WheelVelocityController(
        left=PIDController(0.5, 0.0, 0.0, -12.0, 12.0),
        right=PIDController(0.5, 0.0, 0.0, -12.0, 12.0),
    )
    return navigation_controller, velocity_controller


def test_trial_result_stores_label_and_navigation():
    navigation = NavigationResult(
        (WaypointResult(0.5, 0.0, True, 1.0, 0.0, 0.0, 0.5),)
    )

    result = TrialResult("baseline", navigation)

    assert result.label == "baseline"
    assert result.navigation is navigation


@pytest.mark.parametrize("label", ["", "   "])
def test_trial_result_rejects_empty_label(label):
    navigation = NavigationResult(
        (WaypointResult(0.0, 0.0, True, 0.0, 0.0, 0.0, 0.0),)
    )

    with pytest.raises(ValueError, match="label"):
        TrialResult(label, navigation)


def test_trial_result_rejects_non_navigation_result():
    with pytest.raises(ValueError, match="NavigationResult"):
        TrialResult("trial", None)


def test_run_navigation_trial_completes_demo_route():
    navigation_controller, velocity_controller = make_controllers()
    waypoints = [(0.5, 0.0), (0.5, 0.5), (0.0, 0.5)]

    result = run_navigation_trial(
        "demo route",
        navigation_controller,
        velocity_controller,
        waypoints,
        max_duration_per_waypoint=15.0,
        dt=0.02,
    )

    assert result.label == "demo route"
    assert len(result.navigation.segments) == 3
    assert result.navigation.all_reached is True
    assert result.navigation.total_time == pytest.approx(12.18, abs=0.05)


def test_run_navigation_trial_is_deterministic_and_independent():
    waypoints = [(0.5, 0.0), (0.5, 0.5), (0.0, 0.5)]
    first_navigation, first_velocity = make_controllers()
    second_navigation, second_velocity = make_controllers()

    first = run_navigation_trial(
        "first",
        first_navigation,
        first_velocity,
        waypoints,
        max_duration_per_waypoint=15.0,
        dt=0.02,
    )
    second = run_navigation_trial(
        "second",
        second_navigation,
        second_velocity,
        waypoints,
        max_duration_per_waypoint=15.0,
        dt=0.02,
    )

    assert first.navigation.total_time == pytest.approx(
        second.navigation.total_time,
        abs=1e-12,
    )
    assert first.navigation.total_path_length == pytest.approx(
        second.navigation.total_path_length,
        abs=1e-12,
    )
    expected_targets = waypoints
    assert [
        (segment.target_x, segment.target_y)
        for segment in first.navigation.segments
    ] == expected_targets
    assert [
        (segment.target_x, segment.target_y)
        for segment in second.navigation.segments
    ] == expected_targets


def test_run_navigation_trial_max_speed_changes_travel_time():
    waypoints = [(0.5, 0.0)]
    slow_navigation, slow_velocity = make_controllers(max_linear_speed=0.15)
    fast_navigation, fast_velocity = make_controllers(max_linear_speed=0.3)

    slow = run_navigation_trial(
        "slow",
        slow_navigation,
        slow_velocity,
        waypoints,
        max_duration_per_waypoint=15.0,
        dt=0.02,
    )
    fast = run_navigation_trial(
        "fast",
        fast_navigation,
        fast_velocity,
        waypoints,
        max_duration_per_waypoint=15.0,
        dt=0.02,
    )

    assert slow.navigation.total_time > fast.navigation.total_time
    assert slow.navigation.all_reached is True
    assert fast.navigation.all_reached is True


def test_run_navigation_trial_stops_at_first_timeout():
    navigation_controller, velocity_controller = make_controllers()

    result = run_navigation_trial(
        "timeout",
        navigation_controller,
        velocity_controller,
        [(0.5, 0.0), (0.5, 0.5)],
        max_duration_per_waypoint=0.5,
        dt=0.02,
    )

    assert result.navigation.all_reached is False
    assert len(result.navigation.segments) == 1


@pytest.mark.parametrize("max_duration", [0.0, -1.0])
def test_run_navigation_trial_propagates_invalid_duration(max_duration):
    navigation_controller, velocity_controller = make_controllers()

    with pytest.raises(ValueError):
        run_navigation_trial(
            "invalid duration",
            navigation_controller,
            velocity_controller,
            [(0.5, 0.0)],
            max_duration_per_waypoint=max_duration,
            dt=0.02,
        )


def make_controllers_with_kp(kp):
    navigation_controller = WaypointController(1.0, 2.0, 0.3, 2.0)
    velocity_controller = WheelVelocityController(
        left=PIDController(kp, 0.0, 0.0, -12.0, 12.0),
        right=PIDController(kp, 0.0, 0.0, -12.0, 12.0),
    )
    return navigation_controller, velocity_controller


def make_geared_robot_config():
    from robot_sim.config import MotorConfig, RobotConfig

    motor_config = MotorConfig.from_datasheet(
        12.0,
        200.0,
        0.25,
        6.0,
        gear_ratio=30.0,
    )
    return RobotConfig(
        left_motor=motor_config,
        right_motor=motor_config,
    )


def test_run_navigation_trial_default_robot_config_matches_none():
    from robot_sim.config import RobotConfig

    waypoints = [(0.5, 0.0)]
    default_navigation, default_velocity = make_controllers_with_kp(0.5)
    configured_navigation, configured_velocity = make_controllers_with_kp(0.5)

    default_result = run_navigation_trial(
        "default",
        default_navigation,
        default_velocity,
        waypoints,
        max_duration_per_waypoint=6.0,
        dt=0.02,
    )
    configured_result = run_navigation_trial(
        "configured default",
        configured_navigation,
        configured_velocity,
        waypoints,
        max_duration_per_waypoint=6.0,
        dt=0.02,
        robot_config=RobotConfig(),
    )

    assert configured_result.navigation.total_time == pytest.approx(
        default_result.navigation.total_time,
        abs=1e-12,
    )
    assert configured_result.navigation.total_path_length == pytest.approx(
        default_result.navigation.total_path_length,
        abs=1e-12,
    )


def test_run_navigation_trial_geared_robot_changes_result():
    from robot_sim.config import RobotConfig

    waypoints = [(0.5, 0.0)]
    geared_navigation, geared_velocity = make_controllers_with_kp(2.0)
    placeholder_navigation, placeholder_velocity = make_controllers_with_kp(0.5)

    geared_result = run_navigation_trial(
        "geared",
        geared_navigation,
        geared_velocity,
        waypoints,
        max_duration_per_waypoint=6.0,
        dt=0.02,
        robot_config=make_geared_robot_config(),
    )
    placeholder_result = run_navigation_trial(
        "placeholder",
        placeholder_navigation,
        placeholder_velocity,
        waypoints,
        max_duration_per_waypoint=6.0,
        dt=0.02,
        robot_config=RobotConfig(),
    )

    assert geared_result.navigation.all_reached is True
    assert geared_result.navigation.total_time == pytest.approx(
        3.14,
        abs=0.15,
    )
    assert (
        geared_result.navigation.total_time
        > placeholder_result.navigation.total_time
    )


def test_run_navigation_trial_higher_gain_is_faster_with_geared_robot():
    waypoints = [(0.5, 0.0)]
    higher_navigation, higher_velocity = make_controllers_with_kp(2.0)
    lower_navigation, lower_velocity = make_controllers_with_kp(1.0)
    robot_config = make_geared_robot_config()

    higher_result = run_navigation_trial(
        "higher gain",
        higher_navigation,
        higher_velocity,
        waypoints,
        max_duration_per_waypoint=6.0,
        dt=0.02,
        robot_config=robot_config,
    )
    lower_result = run_navigation_trial(
        "lower gain",
        lower_navigation,
        lower_velocity,
        waypoints,
        max_duration_per_waypoint=6.0,
        dt=0.02,
        robot_config=robot_config,
    )

    assert higher_result.navigation.total_time < lower_result.navigation.total_time
    assert higher_result.navigation.all_reached is True
    assert lower_result.navigation.all_reached is True


def test_run_navigation_trial_geared_robot_is_deterministic():
    waypoints = [(0.5, 0.0)]
    robot_config = make_geared_robot_config()
    first_navigation, first_velocity = make_controllers_with_kp(2.0)
    second_navigation, second_velocity = make_controllers_with_kp(2.0)

    first_result = run_navigation_trial(
        "first geared trial",
        first_navigation,
        first_velocity,
        waypoints,
        max_duration_per_waypoint=6.0,
        dt=0.02,
        robot_config=robot_config,
    )
    second_result = run_navigation_trial(
        "second geared trial",
        second_navigation,
        second_velocity,
        waypoints,
        max_duration_per_waypoint=6.0,
        dt=0.02,
        robot_config=robot_config,
    )

    assert first_result.navigation.total_time == pytest.approx(
        second_result.navigation.total_time,
        abs=1e-12,
    )


@pytest.mark.parametrize("robot_config", [42, "config"])
def test_run_navigation_trial_rejects_invalid_robot_config(robot_config):
    navigation_controller, velocity_controller = make_controllers_with_kp(0.5)

    with pytest.raises(ValueError, match="robot_config"):
        run_navigation_trial(
            "invalid config",
            navigation_controller,
            velocity_controller,
            [(0.5, 0.0)],
            max_duration_per_waypoint=6.0,
            dt=0.02,
            robot_config=robot_config,
        )


def test_run_navigation_trial_forwards_settle_time():
    waypoints = [(0.5, 0.0)]
    moving_navigation, moving_velocity = make_controllers_with_kp(0.5)
    settled_navigation, settled_velocity = make_controllers_with_kp(0.5)

    moving_result = run_navigation_trial(
        "moving",
        moving_navigation,
        moving_velocity,
        waypoints,
        max_duration_per_waypoint=6.0,
        dt=0.02,
    )
    settled_result = run_navigation_trial(
        "settled",
        settled_navigation,
        settled_velocity,
        waypoints,
        max_duration_per_waypoint=6.0,
        dt=0.02,
        settle_time=0.3,
    )

    assert settled_result.navigation.total_time == pytest.approx(
        moving_result.navigation.total_time,
        abs=1e-9,
    )
    assert (
        settled_result.navigation.total_path_length
        > moving_result.navigation.total_path_length
    )


def test_run_navigation_trial_reset_controllers_matches_default_for_p_only():
    waypoints = [(0.5, 0.0), (0.5, 0.5)]
    default_navigation, default_velocity = make_controllers_with_kp(0.5)
    reset_navigation, reset_velocity = make_controllers_with_kp(0.5)

    default_result = run_navigation_trial(
        "default controller state",
        default_navigation,
        default_velocity,
        waypoints,
        dt=0.02,
    )
    reset_result = run_navigation_trial(
        "reset controller state",
        reset_navigation,
        reset_velocity,
        waypoints,
        dt=0.02,
        reset_controllers=True,
    )

    assert reset_result.navigation.total_time == pytest.approx(
        default_result.navigation.total_time,
        abs=1e-12,
    )
    assert reset_result.navigation.total_path_length == pytest.approx(
        default_result.navigation.total_path_length,
        abs=1e-12,
    )

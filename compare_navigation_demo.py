"""Compare navigation performance across motor and controller settings."""

import math

from robot_sim.comparison import TrialResult, run_navigation_trial
from robot_sim.config import MotorConfig, RobotConfig
from robot_sim.controller import PIDController, WheelVelocityController
from robot_sim.navigation import WaypointController


def print_comparison(trials: list[TrialResult], waypoint_count: int) -> None:
    """Print aggregate navigation metrics in a fixed-width table."""

    print(
        f"{'Setting':<27} {'Reached':>9} {'Total time (s)':>15} "
        f"{'Path (m)':>11} {'Max pos err (m)':>17} "
        f"{'Max |heading| (deg)':>21}"
    )
    print("-" * 107)

    for trial in trials:
        navigation = trial.navigation
        max_position_error = max(
            segment.position_error for segment in navigation.segments
        )
        max_heading_error = max(
            abs(math.degrees(segment.heading_error))
            for segment in navigation.segments
        )
        reached = f"{navigation.waypoints_reached}/{waypoint_count}"

        print(
            f"{trial.label:<27} {reached:>9} "
            f"{navigation.total_time:15.2f} "
            f"{navigation.total_path_length:11.3f} "
            f"{max_position_error:17.3f} {max_heading_error:21.2f}"
        )


def main() -> None:
    waypoints = [(0.5, 0.0), (0.5, 0.5), (0.0, 0.5)]
    settings = [
        ("placeholder kp=0.5", "placeholder", 0.5, 0.0, 0.02, 0.0, False),
        ("geared kp=0.5", "geared", 0.5, 0.0, 0.02, 0.0, False),
        ("geared kp=1", "geared", 1.0, 0.0, 0.02, 0.0, False),
        ("geared kp=2", "geared", 2.0, 0.0, 0.02, 0.0, False),
        ("geared kp=2 ki=2", "geared", 2.0, 2.0, 0.02, 0.0, False),
        ("geared kp=5 dt=20ms", "geared", 5.0, 0.0, 0.02, 0.0, False),
        ("geared kp=5 dt=5ms", "geared", 5.0, 0.0, 0.005, 0.0, False),
        ("geared kp=2 ki=2 settle", "geared", 2.0, 2.0, 0.02, 0.5, True),
    ]

    trials = []
    for label, robot_type, kp, ki, dt, settle_time, reset_controllers in settings:
        navigation_controller = WaypointController(
            linear_gain=1.0,
            angular_gain=2.0,
            max_linear_speed=0.3,
            max_angular_speed=2.0,
        )
        velocity_controller = WheelVelocityController(
            left=PIDController(kp, ki, 0.0, -12.0, 12.0),
            right=PIDController(kp, ki, 0.0, -12.0, 12.0),
        )

        if robot_type == "geared":
            motor_config = MotorConfig.from_datasheet(
                12.0,
                200.0,
                0.25,
                6.0,
                gear_ratio=30.0,
            )
            robot_config = RobotConfig(
                left_motor=motor_config,
                right_motor=motor_config,
            )
        else:
            robot_config = RobotConfig()

        trials.append(
            run_navigation_trial(
                label,
                navigation_controller,
                velocity_controller,
                waypoints,
                max_duration_per_waypoint=10.0,
                dt=dt,
                robot_config=robot_config,
                settle_time=settle_time,
                reset_controllers=reset_controllers,
            )
        )

    print_comparison(trials, len(waypoints))


if __name__ == "__main__":
    main()

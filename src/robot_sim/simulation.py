
from dataclasses import dataclass, field
from copy import deepcopy
from collections.abc import Iterable
import math

from robot_sim.robot import Robot
from robot_sim.trajectory import Trajectory
from robot_sim.experiment import Experiment, ExperimentResult
from robot_sim.controller import (
    WheelVelocityController,
    WheelPositionController,
)
from robot_sim.kinematics import DifferentialDriveKinematics
from robot_sim.navigation import (
    WaypointController,
    calculate_distance,
    calculate_heading_error,
)
from robot_sim.metrics import NavigationResult, WaypointResult
@dataclass
class Simulation:
    robot: Robot = field(default_factory=Robot)
    trajectory: Trajectory = field(default_factory=Trajectory)
    elapsed_time: float = 0.0

    def __post_init__(self):
        """Record the initial robot pose at time zero."""

        if not self.trajectory.time:
            self.trajectory.record(self.robot, self.elapsed_time)

    def step(
    self,
    voltage_left: float,
    voltage_right: float,
    dt: float,
    load_torque_left: float = 0.0,
    load_torque_right: float = 0.0,
    ) -> None:
        """Advance the simulation by one time step."""

        if dt <= 0:
            raise ValueError("Time step must be positive.")

        self.robot.update_from_motor_voltages(
            voltage_left,
            voltage_right,
            dt,
            load_torque_left,
            load_torque_right
        )

        self.elapsed_time += dt

        self.trajectory.record(
            self.robot,
            self.elapsed_time
        )

    def run_velocity_control(
        self,
        controller: WheelVelocityController,
        target_left: float,
        target_right: float,
        duration: float,
        dt: float = 0.01,
    ) -> None:
        """Control both wheel velocities using closed-loop PID."""

        if duration <= 0:
            raise ValueError("Duration must be positive.")

        if dt <= 0:
            raise ValueError("Time step must be positive.")

        elapsed = 0.0

        while elapsed < duration - 1e-12:
            step_dt = min(dt, duration - elapsed)

            measured_left = self.robot.left_motor.angular_velocity
            measured_right = self.robot.right_motor.angular_velocity

            voltage_left, voltage_right = (
                controller.compute_voltages(
                    target_left,
                    target_right,
                    measured_left,
                    measured_right,
                    step_dt,
                )
            )

            self.step(
                voltage_left,
                voltage_right,
                step_dt,
            )

            elapsed += step_dt
    def run_chassis_velocity_control(
        self,
        controller: WheelVelocityController,
        linear_velocity: float,
        angular_velocity: float,
        duration: float,
        dt: float = 0.01,
    ) -> None:
        """Control chassis linear and angular velocity using wheel PID."""

        kinematics = DifferentialDriveKinematics(
            wheel_radius=self.robot.config.wheel_radius,
            wheel_base=self.robot.config.wheel_base,
        )

        target_left, target_right = kinematics.inverse_kinematics(
            linear_velocity,
            angular_velocity,
        )

        self.run_velocity_control(
            controller=controller,
            target_left=target_left,
            target_right=target_right,
            duration=duration,
            dt=dt,
        )
    def run_waypoint(
        self,
        navigation_controller: WaypointController,
        velocity_controller: WheelVelocityController,
        target_x: float,
        target_y: float,
        max_duration: float = 20.0,
        dt: float = 0.01,
    ) -> bool:
        """Navigate toward a waypoint using closed-loop wheel control."""

        if max_duration <= 0:
            raise ValueError("Maximum duration must be positive.")

        if dt <= 0:
            raise ValueError("Time step must be positive.")

        kinematics = DifferentialDriveKinematics(
            wheel_radius=self.robot.config.wheel_radius,
            wheel_base=self.robot.config.wheel_base,
        )

        elapsed = 0.0

        while elapsed < max_duration:
            linear_velocity, angular_velocity = (
                navigation_controller.compute_command(
                    self.robot.x,
                    self.robot.y,
                    self.robot.theta,
                    target_x,
                    target_y,
                )
            )

            if (
                linear_velocity == 0.0
                and angular_velocity == 0.0
            ):
                return True

            target_left, target_right = (
                kinematics.inverse_kinematics(
                    linear_velocity,
                    angular_velocity,
                )
            )

            step_dt = min(dt, max_duration - elapsed)

            self.run_velocity_control(
                controller=velocity_controller,
                target_left=target_left,
                target_right=target_right,
                duration=step_dt,
                dt=step_dt,
            )

            elapsed += step_dt

        return (
            calculate_distance(
                self.robot.x,
                self.robot.y,
                target_x,
                target_y,
            )
            <= navigation_controller.distance_tolerance
        )

    def run_waypoint_with_result(
        self,
        navigation_controller: WaypointController,
        velocity_controller: WheelVelocityController,
        target_x: float,
        target_y: float,
        max_duration: float = 20.0,
        dt: float = 0.01,
        settle_time: float = 0.0,
    ) -> WaypointResult:
        """Run waypoint navigation and report segment performance metrics.

        The result records travel time, final position and heading errors, and
        integrated path length for this segment. The existing ``run_waypoint``
        method and its behavior are unchanged. If reached, the robot can be
        settled using zero wheel velocity; travel time excludes settling, while
        pose-based metrics include the end of the settle phase.
        """

        if not math.isfinite(settle_time) or settle_time < 0:
            raise ValueError("settle_time must be finite and non-negative.")

        start_x, start_y = self.robot.x, self.robot.y
        start_time = self.elapsed_time
        start_index = len(self.trajectory.x) - 1

        reached = self.run_waypoint(
            navigation_controller=navigation_controller,
            velocity_controller=velocity_controller,
            target_x=target_x,
            target_y=target_y,
            max_duration=max_duration,
            dt=dt,
        )

        arrival_time = self.elapsed_time
        if reached and settle_time > 0:
            self.run_velocity_control(
                velocity_controller,
                0.0,
                0.0,
                settle_time,
                dt,
            )

        travel_time = arrival_time - start_time
        position_error = calculate_distance(
            self.robot.x,
            self.robot.y,
            target_x,
            target_y,
        )

        path_length = sum((
            math.hypot(x_next - x_prev, y_next - y_prev)
            for x_prev, y_prev, x_next, y_next in zip(
                self.trajectory.x[start_index:-1],
                self.trajectory.y[start_index:-1],
                self.trajectory.x[start_index + 1 :],
                self.trajectory.y[start_index + 1 :],
            )
        ), 0.0)

        if math.hypot(target_x - start_x, target_y - start_y) == 0:
            heading_error = 0.0
        else:
            # calculate_heading_error is bearing minus heading; negate it to
            # report final heading minus the segment bearing.
            heading_error = -calculate_heading_error(
                self.robot.theta,
                target_x,
                target_y,
                start_x,
                start_y,
            )

        return WaypointResult(
            target_x,
            target_y,
            reached,
            travel_time,
            position_error,
            heading_error,
            path_length,
        )

    def run_waypoints(
        self,
        navigation_controller: WaypointController,
        velocity_controller: WheelVelocityController,
        waypoints: Iterable[tuple[float, float]],
        max_duration_per_waypoint: float = 20.0,
        dt: float = 0.01,
        reset_controllers: bool = False,
        settle_time: float = 0.0,
    ) -> NavigationResult:
        """Navigate through waypoints and aggregate each segment's metrics.

        Navigation stops at the first waypoint timeout, and the failed segment
        is included in the returned result. When requested, the velocity
        controller is reset before each segment. Reached segments can be
        settled with zero wheel velocity; their travel time excludes settling.
        """

        waypoint_list = list(waypoints)
        if not waypoint_list:
            raise ValueError("waypoints must not be empty.")

        results = []
        for target_x, target_y in waypoint_list:
            # Preserve controller state by default, as in the waypoint demo.
            if reset_controllers:
                velocity_controller.reset()

            result = self.run_waypoint_with_result(
                navigation_controller,
                velocity_controller,
                target_x,
                target_y,
                max_duration=max_duration_per_waypoint,
                dt=dt,
                settle_time=settle_time,
            )
            results.append(result)
            if not result.reached:
                break

        return NavigationResult(tuple(results))

    def run_position_control(
        self,
        controller: WheelPositionController,
        target_left: float,
        target_right: float,
        duration: float,
        dt: float = 0.01,
        use_encoders: bool = False,
    ) -> None:
        """Control wheel positions using ideal or encoder feedback."""

        if duration <= 0:
            raise ValueError("Duration must be positive.")

        if dt <= 0:
            raise ValueError("Time step must be positive.")

        elapsed = 0.0

        while elapsed < duration - 1e-12:
            step_dt = min(dt, duration - elapsed)

            if use_encoders:
                measured_left = self.robot.left_encoder_position
                measured_right = self.robot.right_encoder_position
            else:
                measured_left = self.robot.left_motor.angular_position
                measured_right = self.robot.right_motor.angular_position

            voltage_left, voltage_right = (
                controller.compute_voltages(
                    target_left,
                    target_right,
                    measured_left,
                    measured_right,
                    step_dt,
                )
            )

            self.step(
                voltage_left,
                voltage_right,
                step_dt,
            )

            elapsed += step_dt

    def run_experiment(
        self,
        experiment: Experiment,
        dt: float = 0.01
    ) -> ExperimentResult:
        """Execute an experiment and return its results."""

        if dt <= 0:
            raise ValueError("Time step must be positive.")

        start_time = self.elapsed_time

        for experiment_step in experiment.steps:
            elapsed = 0.0

            while elapsed < experiment_step.duration - 1e-12:
                step_dt = min(
                    dt,
                    experiment_step.duration - elapsed
                )

                self.step(
                    experiment_step.voltage_left,
                    experiment_step.voltage_right,
                    step_dt
                )

                elapsed += step_dt

        return ExperimentResult(
            name=experiment.name,
            description=experiment.description,
            robot_config=deepcopy(self.robot.config),
            trajectory=deepcopy(self.trajectory),
            duration=self.elapsed_time - start_time,
            left_wheel_velocity=self.robot.left_motor.angular_velocity,
            right_wheel_velocity=self.robot.right_motor.angular_velocity,
            time_step=dt,
            steps=deepcopy(experiment.steps)
        )

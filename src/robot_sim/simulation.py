
from dataclasses import dataclass, field
from copy import deepcopy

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
)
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


from dataclasses import dataclass, field
from copy import deepcopy

from robot_sim.robot import Robot
from robot_sim.trajectory import Trajectory
from robot_sim.experiment import Experiment, ExperimentResult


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
        dt: float
    ) -> None:
        """Advance the simulation by one time step."""

        if dt <= 0:
            raise ValueError("Time step must be positive.")

        self.robot.update_from_motor_voltages(
            voltage_left,
            voltage_right,
            dt
        )

        self.elapsed_time += dt

        self.trajectory.record(
            self.robot,
            self.elapsed_time
        )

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

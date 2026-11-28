
from dataclasses import dataclass, field

from robot_sim.robot import Robot
from robot_sim.trajectory import Trajectory


@dataclass
class Simulation:
    robot: Robot = field(default_factory=Robot)
    trajectory: Trajectory = field(default_factory=Trajectory)
    elapsed_time: float = 0.0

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

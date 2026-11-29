
from dataclasses import dataclass, field

from robot_sim.config import RobotConfig
from robot_sim.trajectory import Trajectory


@dataclass
class ExperimentStep:
    """One motor command applied for a specified duration."""

    voltage_left: float
    voltage_right: float
    duration: float

    def __post_init__(self):
        if self.duration <= 0:
            raise ValueError("Experiment duration must be positive.")


@dataclass
class Experiment:
    """A sequence of motor commands."""

    name: str = "Unnamed Experiment"
    description: str = ""
    steps: list[ExperimentStep] = field(default_factory=list)

    def add_step(self, step: ExperimentStep) -> None:
        """Add a step to the experiment."""

        self.steps.append(step)


@dataclass
class ExperimentResult:
    name: str
    description: str
    robot_config: RobotConfig
    trajectory: Trajectory
    duration: float
    left_wheel_velocity: float
    right_wheel_velocity: float
    time_step: float
    steps: list[ExperimentStep] = field(default_factory=list)

    @property
    def final_x(self) -> float:
        return self.trajectory.x[-1]

    @property
    def final_y(self) -> float:
        return self.trajectory.y[-1]

    @property
    def final_theta(self) -> float:
        return self.trajectory.theta[-1]

    @property
    def final_linear_velocity(self) -> float:
        return (
            self.robot_config.wheel_radius
            * (self.left_wheel_velocity + self.right_wheel_velocity)
            / 2
        )

    def compare(self, other: "ExperimentResult") -> dict:
        """Compare this experiment result with another one."""

        return {
            "final_x_difference": self.final_x - other.final_x,
            "final_y_difference": self.final_y - other.final_y,
            "linear_velocity_difference": (
                self.final_linear_velocity
                - other.final_linear_velocity
            ),
            "mass_difference": (
                self.robot_config.mass
                - other.robot_config.mass
            ),
        }

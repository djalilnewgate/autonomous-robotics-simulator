"""Utilities for running independent navigation trials."""

from collections.abc import Iterable
from dataclasses import dataclass

from robot_sim.config import RobotConfig
from robot_sim.controller import WheelVelocityController
from robot_sim.metrics import NavigationResult
from robot_sim.navigation import WaypointController
from robot_sim.robot import Robot
from robot_sim.simulation import Simulation


@dataclass(frozen=True)
class TrialResult:
    """Labeled result of one navigation trial."""

    label: str
    """Human-readable label identifying the trial."""

    navigation: NavigationResult
    """Aggregate navigation metrics recorded during the trial."""

    def __post_init__(self) -> None:
        """Validate the trial label and navigation result."""

        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("label must be a non-empty string.")
        if not isinstance(self.navigation, NavigationResult):
            raise ValueError("navigation must be a NavigationResult.")


def run_navigation_trial(
    label: str,
    navigation_controller: WaypointController,
    velocity_controller: WheelVelocityController,
    waypoints: Iterable[tuple[float, float]],
    max_duration_per_waypoint: float = 20.0,
    dt: float = 0.01,
    robot_config: RobotConfig | None = None,
    settle_time: float = 0.0,
    reset_controllers: bool = False,
) -> TrialResult:
    """Run navigation from a fresh simulation and return its labeled result.

    The optional ``robot_config`` sets the robot and motor model. Every trial
    still starts from a fresh simulation so trials are independent. The caller
    must pass freshly constructed controllers because PID controllers keep
    internal state. Reached waypoints may be settled with zero wheel velocity;
    travel time excludes settling. Controllers may optionally be reset before
    each waypoint segment.
    """

    if robot_config is not None and not isinstance(robot_config, RobotConfig):
        raise ValueError("robot_config must be a RobotConfig or None.")

    if robot_config is None:
        simulation = Simulation()
    else:
        simulation = Simulation(robot=Robot(config=robot_config))

    result = simulation.run_waypoints(
        navigation_controller,
        velocity_controller,
        waypoints,
        max_duration_per_waypoint=max_duration_per_waypoint,
        dt=dt,
        reset_controllers=reset_controllers,
        settle_time=settle_time,
    )
    return TrialResult(label, result)

"""Utilities for running independent navigation trials."""

from collections.abc import Iterable
from dataclasses import dataclass

from robot_sim.controller import WheelVelocityController
from robot_sim.metrics import NavigationResult
from robot_sim.navigation import WaypointController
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
) -> TrialResult:
    """Run navigation from a fresh simulation and return its labeled result.

    Every trial starts from a fresh simulation so trials are independent. The
    caller must pass freshly constructed controllers because PID controllers
    keep internal state.
    """

    simulation = Simulation()
    result = simulation.run_waypoints(
        navigation_controller,
        velocity_controller,
        waypoints,
        max_duration_per_waypoint=max_duration_per_waypoint,
        dt=dt,
    )
    return TrialResult(label, result)

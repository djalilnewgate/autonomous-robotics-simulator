"""Reusable result types for navigation performance metrics."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class WaypointResult:
    """Metrics recorded for one waypoint navigation segment.

    ``heading_error`` is the final robot heading minus the bearing from the
    segment start to its target, normalized to the range ``[-pi, pi]``.
    """

    target_x: float
    """Target x coordinate in meters."""

    target_y: float
    """Target y coordinate in meters."""

    reached: bool
    """Whether the robot reached the waypoint within its tolerance."""

    travel_time: float
    """Elapsed time for this segment, in seconds."""

    position_error: float
    """Distance from the final robot position to the target, in meters."""

    heading_error: float
    """Normalized final heading error in radians, in ``[-pi, pi]``."""

    path_length: float
    """Integrated distance traveled during this segment, in meters."""

    def __post_init__(self) -> None:
        """Validate metric ranges and finite numeric values."""

        for name in ("target_x", "target_y"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite.")

        for name in ("travel_time", "position_error", "path_length"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative.")

        if not isinstance(self.reached, bool):
            raise ValueError("reached must be a boolean.")

        if (
            not math.isfinite(self.heading_error)
            or not -math.pi <= self.heading_error <= math.pi
        ):
            raise ValueError(
                "heading_error must be finite and within [-pi, pi]."
            )


@dataclass(frozen=True)
class NavigationResult:
    """Aggregate performance metrics for a sequence of waypoint segments."""

    segments: tuple[WaypointResult, ...]
    """Immutable results for each waypoint segment."""

    def __post_init__(self) -> None:
        """Convert segments to a tuple and validate the contained results."""

        segments = tuple(self.segments)
        if not segments:
            raise ValueError("segments must not be empty.")
        if any(not isinstance(segment, WaypointResult) for segment in segments):
            raise ValueError("segments must contain only WaypointResult values.")
        object.__setattr__(self, "segments", segments)

    @property
    def total_time(self) -> float:
        """Total travel time across all segments, in seconds."""

        return sum((segment.travel_time for segment in self.segments), 0.0)

    @property
    def total_path_length(self) -> float:
        """Total distance traveled across all segments, in meters."""

        return sum((segment.path_length for segment in self.segments), 0.0)

    @property
    def waypoints_reached(self) -> int:
        """Number of waypoint segments reached."""

        return sum(segment.reached for segment in self.segments)

    @property
    def all_reached(self) -> bool:
        """Whether every waypoint segment was reached."""

        return all(segment.reached for segment in self.segments)

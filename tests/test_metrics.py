from dataclasses import FrozenInstanceError
import math

import pytest

from robot_sim.metrics import WaypointResult


def test_waypoint_result_stores_all_fields():
    result = WaypointResult(
        target_x=1.0,
        target_y=2.0,
        reached=True,
        travel_time=3.5,
        position_error=0.02,
        heading_error=-0.1,
        path_length=4.25,
    )

    assert result.target_x == 1.0
    assert result.target_y == 2.0
    assert result.reached is True
    assert result.travel_time == 3.5
    assert result.position_error == 0.02
    assert result.heading_error == -0.1
    assert result.path_length == 4.25


def test_negative_travel_time_raises_value_error():
    with pytest.raises(ValueError, match="travel_time"):
        WaypointResult(0.0, 0.0, False, -1.0, 0.0, 0.0, 0.0)


def test_negative_position_error_raises_value_error():
    with pytest.raises(ValueError, match="position_error"):
        WaypointResult(0.0, 0.0, False, 0.0, -1.0, 0.0, 0.0)


def test_negative_path_length_raises_value_error():
    with pytest.raises(ValueError, match="path_length"):
        WaypointResult(0.0, 0.0, False, 0.0, 0.0, 0.0, -1.0)


@pytest.mark.parametrize("heading_error", [-math.pi - 0.01, math.pi + 0.01])
def test_heading_error_outside_normalized_range_raises_value_error(
    heading_error,
):
    with pytest.raises(ValueError, match="heading_error"):
        WaypointResult(0.0, 0.0, False, 0.0, 0.0, heading_error, 0.0)


def test_waypoint_result_is_immutable():
    result = WaypointResult(0.0, 0.0, True, 1.0, 0.0, 0.0, 1.0)

    with pytest.raises(FrozenInstanceError):
        result.target_x = 2.0


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("field_name", ["target_x", "target_y"])
def test_non_finite_target_coordinate_raises_value_error(
    field_name, invalid_value
):
    values = {
        "target_x": 0.0,
        "target_y": 0.0,
        "reached": False,
        "travel_time": 0.0,
        "position_error": 0.0,
        "heading_error": 0.0,
        "path_length": 0.0,
    }
    values[field_name] = invalid_value

    with pytest.raises(ValueError, match=field_name):
        WaypointResult(**values)


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize(
    "field_name", ["travel_time", "position_error", "path_length"]
)
def test_non_finite_nonnegative_metric_raises_value_error(
    field_name, invalid_value
):
    values = {
        "target_x": 0.0,
        "target_y": 0.0,
        "reached": False,
        "travel_time": 0.0,
        "position_error": 0.0,
        "heading_error": 0.0,
        "path_length": 0.0,
    }
    values[field_name] = invalid_value

    with pytest.raises(ValueError, match=field_name):
        WaypointResult(**values)


@pytest.mark.parametrize(
    "invalid_value", [float("nan"), float("inf"), float("-inf")]
)
def test_non_finite_heading_error_raises_value_error(invalid_value):
    with pytest.raises(ValueError, match="heading_error"):
        WaypointResult(0.0, 0.0, False, 0.0, 0.0, invalid_value, 0.0)


@pytest.mark.parametrize("invalid_value", [1, "yes"])
def test_non_boolean_reached_raises_value_error(invalid_value):
    with pytest.raises(ValueError, match="reached"):
        WaypointResult(0.0, 0.0, invalid_value, 0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize("heading_error", [math.pi, -math.pi])
def test_heading_error_inclusive_boundaries_are_accepted(heading_error):
    result = WaypointResult(
        0.0, 0.0, True, 0.0, 0.0, heading_error, 0.0
    )

    assert result.heading_error == heading_error


def test_zero_nonnegative_metrics_are_accepted():
    result = WaypointResult(0.0, 0.0, True, 0.0, 0.0, 0.0, 0.0)

    assert result.travel_time == 0.0
    assert result.position_error == 0.0
    assert result.path_length == 0.0

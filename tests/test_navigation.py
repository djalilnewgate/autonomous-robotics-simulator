import math
from robot_sim.navigation import WaypointController
from robot_sim.navigation import (
    calculate_heading_error,
    calculate_distance,
)


def test_calculate_distance():
    distance = calculate_distance(0.0, 0.0, 3.0, 4.0)

    assert distance == 5.0


def test_heading_error_toward_positive_y():
    error = calculate_heading_error(
        0.0, 0.0, 1.0, 0.0, 0.0
    )

    assert math.isclose(error, math.pi / 2)


def test_heading_error_is_normalized():
    error = calculate_heading_error(
        math.radians(170),
        -1.0,
        -math.tan(math.radians(10)),
        0.0,
        0.0,
    )

    assert math.isclose(error, math.radians(20))
def test_waypoint_controller_rotates_before_moving():
    controller = WaypointController()

    linear, angular = controller.compute_command(
        0.0, 0.0, 0.0,
        0.0, 1.0,
    )

    assert linear == 0.0
    assert angular > 0.0


def test_waypoint_controller_moves_when_aligned():
    controller = WaypointController()

    linear, angular = controller.compute_command(
        0.0, 0.0, 0.0,
        1.0, 0.0,
    )

    assert linear > 0.0
    assert angular == 0.0


def test_waypoint_controller_stops_at_target():
    controller = WaypointController()

    linear, angular = controller.compute_command(
        1.0, 1.0, 0.0,
        1.02, 1.0,
    )

    assert linear == 0.0
    assert angular == 0.0
    
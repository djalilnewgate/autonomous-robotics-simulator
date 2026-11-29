import pytest

from robot_sim.robot import Robot
from robot_sim.trajectory import Trajectory


def test_record_initial_pose():
    robot = Robot()
    trajectory = Trajectory()

    trajectory.record(robot, 0.0)

    assert trajectory.time == [0.0]
    assert trajectory.x == [0.0]
    assert trajectory.y == [0.0]
    assert trajectory.theta == [0.0]


def test_record_multiple_poses():
    robot = Robot()
    trajectory = Trajectory()

    trajectory.record(robot, 0.0)

    robot.update(1.0, 1.0, 1.0)
    trajectory.record(robot, 1.0)

    assert trajectory.time == [0.0, 1.0]
    assert trajectory.x == pytest.approx([0.0, 1.0])
    assert trajectory.y == pytest.approx([0.0, 0.0])
    assert trajectory.theta == pytest.approx([0.0, 0.0])


def test_trajectories_have_independent_storage():
    first = Trajectory()
    second = Trajectory()

    first.record(Robot(), 0.0)

    assert len(first.time) == 1
    assert len(second.time) == 0
def test_record_initial_wheel_positions():
    robot = Robot()
    trajectory = Trajectory()

    trajectory.record(robot, 0.0)

    assert trajectory.left_wheel_position == [0.0]
    assert trajectory.right_wheel_position == [0.0]


def test_record_wheel_positions_after_motor_update():
    robot = Robot()
    trajectory = Trajectory()

    trajectory.record(robot, 0.0)

    robot.update_from_motor_voltages(10.0, 10.0, 0.1)
    trajectory.record(robot, 0.1)

    assert len(trajectory.left_wheel_position) == 2
    assert len(trajectory.right_wheel_position) == 2

    assert trajectory.left_wheel_position[1] > 0.0
    assert trajectory.right_wheel_position[1] > 0.0
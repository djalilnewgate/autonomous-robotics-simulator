import pytest

from robot_sim.kinematics import DifferentialDriveKinematics


@pytest.fixture
def kinematics():
    return DifferentialDriveKinematics(
        wheel_radius=0.05,
        wheel_base=0.20,
    )


def test_straight_motion(kinematics):
    left, right = kinematics.inverse_kinematics(1.0, 0.0)

    assert left == pytest.approx(20.0)
    assert right == pytest.approx(20.0)


def test_rotation_in_place(kinematics):
    left, right = kinematics.inverse_kinematics(0.0, 2.0)

    assert left == pytest.approx(-4.0)
    assert right == pytest.approx(4.0)


def test_curved_motion(kinematics):
    left, right = kinematics.inverse_kinematics(1.0, 1.0)

    assert left == pytest.approx(18.0)
    assert right == pytest.approx(22.0)


def test_invalid_wheel_radius():
    with pytest.raises(ValueError):
        DifferentialDriveKinematics(0.0, 0.20)


def test_invalid_wheel_base():
    with pytest.raises(ValueError):
        DifferentialDriveKinematics(0.05, 0.0)
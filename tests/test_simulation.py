
import pytest

from robot_sim.simulation import Simulation


def test_simulation_records_initial_step():
    simulation = Simulation()

    simulation.step(10.0, 10.0, 0.1)

    assert simulation.elapsed_time == pytest.approx(0.1)
    assert len(simulation.trajectory.time) == 1
    assert simulation.trajectory.time[0] == pytest.approx(0.1)


def test_simulation_records_multiple_steps():
    simulation = Simulation()

    simulation.step(10.0, 10.0, 0.1)
    simulation.step(10.0, 10.0, 0.1)
    simulation.step(10.0, 10.0, 0.1)

    assert simulation.elapsed_time == pytest.approx(0.3)
    assert len(simulation.trajectory.time) == 3
    assert simulation.trajectory.time == pytest.approx(
        [0.1, 0.2, 0.3]
    )


def test_simulation_rejects_zero_time_step():
    simulation = Simulation()

    with pytest.raises(ValueError):
        simulation.step(10.0, 10.0, 0.0)


def test_simulation_rejects_negative_time_step():
    simulation = Simulation()

    with pytest.raises(ValueError):
        simulation.step(10.0, 10.0, -0.1)


def test_simulations_have_independent_state():
    first = Simulation()
    second = Simulation()

    first.step(10.0, 10.0, 0.1)

    assert len(first.trajectory.time) == 1
    assert len(second.trajectory.time) == 0
    assert second.elapsed_time == 0.0


import pytest

from robot_sim.simulation import Simulation
from robot_sim.experiment import Experiment, ExperimentStep

def test_simulation_rejects_zero_time_step():
    simulation = Simulation()

    with pytest.raises(ValueError):
        simulation.step(10.0, 10.0, 0.0)


def test_simulation_rejects_negative_time_step():
    simulation = Simulation()

    with pytest.raises(ValueError):
        simulation.step(10.0, 10.0, -0.1)



def test_simulation_records_initial_step():
    simulation = Simulation()

    simulation.step(10.0, 10.0, 0.1)

    assert simulation.elapsed_time == pytest.approx(0.1)
    assert len(simulation.trajectory.time) == 2
    assert simulation.trajectory.time == pytest.approx([0.0, 0.1])


def test_simulation_records_multiple_steps():
    simulation = Simulation()

    simulation.step(10.0, 10.0, 0.1)
    simulation.step(10.0, 10.0, 0.1)
    simulation.step(10.0, 10.0, 0.1)

    assert simulation.elapsed_time == pytest.approx(0.3)
    assert len(simulation.trajectory.time) == 4
    assert simulation.trajectory.time == pytest.approx(
        [0.0, 0.1, 0.2, 0.3]
    )


def test_simulations_have_independent_state():
    first = Simulation()
    second = Simulation()

    first.step(10.0, 10.0, 0.1)

    assert len(first.trajectory.time) == 2
    assert len(second.trajectory.time) == 1
    assert second.elapsed_time == 0.0

def test_simulation_records_initial_pose():
    simulation = Simulation()

    assert simulation.trajectory.time == [0.0]
    assert simulation.trajectory.x == [0.0]
    assert simulation.trajectory.y == [0.0]
    assert simulation.trajectory.theta == [0.0]
def test_simulation_runs_experiment():
    simulation = Simulation()
    experiment = Experiment()

    experiment.add_step(ExperimentStep(6.0, 6.0, 1.0))
    experiment.add_step(ExperimentStep(2.0, 6.0, 1.0))
    experiment.add_step(ExperimentStep(6.0, 6.0, 1.0))

    simulation.run_experiment(experiment)

    assert simulation.elapsed_time == pytest.approx(3.0)
    assert len(simulation.trajectory.time) == 301
def test_experiment_rejects_zero_time_step():
    simulation = Simulation()
    experiment = Experiment()

    with pytest.raises(ValueError):
        simulation.run_experiment(experiment, dt=0.0)


def test_experiment_rejects_negative_time_step():
    simulation = Simulation()
    experiment = Experiment()

    with pytest.raises(ValueError):
        simulation.run_experiment(experiment, dt=-0.01)
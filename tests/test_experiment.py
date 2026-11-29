import pytest

from robot_sim.config import RobotConfig
from robot_sim.experiment import Experiment, ExperimentStep
from robot_sim.robot import Robot
from robot_sim.simulation import Simulation
def test_experiment_step_creation():
    step = ExperimentStep(6.0, 6.0, 1.0)

    assert step.voltage_left == 6.0
    assert step.voltage_right == 6.0
    assert step.duration == 1.0


def test_experiment_step_rejects_zero_duration():
    with pytest.raises(ValueError):
        ExperimentStep(6.0, 6.0, 0.0)


def test_experiment_step_rejects_negative_duration():
    with pytest.raises(ValueError):
        ExperimentStep(6.0, 6.0, -1.0)
from robot_sim.experiment import Experiment, ExperimentStep


def test_experiment_stores_multiple_steps():
    experiment = Experiment()

    first = ExperimentStep(6.0, 6.0, 1.0)
    second = ExperimentStep(2.0, 6.0, 1.0)

    experiment.add_step(first)
    experiment.add_step(second)

    assert len(experiment.steps) == 2
    assert experiment.steps[0] is first
    assert experiment.steps[1] is second
def test_experiment_metadata():
    experiment = Experiment(
        name="Motor Voltage Test",
        description="Compare different motor voltages."
    )

    assert experiment.name == "Motor Voltage Test"
    assert experiment.description == "Compare different motor voltages."
    assert experiment.steps == []
def test_experiment_returns_result():
    simulation = Simulation()

    experiment = Experiment(
        name="Forward Motion",
        description="Test forward movement."
    )
    experiment.add_step(ExperimentStep(6.0, 6.0, 1.0))

    result = simulation.run_experiment(experiment)

    assert result.name == "Forward Motion"
    assert result.description == "Test forward movement."
    assert result.duration == pytest.approx(1.0)
    assert result.final_x > 0.0
    assert result.final_y == pytest.approx(0.0)
    assert result.time_step == pytest.approx(0.01)
    assert result.steps == experiment.steps
    assert result.steps is not experiment.steps

def test_experiment_result_stores_robot_configuration():
    simulation = Simulation(
        robot=Robot(config=RobotConfig(mass=4.0))
    )

    experiment = Experiment()
    experiment.add_step(ExperimentStep(6.0, 6.0, 1.0))

    result = simulation.run_experiment(experiment)

    assert result.robot_config.mass == 4.0


def test_experiment_result_is_independent():
    simulation = Simulation()
    experiment = Experiment()
    experiment.add_step(ExperimentStep(6.0, 6.0, 1.0))

    result = simulation.run_experiment(experiment)
    original_x = result.final_x

    simulation.step(6.0, 6.0, 1.0)

    assert result.final_x == original_x
def test_experiment_result_comparison():
    light_simulation = Simulation(
        robot=Robot(config=RobotConfig(mass=2.0))
    )
    heavy_simulation = Simulation(
        robot=Robot(config=RobotConfig(mass=4.0))
    )

    experiment = Experiment()
    experiment.add_step(ExperimentStep(6.0, 6.0, 1.0))

    light_result = light_simulation.run_experiment(experiment)
    heavy_result = heavy_simulation.run_experiment(experiment)

    comparison = light_result.compare(heavy_result)

    assert comparison["mass_difference"] == pytest.approx(-2.0)
    assert comparison["final_x_difference"] > 0.0
    assert comparison["final_y_difference"] == pytest.approx(0.0)
    assert comparison["linear_velocity_difference"] > 0.0

def test_experiment_result_preserves_original_steps():
    simulation = Simulation()
    experiment = Experiment(name="Reproducibility Test")

    original_step = ExperimentStep(6.0, 6.0, 1.0)
    experiment.add_step(original_step)

    result = simulation.run_experiment(experiment)

    experiment.add_step(ExperimentStep(2.0, 6.0, 2.0))

    assert len(result.steps) == 1
    assert len(experiment.steps) == 2
    assert result.steps[0] is not original_step
    assert result.steps[0].voltage_left == 6.0
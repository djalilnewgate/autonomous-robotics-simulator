
from robot_sim.experiment import Experiment, ExperimentStep
from robot_sim.experiment_io import save_experiment, load_experiment


def test_save_and_load_experiment(tmp_path):
    experiment = Experiment(
        name="Straight Line Test",
        description="Test robot movement with equal motor voltages."
    )

    experiment.add_step(ExperimentStep(6.0, 6.0, 2.0))
    experiment.add_step(ExperimentStep(3.0, 5.0, 1.5))

    filepath = tmp_path / "experiment.json"

    save_experiment(experiment, filepath)
    loaded = load_experiment(filepath)

    assert loaded.name == experiment.name
    assert loaded.description == experiment.description
    assert len(loaded.steps) == 2

    assert loaded.steps[0].voltage_left == 6.0
    assert loaded.steps[0].voltage_right == 6.0
    assert loaded.steps[0].duration == 2.0

    assert loaded.steps[1].voltage_left == 3.0
    assert loaded.steps[1].voltage_right == 5.0
    assert loaded.steps[1].duration == 1.5

def test_save_and_load_empty_experiment(tmp_path):
    experiment = Experiment(
        name="Empty Experiment",
        description="No motor commands."
    )

    filepath = tmp_path / "empty.json"

    save_experiment(experiment, filepath)
    loaded = load_experiment(filepath)

    assert loaded.name == "Empty Experiment"
    assert loaded.description == "No motor commands."
    assert loaded.steps == []


def test_load_experiment_creates_independent_steps(tmp_path):
    experiment = Experiment(name="Independence Test")
    experiment.add_step(ExperimentStep(6.0, 6.0, 1.0))

    filepath = tmp_path / "independent.json"

    save_experiment(experiment, filepath)
    loaded = load_experiment(filepath)

    assert loaded.steps[0] is not experiment.steps[0]


def test_save_creates_valid_json(tmp_path):
    import json

    experiment = Experiment(name="JSON Validation")
    experiment.add_step(ExperimentStep(4.0, 5.0, 2.0))

    filepath = tmp_path / "valid.json"

    save_experiment(experiment, filepath)

    with filepath.open("r", encoding="utf-8") as file:
        data = json.load(file)

    assert data["name"] == "JSON Validation"
    assert len(data["steps"]) == 1

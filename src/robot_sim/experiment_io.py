
import json
from pathlib import Path

from robot_sim.experiment import Experiment,ExperimentStep


def save_experiment(
    experiment: Experiment,
    filepath: str | Path
) -> None:
    """Save an experiment to a JSON file."""

    data = {
        "name": experiment.name,
        "description": experiment.description,
        "steps": [
            {
                "voltage_left": step.voltage_left,
                "voltage_right": step.voltage_right,
                "duration": step.duration,
            }
            for step in experiment.steps
        ],
    }

    filepath = Path(filepath)

    with filepath.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

def load_experiment(filepath: str | Path) -> Experiment:
    """Load an experiment from a JSON file."""

    filepath = Path(filepath)

    with filepath.open("r", encoding="utf-8") as file:
        data = json.load(file)

    experiment = Experiment(
        name=data["name"],
        description=data["description"],
    )

    for step_data in data["steps"]:
        experiment.add_step(
            ExperimentStep(
                voltage_left=step_data["voltage_left"],
                voltage_right=step_data["voltage_right"],
                duration=step_data["duration"],
            )
        )

    return experiment


from robot_sim.simulation import Simulation
from robot_sim.experiment import Experiment, ExperimentStep
from robot_sim.config import RobotConfig
from robot_sim.robot import Robot
import matplotlib.pyplot as plt


# Define the experiment
experiment = Experiment(
    name="Robot Mass Comparison",
    description="Compare acceleration with different robot masses."
)

experiment.add_step(ExperimentStep(6.0, 6.0, 3.0))


# Create two robot configurations
light_config = RobotConfig(mass=2.0)
heavy_config = RobotConfig(mass=4.0)


# Create two independent simulations
light_simulation = Simulation(robot=Robot(config=light_config))
heavy_simulation = Simulation(robot=Robot(config=heavy_config))


# Run the experiment and store the results
light_result = light_simulation.run_experiment(experiment, dt=0.01)
heavy_result = heavy_simulation.run_experiment(experiment, dt=0.01)
comparison = light_result.compare(heavy_result)

# Display experiment comparison
print("\nMass Comparison Results")
print("-----------------------")

print(f"Experiment: {light_result.name}")
print(f"Duration: {light_result.duration:.2f} s")

print("\nLight robot:")
print(f"Mass: {light_result.robot_config.mass} kg")
print(f"Final X: {light_result.final_x:.4f} m")
print(f"Final Y: {light_result.final_y:.4f} m")
print(f"Final velocity: {light_result.final_linear_velocity:.4f} m/s")

print("\nHeavy robot:")
print(f"Mass: {heavy_result.robot_config.mass} kg")
print(f"Final X: {heavy_result.final_x:.4f} m")
print(f"Final Y: {heavy_result.final_y:.4f} m")
print(f"Final velocity: {heavy_result.final_linear_velocity:.4f} m/s")

print("\nDifferences (Light - Heavy):")
for quantity, difference in comparison.items():
    print(f"{quantity}: {difference:.4f}")

# Compare robot trajectories
plt.figure(figsize=(10, 6))

plt.plot(
    light_result.trajectory.x,
    light_result.trajectory.y,
    label="Light robot (2 kg)"
)

plt.plot(
    heavy_result.trajectory.x,
    heavy_result.trajectory.y,
    label="Heavy robot (4 kg)"
)

plt.scatter(0, 0, color="green", label="Start")

plt.scatter(
    light_result.final_x,
    light_result.final_y,
    color="blue",
    marker="o",
    label="Light robot - End"
)

plt.scatter(
    heavy_result.final_x,
    heavy_result.final_y,
    color="orange",
    marker="o",
    label="Heavy robot - End"
)

plt.title("Robot Mass Comparison")
plt.xlabel("X position (m)")
plt.ylabel("Y position (m)")
plt.axis("equal")
plt.grid(True)
plt.legend()


# Compare robot positions over time
plt.figure(figsize=(10, 6))

plt.plot(
    light_result.trajectory.time,
    light_result.trajectory.x,
    label="Light robot (2 kg)"
)

plt.plot(
    heavy_result.trajectory.time,
    heavy_result.trajectory.x,
    label="Heavy robot (4 kg)"
)

plt.title("Robot Position vs Time")
plt.xlabel("Time (s)")
plt.ylabel("X Position (m)")
plt.grid(True)
plt.legend()
plt.tight_layout()


# Calculate linear velocity from recorded positions
light_velocity = []
heavy_velocity = []
time_points = []

for i in range(1, len(light_result.trajectory.time)):
    dt = (
        light_result.trajectory.time[i]
        - light_result.trajectory.time[i - 1]
    )

    light_v = (
        light_result.trajectory.x[i]
        - light_result.trajectory.x[i - 1]
    ) / dt

    heavy_v = (
        heavy_result.trajectory.x[i]
        - heavy_result.trajectory.x[i - 1]
    ) / dt

    light_velocity.append(light_v)
    heavy_velocity.append(heavy_v)

    time_points.append(
        (
            light_result.trajectory.time[i]
            + light_result.trajectory.time[i - 1]
        ) / 2
    )


# Compare linear velocities over time
plt.figure(figsize=(10, 6))

plt.plot(
    time_points,
    light_velocity,
    label="Light robot (2 kg)"
)

plt.plot(
    time_points,
    heavy_velocity,
    label="Heavy robot (4 kg)"
)

plt.title("Robot Linear Velocity vs Time")
plt.xlabel("Time (s)")
plt.ylabel("Linear Velocity (m/s)")
plt.grid(True)
plt.legend()
plt.tight_layout()


# Calculate linear acceleration
light_acceleration = []
heavy_acceleration = []
acceleration_time = []

for i in range(1, len(time_points)):
    dt = time_points[i] - time_points[i - 1]

    light_a = (
        light_velocity[i] - light_velocity[i - 1]
    ) / dt

    heavy_a = (
        heavy_velocity[i] - heavy_velocity[i - 1]
    ) / dt

    light_acceleration.append(light_a)
    heavy_acceleration.append(heavy_a)

    acceleration_time.append(
        (time_points[i] + time_points[i - 1]) / 2
    )


# Compare acceleration over time
plt.figure(figsize=(10, 6))

plt.plot(
    acceleration_time,
    light_acceleration,
    label="Light robot (2 kg)"
)

plt.plot(
    acceleration_time,
    heavy_acceleration,
    label="Heavy robot (4 kg)"
)

plt.title("Robot Linear Acceleration vs Time")
plt.xlabel("Time (s)")
plt.ylabel("Linear Acceleration (m/s²)")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()

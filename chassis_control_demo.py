import matplotlib.pyplot as plt

from robot_sim.simulation import Simulation
from robot_sim.controller import PIDController, WheelVelocityController


simulation = Simulation()

controller = WheelVelocityController(
    left=PIDController(0.5, 0.0, 0.0, -12.0, 12.0),
    right=PIDController(0.5, 0.0, 0.0, -12.0, 12.0),
)

commands = [
    # linear velocity, angular velocity, duration
    (0.3, 0.0, 2.0),    # Straight
    (0.3, 1.0, 2.0),    # Curve
    (0.0, 2.0, 1.5),    # Rotate
    (0.0, 0.0, 0.5),    # Stop
]

for linear, angular, duration in commands:
    simulation.run_chassis_velocity_control(
        controller=controller,
        linear_velocity=linear,
        angular_velocity=angular,
        duration=duration,
        dt=0.02,
    )

trajectory = simulation.trajectory

print(f"Simulation duration: {simulation.elapsed_time:.2f} s")
print(f"Final position: ({trajectory.x[-1]:.3f}, {trajectory.y[-1]:.3f}) m")
print(f"Final heading: {trajectory.theta[-1]:.3f} rad")

plt.figure(figsize=(8, 6))
plt.plot(trajectory.x, trajectory.y)
plt.scatter(trajectory.x[0], trajectory.y[0], label="Start")
plt.scatter(trajectory.x[-1], trajectory.y[-1], label="End")
plt.xlabel("X position (m)")
plt.ylabel("Y position (m)")
plt.title("Chassis Velocity Control")
plt.axis("equal")
plt.grid()
plt.legend()
plt.show()
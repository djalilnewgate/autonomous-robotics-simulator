
import matplotlib.pyplot as plt

from robot_sim.simulation import Simulation
from robot_sim.navigation import WaypointController
from robot_sim.controller import PIDController, WheelVelocityController


simulation = Simulation()

navigation_controller = WaypointController(
    linear_gain=1.0,
    angular_gain=2.0,
    max_linear_speed=0.3,
    max_angular_speed=2.0,
)

velocity_controller = WheelVelocityController(
    left=PIDController(0.5, 0.0, 0.0, -12.0, 12.0),
    right=PIDController(0.5, 0.0, 0.0, -12.0, 12.0),
)

waypoints = [
    (0.5, 0.0),
    (0.5, 0.5),
    (0.0, 0.5),
]

for index, (target_x, target_y) in enumerate(waypoints, start=1):
    reached = simulation.run_waypoint(
        navigation_controller=navigation_controller,
        velocity_controller=velocity_controller,
        target_x=target_x,
        target_y=target_y,
        max_duration=15.0,
        dt=0.02,
    )

    print(
        f"Waypoint {index}: "
        f"({target_x:.2f}, {target_y:.2f}) - "
        f"{'Reached' if reached else 'Timeout'}"
    )

trajectory = simulation.trajectory

print(f"\nSimulation duration: {simulation.elapsed_time:.2f} s")
print(
    f"Final position: "
    f"({simulation.robot.x:.3f}, {simulation.robot.y:.3f}) m"
)

plt.figure(figsize=(8, 6))

plt.plot(trajectory.x, trajectory.y, label="Robot trajectory")
plt.scatter(0, 0, marker="o", label="Start")

for index, (x, y) in enumerate(waypoints, start=1):
    plt.scatter(x, y, marker="x")
    plt.annotate(f"WP{index}", (x, y), xytext=(5, 5),
                 textcoords="offset points")

plt.xlabel("X position (m)")
plt.ylabel("Y position (m)")
plt.title("Autonomous Waypoint Navigation")
plt.axis("equal")
plt.grid()
plt.legend()
plt.show()

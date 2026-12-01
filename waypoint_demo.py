
import math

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

result = simulation.run_waypoints(
    navigation_controller,
    velocity_controller,
    waypoints,
    max_duration_per_waypoint=15.0,
    dt=0.02,
)

print(
    f"{'WP':>2}  {'Target (x, y) m':>18}  {'Status':<8}  "
    f"{'Time (s)':>9}  {'Pos err (m)':>12}  "
    f"{'Heading (deg)':>14}  {'Path (m)':>9}"
)
print("-" * 96)

for index, segment in enumerate(result.segments, start=1):
    status = "Reached" if segment.reached else "Timeout"
    print(
        f"{index:2d}  ({segment.target_x:6.2f}, {segment.target_y:6.2f})  "
        f"{status:<8}  {segment.travel_time:9.2f}  "
        f"{segment.position_error:12.3f}  "
        f"{math.degrees(segment.heading_error):14.2f}  "
        f"{segment.path_length:9.3f}"
    )

trajectory = simulation.trajectory

print(f"\nTotal time: {result.total_time:.2f} s")
print(f"Total path length: {result.total_path_length:.3f} m")
print(f"Waypoints reached: {result.waypoints_reached}/{len(waypoints)}")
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

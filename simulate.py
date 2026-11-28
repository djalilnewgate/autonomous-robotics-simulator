
from robot_sim.simulation import Simulation


simulation = Simulation()

# Drive forward
for _ in range(100):
    simulation.step(6.0, 6.0, 0.01)

# Turn left
for _ in range(100):
    simulation.step(2.0, 6.0, 0.01)

# Drive forward again
for _ in range(100):
    simulation.step(6.0, 6.0, 0.01)

# Display the trajectory
simulation.trajectory.animate(interval=30)
print("Number of recorded positions:", len(simulation.trajectory.x))
print("First 5 X positions:", simulation.trajectory.x[:5])
print("First 5 Y positions:", simulation.trajectory.y[:5])
print("Last position:", simulation.trajectory.x[-1], simulation.trajectory.y[-1])
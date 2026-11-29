
from robot_sim.simulation import Simulation
from robot_sim.controller import PIDController, WheelVelocityController

import matplotlib.pyplot as plt


# Experiment settings
duration = 15.0
dt = 0.01
#Target velocity schedule : (start_time, end_time, target_velocity)
target_schedule = [
    (0.0, 10.0),
    (5.0, 5.0),
    (10.0, 12.0),
]

# Create independent PID controllers for both wheels
controller = WheelVelocityController(
    left=PIDController(
        kp=20.0,
        ki=2.0,
        kd=0.0,
        output_min=-12.0,
        output_max=12.0,
    ),
    right=PIDController(
        kp=20.0,
        ki=2.0,
        kd=0.0,
        output_min=-12.0,
        output_max=12.0,
    ),
)


# Create simulation
simulation = Simulation()


# Record measured wheel velocities
time_points = [0.0]

left_velocity = [simulation.robot.left_motor.angular_velocity]
right_velocity = [simulation.robot.right_motor.angular_velocity]

left_voltage = []
right_voltage = []

# Run closed-loop velocity control while recording measurements
elapsed = 0.0

while elapsed < duration - 1e-12:

    step_dt = min(dt, duration - elapsed)

    # Select target velocity based on elapsed time
    target = target_schedule[0][1]

    for start_time, velocity in target_schedule:
        if elapsed >= start_time:
            target = velocity

    measured_left = simulation.robot.left_motor.angular_velocity
    measured_right = simulation.robot.right_motor.angular_velocity

    voltage_left, voltage_right = controller.compute_voltages(
        target,
        target,
        measured_left,
        measured_right,
        step_dt,
    )

    left_voltage.append(voltage_left)
    right_voltage.append(voltage_right)

    simulation.step(
        voltage_left,
        voltage_right,
        step_dt,
        load_torque_left=0.0,
        load_torque_right=0.02,
    )

    elapsed += step_dt
    time_points.append(elapsed)

    left_velocity.append(
        simulation.robot.left_motor.angular_velocity
    )

    right_velocity.append(
        simulation.robot.right_motor.angular_velocity
    )


# Build target reference history
target_values = []

for time in time_points:
    target = target_schedule[0][1]

    for start_time, velocity in target_schedule:
        if time >= start_time:
            target = velocity

    target_values.append(target)


# Display final results
print("\nPID Velocity Tracking Results")
print("-----------------------------")
print(f"Final target velocity: {target_values[-1]:.2f} rad/s")
print(f"Final left velocity:   {left_velocity[-1]:.2f} rad/s")
print(f"Final right velocity:  {right_velocity[-1]:.2f} rad/s")
# Plot target and measured wheel velocities
plt.figure(figsize=(10, 6))

plt.plot(
    time_points,
    left_velocity,
    label="Left wheel",
)

plt.plot(
    time_points,
    right_velocity,
    label="Right wheel",
)

plt.plot(
    time_points,
    target_values,
    linestyle="--",
    label="Target velocity",
)

plt.title("PID Wheel Velocity Tracking")
plt.xlabel("Time (s)")
plt.ylabel("Angular velocity (rad/s)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.figure(figsize=(10, 5))

plt.plot(time_points[1:], left_voltage, label="Left motor voltage")
plt.plot(time_points[1:], right_voltage, label="Right motor voltage")

plt.xlabel("Time (s)")
plt.ylabel("Voltage (V)")
plt.title("PID Controller Output Voltage")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
print("\nPID Internal State")
print("------------------")
print(f"Left integral:  {controller.left.integral:.6f}")
print(f"Right integral: {controller.right.integral:.6f}")


import matplotlib.pyplot as plt

from robot_sim.simulation import Simulation
from robot_sim.controller import PIDController, WheelPositionController


def main():
    target_position = 5.0
    duration = 5.0
    dt = 0.01

    simulation = Simulation()

    controller = WheelPositionController(
        left=PIDController(
            kp=5.0,
            ki=0.0,
            kd=1.0,
            output_min=-12.0,
            output_max=12.0,
        ),
        right=PIDController(
            kp=5.0,
            ki=0.0,
            kd=1.0,
            output_min=-12.0,
            output_max=12.0,
        ),
    )

    simulation.run_position_control(
        controller,
        target_left=target_position,
        target_right=target_position,
        duration=duration,
        dt=dt,
    )

    trajectory = simulation.trajectory

    # Position tracking
    plt.figure(figsize=(10, 5))
    plt.plot(
        trajectory.time,
        [target_position] * len(trajectory.time),
        "--",
        label="Target position",
    )
    plt.plot(
        trajectory.time,
        trajectory.left_wheel_position,
        label="Left wheel",
    )
    plt.plot(
        trajectory.time,
        trajectory.right_wheel_position,
        label="Right wheel",
    )
    plt.xlabel("Time (s)")
    plt.ylabel("Angular position (rad)")
    plt.title("Wheel Position Tracking")
    plt.legend()
    plt.grid(True)

    # Wheel angular velocity
    plt.figure(figsize=(10, 5))
    plt.plot(
        trajectory.time,
        trajectory.left_wheel_velocity,
        label="Left wheel",
    )
    plt.plot(
        trajectory.time,
        trajectory.right_wheel_velocity,
        label="Right wheel",
    )
    plt.xlabel("Time (s)")
    plt.ylabel("Angular velocity (rad/s)")
    plt.title("Wheel Angular Velocity During Position Control")
    plt.legend()
    plt.grid(True)
    # Final performance report
    print("Wheel Position Control Results")
    print("------------------------------")

    for name, motor in [
        ("Left", simulation.robot.left_motor),
        ("Right", simulation.robot.right_motor),
    ]:
        error = target_position - motor.angular_position

        print(f"\n{name} wheel:")
        print(f"Target position: {target_position:.4f} rad")
        print(f"Final position:  {motor.angular_position:.4f} rad")
        print(f"Position error:  {error:.4f} rad")
        print(f"Final velocity:  {motor.angular_velocity:.4f} rad/s")

    plt.show()


if __name__ == "__main__":
    main()

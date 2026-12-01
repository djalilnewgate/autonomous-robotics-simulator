
import matplotlib.pyplot as plt

from robot_sim.simulation import Simulation


def main():
    duration = 2.0
    dt = 0.01

    simulation = Simulation()

    # Apply a constant voltage to both motors.
    elapsed = 0.0

    while elapsed < duration - 1e-12:
        step_dt = min(dt, duration - elapsed)
        simulation.step(3.0, 3.0, step_dt)
        elapsed += step_dt

    trajectory = simulation.trajectory
    robot = simulation.robot

    # Obtain encoder measurements for every recorded position.
    left_measured = [
        robot.left_encoder.measure_angle(position)
        for position in trajectory.left_wheel_position
    ]

    right_measured = [
        robot.right_encoder.measure_angle(position)
        for position in trajectory.right_wheel_position
    ]

    left_error = [
        actual - measured
        for actual, measured in zip(
            trajectory.left_wheel_position,
            left_measured,
        )
    ]

    right_error = [
        actual - measured
        for actual, measured in zip(
            trajectory.right_wheel_position,
            right_measured,
        )
    ]

    # True position versus measured position.
    plt.figure(figsize=(10, 5))
    plt.plot(
        trajectory.time,
        trajectory.left_wheel_position,
        label="Left true position",
    )
    plt.step(
        trajectory.time,
        left_measured,
        where="post",
        label="Left encoder measurement",
    )
    plt.xlabel("Time (s)")
    plt.ylabel("Angular position (rad)")
    plt.title("True Position vs Encoder Measurement")
    plt.legend()
    plt.grid(True)

    # Quantization error.
    plt.figure(figsize=(10, 5))
    plt.plot(
        trajectory.time,
        left_error,
        label="Left encoder error",
    )
    plt.plot(
        trajectory.time,
        right_error,
        label="Right encoder error",
    )
    plt.axhline(0, linestyle="--")
    plt.xlabel("Time (s)")
    plt.ylabel("Position error (rad)")
    plt.title("Encoder Quantization Error")
    plt.legend()
    plt.grid(True)

    resolution = robot.left_encoder.angular_resolution

    print("Encoder Measurement Results")
    print("---------------------------")
    print(f"Encoder resolution: {robot.left_encoder.counts_per_revolution} CPR")
    print(f"Angular resolution: {resolution:.6f} rad/count")
    print(f"Maximum theoretical quantization error: {resolution / 2:.6f} rad")
    print(
        f"Observed maximum left error: "
        f"{max(abs(error) for error in left_error):.6f} rad"
    )
    print(
        f"Observed maximum right error: "
        f"{max(abs(error) for error in right_error):.6f} rad"
    )

    plt.show()


if __name__ == "__main__":
    main()

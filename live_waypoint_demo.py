
import math

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon

from robot_sim.simulation import Simulation
from robot_sim.navigation import WaypointController, calculate_distance
from robot_sim.controller import PIDController, WheelVelocityController


def main():
    dt = 0.05
    playback_speed = 10.0
    max_duration = 40.0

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

    waypoint_index = 0
    elapsed = 0.0
    finished = False
    waypoint_start_time = 0.0

    chassis_length = 0.30
    chassis_width = 0.20
    wheel_length = 0.21
    wheel_width = 0.04

    chassis_points = [
        (-chassis_length / 2, -chassis_width / 2),
        (chassis_length / 2, -chassis_width / 2),
        (chassis_length / 2, chassis_width / 2),
        (-chassis_length / 2, chassis_width / 2),
    ]

    left_wheel_points = [
        (-wheel_length / 2, chassis_width / 2),
        (wheel_length / 2, chassis_width / 2),
        (wheel_length / 2, chassis_width / 2 + wheel_width),
        (-wheel_length / 2, chassis_width / 2 + wheel_width),
    ]

    right_wheel_points = [
        (-wheel_length / 2, -chassis_width / 2 - wheel_width),
        (wheel_length / 2, -chassis_width / 2 - wheel_width),
        (wheel_length / 2, -chassis_width / 2),
        (-wheel_length / 2, -chassis_width / 2),
    ]

    fig, (ax, telemetry_ax) = plt.subplots(
        1, 2,
        figsize=(13, 7),
        gridspec_kw={"width_ratios": [2, 1]},
    )

    ax.set_xlim(-0.8, 1.3)
    ax.set_ylim(-0.5, 1.2)
    ax.set_aspect("equal")
    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.set_title("Live Autonomous Waypoint Navigation")
    ax.grid(True)

    for i, (x, y) in enumerate(waypoints, start=1):
        ax.scatter(x, y, marker="x", s=100)
        ax.annotate(f"WP{i}", (x, y), xytext=(7, 7),
                    textcoords="offset points")

    ax.scatter(0, 0, marker="o", label="Start")

    path, = ax.plot([], [], "b-", linewidth=1.5, label="Robot path")

    chassis = Polygon(
        chassis_points,
        closed=True,
        facecolor="steelblue",
        edgecolor="black",
    )

    left_wheel = Polygon(
        left_wheel_points,
        closed=True,
        facecolor="black",
    )

    right_wheel = Polygon(
        right_wheel_points,
        closed=True,
        facecolor="black",
    )

    ax.add_patch(chassis)
    ax.add_patch(left_wheel)
    ax.add_patch(right_wheel)

    heading = ax.quiver(
        [0], [0], [1], [0],
        color="orange",
        scale=1,
        scale_units="xy",
        angles="xy",
    )

    ax.legend()

    telemetry_ax.axis("off")

    telemetry = telemetry_ax.text(
        0.02, 0.98, "",
        transform=telemetry_ax.transAxes,
        verticalalignment="top",
        family="monospace",
        fontsize=10,
    )

    history_x = []
    history_y = []

    def transform_points(points, x, y, theta):
        c = math.cos(theta)
        s = math.sin(theta)

        return [
            (
                x + px * c - py * s,
                y + px * s + py * c,
            )
            for px, py in points
        ]

    def update(_frame):
        nonlocal elapsed
        nonlocal waypoint_index
        nonlocal finished
        nonlocal waypoint_start_time

        robot = simulation.robot

        if not finished and elapsed < max_duration:
            target_x, target_y = waypoints[waypoint_index]

            linear_velocity, angular_velocity = (
                navigation_controller.compute_command(
                    robot.x,
                    robot.y,
                    robot.theta,
                    target_x,
                    target_y,
                )
            )

            if (
                linear_velocity == 0.0
                and angular_velocity == 0.0
            ):
                print(
                    f"Waypoint {waypoint_index + 1} reached "
                    f"at {elapsed:.2f} s"
                )

                waypoint_index += 1
                waypoint_start_time = elapsed

                if waypoint_index >= len(waypoints):
                    finished = True
                    target_left = 0.0
                    target_right = 0.0
                else:
                    target_left = 0.0
                    target_right = 0.0

            else:
                from robot_sim.kinematics import DifferentialDriveKinematics

                kinematics = DifferentialDriveKinematics(
                    wheel_radius=robot.config.wheel_radius,
                    wheel_base=robot.config.wheel_base,
                )

                target_left, target_right = (
                    kinematics.inverse_kinematics(
                        linear_velocity,
                        angular_velocity,
                    )
                )

            measured_left = robot.left_motor.angular_velocity
            measured_right = robot.right_motor.angular_velocity

            voltage_left, voltage_right = (
                velocity_controller.compute_voltages(
                    target_left,
                    target_right,
                    measured_left,
                    measured_right,
                    dt,
                )
            )

            simulation.step(
                voltage_left,
                voltage_right,
                dt,
            )

            elapsed += dt

        else:
            target_left = 0.0
            target_right = 0.0
            measured_left = robot.left_motor.angular_velocity
            measured_right = robot.right_motor.angular_velocity
            voltage_left, voltage_right = velocity_controller.compute_voltages(
                0.0, 0.0, measured_left, measured_right, dt
            )

            if not finished and elapsed >= max_duration:
                finished = True
                print("Navigation timed out.")

            simulation.step(voltage_left, voltage_right, dt)
            elapsed += dt

        robot = simulation.robot

        history_x.append(robot.x)
        history_y.append(robot.y)

        theta = robot.theta

        chassis.set_xy(
            transform_points(chassis_points, robot.x, robot.y, theta)
        )

        left_wheel.set_xy(
            transform_points(left_wheel_points, robot.x, robot.y, theta)
        )

        right_wheel.set_xy(
            transform_points(right_wheel_points, robot.x, robot.y, theta)
        )

        path.set_data(history_x, history_y)

        heading.set_offsets([[robot.x, robot.y]])
        heading.set_UVC([math.cos(theta)], [math.sin(theta)])

        if waypoint_index < len(waypoints):
            target_x, target_y = waypoints[waypoint_index]
            distance = calculate_distance(
                robot.x, robot.y, target_x, target_y
            )
            target_text = (
                f"WP{waypoint_index + 1}: "
                f"({target_x:.2f}, {target_y:.2f})"
            )
            phase = "Navigating"
        else:
            distance = 0.0
            target_text = "All waypoints reached"
            phase = "Completed" if finished else "Stopping"

        telemetry.set_text(
            f"TIME: {elapsed:6.2f} s\n"
            f"STATUS: {phase}\n"
            f"TARGET: {target_text}\n"
            f"DISTANCE: {distance:.3f} m\n\n"
            f"POSITION\n"
            f"X: {robot.x:8.3f} m\n"
            f"Y: {robot.y:8.3f} m\n"
            f"HEADING: {math.degrees(theta):7.2f} deg\n\n"
            f"WHEEL SPEEDS\n"
            f"Left:  {measured_left:7.3f} rad/s\n"
            f"Right: {measured_right:7.3f} rad/s\n\n"
            f"MOTOR VOLTAGES\n"
            f"Left:  {voltage_left:7.3f} V\n"
            f"Right: {voltage_right:7.3f} V"
        )

        return path, chassis, left_wheel, right_wheel, heading, telemetry

    animation = FuncAnimation(
    fig,
    update,
    interval = 1000 * dt / playback_speed,
    blit=False,
    cache_frame_data=False,
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

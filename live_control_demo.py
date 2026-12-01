
import math

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon

from robot_sim.simulation import Simulation
from robot_sim.controller import PIDController, WheelVelocityController


def main():
    dt = 0.01
    duration = 12.0

    simulation = Simulation()

    controller = WheelVelocityController(
        left=PIDController(
            kp=1.0,
            ki=0.0,
            kd=0.001,
            output_min=-12.0,
            output_max=12.0,
        ),
        right=PIDController(
            kp=1.0,
            ki=0.0,
            kd=0.001,
            output_min=-12.0,
            output_max=12.0,
        ),
    )

    # Robot geometry in local coordinates.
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
        1, 2, figsize=(13, 7),
        gridspec_kw={"width_ratios": [2, 1]},
    )

    ax.set_xlim(-1.0, 2.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.set_title("Live Differential-Drive Robot")
    ax.grid(True)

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
    elapsed = 0.0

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

        if elapsed >= duration:
            return

        # Reference wheel speeds (rad/s).
        if elapsed < 4.0:
            target_left = 8.0
            target_right = 8.0
            phase = "Straight motion"

        elif elapsed < 8.0:
            target_left = 4.0
            target_right = 8.0
            phase = "Curved motion"

        elif elapsed < 10.0:
            target_left = -4.0
            target_right = 4.0
            phase = "Rotation in place"

        else:
            target_left = 0.0
            target_right = 0.0
            phase = "Stopping"

        # Closed-loop wheel-speed control.
        measured_left = simulation.robot.left_motor.angular_velocity
        measured_right = simulation.robot.right_motor.angular_velocity

        voltage_left, voltage_right = controller.compute_voltages(
            target_left,
            target_right,
            measured_left,
            measured_right,
            dt,
        )

        # Advance the actual robot simulation.
        simulation.step(
            voltage_left,
            voltage_right,
            dt,
        )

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

        telemetry.set_text(
            f"TIME: {elapsed:6.2f} s\n"
            f"PHASE: {phase}\n\n"
            f"POSITION\n"
            f"X: {robot.x:8.3f} m\n"
            f"Y: {robot.y:8.3f} m\n"
            f"HEADING: {math.degrees(theta):7.2f} deg\n\n"
            f"WHEEL SPEEDS\n"
            f"Left:  {measured_left:7.3f} rad/s\n"
            f"Right: {measured_right:7.3f} rad/s\n\n"
            f"TARGETS\n"
            f"Left:  {target_left:7.3f} rad/s\n"
            f"Right: {target_right:7.3f} rad/s\n\n"
            f"MOTOR VOLTAGES\n"
            f"Left:  {voltage_left:7.3f} V\n"
            f"Right: {voltage_right:7.3f} V"
        )

        return path, chassis, left_wheel, right_wheel, heading, telemetry

    animation = FuncAnimation(
        fig,
        update,
        interval=20,
        blit=False,
        cache_frame_data=False,
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

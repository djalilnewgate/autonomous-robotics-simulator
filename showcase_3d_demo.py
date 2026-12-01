"""Animate the planar robotics model with a 3D-rendered robot chassis.

The dynamics remain planar and use the existing differential-drive model.
The 3D chassis geometry is for visualization; this script does not model 3D
contact, tire slip, or obstacle interactions.
"""

import math

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from robot_sim.comparison import run_navigation_trial
from robot_sim.config import MotorConfig, RobotConfig
from robot_sim.controller import PIDController, WheelVelocityController
from robot_sim.navigation import WaypointController, calculate_distance
from robot_sim.robot import Robot
from robot_sim.simulation import Simulation


class ShowcaseSimulation(Simulation):
    """Simulation that records display telemetry at every physics step."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.left_current = [self.robot.left_motor.current]
        self.right_current = [self.robot.right_motor.current]
        self.left_voltage = [0.0]
        self.right_voltage = [0.0]
        self.left_encoder_angle = [self.robot.left_encoder_position]
        self.right_encoder_angle = [self.robot.right_encoder_position]

    def step(
        self,
        voltage_left: float,
        voltage_right: float,
        dt: float,
        load_torque_left: float = 0.0,
        load_torque_right: float = 0.0,
    ) -> None:
        super().step(
            voltage_left,
            voltage_right,
            dt,
            load_torque_left,
            load_torque_right,
        )
        self.left_current.append(self.robot.left_motor.current)
        self.right_current.append(self.robot.right_motor.current)
        self.left_voltage.append(voltage_left)
        self.right_voltage.append(voltage_right)
        self.left_encoder_angle.append(self.robot.left_encoder_position)
        self.right_encoder_angle.append(self.robot.right_encoder_position)


def make_controllers(
    kp: float,
    ki: float = 0.0,
) -> tuple[WaypointController, WheelVelocityController]:
    """Build fresh navigation and wheel-velocity controllers."""

    navigation_controller = WaypointController(
        linear_gain=1.0,
        angular_gain=2.0,
        max_linear_speed=0.3,
        max_angular_speed=2.0,
    )
    velocity_controller = WheelVelocityController(
        left=PIDController(kp, ki, 0.0, -12.0, 12.0),
        right=PIDController(kp, ki, 0.0, -12.0, 12.0),
    )
    return navigation_controller, velocity_controller


def box_faces(
    center: tuple[float, float, float],
    dimensions: tuple[float, float, float],
    heading: float,
) -> list[list[tuple[float, float, float]]]:
    """Return a rotated rectangular prism as six polygon faces."""

    x, y, z = center
    length, width, height = dimensions
    local_vertices = [
        (-length / 2, -width / 2, -height / 2),
        (length / 2, -width / 2, -height / 2),
        (length / 2, width / 2, -height / 2),
        (-length / 2, width / 2, -height / 2),
        (-length / 2, -width / 2, height / 2),
        (length / 2, -width / 2, height / 2),
        (length / 2, width / 2, height / 2),
        (-length / 2, width / 2, height / 2),
    ]
    cosine = math.cos(heading)
    sine = math.sin(heading)
    vertices = [
        (
            x + local_x * cosine - local_y * sine,
            y + local_x * sine + local_y * cosine,
            z + local_z,
        )
        for local_x, local_y, local_z in local_vertices
    ]
    face_indices = [
        (0, 1, 2, 3),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ]
    return [[vertices[index] for index in face] for face in face_indices]


def main() -> None:
    waypoints = [(0.5, 0.0), (0.5, 0.5), (0.0, 0.5)]
    dt = 0.02
    playback_speed = 8.0
    settle_time = 0.5

    baseline_navigation, baseline_velocity = make_controllers(kp=0.5)
    baseline = run_navigation_trial(
        "placeholder model",
        baseline_navigation,
        baseline_velocity,
        waypoints,
        max_duration_per_waypoint=10.0,
        dt=dt,
        robot_config=RobotConfig(),
    )

    motor_config = MotorConfig.from_datasheet(
        12.0,
        200.0,
        0.25,
        6.0,
        gear_ratio=30.0,
    )
    geared_config = RobotConfig(
        left_motor=motor_config,
        right_motor=motor_config,
    )
    navigation_controller, velocity_controller = make_controllers(
        kp=2.0,
        ki=2.0,
    )

    simulation = ShowcaseSimulation(robot=Robot(config=geared_config))
    result = simulation.run_waypoints(
        navigation_controller,
        velocity_controller,
        waypoints,
        max_duration_per_waypoint=10.0,
        dt=dt,
        reset_controllers=True,
        settle_time=settle_time,
    )

    print("Navigation model comparison")
    print(
        f"Placeholder: {baseline.navigation.waypoints_reached}/3 reached, "
        f"{baseline.navigation.total_time:.2f} s travel"
    )
    print(
        f"Geared 30:1: {result.waypoints_reached}/3 reached, "
        f"{result.total_time:.2f} s travel, "
        f"{result.total_path_length:.3f} m path"
    )
    print("Opening 3D planar-robot visualization...")

    trajectory = simulation.trajectory
    chassis_height = 0.12
    wheel_offset = 0.12
    fig = plt.figure(figsize=(15, 8))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    panel = fig.add_subplot(1, 2, 2)
    panel.axis("off")

    ax.set_title("Planar Differential-Drive Robot | 3D View")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Height (m)")
    ax.set_xlim(-0.35, 0.85)
    ax.set_ylim(-0.35, 0.85)
    ax.set_zlim(0.0, 0.42)
    ax.set_box_aspect((1.2, 1.2, 0.55))
    ax.view_init(elev=32, azim=-58)
    ax.grid(True, alpha=0.3)

    ground = Poly3DCollection(
        [[
            (-0.35, -0.35, 0.0),
            (0.85, -0.35, 0.0),
            (0.85, 0.85, 0.0),
            (-0.35, 0.85, 0.0),
        ]],
        facecolors="lightsteelblue",
        edgecolors="none",
        alpha=0.12,
    )
    ax.add_collection3d(ground)

    for index, (x, y) in enumerate(waypoints, start=1):
        ax.scatter([x], [y], [0.01], marker="x", s=90, color="crimson")
        ax.text(x, y, 0.04, f"WP{index}", color="crimson")
    ax.scatter([0.0], [0.0], [0.01], marker="o", color="green", label="Start")

    path, = ax.plot([], [], [], color="royalblue", linewidth=2, label="Path")
    heading_line, = ax.plot([], [], [], color="darkorange", linewidth=2.5)
    chassis = Poly3DCollection(
        box_faces((0.0, 0.0, chassis_height), (0.30, 0.20, 0.10), 0.0),
        facecolors="steelblue",
        edgecolors="black",
        alpha=0.92,
    )
    left_wheel = Poly3DCollection(
        box_faces((0.0, wheel_offset, 0.055), (0.08, 0.035, 0.07), 0.0),
        facecolors="black",
        edgecolors="dimgray",
    )
    right_wheel = Poly3DCollection(
        box_faces((0.0, -wheel_offset, 0.055), (0.08, 0.035, 0.07), 0.0),
        facecolors="black",
        edgecolors="dimgray",
    )
    ax.add_collection3d(chassis)
    ax.add_collection3d(left_wheel)
    ax.add_collection3d(right_wheel)
    ax.legend(loc="upper left")

    panel.text(
        0.02,
        0.98,
        "AUTONOMOUS ROBOTICS SHOWCASE\n"
        "Planar physics with a 3D-rendered chassis\n\n"
        "PHYSICS\n"
        "• Coupled DC motor and chassis dynamics\n"
        "• Datasheet-derived 30:1 gearmotor model\n"
        "• RK4 integration with electrical substeps\n\n"
        "CONTROL AND SENSING\n"
        "• Wheel PID with integral action and saturation\n"
        "• 600-count wheel encoders\n"
        "• Encoder angle is quantized from wheel position\n\n"
        "NAVIGATION AND EVALUATION\n"
        "• Waypoint P controller and inverse kinematics\n"
        "• Reset controller at each segment\n"
        "• Settle for 0.5 s after each reached waypoint\n"
        f"• Placeholder baseline: {baseline.navigation.total_time:.2f} s\n"
        f"• Geared travel time: {result.total_time:.2f} s\n\n"
        "LIVE TELEMETRY\n",
        transform=panel.transAxes,
        va="top",
        family="monospace",
        fontsize=10,
        linespacing=1.35,
    )
    telemetry = panel.text(
        0.02,
        0.28,
        "",
        transform=panel.transAxes,
        va="top",
        family="monospace",
        fontsize=9,
        linespacing=1.4,
    )

    physical_segment_durations = [
        segment.travel_time + (settle_time if segment.reached else 0.0)
        for segment in result.segments
    ]
    frame_stride = max(1, math.ceil(len(trajectory.time) / 450))
    frame_indices = list(range(0, len(trajectory.time), frame_stride))
    if frame_indices[-1] != len(trajectory.time) - 1:
        frame_indices.append(len(trajectory.time) - 1)
    interval_ms = max(1, int(1000 * dt * frame_stride / playback_speed))

    def update(frame_number: int):
        sample = frame_indices[frame_number]
        x = trajectory.x[sample]
        y = trajectory.y[sample]
        heading = trajectory.theta[sample]
        sim_time = trajectory.time[sample]

        path.set_data_3d(
            trajectory.x[: sample + 1],
            trajectory.y[: sample + 1],
            [0.025] * (sample + 1),
        )
        heading_line.set_data_3d(
            [x, x + 0.22 * math.cos(heading)],
            [y, y + 0.22 * math.sin(heading)],
            [chassis_height + 0.06, chassis_height + 0.06],
        )
        chassis.set_verts(
            box_faces((x, y, chassis_height), (0.30, 0.20, 0.10), heading)
        )
        left_wheel_x = x - wheel_offset * math.sin(heading)
        left_wheel_y = y + wheel_offset * math.cos(heading)
        right_wheel_x = x + wheel_offset * math.sin(heading)
        right_wheel_y = y - wheel_offset * math.cos(heading)
        left_wheel.set_verts(
            box_faces(
                (left_wheel_x, left_wheel_y, 0.055),
                (0.08, 0.035, 0.07),
                heading,
            )
        )
        right_wheel.set_verts(
            box_faces(
                (right_wheel_x, right_wheel_y, 0.055),
                (0.08, 0.035, 0.07),
                heading,
            )
        )

        elapsed_segment_time = 0.0
        active_segment = len(result.segments)
        for segment_index, duration in enumerate(physical_segment_durations):
            elapsed_segment_time += duration
            if sim_time < elapsed_segment_time:
                active_segment = segment_index
                break

        if active_segment < len(result.segments):
            segment = result.segments[active_segment]
            arrival_time = sum(
                physical_segment_durations[:active_segment]
            ) + segment.travel_time
            status = f"Waypoint {active_segment + 1}: " + (
                "Reached / settling" if sim_time > arrival_time else "Navigating"
            )
            distance = calculate_distance(
                x,
                y,
                segment.target_x,
                segment.target_y,
            )
        else:
            segment = result.segments[-1]
            status = "Route complete" if result.all_reached else "Route timed out"
            distance = segment.position_error

        telemetry.set_text(
            f"TIME: {sim_time:6.2f} s   STATUS: {status}\n"
            f"POSE: x={x:6.3f} m  y={y:6.3f} m\n"
            f"HEADING: {math.degrees(heading):6.2f} deg\n"
            f"TARGET ERROR: {distance:6.3f} m\n\n"
            f"WHEEL SPEED (rad/s)\n"
            f"L {trajectory.left_wheel_velocity[sample]:7.3f}  "
            f"R {trajectory.right_wheel_velocity[sample]:7.3f}\n"
            f"MOTOR CURRENT (A)\n"
            f"L {simulation.left_current[sample]:7.3f}  "
            f"R {simulation.right_current[sample]:7.3f}\n"
            f"MOTOR VOLTAGE (V)\n"
            f"L {simulation.left_voltage[sample]:7.3f}  "
            f"R {simulation.right_voltage[sample]:7.3f}\n"
            f"ENCODER ANGLE (rad, quantized)\n"
            f"L {simulation.left_encoder_angle[sample]:7.3f}  "
            f"R {simulation.right_encoder_angle[sample]:7.3f}"
        )

        return path, heading_line, chassis, left_wheel, right_wheel, telemetry

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frame_indices),
        interval=interval_ms,
        blit=False,
        repeat=False,
        cache_frame_data=False,
    )
    fig.tight_layout()
    plt.show()
    _ = animation


if __name__ == "__main__":
    main()

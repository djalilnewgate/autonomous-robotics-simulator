
from dataclasses import dataclass, field
import math

from robot_sim import robot


@dataclass
class Trajectory:
    """Stores the robot's pose history."""

    time: list[float] = field(default_factory=list)
    x: list[float] = field(default_factory=list)
    y: list[float] = field(default_factory=list)
    theta: list[float] = field(default_factory=list)
    left_wheel_position: list[float] = field(default_factory=list)
    right_wheel_position: list[float] = field(default_factory=list)
    left_wheel_velocity: list[float] = field(default_factory=list)
    right_wheel_velocity: list[float] = field(default_factory=list)

    def record(self, robot, elapsed_time: float) -> None:
        """Record the robot pose and wheel positions."""

        self.time.append(elapsed_time)
        self.x.append(robot.x)
        self.y.append(robot.y)
        self.theta.append(robot.theta)
        self.left_wheel_velocity.append(robot.left_motor.angular_velocity)
        self.right_wheel_velocity.append(robot.right_motor.angular_velocity) 
        self.left_wheel_position.append(
            robot.left_motor.angular_position
        )
        self.right_wheel_position.append(
            robot.right_motor.angular_position
        )
    def plot(self):
        """Plot the robot's trajectory and orientation."""

        import matplotlib.pyplot as plt

        if not self.x:
            raise ValueError("Cannot plot an empty trajectory.")

        plt.figure(figsize=(8, 6))

        plt.plot(self.x, self.y, label="Robot trajectory")
        plt.scatter(self.x[0], self.y[0], color="green", label="Start")
        plt.scatter(self.x[-1], self.y[-1], color="red", label="End")

        heading_length = 0.15

        for i in range(0, len(self.x), 20):
            dx = heading_length * math.cos(self.theta[i])
            dy = heading_length * math.sin(self.theta[i])

            plt.arrow(
                self.x[i],
                self.y[i],
                dx,
                dy,
                head_width=0.04,
                color="orange",
                length_includes_head=True
            )

        plt.xlabel("X position (m)")
        plt.ylabel("Y position (m)")
        plt.title("Robot Trajectory")
        plt.axis("equal")
        plt.grid(True)
        plt.legend()
        plt.show()

    def animate(self, interval: int = 30):
        """Animate the robot moving along its recorded trajectory."""

        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
        from matplotlib.patches import Polygon

        if not self.x:
            raise ValueError("Cannot animate an empty trajectory.")

        fig, ax = plt.subplots(figsize=(8, 6))

        # Robot visual dimensions (meters)
        chassis_length = 0.30
        chassis_width = 0.20
        wheel_length = chassis_length * 0.7
        wheel_width = 0.04

        # Plot boundaries
        margin = 0.3

        ax.set_xlim(min(self.x) - margin, max(self.x) + margin)
        ax.set_ylim(min(self.y) - margin, max(self.y) + margin)

        ax.set_aspect("equal")
        ax.set_xlabel("X position (m)")
        ax.set_ylabel("Y position (m)")
        ax.set_title("Robot Motion Simulation")
        ax.grid(True)

        # Complete trajectory in the background
        ax.plot(
            self.x,
            self.y,
            "--",
            color="lightgray",
            label="Recorded trajectory"
        )

        # Animated trajectory trail
        path, = ax.plot(
            [],
            [],
            color="blue",
            label="Robot path"
        )

        # Robot geometry in local coordinates
        chassis_points = [
            (-chassis_length / 2, -chassis_width / 2),
            (chassis_length / 2, -chassis_width / 2),
            (chassis_length / 2, chassis_width / 2),
            (-chassis_length / 2, chassis_width / 2)
        ]

        left_wheel_points = [
            (-wheel_length / 2, chassis_width / 2),
            (wheel_length / 2, chassis_width / 2),
            (wheel_length / 2, chassis_width / 2 + wheel_width),
            (-wheel_length / 2, chassis_width / 2 + wheel_width)
        ]

        right_wheel_points = [
            (-wheel_length / 2, -chassis_width / 2 - wheel_width),
            (wheel_length / 2, -chassis_width / 2 - wheel_width),
            (wheel_length / 2, -chassis_width / 2),
            (-wheel_length / 2, -chassis_width / 2)
        ]

        # Create robot polygons
        chassis = Polygon(
            chassis_points,
            closed=True,
            facecolor="steelblue",
            edgecolor="black",
            label="Robot chassis"
        )

        left_wheel = Polygon(
            left_wheel_points,
            closed=True,
            facecolor="black"
        )

        right_wheel = Polygon(
            right_wheel_points,
            closed=True,
            facecolor="black"
        )

        ax.add_patch(chassis)
        ax.add_patch(left_wheel)
        ax.add_patch(right_wheel)

        # Robot heading indicator
        heading = ax.quiver(
            [self.x[0]],
            [self.y[0]],
            [math.cos(self.theta[0])],
            [math.sin(self.theta[0])],
            color="orange",
            scale=1,
            scale_units="xy",
            angles="xy"
        )

        def transform_points(points, x, y, theta):
            """Transform local robot coordinates into world coordinates."""

            cos_theta = math.cos(theta)
            sin_theta = math.sin(theta)

            transformed = []

            for local_x, local_y in points:
                world_x = x + local_x * cos_theta - local_y * sin_theta
                world_y = y + local_x * sin_theta + local_y * cos_theta

                transformed.append((world_x, world_y))

            return transformed

        def update(frame):
            """Update the robot's position and orientation."""

            x = self.x[frame]
            y = self.y[frame]
            theta = self.theta[frame]

            cos_theta = math.cos(theta)
            sin_theta = math.sin(theta)

            # Update trajectory trail
            path.set_data(
                self.x[:frame + 1],
                self.y[:frame + 1]
            )

            # Transform chassis and wheels around robot center
            chassis.set_xy(
                transform_points(chassis_points, x, y, theta)
            )

            left_wheel.set_xy(
                transform_points(left_wheel_points, x, y, theta)
            )

            right_wheel.set_xy(
                transform_points(right_wheel_points, x, y, theta)
            )

            # Update heading indicator
            heading.set_offsets([[x, y]])
            heading.set_UVC([cos_theta], [sin_theta])

            return (
                path,
                chassis,
                left_wheel,
                right_wheel,
                heading
            )

        ax.legend()

        # Create animation
        animation = FuncAnimation(
            fig,
            update,
            frames=len(self.x),
            interval=interval,
            blit=False,
            repeat=False
        )

        plt.show()

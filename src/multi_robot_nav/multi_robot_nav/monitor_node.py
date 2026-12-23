"""Referee of a run: gives the start, checks the collisions, and saves the metrics.

It uses the exact poses given by Gazebo, which the robots do not receive. The
log has the same format as in the 2D simulator, and the same metrics.
"""

import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool, Float64
from visualization_msgs.msg import Marker, MarkerArray

from multi_robot_nav.colors import robot_color
from multi_robot_nav.gazebo_world import WALL_HEIGHT
from multi_robot_nav.robot_node import LATCHED, axes_of, yaw_of

import metrics
import scenario as scenario_module
from logger import RunLog
from robot import UNICYCLE, Robot, RobotSpec
from world import World

BODY_RADIUS = 0.125       # [m] TurtleBot 3 Burger, around the middle of its wheels
ARRIVAL_DISTANCE = 0.25   # [m] between the center of the robot and its goal
START_DELAY = 1.0         # [s] between the last robot ready and the start


class RobotState:
    """Last messages received about a robot."""

    def __init__(self, node, i):
        self.ready = False
        self.pose = None             # x, y, theta
        self.speed = 0.0
        self.command = np.zeros(2)   # v, w
        self.solve_time = np.nan
        node.create_subscription(Bool, f"/robot_{i}/ready", self.on_ready, LATCHED)
        node.create_subscription(Odometry, f"/robot_{i}/ground_truth", self.on_pose, 10)
        node.create_subscription(Twist, f"/robot_{i}/cmd_vel", self.on_command, 10)
        node.create_subscription(Float64, f"/robot_{i}/solve_time", self.on_solve_time, 10)

    def on_ready(self, message):
        self.ready = True

    def on_pose(self, message):
        pose = message.pose.pose
        self.pose = np.array([pose.position.x, pose.position.y, yaw_of(pose.orientation)])
        self.speed = message.twist.twist.linear.x

    def on_command(self, message):
        self.command = np.array([message.linear.x, message.angular.z])

    def on_solve_time(self, message):
        self.solve_time = message.data


class MonitorNode(Node):
    def __init__(self):
        super().__init__("monitor")
        scenario_name = self.declare_parameter("scenario", "corridor_2").value
        planner = self.declare_parameter("planner", "orca").value
        seed = self.declare_parameter("seed", 0).value
        v_max = self.declare_parameter("v_max", 0.22).value
        self.output = self.declare_parameter("output", "results/logs").value
        self.t_max = self.declare_parameter("t_max", 240.0).value

        # world of the 2D simulator, where the robots are placed at their poses in Gazebo
        scenario = scenario_module.load(scenario_name)
        robots = []
        for robot in scenario.build_world(seed).robots:
            spec = RobotSpec(radius=BODY_RADIUS, v_max=v_max, model=UNICYCLE)
            robots.append(Robot(robot.id, spec, robot.start, robot.goal))
        self.world = World(robots, scenario.static_map, scenario.dt, goal_tol=ARRIVAL_DISTANCE)
        self.log = RunLog(scenario.name, planner, seed, self.world, self.t_max)

        self.states = [RobotState(self, robot.id) for robot in robots]
        self.start_time = None
        self.step = 0
        self.finished = False
        self.start_publisher = self.create_publisher(Float64, "/fleet/start", LATCHED)
        self.map_publisher = self.create_publisher(MarkerArray, "/fleet/map", LATCHED)
        self.publish_map()
        self.create_timer(0.02, self.update)

    def publish_map(self):
        """Walls and goals, for RViz."""
        message = MarkerArray()
        for start, end in self.world.map.segments:
            marker = self.new_marker(message, Marker.CUBE, (start + end) / 2, WALL_HEIGHT / 2)
            angle = np.arctan2(end[1] - start[1], end[0] - start[0])
            marker.pose.orientation.z = float(np.sin(angle / 2))
            marker.pose.orientation.w = float(np.cos(angle / 2))
            marker.scale.x = float(np.linalg.norm(end - start))
            marker.scale.y = 0.03
            marker.scale.z = WALL_HEIGHT
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.45, 0.5, 0.55, 0.6
        for robot in self.world.robots:
            marker = self.new_marker(message, Marker.CYLINDER, robot.goal, 0.005)
            marker.scale.x = marker.scale.y = 2 * ARRIVAL_DISTANCE
            marker.scale.z = 0.01
            marker.color.r, marker.color.g, marker.color.b = robot_color(robot.id)
            marker.color.a = 0.5
        self.map_publisher.publish(message)

    def new_marker(self, message, kind, position, height):
        marker = Marker()
        marker.header.frame_id = "map"
        marker.id = len(message.markers)
        marker.type = kind
        marker.pose.position.x = float(position[0])
        marker.pose.position.y = float(position[1])
        marker.pose.position.z = height
        marker.pose.orientation.w = 1.0
        message.markers.append(marker)
        return marker

    def update(self):
        now = 1e-9 * self.get_clock().now().nanoseconds
        if self.start_time is None:
            if all(state.ready and state.pose is not None for state in self.states):
                self.start_time = now + START_DELAY
                self.start_publisher.publish(Float64(data=self.start_time))
                self.get_logger().info("all the robots are ready")
            return

        t = (self.step + 1) * self.world.dt
        if now - self.start_time >= t:
            if self.step == 0:
                self.first_step_clock = time.perf_counter()
            self.step += 1
            self.record(t)
            if self.world.all_arrived or t >= self.t_max:
                self.finish()

    def record(self, t):
        """Copy the state of Gazebo in the world, check it, and save it in the log."""
        self.world.t = t
        for robot, state in zip(self.world.robots, self.states):
            forward, _ = axes_of(state.pose[2])
            robot.p = state.pose[:2]
            robot.theta = state.pose[2]
            robot.v = state.speed * forward

        n_collisions = len(self.world.collision_events)
        self.world.check_collisions()
        self.world.check_arrivals()
        for _, i, j in self.world.collision_events[n_collisions:]:
            other = "a wall" if j < 0 else f"robot {j}"
            self.get_logger().warn(f"t = {t:.1f} s: robot {i} touches {other}")

        commands = [state.command for state in self.states]
        solve_times = {i: state.solve_time for i, state in enumerate(self.states)}
        self.log.record_step(commands, solve_times)
        self.log.record_state(self.world)
        for state in self.states:
            state.solve_time = np.nan

    def finish(self):
        self.finished = True
        self.log.finish(self.world)
        results = metrics.compute(self.log)
        # below 1, the planners had more time to compute than on real robots
        elapsed = time.perf_counter() - self.first_step_clock
        results["real_time_factor"] = (self.step - 1) * self.world.dt / elapsed
        file = self.log.save(self.output, results)
        print(metrics.table_header())
        print(metrics.table_row(f"{self.log.scenario}/{self.log.planner}/s{self.log.seed}", results), flush=True)
        self.get_logger().info(f"simulation speed: {results['real_time_factor']:.2f} x real time")
        self.get_logger().info(f"log saved to {file}")


def main():
    rclpy.init()
    node = MonitorNode()
    try:
        while not node.finished:
            rclpy.spin_once(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass

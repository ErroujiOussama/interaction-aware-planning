"""Brain of one TurtleBot 3: lidar and odometry in, velocity command out.

At each scan, the robot corrects its position in the map and updates the tracks
of the other robots. At 10 Hz, it calls a planner of the 2D simulator, which gives
a velocity. At each odometry message, this velocity is converted into a command
for the wheels with the current orientation. Nothing is exchanged between the robots.

The planner has its own thread: a long computation does not delay the sensors.

The planners suppose that the robot can move in any direction, which is wrong for
two wheels. They are applied to a control point, placed CONTROL_OFFSET in front of
the center, which can move in any direction. The disc of the planners (radius
0.25 m around this point) contains the whole robot, which reaches 0.19 m from it.
"""

import json
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float64
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from multi_robot_nav import simulator  # noqa: F401
from multi_robot_nav.lidar import Tracker, compose, detect_robots, inverse, localize, scan_to_points, transform

import scenario as scenario_module
from planners import PlannerContext, make_planner
from robot import RobotSpec
from world import NeighborObs, Observation

CONTROL_OFFSET = 0.07     # [m] from the center of the robot to the control point
LIDAR_POSE = np.array([-0.032, 0.0, 0.0])   # x, y [m] and yaw [rad] of the lidar on the robot
SCHEDULE_SPEED = 0.6      # the prioritized plans use this part of v_max, to leave time for the rotations

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)   # last message kept for late nodes


def to_seconds(stamp):
    return stamp.sec + 1e-9 * stamp.nanosec


def yaw_of(quaternion):
    return 2 * np.arctan2(quaternion.z, quaternion.w)


def axes_of(theta):
    """Unit vectors in front of the robot and on its left."""
    return np.array([np.cos(theta), np.sin(theta)]), np.array([-np.sin(theta), np.cos(theta)])


def wheel_command(velocity, theta, v_max, w_max):
    """Linear and angular speeds of the robot that give this velocity to its control point."""
    forward, left = axes_of(theta)
    v = velocity @ forward
    w = velocity @ left / CONTROL_OFFSET
    scale = max(1.0, abs(v) / v_max, abs(w) / w_max)   # too fast: same direction, but slower
    return v / scale, w / scale


class RobotNode(Node):
    def __init__(self):
        super().__init__("planner")
        self.id = self.declare_parameter("robot_id", 0).value
        scenario_name = self.declare_parameter("scenario", "corridor_2").value
        planner_name = self.declare_parameter("planner", "orca").value
        planner_params = json.loads(self.declare_parameter("planner_params", "{}").value)
        seed = self.declare_parameter("seed", 0).value
        self.v_max = self.declare_parameter("v_max", 0.22).value
        self.w_max = self.declare_parameter("w_max", 2.5).value
        self.name = f"robot_{self.id}"

        scenario = scenario_module.load(scenario_name)
        robots = scenario.build_world(seed).robots
        robot = robots[self.id]
        self.map = scenario.static_map
        self.goal = robot.goal
        self.goal_tol = scenario.goal_tol
        self.dt = scenario.dt
        self.spec = RobotSpec(radius=robot.spec.radius, v_max=self.v_max)
        self.planner = self.create_planner(planner_name, planner_params, robots, scenario.t_max)

        self.map_to_odom = np.array([robot.start[0], robot.start[1], robot.theta])   # corrected by the lidar
        self.odometry = []               # recent (time, pose)
        self.scan = None                 # last scan, until it is processed
        self.wheel_speed = np.zeros(2)   # (v, w) measured by the wheels
        self.tracker = Tracker(self.v_max)
        self.velocity = None             # velocity asked by the planner, in the map
        self.lock = threading.Lock()     # the sensors and the planner use the same data
        self.start_time = None
        self.ready = False
        self.arrived = False

        self.command_publisher = self.create_publisher(Twist, "cmd_vel", 1)
        self.solve_time_publisher = self.create_publisher(Float64, "solve_time", 10)
        self.ready_publisher = self.create_publisher(Bool, "ready", LATCHED)
        self.path_publisher = self.create_publisher(Path, "plan", 1)
        self.marker_publisher = self.create_publisher(MarkerArray, "detected_robots", 1)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.create_subscription(Odometry, "odom", self.on_odometry, 50)
        self.create_subscription(LaserScan, "scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Float64, "/fleet/start", self.on_start, LATCHED)
        self.create_timer(self.dt, self.plan, callback_group=MutuallyExclusiveCallbackGroup())

    def create_planner(self, name, params, robots, t_max):
        # only the prioritized planner looks at the fleet: each robot computes the same plans

        fleet = []
        for robot in robots:
            spec = RobotSpec(radius=robot.spec.radius, v_max=SCHEDULE_SPEED * self.v_max)
            fleet.append({"id": robot.id, "start": robot.start, "goal": robot.goal, "spec": spec})
        planner = make_planner(name, params)
        planner.reset(PlannerContext(
            robot_id=self.id, spec=self.spec, start=robots[self.id].start, goal=self.goal,
            static_map=self.map, dt=self.dt, fleet=fleet, shared={}, t_max=t_max))
        return planner

    # ---------------------------------------------------------------- sensors

    def on_odometry(self, message):
        position = message.pose.pose.position
        pose = np.array([position.x, position.y, yaw_of(message.pose.pose.orientation)])
        with self.lock:
            self.odometry.append((to_seconds(message.header.stamp), pose))
            self.odometry = self.odometry[-50:]
            self.wheel_speed = np.array([message.twist.twist.linear.x, message.twist.twist.angular.z])

            # a scan is only used when the odometry of the same time is known
            if self.scan is not None and self.odometry[-1][0] >= to_seconds(self.scan.header.stamp):
                self.process_scan(self.scan)
                self.scan = None
        self.drive()

    def on_scan(self, message):
        self.scan = message


    def process_scan(self, message):
        t = to_seconds(message.header.stamp)
        _, odometry_pose = min(self.odometry, key=lambda item: abs(item[0] - t))

        ranges = np.array(message.ranges)
        angles = message.angle_min + np.arange(len(ranges)) * message.angle_increment
        points = transform(LIDAR_POSE, scan_to_points(ranges, angles, message.range_min, message.range_max))

        pose = localize(points, compose(self.map_to_odom, odometry_pose), self.map.segments)
        self.map_to_odom = compose(pose, inverse(odometry_pose))
        self.tracker.update(detect_robots(transform(pose, points), self.map), t)
        self.publish_transform(message.header.stamp)
        self.publish_detections(message.header.stamp)

        if not self.ready:
            self.ready = True
            self.ready_publisher.publish(Bool(data=True))

    # ---------------------------------------------------------------- control

    def on_start(self, message):
        self.start_time = message.data

    def observe(self, now):
        """Same observation as in the 2D simulator, for the control point of the robot."""
        t, odometry_pose = self.odometry[-1]
        v, w = self.wheel_speed
        pose = compose(self.map_to_odom, odometry_pose)
        pose = compose(pose, np.array([v * (now - t), 0.0, w * (now - t)]))   # motion since the last odometry
        forward, left = axes_of(pose[2])
        neighbors = []
        for track in self.tracker.robots():
            neighbors.append(NeighborObs(track.id, track.position_at(now), track.v, self.spec.radius))
        return Observation(
            t=now - self.start_time,
            robot_id=-1,   # the numbers of the neighbors are those of the tracks, which start at 0
            p=pose[:2] + CONTROL_OFFSET * forward,
            v=v * forward + w * CONTROL_OFFSET * left,
            theta=pose[2], goal=self.goal, spec=self.spec, neighbors=neighbors)

    def plan(self):
        """Ask the planner for a new velocity."""
        now = 1e-9 * self.get_clock().now().nanoseconds
        if self.start_time is None or now < self.start_time or self.arrived:
            return
        with self.lock:
            obs = self.observe(now)
        if np.linalg.norm(obs.p - self.goal) < self.goal_tol:
            self.arrived = True
            self.velocity = np.zeros(2)
            return
        before = time.perf_counter()
        self.velocity = self.planner.compute_control(obs)
        self.solve_time_publisher.publish(Float64(data=time.perf_counter() - before))
        self.publish_plan()

    def drive(self):
        """Send the wheel command that follows the last velocity of the planner."""
        if self.velocity is None:
            return
        theta = compose(self.map_to_odom, self.odometry[-1][1])[2]
        v, w = wheel_command(self.velocity, theta, self.v_max, self.w_max)
        command = Twist()
        command.linear.x = float(v)
        command.angular.z = float(w)
        self.command_publisher.publish(command)

    # ---------------------------------------------------------------- display

    def publish_transform(self, stamp):
        x, y, theta = self.map_to_odom
        message = TransformStamped()
        message.header.stamp = stamp
        message.header.frame_id = "map"
        message.child_frame_id = f"{self.name}/odom"
        message.transform.translation.x = float(x)
        message.transform.translation.y = float(y)
        message.transform.rotation.z = float(np.sin(theta / 2))
        message.transform.rotation.w = float(np.cos(theta / 2))
        self.tf_broadcaster.sendTransform(message)

    def publish_plan(self):
        """Plan of the MPC planners, or path of the other planners."""
        plan = getattr(self.planner, "plan", None)
        points = plan.positions if hasattr(plan, "positions") else self.planner.path_to_draw
        if points is None:
            return
        message = Path()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = "map"
        for x, y in points:
            pose = PoseStamped()
            pose.header = message.header
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            message.poses.append(pose)
        self.path_publisher.publish(message)

    def publish_detections(self, stamp):
        """A transparent cylinder on each detected robot."""
        message = MarkerArray()
        message.markers.append(Marker(action=Marker.DELETEALL))
        for track in self.tracker.robots():
            marker = Marker()
            marker.header.stamp = stamp
            marker.header.frame_id = "map"
            marker.ns = self.name
            marker.id = track.id
            marker.type = Marker.CYLINDER
            marker.pose.position.x = float(track.p[0])
            marker.pose.position.y = float(track.p[1])
            marker.pose.position.z = 0.1
            marker.pose.orientation.w = 1.0
            marker.scale.x = marker.scale.y = 2 * self.spec.radius
            marker.scale.z = 0.2
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.84, 0.37, 0.0, 0.35
            message.markers.append(marker)
        self.marker_publisher.publish(message)


def main():
    rclpy.init()
    node = RobotNode()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        if rclpy.ok():   # an error after the end of the run only means that the planner was still working
            raise

"""Fleet of TurtleBot 3 Burger in Gazebo, in one of the scenarios of the 2D simulator.

    ros2 launch multi_robot_nav multi_robot.launch.py scenario:=crossing_4 planner:=ibr_mpc
    ros2 launch multi_robot_nav multi_robot.launch.py scenario:=doorway_4 planner:=mpc_cv rviz:=true
    ros2 launch multi_robot_nav multi_robot.launch.py scenario:=corridor_2 planner:=orca gui:=false
"""

import pathlib
import subprocess
import tempfile
import time

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription, OpaqueFunction,
                            RegisterEventHandler)
from launch.event_handlers import OnProcessExit, OnShutdown
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from multi_robot_nav import simulator
from multi_robot_nav.colors import robot_color
from multi_robot_nav.gazebo_world import make_world
from multi_robot_nav.monitor_node import ARRIVAL_DISTANCE
from multi_robot_nav.rviz_config import make_rviz_config

import scenario as scenario_module

ARGUMENTS = {
    "scenario": ("corridor_2", "name of a scenario of the 2D simulator"),
    "planner": ("orca", "naive, prioritized, orca, mpc_cv, ibr_mpc or mpc_cbf"),
    "planner_params": ("{}", "parameters of the planner, for example '{\"K\": 2}'"),
    "seed": ("0", "noise on the starts"),
    "v_max": ("0.22", "[m/s] maximum speed (0.22 for the real robot)"),
    "t_max": ("240.0", "[s] timeout of the run"),
    "gui": ("true", "open the window of Gazebo"),
    "rviz": ("false", "open RViz"),
    "real_time_factor": ("1.0", "speed of the simulation, to reduce if the computer is too slow"),
    "output": (str(simulator.PROJECT / "experiments" / "gazebo" / "results" / "logs"), "folder of the logs"),
}

SHARE = pathlib.Path(get_package_share_directory("multi_robot_nav"))
SIM_TIME = {"use_sim_time": True}


def start_gazebo(scenario, goals, gui, real_time_factor):
    world_file = pathlib.Path(tempfile.gettempdir()) / f"multi_robot_nav_{scenario.name}.sdf"
    world_file.write_text(make_world(scenario.static_map, real_time_factor, goals, ARRIVAL_DISTANCE))
    options = "-r" if gui else "-r -s --headless-rendering"
    launch_file = pathlib.Path(get_package_share_directory("ros_gz_sim")) / "launch" / "gz_sim.launch.py"
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(launch_file)),
        launch_arguments={"gz_args": f"{options} {world_file}", "on_exit_shutdown": "true"}.items())

    # the simulator is a child of the launched process, and would continue to run after it
    def stop_gazebo(event, context):
        pattern = f"gz sim.*{world_file}"
        subprocess.run(["pkill", "-f", pattern])
        time.sleep(3)
        subprocess.run(["pkill", "-9", "-f", pattern])   # it sometimes hangs while it stops

    return [gazebo, RegisterEventHandler(OnShutdown(on_shutdown=stop_gazebo))]


def start_rviz(scenario):
    config_file = pathlib.Path(tempfile.gettempdir()) / f"multi_robot_nav_{scenario.name}.rviz"
    config_file.write_text(make_rviz_config(len(scenario.robots), scenario.static_map.bounds))
    return Node(package="rviz2", executable="rviz2", output="log", arguments=["-d", str(config_file)],
                parameters=[SIM_TIME])


def start_robot(robot, run_parameters, planner_params):
    """Model in Gazebo, bridge between Gazebo and ROS, and planner of one robot."""
    name = f"robot_{robot.id}"
    color = " ".join(f"{c:.3f}" for c in robot_color(robot.id))
    model = xacro.process_file(str(SHARE / "urdf" / "turtlebot3.urdf.xacro"),
                               mappings={"namespace": name + "/", "color": color})
    # Gazebo does not search the ROS packages: absolute path of the meshes
    description = model.toxml().replace("package://turtlebot3_description",
                                        "file://" + get_package_share_directory("turtlebot3_description"))

    state_publisher = Node(
        package="robot_state_publisher", executable="robot_state_publisher", namespace=name, output="log",
        parameters=[{"robot_description": description}, SIM_TIME])
    spawner = Node(
        package="ros_gz_sim", executable="create", output="log",
        arguments=["-world", "fleet", "-name", name, "-string", description,
                   "-x", str(robot.start[0]), "-y", str(robot.start[1]), "-z", "0.02", "-Y", str(robot.theta)])
    bridge = Node(
        package="ros_gz_bridge", executable="parameter_bridge", name=f"bridge_{robot.id}", output="log",
        arguments=[
            f"/{name}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
            f"/{name}/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
            f"/{name}/ground_truth@nav_msgs/msg/Odometry[gz.msgs.Odometry",
            f"/{name}/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
            f"/{name}/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model",
            f"/{name}/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V",
        ],
        remappings=[(f"/{name}/tf", "/tf")])
    planner = Node(
        package="multi_robot_nav", executable="robot_node", namespace=name, output="screen",
        parameters=[run_parameters, {"robot_id": robot.id, "planner_params": planner_params}, SIM_TIME],
        additional_env={"OMP_NUM_THREADS": "1"})
    return [state_publisher, spawner, bridge, planner]


def launch_fleet(context):
    values = {name: LaunchConfiguration(name).perform(context) for name in ARGUMENTS}
    scenario = scenario_module.load(values["scenario"])
    run_parameters = {"scenario": values["scenario"], "planner": values["planner"],
                      "seed": int(values["seed"]), "v_max": float(values["v_max"])}

    robots = scenario.build_world(int(values["seed"])).robots
    actions = start_gazebo(scenario, [robot.goal for robot in robots], values["gui"] == "true",
                           values["real_time_factor"])
    actions.append(Node(package="ros_gz_bridge", executable="parameter_bridge", name="bridge_clock", output="log",
                        arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"]))
    for robot in robots:
        actions += start_robot(robot, run_parameters, values["planner_params"])

    monitor = Node(
        package="multi_robot_nav", executable="monitor_node", output="screen",
        parameters=[run_parameters, {"output": values["output"], "t_max": float(values["t_max"])}, SIM_TIME])
    actions.append(monitor)
    actions.append(RegisterEventHandler(OnProcessExit(
        target_action=monitor, on_exit=[EmitEvent(event=Shutdown(reason="end of the run"))])))

    if values["rviz"] == "true":
        actions.append(start_rviz(scenario))
    return actions


def generate_launch_description():
    arguments = []
    for name, (default, description) in ARGUMENTS.items():
        arguments.append(DeclareLaunchArgument(name, default_value=default, description=description))
    return LaunchDescription(arguments + [OpaqueFunction(function=launch_fleet)])

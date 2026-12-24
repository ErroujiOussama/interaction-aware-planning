<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/banner_dark.svg">
  <img src="docs/media/banner_light.svg" alt="Interaction-aware multi-robot planning" width="100%">
</picture>

Decentralized collision avoidance for mobile robots that share a doorway, a hallway or a crossing without knowing the plans of the others. Six planners are compared in a 2D simulator, then on TurtleBot3 robots with lidar in Gazebo.

![Four TurtleBot3 cross a 0.5 m door](docs/media/doorway.gif)

*Four TurtleBot3 take turns at a 0.5 m door with `mpc_cbf`, at 4x speed. All the animations use the poses recorded in Gazebo, rendered in Blender. [Full video](docs/media/four_robots.mp4)*

![Four TurtleBot3 in a hallway, then in an intersection](docs/media/hallway_intersection.gif)

## Planners

| Name | Method |
|---|---|
| `naive` | straight to the goal (baseline) |
| `prioritized` | centralized: one plan after the other, in space and time |
| `orca` | reciprocal velocity obstacles |
| `mpc_cv` | MPC, neighbors predicted at constant velocity |
| `ibr_mpc` | MPC, iterated best response with the closest neighbors |
| `mpc_cbf` | convex MPC with control barrier functions for the safety and for the passing order in narrow passages |

## Results

Scenarios and metrics follow the [Social Mini-Games benchmark](experiments/benchmark/README.md). TurtleBot3 robots, 2D simulator, successful runs out of 10:

| Scenario | Robots | `prioritized` | `orca` | `mpc_cv` | `ibr_mpc` | `mpc_cbf` |
|---|---|---|---|---|---|---|
| Doorway (0.5 m) | 2 | 10 | 9 | 10 | 10 | **10** |
| Doorway (0.5 m) | 4 | 10 | 0 | 0 | 8 | **10** |
| Hallway (1 m) | 2 | 0 | 10 | 10 | 10 | **10** |
| Hallway (1 m) | 4 | 0 | 10 | 4 | 9 | **10** |
| Intersection | 2 | 10 | 10 | 10 | 10 | **10** |
| Intersection | 4 | 0 | 10 | 10 | 10 | **10** |

![The six planners at the door](docs/media/comparison_doorway.gif)

*The six planners in Gazebo, from the same start (one run each). `orca` stays blocked; `ibr_mpc` too, then touches a wall after the part shown.*

At a door, `mpc_cbf` keeps the robots in order with a second barrier function, without communication: see the [method, its properties and its limits](experiments/benchmark/ORDER_BARRIER.md).

In Gazebo, with lidar, `mpc_cbf` succeeded in its 12 runs without contact: 4 starts at the door with two robots, 4 with four robots, and one run of each other scenario.

## Quick start

Python 3.10 or newer, on Windows or Ubuntu:

```bash
git clone --recurse-submodules https://github.com/ErroujiOussama/interaction-aware-planning.git
cd interaction-aware-planning
pip install -r requirements.txt
cd src/simulator
python run.py --list
python run.py --scenario tb3_intersection_4 --planner mpc_cbf
```

Gazebo, with Ubuntu 24.04 (or WSL2), ROS 2 Jazzy and Gazebo Harmonic, from the root of the repository:

```bash
sudo apt install python3-pip python3-scipy python3-matplotlib python3-colcon-common-extensions \
                 ros-jazzy-ros-gz ros-jazzy-xacro ros-jazzy-robot-state-publisher ros-jazzy-rviz2 \
                 ros-jazzy-turtlebot3-description
pip install --user --break-system-packages --no-deps casadi
mkdir -p ~/multi_robot_ws/src
ln -s "$(pwd)/src/multi_robot_nav" ~/multi_robot_ws/src/
cd ~/multi_robot_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 launch multi_robot_nav multi_robot.launch.py scenario:=tb3_intersection_4 planner:=mpc_cbf
```

## Repository

```
src/simulator/         2D simulator and planners
src/multi_robot_nav/   ROS 2 package: Gazebo world, lidar, one node per robot
scenarios/             scenarios, used by both simulators
experiments/           benchmark, comparison campaign, Gazebo runs
tests/                 python -m pytest tests
```

## References

- R. Chandra et al., *Deadlock-free, safe, and decentralized multi-robot navigation in social mini-games via discrete-time control barrier functions*, [arXiv:2308.10966](https://arxiv.org/abs/2308.10966)
- R. Chandra et al., *Multi-robot navigation in social mini-games: definitions, taxonomy, and algorithms*, [arXiv:2508.13459](https://arxiv.org/abs/2508.13459)
- J. van den Berg et al., *Reciprocal n-body collision avoidance*, 2011
- M. Čáp et al., *Prioritized planning algorithms for trajectory coordination of multiple mobile robots*, 2015
- R. Spica et al., *A real-time game theoretic planner for autonomous two-player drone racing*, 2018
- [PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics), used for A* and the space-time search

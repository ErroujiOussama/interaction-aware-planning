# Multi-robot planning

Several mobile robots share a corridor, a crossing or a doorway. Each one has its own goal and does not know the plans of the others. This repository compares five ways to avoid collisions, first in a 2D simulator, then on a fleet of TurtleBot 2 with lidar in Gazebo.

Research project.

![Four robots in a crossing](docs/crossing_4.gif)

## Planners

| Name | Type | How it works |
|---|---|---|
| `naive` | baseline | goes straight to the goal |
| `prioritized` | centralized | plans the robots one by one on a grid, in space and time; each plan avoids the previous ones |
| `orca` | decentralized | each neighbor and wall removes a half-plane of velocities; takes the closest safe velocity to the desired one |
| `mpc_cv` | decentralized | MPC over 2 s, with neighbors predicted at constant velocity |
| `ibr_mpc` | decentralized | same MPC, but the closest neighbors are also expected to plan (iterated best response, no communication) |
| `mpc_cbf` | decentralized | convex MPC with hard safety constraints (control barrier functions); where two robots cannot pass, the closest goes first |

The ROS 2 package runs the same planner classes as the 2D simulator.

```
simulator/   2D simulator, planners, scenarios, tests (Python)
ros2/        ROS 2 package multi_robot_nav and scripts to run it
```

## 2D simulator

Python 3.10 or newer.

```bash
git clone --recurse-submodules --shallow-submodules https://github.com/ErroujiOussama/multi-robot-planning.git
cd multi-robot-planning/simulator
pip install -r requirements.txt

cd src
python run.py --list
python run.py --scenario crossing_4 --planner ibr_mpc
python run.py --scenario doorway_4 --planner ibr_mpc --param H=10
python run.py --scenario circle_swap_8 --planner orca --save swap.gif --no-show
python compare.py --planners orca mpc_cv --seeds 0 1 2
```

If you cloned without `--recurse-submodules`, run `git submodule update --init`. The submodule is [PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics), used for A*, the space-time search and the unicycle controller.

Scenarios are YAML files in `simulator/scenarios`: `corridor_2`, `crossing_4`, `doorway_4`, and `circle_swap_4`, `_8` and `_16`. The number is the number of robots. The format is described at the top of `src/scenario.py`.

To add a planner, copy `src/planners/template.py` and register the class in `src/planners/__init__.py`.

## ROS 2 and Gazebo

Ubuntu 24.04 (or WSL2), ROS 2 Jazzy, Gazebo Harmonic.

```bash
sudo apt install ros-jazzy-ros-gz ros-jazzy-xacro ros-jazzy-robot-state-publisher ros-jazzy-rviz2 \
                 ros-jazzy-easynav-playground-kobuki-description python3-pip
pip install --user --break-system-packages --no-deps casadi

# from the root of this repository
mkdir -p ~/multi_robot_ws/src
ln -s "$(pwd)/ros2/multi_robot_nav" ~/multi_robot_ws/src/multi_robot_nav
cd ~/multi_robot_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash

ros2 launch multi_robot_nav multi_robot.launch.py scenario:=crossing_4 planner:=ibr_mpc rviz:=true
ros2 launch multi_robot_nav multi_robot.launch.py --show-args
```

Keep `--symlink-install`: the package finds the simulator from its own location. Otherwise set `SIMULATOR_2D` to the path of `simulator/src`.

`ros2/run_all.sh` runs every planner in five scenarios without a window, and `ros2/summary.py` prints the results. Run one simulation at a time, because two would share the same topics.

Each robot knows the map, its start and its goal. It only uses its own odometry and lidar:

1. `lidar.py` corrects the odometry by aligning the scan with the walls.
2. Points that are not on a wall are grouped into robots and tracked to estimate their velocity.
3. `robot_node.py` calls the planner at 10 Hz in a separate thread.
4. The velocity is applied to a point 7 cm in front of the robot center, since a TurtleBot cannot move sideways.

`monitor_node.py` starts the run and checks collisions with the exact poses from Gazebo. The robots do not receive these poses.

## Results

2D simulator, 10 seeds per case. A run succeeds if every robot arrives without collision. Time is when the last robot arrives.

| Scenario | `prioritized` | `orca` | `mpc_cv` | `ibr_mpc` | `mpc_cbf` |
|---|---|---|---|---|---|
| `corridor_2` | 100 %, 22.6 s | 100 %, 12.6 s | 100 %, 12.2 s | 100 %, 12.2 s | 100 %, 12.4 s |
| `crossing_4` | 100 %, 14.7 s | 100 %, 17.9 s | 100 %, 14.0 s | 100 %, 12.2 s | 100 %, 14.2 s |
| `doorway_4` | 100 %, 14.9 s | 60 %, 30.1 s | 20 %, 34.5 s | 20 %, 34.3 s | 100 %, 12.5 s |
| `circle_swap_4` | 100 %, 11.0 s | 100 %, 10.4 s | 100 %, 8.6 s | 100 %, 8.5 s | 100 %, 8.4 s |
| `circle_swap_8` | 100 %, 13.1 s | 100 %, 12.4 s | 90 %, 11.6 s | 100 %, 11.0 s | 100 %, 9.0 s |
| `circle_swap_16` | 100 %, 16.8 s | 100 %, 16.4 s | 0 %, 15.7 s | 20 %, 14.8 s | 100 %, 12.5 s |

`mpc_cbf` takes about 5 ms per step. `ibr_mpc` is still faster in the crossing.

In Gazebo, with five scenarios and one seed, `mpc_cbf` succeeded in 5 runs out of 5, and the four other planners (without `naive`) in 17 out of 20. `orca` got stuck in `doorway_4` and `circle_swap_4`, and `ibr_mpc` touched a wall in `doorway_4`.

Known limits:

- `mpc_cv` and `ibr_mpc` often block in the doorway, because their target on the path can be behind the wall. `mpc_cbf` only aims at visible points. With the same change, both succeed in 10 runs out of 10; the table shows them without it.
- The collision constraint of `mpc_cv` and `ibr_mpc` is soft, and they collide with 16 robots.
- `mpc_cbf` only keeps its safety distance if the other robots follow the same rule.
- `ibr_mpc` needs 56 to 235 ms per step on average, for a control period of 100 ms.
- The planners assume robots that can move in any direction. The 2D simulator has a unicycle mode, but it is not reliable.

## Tests

```bash
cd simulator && python -m pytest tests
cd ros2/multi_robot_nav && python3 -m pytest test    # with ROS 2 sourced
```

## References

- R. Chandra et al., *Deadlock-free, safe, and decentralized multi-robot navigation in social mini-games via discrete-time control barrier functions*, 2025, [arXiv:2308.10966](https://arxiv.org/abs/2308.10966) (basis of `mpc_cbf`; the differences are listed in `mpc_cbf.py`)
- J. van den Berg et al., *Reciprocal n-body collision avoidance*, 2011 (ORCA)
- M. Čáp et al., *Prioritized planning algorithms for trajectory coordination of multiple mobile robots*, 2015
- C. Schöller et al., *What the constant velocity model can teach us about pedestrian motion prediction*, 2020
- R. Spica et al., *A real-time game theoretic planner for autonomous two-player drone racing*, 2018 (iterated best response)

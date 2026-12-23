# Multi-robot planning

Several mobile robots share a corridor, a crossing or a doorway. Each one has its own goal and does not know the plans of the others. This repository compares six planners, first in a 2D simulator, then on a fleet of TurtleBot 3 Burger with lidar in Gazebo.

Research project.

![Four robots in a crossing](docs/media/crossing_4.gif)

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
src/simulator/         2D simulator and planners (Python)
src/multi_robot_nav/   ROS 2 package: Gazebo world, lidar, one node per robot
scenarios/             scenarios, used by both simulators (YAML)
tests/                 tests of the 2D simulator and the planners
experiments/campaign/  2D comparison: runs, tables and figures
experiments/benchmark/ Social Mini-Games benchmark: scenarios of published papers
experiments/gazebo/    Gazebo runs and their summary
third_party/           PythonRobotics (git submodule)
docs/                  documentation
```

## 2D simulator

Works on Windows and Ubuntu. You need Git and Python 3.10 or newer.

### Install on Windows

Install [Git](https://git-scm.com/download/win) and [Python](https://www.python.org/downloads/windows/), then in PowerShell:

```powershell
git clone --recurse-submodules https://github.com/ErroujiOussama/interaction-aware-planning.git
cd interaction-aware-planning
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process Bypass` and try again.

### Install on Ubuntu

```bash
sudo apt update
sudo apt install git python3-venv python3-tk
git clone --recurse-submodules https://github.com/ErroujiOussama/interaction-aware-planning.git
cd interaction-aware-planning
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run

The commands are the same on both systems. Run them from `src/simulator`, with the virtual environment active:

```bash
cd src/simulator
python run.py --list
python run.py --scenario crossing_4 --planner orca
```

The first command lists the scenarios and planners. The second computes a run, prints its metrics and opens the animation.

More examples:

```bash
python run.py --scenario doorway_4 --planner ibr_mpc --param H=10
python run.py --scenario circle_swap_8 --planner orca --save swap.gif --no-show
python compare.py --planners orca mpc_cv --seeds 0 1 2
```

In a new terminal, activate the environment again before running. If `third_party/PythonRobotics` is empty, run `git submodule update --init`. It contains [PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics), used for A*, the space-time search and the unicycle controller.

### Scenarios and planners

Scenarios are YAML files in `scenarios`: `corridor_2`, `crossing_4`, `doorway_4`, and `circle_swap_4`, `_8` and `_16`. The number is the number of robots. Six more follow the Social Mini-Games benchmark (`smg_*` and `tb3_*`, see `experiments/benchmark/README.md`). The format is described at the top of `src/simulator/scenario.py`.

To add a planner, copy `src/simulator/planners/template.py` and register the class in `src/simulator/planners/__init__.py`.

## ROS 2 and Gazebo

Needs Ubuntu 24.04, ROS 2 Jazzy and Gazebo Harmonic. On Windows, install Ubuntu 24.04 in WSL2 with `wsl --install -d Ubuntu-24.04`, then run everything below in the Ubuntu terminal.

1. Install [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html) (`ros-jazzy-desktop`).

2. Install the other packages. `ros-jazzy-ros-gz` installs Gazebo.

   ```bash
   sudo apt install git python3-pip python3-scipy python3-matplotlib python3-colcon-common-extensions \
                    ros-jazzy-ros-gz ros-jazzy-xacro ros-jazzy-robot-state-publisher ros-jazzy-rviz2 \
                    ros-jazzy-turtlebot3-description
   pip install --user --break-system-packages --no-deps casadi
   ```

3. Clone and build, in a terminal where the Python environment of the 2D simulator is not active.

   ```bash
   cd ~
   git clone --recurse-submodules https://github.com/ErroujiOussama/interaction-aware-planning.git
   mkdir -p ~/multi_robot_ws/src
   ln -s ~/interaction-aware-planning/src/multi_robot_nav ~/multi_robot_ws/src/multi_robot_nav
   cd ~/multi_robot_ws
   source /opt/ros/jazzy/setup.bash
   colcon build --symlink-install
   ```

4. Run.

   ```bash
   source ~/multi_robot_ws/install/setup.bash
   ros2 launch multi_robot_nav multi_robot.launch.py scenario:=crossing_4 planner:=orca
   ```

In a new terminal, source both `setup.bash` files again. Add `rviz:=true` to open RViz, or `gui:=false` to run without the Gazebo window. `--show-args` lists all the options. If the simulation is too slow, try `real_time_factor:=0.5`.

Keep `--symlink-install`: the package finds the simulator from its own location. Otherwise set `SIMULATOR_2D` to the path of `src/simulator`.

`experiments/gazebo/run_all.sh` runs every planner in five scenarios without a window, and `experiments/gazebo/summary.py` prints the results. Run one simulation at a time, because two would share the same topics.

Each robot knows the map, its start and its goal. It only uses its own odometry and lidar:

1. `lidar.py` corrects the odometry by aligning the scan with the walls.
2. Points that are not on a wall are grouped into robots and tracked to estimate their velocity. At the height of the lidar, a Burger only shows the lidar of the others, 6 cm wide: they are detected up to about 3.6 m.
3. `robot_node.py` calls the planner at 10 Hz in a separate thread.
4. The velocity is applied to a point 7 cm in front of the robot center, since a TurtleBot cannot move sideways.

`monitor_node.py` starts the run and checks collisions with the exact poses from Gazebo. The robots do not receive these poses.

## Results

2D simulator, 10 seeds per case. A run succeeds if every robot arrives without collision. Time is when the last robot arrives.

| Scenario | `prioritized` | `orca` | `mpc_cv` | `ibr_mpc` | `mpc_cbf` |
|---|---|---|---|---|---|
| `corridor_2` | 100 %, 22.6 s | 100 %, 12.6 s | 100 %, 12.2 s | 100 %, 12.2 s | 100 %, 12.4 s |
| `crossing_4` | 100 %, 14.7 s | 100 %, 17.9 s | 100 %, 14.0 s | 100 %, 12.2 s | 100 %, 14.2 s |
| `doorway_4` | 100 %, 14.9 s | 60 %, 30.1 s | 100 %, 12.5 s | 100 %, 12.3 s | 100 %, 12.5 s |
| `circle_swap_4` | 100 %, 11.0 s | 100 %, 10.4 s | 100 %, 8.6 s | 100 %, 8.5 s | 100 %, 8.4 s |
| `circle_swap_8` | 100 %, 13.1 s | 100 %, 12.4 s | 90 %, 11.6 s | 100 %, 11.0 s | 100 %, 9.0 s |
| `circle_swap_16` | 100 %, 16.8 s | 100 %, 16.4 s | 0 %, 15.7 s | 20 %, 14.8 s | 100 %, 12.5 s |

`mpc_cbf` takes about 5 ms per step. `ibr_mpc` is still faster in the crossing.

The Gazebo runs with the TurtleBot 3 are in progress. The earlier ones, with a TurtleBot 2 and before the change of target below: with five scenarios and one seed, `mpc_cbf` succeeded in 5 runs out of 5, and the four other planners (without `naive`) in 17 out of 20. `orca` got stuck in `doorway_4` and `circle_swap_4`, and `ibr_mpc` touched a wall in `doorway_4`.

Known limits:

- `mpc_cv` and `ibr_mpc` used to block in the doorway (20 % success), because their target on the path could be behind the wall. They now only aim at visible points, like `mpc_cbf`. `--param visible_target=false` gives the old behaviour.
- `mpc_cbf` has no priority rule for robots that arrive at a door from the same side: it blocks in `tb3_doorway`.
- `prioritized` finds no plan for the second robot in `tb3_hallway`: the first one takes the middle.
- The collision constraint of `mpc_cv` and `ibr_mpc` is soft, and they collide with 16 robots.
- `mpc_cbf` only keeps its safety distance if the other robots follow the same rule.
- `ibr_mpc` needs 53 to 356 ms per step on average, for a control period of 100 ms.
- The planners assume robots that can move in any direction. The 2D simulator has a unicycle mode, but it is not reliable.

## Tests

```bash
python -m pytest tests
cd src/multi_robot_nav && python3 -m pytest test    # with ROS 2 sourced
```

## References

- R. Chandra et al., *Deadlock-free, safe, and decentralized multi-robot navigation in social mini-games via discrete-time control barrier functions*, 2025, [arXiv:2308.10966](https://arxiv.org/abs/2308.10966) (basis of `mpc_cbf`; the differences are listed in `mpc_cbf.py`)
- J. van den Berg et al., *Reciprocal n-body collision avoidance*, 2011 (ORCA)
- M. Čáp et al., *Prioritized planning algorithms for trajectory coordination of multiple mobile robots*, 2015
- C. Schöller et al., *What the constant velocity model can teach us about pedestrian motion prediction*, 2020
- R. Spica et al., *A real-time game theoretic planner for autonomous two-player drone racing*, 2018 (iterated best response)

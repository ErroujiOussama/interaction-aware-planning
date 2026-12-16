"""Record of one run (positions, velocities, controls, computation times) and its export."""

import json
import pathlib

import numpy as np


class RunLog:
    """T is the number of steps, N the number of robots.

    t             (T+1,)       time [s]
    pos, vel      (T+1, N, 2)  positions and velocities
    theta         (T+1, N)     headings
    clearance     (T+1,)       smallest distance between the edges of two robots
    u             (T, N, 2)    applied controls
    solve_time    (T, N)       computation times [s], nan once a robot has arrived
    arrival_time  (N,)         nan if the robot never arrived
    collisions    list of (t, i, j), with j = -1 for a wall
    paths         robot id -> path planned by its planner (K, 2)
    """

    def __init__(self, scenario_name, planner_name, seed, world, t_max):
        robots = world.robots
        self.scenario = scenario_name
        self.planner = planner_name
        self.seed = seed
        self.model = robots[0].spec.model
        self.dt = world.dt
        self.t_max = t_max
        self.static_map = world.map
        self.radii = np.array([robot.spec.radius for robot in robots])
        self.v_max = np.array([robot.spec.v_max for robot in robots])
        self.starts = np.array([robot.start for robot in robots])
        self.goals = np.array([robot.goal for robot in robots])

        self.t = []
        self.pos = []
        self.theta = []
        self.vel = []
        self.clearance = []
        self.u = []
        self.solve_time = []
        self.collisions = []
        self.arrival_time = []
        self.paths = {}
        self.record_state(world)

    def record_state(self, world):
        self.t.append(world.t)
        self.pos.append([robot.p for robot in world.robots])
        self.theta.append([robot.theta for robot in world.robots])
        self.vel.append([robot.v for robot in world.robots])
        self.clearance.append(world.min_clearance())

    def record_step(self, applied, solve_times):
        n = len(self.radii)
        self.u.append([applied[i] for i in range(n)])
        self.solve_time.append([solve_times.get(i, np.nan) for i in range(n)])

    def finish(self, world):
        """Convert the lists to arrays at the end of the run."""
        n = len(self.radii)
        self.t = np.array(self.t)
        self.pos = np.array(self.pos)
        self.theta = np.array(self.theta)
        self.vel = np.array(self.vel)
        self.clearance = np.array(self.clearance)
        self.u = np.array(self.u).reshape(-1, n, 2)
        self.solve_time = np.array(self.solve_time).reshape(-1, n)
        self.collisions = world.collision_events
        for robot in world.robots:
            self.arrival_time.append(robot.arrival_time if robot.arrived else np.nan)
        self.arrival_time = np.array(self.arrival_time)

    def save(self, folder, metrics, name=None):
        """Write <name>.npz (arrays) and <name>.json (metrics). Returns the path without extension."""
        folder = pathlib.Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        if name is None:
            name = f"{self.scenario}__{self.planner}__s{self.seed}"
        np.savez_compressed(
            folder / f"{name}.npz",
            t=self.t, pos=self.pos, theta=self.theta, vel=self.vel, u=self.u,
            solve_time=self.solve_time, clearance=self.clearance, radii=self.radii, v_max=self.v_max,
            starts=self.starts, goals=self.goals, arrival_time=self.arrival_time,
            collisions=np.array(self.collisions, dtype=float).reshape(-1, 3),
        )
        info = {"scenario": self.scenario, "planner": self.planner, "seed": self.seed,
                "model": self.model, "dt": self.dt, "t_max": self.t_max, "metrics": metrics}
        (folder / f"{name}.json").write_text(json.dumps(info, indent=2, default=float))
        return folder / name

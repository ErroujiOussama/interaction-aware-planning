"""Planner interface. Each robot has its own planner.

    planner = make_planner("orca", params)
    planner.reset(ctx)                   # once, before t = 0
    u = planner.compute_control(obs)     # at every step, until the robot arrives

compute_control only receives an Observation: the state of the robot and of the
neighbors in its sensing range. The map and the goal are given once, in the
PlannerContext. `fleet` and `shared` are reserved to centralized planners.

The control u is (vx, vy) for "single_integrator" and (v, omega) for "unicycle".
"""

from dataclasses import dataclass

import numpy as np

from robot import RobotSpec
from world import StaticMap


@dataclass
class PlannerContext:
    robot_id: int
    spec: RobotSpec
    start: np.ndarray
    goal: np.ndarray
    static_map: StaticMap
    dt: float
    fleet: list      # {"id", "start", "goal", "spec"} of every robot (centralized planners only)
    shared: dict     # dictionary common to all the robots (centralized planners only)
    t_max: float     # [s] timeout of the run


class Planner:
    defaults = {}   # parameters and their default values

    def __init__(self, params=None):
        self.params = dict(self.defaults)
        for key, value in (params or {}).items():
            if key not in self.defaults:
                raise TypeError(f"unknown parameter {key!r}, expected one of {sorted(self.defaults)}")
            self.params[key] = value
        self.ctx = None
        self.path_to_draw = None   # optional path (K, 2), drawn as a dotted line

    def reset(self, ctx):
        self.ctx = ctx

    def compute_control(self, obs):
        raise NotImplementedError

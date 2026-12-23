"""MPC-CV: model predictive control with constant-velocity predictions (decentralized).

At each step, the robot predicts that its neighbors keep their current velocity.
The predicted positions are moving obstacles in the MPC of mpc_core.py. The
robot applies the first velocity of its plan, then plans again at the next step.

The plan is made for a single integrator. With the unicycle model, the robot
tracks the point where its first planned velocity leads.
"""

import numpy as np

from planners.base import Planner
from planners.common import GlobalPath, track_point
from planners.mpc_core import MpcSolver, constant_velocity, straight_plan, wall_halfplanes
from robot import SINGLE_INTEGRATOR


class MpcCvPlanner(Planner):
    defaults = {
        "H": 20,               # horizon [steps]
        "margin": 0.2,         # [m] extra distance between robots
        "max_neighbors": 4,
        "neighbor_dist": 4.0,  # [m] robots farther away are ignored
        "max_walls": 4,
        "wall_dist": 2.0,      # [m] walls farther away are ignored
        "wall_margin": 0.02,   # [m] extra distance to the walls
        "Qf": 10.0,            # weights of the cost, see mpc_core.py
        "Q": 1.0,
        "R": 0.1,
        "S": 1.0,
        "rho": 1e4,
        "right": 0.5,
        "visible_target": True,   # False: the target can be behind a wall (results before 23/12/2026)
    }

    def reset(self, ctx):
        super().reset(ctx)
        self.path = GlobalPath(ctx.static_map, ctx.start, ctx.goal, ctx.spec.radius)
        self.path_to_draw = self.path.points
        self.solver = MpcSolver(self.params["H"], ctx.dt, self.params["max_neighbors"],
                                self.params["max_walls"], self.params)
        self.plan = None   # last plan of the robot

    def close_neighbors(self, obs):
        """The closest neighbors, sorted by distance."""
        neighbors = sorted(obs.neighbors, key=lambda nb: np.linalg.norm(nb.p - obs.p))
        neighbors = neighbors[:self.params["max_neighbors"]]
        return [nb for nb in neighbors if np.linalg.norm(nb.p - obs.p) < self.params["neighbor_dist"]]

    def predict(self, nb):
        return constant_velocity(nb.p, nb.v, self.params["H"], self.ctx.dt)

    def halfplanes(self, p, radius):
        return wall_halfplanes(self.ctx.static_map, p, radius + self.params["wall_margin"],
                               self.params["wall_dist"], self.params["max_walls"])

    def plan_robot(self, obs, target, neighbors, predictions, guess):
        """MPC of the robot against the predicted positions of its neighbors (dictionary id -> positions)."""
        obstacles = []
        for nb in neighbors:
            safe_dist = obs.spec.radius + nb.radius + self.params["margin"]
            obstacles.append((predictions[nb.id], safe_dist))
        halfplanes = self.halfplanes(obs.p, obs.spec.radius)
        return self.solver.solve(obs.p, obs.v, target, obs.spec.v_max, obstacles, halfplanes, guess)

    def first_guess(self, obs, target):
        """Previous plan moved by one step, or a straight line at the beginning."""
        if self.plan is None:
            return straight_plan(obs.p, target, obs.spec.v_max, self.params["H"], self.ctx.dt)
        return self.plan.shifted()

    def local_target(self, obs):
        """Point of the A* path that the robot can reach in one horizon."""
        distance = obs.spec.v_max * self.params["H"] * self.ctx.dt
        if self.params["visible_target"]:
            return self.path.visible_target(obs.p, obs.spec.radius, distance)
        return self.path.lookahead(obs.p, distance)

    def apply(self, obs, plan):
        """Control that follows the first velocity of the plan."""
        if plan is None:                       # the solver failed: continue the previous plan, or stop
            if self.plan is None:
                return np.zeros(2)
            plan = self.plan.shifted()
        self.plan = plan
        velocity = plan.velocities[0]
        if obs.spec.model == SINGLE_INTEGRATOR:
            return velocity
        return track_point(obs, obs.p + velocity, slow_down=False)

    def compute_control(self, obs):
        target = self.local_target(obs)
        neighbors = self.close_neighbors(obs)
        predictions = {nb.id: self.predict(nb) for nb in neighbors}
        plan = self.plan_robot(obs, target, neighbors, predictions, self.first_guess(obs, target))
        return self.apply(obs, plan)

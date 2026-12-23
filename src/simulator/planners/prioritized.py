"""Prioritized planning (centralized): the robots are planned one by one, longest trip first.

Each robot looks for the fastest path on a grid, in space and time, that avoids
the cells reserved by the robots planned before it. The search (SIPP) and the
reservation table (Grid) come from PythonRobotics. This file adds what is needed
for robots that are discs:

- the cells too close to a wall are reserved forever;
- a robot reserves all the cells closer than r_i + r_max + margin to its own cell;
- a robot stays at its goal after its arrival, so its goal stays reserved, and it
  only enters it after the last robot planned before it has passed there.

The robots then follow their plan in time, one cell per time step.
"""

import logging

import numpy as np

from planners.base import Planner
from planners.common import get_grid, track_point
from prlib import Grid, Position, SafeIntervalPathPlanner, quiet
from robot import SINGLE_INTEGRATOR

logger = logging.getLogger(__name__)

FREE = 0          # values of the reservation table; the robot i uses i + 1
WALL = -1
START_HOLD = 10   # [time steps] reservation of the starts of the robots not planned yet


class ReservationTable:
    """Who occupies each cell of the grid at each time step."""

    def __init__(self, static_map, r_max, margin, resolution, max_steps):
        self.r_max = r_max
        self.margin = margin
        self.resolution = resolution
        self.max_steps = max_steps
        self.walls = get_grid(static_map, r_max + margin, resolution)

        occupied = np.array(self.walls.obstacle_map)
        with quiet():
            self.grid = Grid(np.array(occupied.shape), num_obstacles=0, time_limit=max_steps)
        self.table = np.zeros((occupied.shape[0], occupied.shape[1], max_steps), dtype=int)
        self.table[occupied] = WALL
        self.grid.reservation_matrix = self.table

    def to_cell(self, p):
        x = round((p[0] - self.walls.min_x) / self.resolution)
        y = round((p[1] - self.walls.min_y) / self.resolution)
        return Position(x, y)

    def to_point(self, cell):
        x = self.walls.min_x + cell.x * self.resolution
        y = self.walls.min_y + cell.y * self.resolution
        return np.array([x, y])

    def reserve(self, cell, t_first, t_last, agent, radius):
        """Reserve the cells around `cell`, from t_first to t_last, for an agent of given radius."""
        safety = radius + self.r_max + self.margin
        k = int(safety / self.resolution)
        for dx in range(-k, k + 1):
            for dy in range(-k, k + 1):
                x, y = cell.x + dx, cell.y + dy
                close = self.resolution * np.hypot(dx, dy) < safety
                if close and self.grid.inside_grid_bounds(Position(x, y)):
                    times = self.table[x, y, t_first:t_last + 1]
                    times[times != WALL] = agent

    def release(self, agent):
        self.table[self.table == agent] = FREE

    def find_path(self, start, goal):
        """List of cells, one per time step. None if there is no path."""
        if not self.grid.inside_grid_bounds(goal):
            return None

        # the goal is closed until the last reservation made on it
        goal_times = self.table[goal.x, goal.y]
        saved = goal_times.copy()
        reserved = np.flatnonzero(goal_times)
        if len(reserved) > 0:
            goal_times[:reserved[-1] + 1] = WALL

        try:
            with quiet():
                path = SafeIntervalPathPlanner.plan(self.grid, start, goal)
            cells = [path.get_position(t) for t in range(path.goal_reached_time() + 1)]
        except Exception:   # raised by the library when no path exists
            cells = None

        goal_times[:] = saved
        return cells


class PrioritizedPlanner(Planner):
    defaults = {
        "resolution": None,  # [m] size of a cell; None: about the diameter of the largest robot
        "margin": 0.05,      # [m] extra distance between robots
        "max_steps": 400,    # duration of the reservation table [time steps]
    }

    def reset(self, ctx):
        super().reset(ctx)
        if self.params["resolution"] is None:
            diameter = 2 * max(robot["spec"].radius for robot in ctx.fleet)
            self.params["resolution"] = 1 / round(1 / diameter)   # whole number of cells per metre
        if "plans" not in ctx.shared:   # the first robot plans for all the others
            ctx.shared["plans"] = self.plan_fleet()
        self.plan = ctx.shared["plans"][ctx.robot_id]
        self.path_to_draw = self.plan

        slowest = min(robot["spec"].v_max for robot in ctx.fleet)
        self.time_step = self.params["resolution"] / slowest   # [s] to cross one cell

    def plan_fleet(self):
        """Dictionary robot id -> plan, an array with one point per time step."""
        params = self.params
        fleet = sorted(self.ctx.fleet, key=lambda robot: -np.linalg.norm(robot["goal"] - robot["start"]))
        r_max = max(robot["spec"].radius for robot in fleet)
        table = ReservationTable(self.ctx.static_map, r_max, params["margin"], params["resolution"],
                                 params["max_steps"])

        for robot in fleet:
            table.reserve(table.to_cell(robot["start"]), 0, START_HOLD, robot["id"] + 1, robot["spec"].radius)

        plans = {}
        for robot in fleet:
            agent = robot["id"] + 1
            radius = robot["spec"].radius
            start = table.to_cell(robot["start"])
            table.release(agent)

            cells = table.find_path(start, table.to_cell(robot["goal"]))
            if cells is None:
                logger.warning("prioritized: no path for robot %s, it stays at its start", robot["id"])
                cells = [start]
                plan = np.array([robot["start"]])
            else:
                plan = np.array([table.to_point(cell) for cell in cells])
                plan[-1] = robot["goal"]   # exact goal instead of the center of its cell
            plans[robot["id"]] = plan

            for t, cell in enumerate(cells):
                table.reserve(cell, t, t + 1, agent, radius)
            table.reserve(cells[-1], len(cells) - 1, params["max_steps"], agent, radius)
        return plans

    def compute_control(self, obs):
        """Go to the point planned for the next time step, and wait there if it is reached early."""
        step = int(obs.t / self.time_step) + 1
        target = self.plan[min(step, len(self.plan) - 1)]
        direction = target - obs.p
        distance = np.linalg.norm(direction)
        if distance < 0.03:
            return np.zeros(2)
        if obs.spec.model == SINGLE_INTEGRATOR:
            speed = min(obs.spec.v_max, distance / self.ctx.dt)   # never go past the point
            return speed * direction / distance
        return track_point(obs, target)

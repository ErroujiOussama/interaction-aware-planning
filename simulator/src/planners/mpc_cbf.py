"""MPC-CBF: convex MPC with control barrier functions and priorities at narrow passages (decentralized).

Based on Chandra et al., "Deadlock-free, Safe, and Decentralized Multi-Robot
Navigation in Social Mini-Games via Discrete-Time Control Barrier Functions"
(2025, arXiv:2308.10966), with two changes: the problem is a convex QP for the
single integrator, and the priorities replace the scaling of the velocities.

Safety. h = distance - (r_i + r_j + margin) must satisfy h[k+1] >= (1 - gamma) h[k].
Each robot takes half of it: its speed towards a neighbor is at most
gamma h / (2 dt). If all the robots do the same, they never get closer than
the margin. Stopping always satisfies these constraints, so there is always a solution.

Next steps of the horizon. The neighbors are predicted at constant velocity, and the
distance is linearized around the previous plan. These constraints have a slack.

Deadlocks. Where the path is too narrow for two robots, the closest robot goes
first. The others wait beside the entrance and leave the way out free.
"""

import casadi as ca
import numpy as np

from planners.base import Planner
from planners.common import GlobalPath, track_point
from planners.mpc_core import constant_velocity, wall_halfplanes
from robot import SINGLE_INTEGRATOR

N_SIDES = 8           # the speed disc is replaced by a polygon in the QP
NO_LIMIT = 1e3        # bound of the unused constraints
PATH_STEP = 0.1       # [m] sampling of the path
MOVING_SPEED = 0.05   # [m/s]
TOLERANCE = 1e-6      # [m/s] precision of the solver, much smaller than the margins


def passage(point, segments):
    """Width of the free space around a point in its narrowest direction, and direction to cross it."""
    best_width, best_axis = np.inf, None
    for angle in np.arange(8) * np.pi / 8:
        ray = np.array([np.cos(angle), np.sin(angle)])
        free = [np.inf, np.inf]   # distance to the walls, forwards and backwards
        for a, b in segments:
            wall = b - a
            det = ray[0] * wall[1] - ray[1] * wall[0]
            if abs(det) < 1e-9:
                continue
            to_wall = a - point
            distance = (to_wall[0] * wall[1] - to_wall[1] * wall[0]) / det
            s = (to_wall[0] * ray[1] - to_wall[1] * ray[0]) / det
            if 0 <= s <= 1:
                side = 0 if distance > 0 else 1
                free[side] = min(free[side], abs(distance))
        if sum(free) < best_width - 1e-9:
            best_width, best_axis = sum(free), np.array([-ray[1], ray[0]])
    return best_width, best_axis


class Gate:
    """Part of the path that is too narrow for two robots."""

    def __init__(self, points, axis):
        self.points = np.array(points)
        self.center = self.points.mean(axis=0)
        self.entrance = self.points[0]
        self.axis = axis   # direction of the robot when it enters

    def distance(self, p):
        return np.linalg.norm(self.points - p, axis=1).min()


class MpcCbfPlanner(Planner):
    defaults = {
        "H": 20,               # horizon [steps]
        "margin": 0.1,         # [m] distance between robots that is always kept
        "plan_margin": 0.1,    # [m] added to the margin after the first step
        "gamma": 0.8,          # between 0 and 1: how fast a robot may approach another one
        "max_neighbors": 8,    # neighbors in the MPC
        "neighbor_dist": 4.0,  # [m] robots farther away are ignored
        "max_walls": 4,
        "wall_dist": 2.0,      # [m] walls farther away are ignored
        "wall_margin": 0.02,   # [m] extra distance to the walls
        "Qf": 10.0,            # weights of the cost, as in mpc_core.py
        "Q": 1.0,
        "R": 0.1,
        "S": 0.5,
        "rho": 1e3,
        "right": 1.0,
        "gate_dist": 2.5,      # [m] distance where the priorities start (0: no priorities)
        "exit_dist": 0.8,      # [m] a robot that comes out is waited for until this distance
        "wait_back": 0.8,      # [m] waiting point: distance before the entrance ...
        "wait_side": 0.9,      # [m] ... and to the side
        "patience": 3.0,       # [s] a robot that does not move for this time loses its priority
    }

    def reset(self, ctx):
        super().reset(ctx)
        self.path = GlobalPath(ctx.static_map, ctx.start, ctx.goal, ctx.spec.radius)
        self.path_to_draw = self.path.points
        self.gates = self.find_gates()
        self.last_move = {}       # neighbor id -> last time it was seen moving
        self.positions = None     # last plan
        self.build_qp()

    # ------------------------------------------------------------ path

    def visible(self, p, q, radius):
        """True if the robot can go straight from p to q."""
        n = max(int(np.ceil(np.linalg.norm(q - p) / PATH_STEP)), 1)
        points = p + np.arange(1, n + 1).reshape(-1, 1) / n * (q - p)
        start = self.ctx.static_map.segments[:, 0]
        wall = self.ctx.static_map.segments[:, 1] - start
        to_point = points[:, None] - start
        s = np.clip(np.sum(to_point * wall, axis=2) / np.sum(wall ** 2, axis=1), 0, 1)
        return np.linalg.norm(to_point - s[..., None] * wall, axis=2).min() > radius

    def visible_target(self, p, radius, distance):
        """Farthest point of the path that is visible and at most one step after `distance`."""
        self.path.lookahead(p, distance)   # updates the index of the closest point
        points = self.path.points
        last = self.path.index
        while last < len(points) - 1 and np.linalg.norm(points[last] - p) < distance:
            last += 1
        for k in range(last, -1, -1):
            if self.visible(p, points[k], radius):
                return points[k]
        return points[self.path.index]

    # ------------------------------------------------------------ narrow passages

    def find_gates(self):
        points = [self.path.points[0]]
        for a, b in zip(self.path.points[:-1], self.path.points[1:]):
            n = max(int(np.ceil(np.linalg.norm(b - a) / PATH_STEP)), 1)
            points += [a + k / n * (b - a) for k in range(1, n + 1)]

        two_robots = 4 * self.ctx.spec.radius + 2 * self.params["margin"]
        passages = [passage(point, self.ctx.static_map.segments) for point in points]
        narrow = [width < two_robots for width, _ in passages] + [False]

        gates = []
        first = None
        for k, is_narrow in enumerate(narrow):
            if is_narrow and first is None:
                first = k
            elif not is_narrow and first is not None:
                way = points[min(k + 2, len(points) - 1)] - points[max(first - 3, 0)]
                axis = passages[first][1]
                gates.append(Gate(points[first:k], axis if axis @ way > 0 else -axis))
                first = None
        return gates

    def goes_first(self, nb, gate, own_distance, t):
        """True if the neighbor nb uses the gate before the robot."""
        speed = np.linalg.norm(nb.v)
        if speed > MOVING_SPEED or nb.id not in self.last_move:
            self.last_move[nb.id] = t
        if t - self.last_move[nb.id] > self.params["patience"]:
            return False

        distance = gate.distance(nb.p)
        inside = distance < 0.05
        on_my_side = gate.axis @ (nb.p - gate.center) < 0
        if nb.v @ (nb.p - gate.center) > MOVING_SPEED * speed and not inside:   # it moves away
            return on_my_side and distance < self.params["exit_dist"]
        if on_my_side and not (inside and nb.v @ gate.axis < 0):
            return False   # same direction as the robot: no conflict
        return distance < own_distance - 0.02

    def waiting_point(self, obs, neighbors):
        """Where to wait if another robot uses the next gate first, None if the way is free."""
        for gate in self.gates:
            distance = gate.distance(obs.p)
            if distance > self.params["gate_dist"] or gate.axis @ (gate.entrance - obs.p) < 0.05:
                continue   # far away, inside or already behind
            if not any([self.goes_first(nb, gate, distance, obs.t) for nb in neighbors]):
                return None
            right = np.array([gate.axis[1], -gate.axis[0]])
            for side in (self.params["wait_side"], -self.params["wait_side"], 0.0):
                point = gate.entrance - self.params["wait_back"] * gate.axis + side * right
                if self.ctx.static_map.distance(point) > obs.spec.radius + 0.05:
                    return point
            return obs.p
        return None

    # ------------------------------------------------------------ QP

    def build_qp(self):
        """Constant part of the QP. Variables: velocities (H, 2), then one slack per neighbor."""
        params, dt = self.params, self.ctx.dt
        H, N = params["H"], params["max_neighbors"]
        self.n_u = 2 * H

        # positions = p + to_positions @ velocities
        self.to_positions = np.kron(np.tril(np.full((H, H), dt)), np.eye(2))
        change = np.kron(np.eye(H) - np.eye(H, k=-1), np.eye(2))
        weights = np.full(H, params["Q"])
        weights[-1] = params["Qf"]
        self.position_weights = np.kron(np.diag(weights), np.eye(2))

        self.hessian = np.eye(self.n_u + N)
        self.hessian[:self.n_u, :self.n_u] = 2 * (
            self.to_positions.T @ self.position_weights @ self.to_positions
            + params["R"] * np.eye(self.n_u) + params["S"] * change.T @ change)

        angles = 2 * np.pi * np.arange(N_SIDES) / N_SIDES
        self.speed_rows = np.kron(np.eye(H), np.column_stack([np.cos(angles), np.sin(angles)]))

        self.n_rows = N_SIDES * H + params["max_walls"] * H + N + N * H + N
        shapes = {"h": ca.Sparsity.dense(self.n_u + N, self.n_u + N),
                  "a": ca.Sparsity.dense(self.n_rows, self.n_u + N)}
        self.qp = ca.conic("qp", "daqp", shapes, {"error_on_fail": False})

    def approach_limits(self, obs, neighbors, halfplanes):
        """Limits (direction, speed) of the next velocity: direction . u <= speed."""
        dt = self.ctx.dt
        limits = []
        for nb in neighbors:
            distance = np.linalg.norm(nb.p - obs.p)
            h = distance - (obs.spec.radius + nb.radius + self.params["margin"])
            limits.append(((nb.p - obs.p) / distance, self.params["gamma"] * max(h, 0) / (2 * dt)))
        for normal, offset in halfplanes:
            limits.append((-normal, max(normal @ obs.p - offset, 0) / dt))
        return limits

    def solve(self, obs, target, neighbors, limits, halfplanes):
        """Velocities (H, 2) of the plan, None if the solver fails."""
        params, dt, H, n_u = self.params, self.ctx.dt, self.params["H"], self.n_u
        v_max = obs.spec.v_max
        direction = (target - obs.p) / max(np.linalg.norm(target - obs.p), 1e-9)
        if self.positions is None:
            guess = constant_velocity(obs.p, v_max * direction, H, dt)[1:]
        else:
            guess = np.vstack([self.positions[1:], 2 * self.positions[-1] - self.positions[-2]])

        rows = np.zeros((self.n_rows, n_u + params["max_neighbors"]))
        bounds = np.full(self.n_rows, NO_LIMIT)
        n = N_SIDES * H
        rows[:n, :n_u] = self.speed_rows
        bounds[:n] = v_max

        for normal, offset in halfplanes:
            for k in range(H):
                rows[n, :n_u] = -normal @ self.to_positions[2 * k:2 * k + 2]
                bounds[n] = normal @ obs.p - offset
                n += 1
        for normal, speed in limits[:len(neighbors)]:
            rows[n, :2] = normal
            bounds[n] = speed
            n += 1
        for j, nb in enumerate(neighbors):
            safe_dist = obs.spec.radius + nb.radius + params["margin"] + params["plan_margin"]
            predicted = constant_velocity(nb.p, nb.v, H, dt)[1:]
            for k in range(H):
                normal = guess[k] - predicted[k]
                length = np.linalg.norm(normal)
                normal = normal / length if length > 1e-6 else np.array([-direction[1], direction[0]])
                rows[n, :n_u] = -normal @ self.to_positions[2 * k:2 * k + 2]
                rows[n, n_u + j] = -1
                bounds[n] = normal @ (obs.p - predicted[k]) - safe_dist
                n += 1
        for j in range(params["max_neighbors"]):   # slacks >= 0
            rows[n, n_u + j] = -1
            bounds[n] = 0
            n += 1

        to_target = target - obs.p
        left = np.array([-to_target[1], to_target[0]]) / (v_max * H * dt)
        gradient = np.full(n_u + params["max_neighbors"], params["rho"])
        gradient[:n_u] = self.to_positions.T @ (
            params["right"] * np.tile(left, H) - 2 * self.position_weights @ np.tile(to_target, H))
        gradient[:2] -= 2 * params["S"] * obs.v

        solution = self.qp(h=self.hessian, g=gradient, a=rows, lba=-np.inf, uba=bounds)
        velocities = np.array(solution["x"]).ravel()[:n_u]
        if not self.qp.stats()["success"] or not np.all(np.isfinite(velocities)):
            return None
        self.positions = obs.p + (self.to_positions @ velocities).reshape(H, 2)
        return velocities.reshape(H, 2)

    def compute_control(self, obs):
        params = self.params
        neighbors = sorted(obs.neighbors, key=lambda nb: np.linalg.norm(nb.p - obs.p))
        neighbors = [nb for nb in neighbors if np.linalg.norm(nb.p - obs.p) < params["neighbor_dist"]]

        target = self.waiting_point(obs, neighbors)
        if target is None:
            target = self.visible_target(obs.p, obs.spec.radius, obs.spec.v_max * params["H"] * self.ctx.dt)

        halfplanes = wall_halfplanes(self.ctx.static_map, obs.p, obs.spec.radius + params["wall_margin"],
                                     params["wall_dist"], params["max_walls"])
        limits = self.approach_limits(obs, neighbors, halfplanes)
        velocities = self.solve(obs, target, neighbors[:params["max_neighbors"]], limits, halfplanes)
        if velocities is None:
            return np.zeros(2)

        # the limits are also applied here, so that they do not depend on the precision of the solver
        u = velocities[0] * min(1.0, obs.spec.v_max / max(np.linalg.norm(velocities[0]), 1e-9))
        for normal, speed in limits:
            if normal @ u > speed + TOLERANCE:
                u = u * speed / (normal @ u)
        if obs.spec.model == SINGLE_INTEGRATOR:
            return u
        return track_point(obs, obs.p + u, slow_down=False)

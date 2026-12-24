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
first. The others wait beside the entrance and leave the way out free. The robots of
the same side keep their order with a second barrier, on the distance to the passage
(see experiments/benchmark/ORDER_BARRIER.md).
"""

import casadi as ca
import numpy as np

from planners.base import Planner
from planners.common import PATH_STEP, GlobalPath, track_point
from planners.mpc_core import constant_velocity, wall_halfplanes
from robot import SINGLE_INTEGRATOR

N_SIDES = 8           # the speed disc is replaced by a polygon in the QP
NO_LIMIT = 1e3        # bound of the unused constraints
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

    def direction(self, p):
        """Unit vector from p to the closest point of the gate."""
        to_gate = self.points[np.linalg.norm(self.points - p, axis=1).argmin()] - p
        return to_gate / max(np.linalg.norm(to_gate), 1e-9)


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
        "order": True,         # order between the robots that enter from the same side
        "order_gap": 0.5,      # [m] the next robot stays this much farther from the entrance
        "tie": 0.05,           # [m] smaller differences of distance are a tie
        "side_tie": 0.3,       # [m] same for robots of opposite sides
        "leave_speed": 0.4,    # fraction of v_max: slower robots do not count as going away
        "patience": 3.0,       # [s] a robot that does not move for this time loses its priority
    }

    def reset(self, ctx):
        super().reset(ctx)
        self.path = GlobalPath(ctx.static_map, ctx.start, ctx.goal, ctx.spec.radius)
        self.path_to_draw = self.path.points
        self.gates = self.find_gates()
        self.coming_out = {}      # (neighbor id, gate) -> True if it was seen in the gate or behind it
        self.last_move = {}       # neighbor id -> last time it was seen moving
        self.positions = None     # last plan
        self.build_qp()

    # ------------------------------------------------------------ narrow passages

    def find_gates(self):
        points = [self.path.points[0]]
        for a, b in zip(self.path.points[:-1], self.path.points[1:]):
            n = max(int(np.ceil(np.linalg.norm(b - a) / PATH_STEP)), 1)
            points += [a + k / n * (b - a) for k in range(1, n + 1)]

        two_robots = 4 * self.ctx.spec.radius + 2 * self.params["margin"]
        passages = [passage(point, self.ctx.static_map.segments) for point in points]
        self.samples = np.array(points)
        self.widths = np.array([width for width, _ in passages])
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

    def plan_margin(self, p):
        """Margin of the horizon. Two robots that pass each other must be able to respect it."""
        params = self.params
        near = np.linalg.norm(self.samples - p, axis=1) < 1.0
        two_robots = 4 * self.ctx.spec.radius + 2 * params["margin"]
        widths = self.widths[near & (self.widths >= two_robots)]
        if not params["order"] or len(widths) == 0:
            return params["plan_margin"]
        room = widths.min() - 4 * self.ctx.spec.radius - params["margin"] - 2 * params["wall_margin"] - 0.02
        return min(params["plan_margin"], max(room, 0.0))

    def is_before(self, nb, gate, p, same_side):
        """Order of two robots for a gate: the closest one first.

        Tie on the same side: order of the coordinates. Tie between the two sides: the
        direction of the robots decides, noise cannot change it. All the robots know the
        map, so they find the same order without communication and without memory."""
        difference = gate.distance(p) - gate.distance(nb.p)   # > 0: the neighbor is closer
        if abs(difference) > self.params["tie" if same_side else "side_tie"]:
            return difference > 0
        if same_side:
            return tuple(nb.p) < tuple(p)
        main = gate.axis[np.abs(gate.axis).argmax()]   # the axis of the neighbor is the opposite one
        return main < 0

    def order_limits(self, obs, neighbors):
        """Order barrier: h = d_own - d_first - order_gap >= 0 for the robots of the same side that go first.

        Returns limits (direction, speed) of the next velocity, and True if the robot is in the way."""
        limits, in_the_way = [], False
        if not self.params["order"]:
            return limits, in_the_way
        for gate in self.gates:
            distance = gate.distance(obs.p)
            if distance > self.params["gate_dist"] or gate.axis @ (gate.entrance - obs.p) < 0.05:
                continue
            for nb in neighbors:
                if gate.axis @ (nb.p - gate.entrance) > 0 or gate.distance(nb.p) > self.params["gate_dist"]:
                    continue   # not on this side
                if obs.t - self.last_move.get(nb.id, obs.t) > self.params["patience"]:
                    continue
                if -nb.v @ gate.direction(nb.p) > self.params["leave_speed"] * self.ctx.spec.v_max:
                    continue   # it goes away from the gate
                if self.is_before(nb, gate, obs.p, True):
                    h = distance - gate.distance(nb.p) - self.params["order_gap"]
                    limits.append((gate.direction(obs.p), self.params["gamma"] * max(h, 0) / (2 * self.ctx.dt)))
                    in_the_way |= h < 0 and distance < self.params["order_gap"]
            break
        return limits, in_the_way

    def goes_first(self, nb, gate, p, own_distance, t):
        """True if the neighbor nb uses the gate before the robot."""
        speed = np.linalg.norm(nb.v)
        if speed > MOVING_SPEED or nb.id not in self.last_move:
            self.last_move[nb.id] = t
        if t - self.last_move[nb.id] > self.params["patience"]:
            return False

        distance = gate.distance(nb.p)
        inside = distance < 0.05
        on_my_side = gate.axis @ (nb.p - gate.center) < 0
        moves_away = nb.v @ (nb.p - gate.center) > MOVING_SPEED * speed and not inside
        if self.params["order"]:
            moves_away &= -nb.v @ gate.direction(nb.p) > self.params["leave_speed"] * self.ctx.spec.v_max
        key = (nb.id, id(gate))
        if inside or not on_my_side:
            self.coming_out[key] = True
        elif key not in self.coming_out:
            self.coming_out[key] = bool(moves_away)
        elif distance > self.params["exit_dist"]:
            self.coming_out[key] = False
        if moves_away:
            comes_out = self.coming_out[key] or not self.params["order"]
            return on_my_side and comes_out and distance < self.params["exit_dist"]
        if on_my_side and not (inside and nb.v @ gate.axis < 0):
            return False   # same direction as the robot: no conflict
        if self.params["order"]:
            return inside or self.is_before(nb, gate, p, on_my_side)
        return distance < own_distance - 0.02

    def waiting_point(self, obs, neighbors):
        """Where to wait if another robot uses the next gate first, None if the way is free."""
        for gate in self.gates:
            distance = gate.distance(obs.p)
            if distance > self.params["gate_dist"] or gate.axis @ (gate.entrance - obs.p) < 0.05:
                continue   # far away, inside or already behind
            if not any([self.goes_first(nb, gate, obs.p, distance, obs.t) for nb in neighbors]):
                return None
            right = np.array([gate.axis[1], -gate.axis[0]])
            on_the_left, row = self.place_in_queue(obs, neighbors, gate, right)
            first_side = -self.params["wait_side"] if on_the_left else self.params["wait_side"]
            back = self.params["wait_back"] + row * self.params["order_gap"]
            for side in (first_side, -first_side, 0.0):
                point = gate.entrance - back * gate.axis + side * right
                if self.ctx.static_map.distance(point) > obs.spec.radius + 0.05:
                    return point
            return obs.p
        return None

    def place_in_queue(self, obs, neighbors, gate, right):
        """The waiting robots of one side form two lines, beside the exit: (left line?, row)."""
        if not self.params["order"]:
            return False, 0
        others = [nb.p @ right for nb in neighbors
                  if gate.axis @ (nb.p - gate.entrance) < 0 and gate.distance(nb.p) < self.params["gate_dist"]
                  and not self.coming_out.get((nb.id, id(gate)), False)]
        index = sum(other > obs.p @ right for other in others)   # number of robots more to the right
        n = len(others) + 1
        return (False, index) if index < (n + 1) // 2 else (True, n - 1 - index)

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

        self.n_rows = N_SIDES * H + params["max_walls"] * H + N + N * H + N + N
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

    def solve(self, obs, target, neighbors, limits, halfplanes, order):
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
        for normal, speed in order[:params["max_neighbors"]]:
            rows[n, :2] = normal
            bounds[n] = speed
            n += 1
        plan_margin = self.plan_margin(obs.p)
        for j, nb in enumerate(neighbors):
            safe_dist = obs.spec.radius + nb.radius + params["margin"] + plan_margin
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
        order, in_the_way = self.order_limits(obs, neighbors)
        if in_the_way and target is None:
            gate = min(self.gates, key=lambda g: g.distance(obs.p))
            target = obs.p - 0.5 * gate.axis
        if target is None:
            target = self.path.visible_target(obs.p, obs.spec.radius, obs.spec.v_max * params["H"] * self.ctx.dt)

        halfplanes = wall_halfplanes(self.ctx.static_map, obs.p, obs.spec.radius + params["wall_margin"],
                                     params["wall_dist"], params["max_walls"])
        limits = self.approach_limits(obs, neighbors, halfplanes)
        velocities = self.solve(obs, target, neighbors[:params["max_neighbors"]], limits, halfplanes, order)
        if velocities is None:
            return np.zeros(2)

        # the limits are also applied here, so that they do not depend on the precision of the solver
        u = velocities[0] * min(1.0, obs.spec.v_max / max(np.linalg.norm(velocities[0]), 1e-9))
        for normal, speed in limits + order:
            if normal @ u > speed + TOLERANCE:
                u = u * speed / (normal @ u)
        if obs.spec.model == SINGLE_INTEGRATOR:
            return u
        return track_point(obs, obs.p + u, slow_down=False)

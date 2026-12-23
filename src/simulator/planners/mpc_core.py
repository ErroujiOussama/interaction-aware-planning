"""Model predictive control of one robot among moving obstacles, used by MPC-CV and IBR-MPC.

Variables over a horizon of H steps:
    p[0..H] positions,  u[0..H-1] velocities,  s[j, k] >= 0 slack of the obstacle j at step k

    min   Qf |p[H] - c|^2 + Q sum |p[k] - c|^2            go to the target c
          + R sum |u[k]|^2 + S sum |u[k] - u[k-1]|^2      small and smooth velocities
          + rho sum s[j, k]                               collisions as a last resort
          + right sum left . (p[k] - p[0])                preference for the right side

    s.t.  p[0] = current position
          p[k+1] = p[k] + dt u[k]
          |u[k]|^2 <= v_max^2
          |p[k] - o_j[k]|^2 >= d_j^2 - s[j, k]            o_j[k]: predicted position of the obstacle j
          n_w . p[k] >= b_w                               half-plane of the wall w

`left` points to the left of the direction of the target. Its length is 1 when the
target is one horizon away, and decreases to 0 when the robot reaches the target.

The problem is written once with CasADi and solved with IPOPT. Only the values
of its parameters change from one call to the next.
"""

import casadi as ca
import numpy as np

from world import closest_point

FAR_AWAY = 1000.0   # position of the unused obstacles

IPOPT_OPTIONS = {
    "print_level": 0,
    "sb": "yes",
    "max_iter": 100,
    "tol": 1e-4,
    "acceptable_tol": 1e-2,
    "mu_init": 0.01,
    "warm_start_init_point": "yes",
}


class Plan:
    """Result of an MPC: positions (H+1, 2), velocities (H, 2), and multipliers of the constraints."""

    def __init__(self, positions, velocities, multipliers=None):
        self.positions = positions
        self.velocities = velocities
        self.multipliers = multipliers

    def shifted(self):
        """The same plan one time step later, the last velocity being repeated."""
        last_move = self.positions[-1] - self.positions[-2]
        positions = np.vstack([self.positions[1:], self.positions[-1] + last_move])
        velocities = np.vstack([self.velocities[1:], self.velocities[-1]])
        return Plan(positions, velocities, self.multipliers)


def straight_plan(p, target, v_max, horizon, dt):
    """Straight line to the target, at full speed."""
    direction = target - p
    distance = np.linalg.norm(direction)
    speed = min(v_max, distance / (horizon * dt))
    velocity = speed * direction / max(distance, 1e-9)
    return Plan(constant_velocity(p, velocity, horizon, dt), np.tile(velocity, (horizon, 1)))


def constant_velocity(p, v, horizon, dt):
    """Positions at the steps 0 to H of a robot that keeps its velocity."""
    steps = np.arange(horizon + 1).reshape(-1, 1)
    return p + steps * dt * v


def wall_halfplanes(static_map, p, radius, max_dist, max_walls):
    """Half-planes (normal, offset) that keep the robot away from the closest walls."""
    walls = []
    for a, b in static_map.segments:
        point = closest_point(p, a, b)
        distance = np.linalg.norm(p - point)
        already_used = any(np.allclose(point, other) for _, other in walls)   # corner of two segments
        if 1e-9 < distance < max_dist and not already_used:
            walls.append((distance, point))
    walls.sort(key=lambda wall: wall[0])

    halfplanes = []
    for distance, point in walls[:max_walls]:
        normal = (p - point) / distance
        offset = normal @ point + min(radius, distance)   # the current position is always allowed
        halfplanes.append((normal, offset))
    return halfplanes


class MpcSolver:
    def __init__(self, horizon, dt, n_obstacles, n_walls, weights):
        """weights: dictionary with the keys Qf, Q, R, S, rho and right."""
        self.horizon = horizon
        self.dt = dt
        self.n_obstacles = n_obstacles
        self.n_walls = n_walls

        opti = ca.Opti()
        self.opti = opti
        self.p = opti.variable(2, horizon + 1)
        self.u = opti.variable(2, horizon)
        self.s = opti.variable(n_obstacles, horizon)

        self.p_start = opti.parameter(2)
        self.u_before = opti.parameter(2)
        self.target = opti.parameter(2)
        self.left = opti.parameter(2)
        self.v_max = opti.parameter()
        self.obstacle_x = opti.parameter(n_obstacles, horizon)
        self.obstacle_y = opti.parameter(n_obstacles, horizon)
        self.safe_dist = opti.parameter(n_obstacles)
        self.wall_normal = opti.parameter(2, n_walls)
        self.wall_offset = opti.parameter(n_walls)

        opti.minimize(self.cost(weights))
        self.add_constraints()
        opti.solver("ipopt", {"print_time": False, "expand": True}, IPOPT_OPTIONS)

    def cost(self, weights):
        p, u = self.p, self.u
        cost = weights["Qf"] * ca.sumsqr(p[:, self.horizon] - self.target)
        for k in range(self.horizon):
            u_before = self.u_before if k == 0 else u[:, k - 1]
            cost += weights["R"] * ca.sumsqr(u[:, k])
            cost += weights["S"] * ca.sumsqr(u[:, k] - u_before)
            cost += weights["right"] * ca.dot(self.left, p[:, k + 1] - p[:, 0])
            if k > 0:
                cost += weights["Q"] * ca.sumsqr(p[:, k] - self.target)
        cost += weights["rho"] * ca.sum1(ca.sum2(self.s))
        return cost

    def add_constraints(self):
        opti, p, u, s = self.opti, self.p, self.u, self.s
        opti.subject_to(p[:, 0] == self.p_start)
        for k in range(self.horizon):
            opti.subject_to(p[:, k + 1] == p[:, k] + self.dt * u[:, k])
            opti.subject_to(ca.sumsqr(u[:, k]) <= self.v_max ** 2)
            for j in range(self.n_obstacles):
                dx = p[0, k + 1] - self.obstacle_x[j, k]
                dy = p[1, k + 1] - self.obstacle_y[j, k]
                opti.subject_to(dx ** 2 + dy ** 2 >= self.safe_dist[j] ** 2 - s[j, k])
                opti.subject_to(s[j, k] >= 0)
            for w in range(self.n_walls):
                opti.subject_to(ca.dot(self.wall_normal[:, w], p[:, k + 1]) >= self.wall_offset[w])

    def set_obstacles(self, obstacles):
        """obstacles: list of (predicted positions (H+1, 2), safety distance)."""
        x = np.full((self.n_obstacles, self.horizon), FAR_AWAY)
        y = np.full((self.n_obstacles, self.horizon), FAR_AWAY)
        safe_dist = np.zeros(self.n_obstacles)
        for j, (positions, distance) in enumerate(obstacles):
            x[j] = positions[1:, 0]
            y[j] = positions[1:, 1]
            safe_dist[j] = distance
        self.opti.set_value(self.obstacle_x, x)
        self.opti.set_value(self.obstacle_y, y)
        self.opti.set_value(self.safe_dist, safe_dist)

    def set_walls(self, halfplanes):
        normals = np.zeros((2, self.n_walls))
        offsets = np.full(self.n_walls, -1.0)   # unused walls: 0 >= -1, always true
        for w, (normal, offset) in enumerate(halfplanes):
            normals[:, w] = normal
            offsets[w] = offset
        self.opti.set_value(self.wall_normal, normals)
        self.opti.set_value(self.wall_offset, offsets)

    def solve(self, p, v, target, v_max, obstacles, halfplanes, guess):
        """Plan of a robot at p with velocity v. The search starts from the plan `guess`.

        Returns None if the solver fails.
        """
        direction = (target - p) / (v_max * self.horizon * self.dt)
        self.opti.set_value(self.p_start, p)
        self.opti.set_value(self.u_before, v)
        self.opti.set_value(self.target, target)
        self.opti.set_value(self.left, [-direction[1], direction[0]])
        self.opti.set_value(self.v_max, v_max)
        self.set_obstacles(obstacles)
        self.set_walls(halfplanes)

        self.opti.set_initial(self.p, guess.positions.T)
        self.opti.set_initial(self.u, guess.velocities.T)
        self.opti.set_initial(self.s, 0)
        if guess.multipliers is not None:
            self.opti.set_initial(self.opti.lam_g, guess.multipliers)
        else:
            self.opti.set_initial(self.opti.lam_g, 0)

        try:
            solution = self.opti.solve_limited()   # accepts the result at the iteration limit
        except RuntimeError:
            return None
        return Plan(solution.value(self.p).T, solution.value(self.u).T, solution.value(self.opti.lam_g))

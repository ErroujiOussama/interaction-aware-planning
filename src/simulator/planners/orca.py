"""ORCA: optimal reciprocal collision avoidance (decentralized, reactive).

Each neighbor gives a half-plane of permitted velocities, and each nearby wall
gives one more. The new velocity is the permitted velocity closest to the
preferred one (2D linear program). If no velocity satisfies all the half-planes,
a 3D linear program finds the velocity with the smallest violation of the
half-planes of the robots, while still respecting the walls.

The geometry and the linear programs follow RVO2 (van den Berg et al. 2011).
For the walls, one half-plane is built from the closest point of each segment.

A half-plane is a pair (point, direction): the permitted velocities are on the
left of the line that passes by `point` along `direction`.
"""

import numpy as np

from planners.base import Planner
from planners.common import GlobalPath, track_point
from robot import SINGLE_INTEGRATOR
from world import closest_point

EPS = 1e-6


def det(a, b):
    return a[0] * b[1] - a[1] * b[0]


def normalize(a):
    return a / max(np.linalg.norm(a), EPS)


def violation(line, v):
    """Distance from v to the half-plane: positive if v is not permitted."""
    point, direction = line
    return det(direction, point - v)


# ---------------------------------------------------------------- half-planes

def neighbor_line(p, v, radius, nb, tau, dt):
    """Half-plane given by the neighbor nb to a robot at p with velocity v."""
    rel_pos = nb.p - p
    rel_vel = v - nb.v
    dist_sq = rel_pos @ rel_pos
    r = radius + nb.radius

    if dist_sq <= r ** 2:
        # already in contact: separate within one time step
        w = rel_vel - rel_pos / dt
        unit_w = normalize(w)
        direction = np.array([unit_w[1], -unit_w[0]])
        u = (r / dt - np.linalg.norm(w)) * unit_w
        return v + 0.5 * u, direction

    # u is the smallest change of relative velocity that avoids a collision during tau
    w = rel_vel - rel_pos / tau
    w_dot_pos = w @ rel_pos
    if w_dot_pos < 0 and w_dot_pos ** 2 > r ** 2 * (w @ w):
        # the closest boundary is the disc at the tip of the velocity obstacle
        unit_w = w / np.linalg.norm(w)
        direction = np.array([unit_w[1], -unit_w[0]])
        u = (r / tau - np.linalg.norm(w)) * unit_w
    else:
        # the closest boundary is one of the two legs of the cone
        leg = np.sqrt(dist_sq - r ** 2)
        x, y = rel_pos
        if det(rel_pos, w) > 0:
            direction = np.array([x * leg - y * r, x * r + y * leg]) / dist_sq     # left leg
        else:
            direction = -np.array([x * leg + y * r, -x * r + y * leg]) / dist_sq   # right leg
        u = (rel_vel @ direction) * direction - rel_vel

    return v + 0.5 * u, direction   # each robot does half of the correction


def wall_line(p, radius, wall_point, tau, dt):
    """Half-plane that avoids a wall point during tau. The robot does all the correction."""
    distance = np.linalg.norm(p - wall_point)
    normal = normalize(p - wall_point)   # from the wall to the robot
    if distance > radius:
        point = -normal * (distance - radius) / tau
    else:
        point = normal * (radius - distance) / dt
    return point, np.array([normal[1], -normal[0]])


# ---------------------------------------------------------------- linear programs

def solve_on_line(lines, i, v_max, v_opt, maximize):
    """Best velocity on the line i, inside the speed disc and the half-planes 0 to i-1.

    Returns None if there is no such velocity.
    """
    point, direction = lines[i]
    dot = point @ direction
    discriminant = dot ** 2 + v_max ** 2 - point @ point
    if discriminant < 0:
        return None   # the line does not cross the speed disc

    # velocities of the line: point + t * direction, with t_min <= t <= t_max
    t_min = -dot - np.sqrt(discriminant)
    t_max = -dot + np.sqrt(discriminant)
    for other_point, other_direction in lines[:i]:
        denominator = det(direction, other_direction)
        numerator = det(other_direction, point - other_point)
        if abs(denominator) <= EPS:
            if numerator < 0:
                return None   # parallel lines, and this one is not permitted by the other
            continue
        t = numerator / denominator
        if denominator > 0:
            t_max = min(t_max, t)
        else:
            t_min = max(t_min, t)
        if t_min > t_max:
            return None

    if maximize:
        t = t_max if v_opt @ direction > 0 else t_min
    else:
        t = np.clip(direction @ (v_opt - point), t_min, t_max)
    return point + t * direction


def solve_2d(lines, v_max, v_opt, maximize=False):
    """Velocity closest to v_opt inside all the half-planes and the speed disc.

    With maximize=True, v_opt is a direction and the velocity goes as far as possible along it.
    Returns (number of half-planes treated before a failure, velocity).
    """
    if maximize:
        v = v_opt * v_max
    elif np.linalg.norm(v_opt) > v_max:
        v = normalize(v_opt) * v_max
    else:
        v = v_opt.copy()

    for i, line in enumerate(lines):
        if violation(line, v) > 0:
            new_v = solve_on_line(lines, i, v_max, v_opt, maximize)
            if new_v is None:
                return i, v
            v = new_v
    return len(lines), v


def solve_3d(lines, n_walls, first, v_max, v):
    """Velocity with the smallest violation of the robot half-planes, the walls being respected.

    The walls are the n_walls first lines. `first` is the line where solve_2d failed.
    """
    worst = 0.0
    for i in range(first, len(lines)):
        if violation(lines[i], v) <= worst:
            continue
        point_i, direction_i = lines[i]

        # half-planes where the violation of the line i is larger than the one of the line j
        projected = list(lines[:n_walls])
        for point_j, direction_j in lines[n_walls:i]:
            d = det(direction_i, direction_j)
            if abs(d) > EPS:
                point = point_i + det(direction_j, point_i - point_j) / d * direction_i
            elif direction_i @ direction_j > 0:
                continue   # same direction: the line j adds nothing
            else:
                point = 0.5 * (point_i + point_j)
            projected.append((point, normalize(direction_j - direction_i)))

        inwards = np.array([-direction_i[1], direction_i[0]])
        n_solved, new_v = solve_2d(projected, v_max, inwards, maximize=True)
        if n_solved == len(projected):
            v = new_v
        worst = violation(lines[i], v)
    return v


# ---------------------------------------------------------------- planner

class OrcaPlanner(Planner):
    defaults = {
        "tau": 2.0,            # [s] time horizon for the robots
        "tau_obst": 1.0,       # [s] time horizon for the walls
        "neighbor_dist": 5.0,  # [m] robots farther away are ignored
        "max_neighbors": 10,
        "wall_dist": 1.5,      # [m] walls farther away are ignored
        "lookahead": 1.0,      # [m] distance of the local target on the A* path
        "margin": 0.05,        # [m] added to the radius of the robot
    }

    def reset(self, ctx):
        super().reset(ctx)
        self.path = GlobalPath(ctx.static_map, ctx.start, ctx.goal, ctx.spec.radius)
        self.path_to_draw = self.path.points

    def preferred_velocity(self, obs):
        """Towards the A* path, slower close to the goal."""
        target = self.path.lookahead(obs.p, self.params["lookahead"])
        speed = min(obs.spec.v_max, 2.0 * np.linalg.norm(obs.goal - obs.p))
        return normalize(target - obs.p) * speed

    def wall_lines(self, obs, radius):
        lines = []
        for a, b in self.ctx.static_map.segments:
            wall_point = closest_point(obs.p, a, b)
            if np.linalg.norm(obs.p - wall_point) < self.params["wall_dist"]:
                lines.append(wall_line(obs.p, radius, wall_point, self.params["tau_obst"], self.ctx.dt))
        return lines

    def neighbor_lines(self, obs, radius):
        neighbors = sorted(obs.neighbors, key=lambda nb: np.linalg.norm(nb.p - obs.p))
        lines = []
        for nb in neighbors[:self.params["max_neighbors"]]:
            if np.linalg.norm(nb.p - obs.p) < self.params["neighbor_dist"]:
                lines.append(neighbor_line(obs.p, obs.v, radius, nb, self.params["tau"], self.ctx.dt))
        return lines

    def compute_control(self, obs):
        v_pref = self.preferred_velocity(obs)
        radius = obs.spec.radius + self.params["margin"]
        walls = self.wall_lines(obs, radius)
        lines = walls + self.neighbor_lines(obs, radius)

        n_solved, v_new = solve_2d(lines, obs.spec.v_max, v_pref)
        if n_solved < len(lines):
            v_new = solve_3d(lines, len(walls), n_solved, obs.spec.v_max, v_new)

        if obs.spec.model == SINGLE_INTEGRATOR:
            return v_new
        return track_point(obs, obs.p + v_new, slow_down=False)

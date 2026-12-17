"""Tools shared by the planners: tracking of a point and global path around the walls."""

import numpy as np

from prlib import AStarPlanner, PathFinderController, angle_mod, quiet
from robot import SINGLE_INTEGRATOR


def track_point(obs, target, slow_down=True):
    """Control that drives the robot towards a point.

    slow_down: reduce the speed close to the target, instead of always using v_max
    """
    spec = obs.spec
    direction = target - obs.p
    distance = np.linalg.norm(direction)
    if distance < 1e-9:
        return np.zeros(2)

    if spec.model == SINGLE_INTEGRATOR:
        speed = spec.v_max
        if slow_down:
            speed = min(spec.v_max, 2.0 * distance)
        return direction / distance * speed

    controller = PathFinderController(2.0, 6.0, -1.0)
    bearing = np.arctan2(direction[1], direction[0])
    _, v, w = controller.calc_control_command(direction[0], direction[1], obs.theta, bearing)
    if not slow_down:
        v = np.sign(v) * spec.v_max
    if abs(angle_mod(bearing - obs.theta)) > np.pi / 3:
        v = 0.0   # the target is far from the heading: turn on the spot first
    return np.array([np.clip(v, -spec.v_max, spec.v_max), w])


class FastAStar(AStarPlanner):
    """AStarPlanner of PythonRobotics, with a faster construction of the obstacle map."""

    def calc_obstacle_map(self, ox, oy):
        self.min_x, self.min_y = round(min(ox)), round(min(oy))
        self.max_x, self.max_y = round(max(ox)), round(max(oy))
        self.x_width = round((self.max_x - self.min_x) / self.resolution)
        self.y_width = round((self.max_y - self.min_y) / self.resolution)

        cell_x = self.min_x + np.arange(self.x_width) * self.resolution
        cell_y = self.min_y + np.arange(self.y_width) * self.resolution
        grid_x, grid_y = np.meshgrid(cell_x, cell_y, indexing="ij")
        occupied = np.zeros(grid_x.shape, dtype=bool)
        for x, y in zip(ox, oy):
            occupied |= (grid_x - x) ** 2 + (grid_y - y) ** 2 <= self.rr ** 2
        self.obstacle_map = occupied.tolist()


GRIDS = {}   # grids already built, reused by all the robots


def get_grid(static_map, inflation, resolution):
    """A* grid of a map, where the walls are thickened by `inflation`."""
    key = (static_map.segments.tobytes(), inflation, resolution)
    if key not in GRIDS:
        points = static_map.sample_points(step=resolution / 2)
        with quiet():
            GRIDS[key] = FastAStar(points[:, 0].tolist(), points[:, 1].tolist(), resolution, inflation)
    return GRIDS[key]


class GlobalPath:
    """A* path from start to goal around the walls. The robot follows a point that moves ahead of it."""

    def __init__(self, static_map, start, goal, radius, resolution=0.25, margin=0.05):
        grid = get_grid(static_map, radius + margin, resolution)
        with quiet():
            path_x, path_y = grid.planning(start[0], start[1], goal[0], goal[1])
        points = np.column_stack([path_x, path_y])[::-1]   # A* gives the path from the goal
        if len(points) < 2:
            points = np.array([start, goal], dtype=float)  # no path found: straight line
        points[0] = start
        points[-1] = goal
        self.points = points
        self.index = 0   # closest point already reached

    def lookahead(self, p, distance):
        """First point of the path, after the closest one, at least `distance` away from p."""
        window = self.points[self.index:self.index + 20]
        self.index += int(np.argmin(np.linalg.norm(window - p, axis=1)))
        for point in self.points[self.index:]:
            if np.linalg.norm(point - p) >= distance:
                return point
        return self.points[-1]

"""World: robots and walls, motion, collision checks and observations."""

from dataclasses import dataclass

import numpy as np

from robot import RobotSpec


def closest_point(p, a, b):
    """Point of the segment [a, b] closest to p."""
    ab = b - a
    s = np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12)
    s = min(max(s, 0.0), 1.0)
    return a + s * ab


class StaticMap:
    """Arena bounds and walls. Every obstacle is stored as line segments.

    bounds:   (xmin, ymin, xmax, ymax); its four edges are walls
    polygons: list of closed polygons, each one an array of corners (K, 2)
    segments: list of extra wall segments [[x1, y1], [x2, y2]]
    """

    def __init__(self, bounds, polygons=(), segments=()):
        self.bounds = tuple(float(b) for b in bounds)
        self.polygons = [np.array(polygon, dtype=float) for polygon in polygons]

        all_segments = [np.array(segment, dtype=float) for segment in segments]
        xmin, ymin, xmax, ymax = self.bounds
        arena = np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]])
        for polygon in [arena] + self.polygons:
            for k in range(len(polygon)):
                corner = polygon[k]
                next_corner = polygon[(k + 1) % len(polygon)]
                all_segments.append(np.array([corner, next_corner]))
        self.segments = np.array(all_segments)   # (M, 2, 2)

    def distance(self, p):
        """Distance from point p to the closest wall."""
        distances = [np.linalg.norm(p - closest_point(p, a, b)) for a, b in self.segments]
        return float(min(distances))

    def sample_points(self, step=0.1):
        """Points along all the walls, at most `step` metres apart."""
        points = []
        for a, b in self.segments:
            n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
            for k in range(n + 1):
                points.append(a + (k / n) * (b - a))
        return np.unique(np.round(points, 6), axis=0)


@dataclass
class NeighborObs:
    """What a robot sees of another robot."""
    id: int
    p: np.ndarray
    v: np.ndarray
    radius: float


@dataclass
class Observation:
    """Everything a planner is allowed to see at time t."""
    t: float
    robot_id: int
    p: np.ndarray
    v: np.ndarray
    theta: float
    goal: np.ndarray
    spec: RobotSpec
    neighbors: list   # NeighborObs of the robots within the sensing range


class World:
    def __init__(self, robots, static_map, dt=0.1, goal_tol=0.1, sensing_range=np.inf):
        self.robots = robots
        self.map = static_map
        self.dt = dt
        self.goal_tol = goal_tol
        self.sensing_range = sensing_range
        self.t = 0.0
        self.collision_events = []   # (t, i, j), with j = -1 for a wall
        self.in_contact = set()      # pairs (i, j) in contact at the current step
        self.check_arrivals()

    @property
    def all_arrived(self):
        return all(robot.arrived for robot in self.robots)

    def observe(self, i):
        """Observation of robot i."""
        robot = self.robots[i]
        neighbors = []
        for other in self.robots:
            if other.id != i and np.linalg.norm(other.p - robot.p) <= self.sensing_range:
                neighbors.append(NeighborObs(other.id, other.p.copy(), other.v.copy(), other.spec.radius))
        return Observation(self.t, i, robot.p.copy(), robot.v.copy(), robot.theta, robot.goal.copy(),
                           robot.spec, neighbors)

    def step(self, controls):
        """Move every robot for one time step.

        controls: dictionary robot id -> control. Robots that have arrived stay in place.
        Returns the controls really applied.
        """
        applied = {}
        for robot in self.robots:
            if robot.arrived:
                robot.v = np.zeros(2)
                applied[robot.id] = np.zeros(2)
            else:
                applied[robot.id] = robot.step(controls[robot.id], self.dt)
        self.t += self.dt
        self.check_collisions()
        self.check_arrivals()
        return applied

    def check_arrivals(self):
        for robot in self.robots:
            if not robot.arrived and np.linalg.norm(robot.p - robot.goal) <= self.goal_tol:
                robot.arrived = True
                robot.arrival_time = self.t
                robot.v = np.zeros(2)

    def check_collisions(self):
        """Robots are not stopped by a contact. One event is saved each time a pair enters in contact."""
        contacts = set()
        n = len(self.robots)
        for i in range(n):
            a = self.robots[i]
            for j in range(i + 1, n):
                b = self.robots[j]
                if np.linalg.norm(a.p - b.p) < a.spec.radius + b.spec.radius:
                    contacts.add((i, j))
            if self.map.distance(a.p) < a.spec.radius:
                contacts.add((i, -1))
        for i, j in sorted(contacts - self.in_contact):
            self.collision_events.append((self.t, i, j))
        self.in_contact = contacts

    def min_clearance(self):
        """Smallest distance between the edges of two robots (negative if they overlap)."""
        smallest = np.inf
        n = len(self.robots)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = self.robots[i], self.robots[j]
                clearance = np.linalg.norm(a.p - b.p) - a.spec.radius - b.spec.radius
                smallest = min(smallest, clearance)
        return float(smallest)

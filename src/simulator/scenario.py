"""Load scenarios/*.yaml and build the initial World.

File format:

    name: corridor_2
    dt: 0.1                 # [s]
    t_max: 30.0             # [s] timeout
    goal_tol: 0.1           # [m]
    sensing_range: .inf     # [m] neighbors farther than this are not observed
    model: single_integrator | unicycle
    robot: {radius: 0.25, v_max: 1.0, w_max: 2.0}    # defaults for every robot
    noise: {start: 0.0, goal: 0.0}                   # gaussian std [m], drawn from the run seed
    gap_width: 0.9          # [m] optional, width of the door or corridor (flow rate of benchmark.py)
    map:
      bounds: [xmin, ymin, xmax, ymax]               # outer walls; whole metres, the A* grid rounds them
      rects: [[xmin, ymin, xmax, ymax], ...]
      polygons: [[[x, y], ...], ...]
      segments: [[[x1, y1], [x2, y2]], ...]
    robots:                                          # explicit list ...
      - {start: [x, y], goal: [x, y], radius: 0.3}   # per-robot values allowed
    circle: {n: 8, radius: 4.0, center: [0, 0]}      # ... or n robots swapping across a circle
"""

import pathlib

import numpy as np
import yaml

from robot import SINGLE_INTEGRATOR, Robot, RobotSpec
from world import StaticMap, World

SCENARIO_DIR = pathlib.Path(__file__).resolve().parents[2] / "scenarios"


class Scenario:
    """Content of a scenario file. robots is a list of dictionaries {start, goal, spec}."""

    def __init__(self, name, static_map, robots, dt, t_max, goal_tol, sensing_range, noise, description,
                 gap_width=None):
        self.name = name
        self.static_map = static_map
        self.robots = robots
        self.dt = dt
        self.t_max = t_max
        self.goal_tol = goal_tol
        self.sensing_range = sensing_range
        self.noise = noise
        self.description = description
        self.gap_width = gap_width

    def build_world(self, seed=0, model=None):
        """New World for one run. The seed gives the noise on starts and goals."""
        rng = np.random.default_rng(seed)
        robots = []
        for i, entry in enumerate(self.robots):
            spec = entry["spec"]
            if model is not None:
                spec = RobotSpec(spec.radius, spec.v_max, spec.w_max, model)
            start = np.array(entry["start"], dtype=float) + rng.normal(0, self.noise.get("start", 0.0), 2)
            goal = np.array(entry["goal"], dtype=float) + rng.normal(0, self.noise.get("goal", 0.0), 2)
            robot = Robot(i, spec, start, goal)
            robot.theta = float(np.arctan2(goal[1] - start[1], goal[0] - start[0]))   # facing the goal
            robots.append(robot)
        return World(robots, self.static_map, self.dt, self.goal_tol, self.sensing_range)


def available():
    """Names of all the scenarios."""
    return sorted(path.stem for path in SCENARIO_DIR.glob("*.yaml"))


def find_file(name_or_path):
    path = pathlib.Path(name_or_path)
    if path.exists():
        return path
    path = SCENARIO_DIR / f"{name_or_path}.yaml"
    if path.exists():
        return path
    raise FileNotFoundError(f"scenario {name_or_path!r} not found. Available: {', '.join(available())}")


def load_map(config):
    polygons = []
    for xmin, ymin, xmax, ymax in config.get("rects", []):
        polygons.append([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]])
    for polygon in config.get("polygons", []):
        polygons.append(polygon)
    return StaticMap(config["bounds"], polygons, config.get("segments", []))


def circle_entries(circle):
    """n robots on a circle, each one going to the opposite point."""
    center = np.array(circle.get("center", [0.0, 0.0]), dtype=float)
    entries = []
    for k in range(circle["n"]):
        angle = 2 * np.pi * k / circle["n"]
        start = center + circle["radius"] * np.array([np.cos(angle), np.sin(angle)])
        entries.append({"start": start, "goal": 2 * center - start})
    return entries


def load(name_or_path):
    """Read a scenario file, given its name or its path."""
    path = find_file(name_or_path)
    config = yaml.safe_load(path.read_text())

    entries = config.get("robots", [])
    if "circle" in config:
        entries = entries + circle_entries(config["circle"])
    if len(entries) == 0:
        raise ValueError(f"{path.name}: needs a 'robots' list or a 'circle' block")

    defaults = config.get("robot", {})
    robots = []
    for entry in entries:
        spec = RobotSpec(model=entry.get("model", config.get("model", SINGLE_INTEGRATOR)))
        for key in ("radius", "v_max", "w_max"):
            if key in entry:
                setattr(spec, key, entry[key])
            elif key in defaults:
                setattr(spec, key, defaults[key])
        robots.append({"start": entry["start"], "goal": entry["goal"], "spec": spec})

    return Scenario(
        name=config.get("name", path.stem),
        static_map=load_map(config["map"]),
        robots=robots,
        dt=float(config.get("dt", 0.1)),
        t_max=float(config.get("t_max", 60.0)),
        goal_tol=float(config.get("goal_tol", 0.1)),
        sensing_range=float(config.get("sensing_range", np.inf)),
        noise=config.get("noise", {}),
        description=config.get("description", ""),
        gap_width=config.get("gap_width"),
    )

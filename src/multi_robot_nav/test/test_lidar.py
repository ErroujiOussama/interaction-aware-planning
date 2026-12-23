"""Tests of the lidar processing with artificial scans, without ROS nor Gazebo."""

import numpy as np

from multi_robot_nav import simulator  # noqa: F401
from multi_robot_nav.gazebo_world import make_world
from multi_robot_nav.lidar import Tracker, compose, detect_robots, inverse, localize, scan_to_points, transform

import scenario

DISC_RADIUS = 0.03   # the lidars see each other: only the lidar of a TurtleBot 3 is in the scan plane


def distance_to_segment(origin, ray, a, b):
    """Distance along the ray to the segment [a, b], infinite if it is not reached."""
    matrix = np.column_stack([ray, a - b])
    if abs(np.linalg.det(matrix)) < 1e-9:
        return np.inf
    distance, s = np.linalg.solve(matrix, a - origin)
    return distance if distance > 0 and 0 <= s <= 1 else np.inf


def distance_to_disc(origin, ray, center):
    along = (center - origin) @ ray
    across_squared = (center - origin) @ (center - origin) - along ** 2
    if along < 0 or across_squared > DISC_RADIUS ** 2:
        return np.inf
    return along - np.sqrt(DISC_RADIUS ** 2 - across_squared)


def fake_scan(pose, static_map, robots=()):
    """Points seen by a lidar, in the frame of the robot."""
    rng = np.random.default_rng(0)
    angles = np.linspace(-np.pi, np.pi, 360, endpoint=False)
    ranges = []
    for angle in angles + pose[2]:
        ray = np.array([np.cos(angle), np.sin(angle)])
        distances = [distance_to_segment(pose[:2], ray, a, b) for a, b in static_map.segments]
        distances += [distance_to_disc(pose[:2], ray, center) for center in robots]
        ranges.append(min(distances) + rng.normal(0, 0.01))
    return scan_to_points(np.array(ranges), angles, 0.16, 8.0)


def test_compose_and_inverse():
    a = np.array([1.0, -2.0, 0.7])
    assert np.allclose(compose(a, inverse(a)), 0)
    assert np.allclose(transform(a, np.array([[0.3, 0.4]]))[0], compose(a, np.array([0.3, 0.4, 0]))[:2])


def test_localize():
    poses = {"crossing_4": [-3.0, -0.2, 0.3], "circle_swap_8": [2.0, 1.0, 2.5], "doorway_4": [-2.0, 1.0, -0.5]}
    for name, pose in poses.items():
        static_map = scenario.load(name).static_map
        pose = np.array(pose)
        points = fake_scan(pose, static_map, robots=[pose[:2] + np.array([1.0, 0.1])])
        result = localize(points, pose + np.array([0.04, -0.03, 0.03]), static_map.segments)
        assert np.abs(result - pose).max() < 0.015


def test_detect_robots():
    static_map = scenario.load("circle_swap_8").static_map
    pose = np.array([0.5, -0.5, 1.0])
    robots = [np.array([2.0, 0.0]), np.array([-1.0, 2.0]), np.array([0.5, -3.5])]
    points = transform(pose, fake_scan(pose, static_map, robots))
    centers = detect_robots(points, static_map)
    assert len(centers) == 3
    for robot in robots:
        assert min(np.linalg.norm(center - robot) for center in centers) < DISC_RADIUS


def test_tracker_finds_the_velocities():
    tracker = Tracker(v_max=1.0)
    for k in range(30):
        tracker.update([np.array([0.04 * k, 1.0]), np.array([3.0, -0.03 * k])], 0.1 * k)
    velocities = sorted(track.v.tolist() for track in tracker.robots())
    assert np.allclose(velocities, [[0.0, -0.3], [0.4, 0.0]], atol=0.02)


def test_every_scenario_gives_a_world():
    for name in scenario.available():
        static_map = scenario.load(name).static_map
        assert make_world(static_map).count("<model name=") == 5 + len(static_map.polygons)

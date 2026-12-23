"""Use of the lidar: position of the robot in the map, and detection of the other robots.

A pose is an array (x, y, theta). Nothing here depends on ROS.
"""

import numpy as np

ODOMETRY_STD = 0.02      # [m] and [rad] confidence in the odometry between two scans
LIDAR_STD = 0.02         # [m]
MATCH_DISTANCES = [0.5, 0.3, 0.2, 0.2, 0.2]   # [m] points used to find the pose, at each iteration

WALL_DISTANCE = 0.12     # [m] points closer than this to a wall belong to the wall
CLUSTER_GAP = 0.25       # [m] distance that separates two robots
ROBOT_SIZE = 0.45        # [m] largest size of a robot seen by the lidar

ASSOCIATION_DISTANCE = 0.5   # [m] between a track and a detection
POSITION_GAIN = 0.5
VELOCITY_GAIN = 0.2
MIN_HITS = 3                 # detections needed to trust a track
MAX_AGE = 0.8                # [s] a track that is not seen is forgotten after this time


# ---------------------------------------------------------------- poses

def wrap(angle):
    """Same angle between -pi and pi."""
    return np.arctan2(np.sin(angle), np.cos(angle))


def compose(a, b):
    """Pose b, given in the frame of the pose a, expressed in the frame where a is given."""
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2])])


def inverse(a):
    """Pose such that compose(a, inverse(a)) is zero."""
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2]])


def transform(pose, points):
    """Points (n, 2) given in the frame of the pose, expressed in the map."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    rotation = np.array([[c, -s], [s, c]])
    return points @ rotation.T + pose[:2]


# ---------------------------------------------------------------- localization

def scan_to_points(ranges, angles, range_min, range_max):
    """Points (n, 2) of a scan, without the invalid measures."""
    valid = np.isfinite(ranges) & (ranges > range_min) & (ranges < range_max)
    ranges, angles = ranges[valid], angles[valid]
    return np.column_stack([ranges * np.cos(angles), ranges * np.sin(angles)])


def closest_walls(points, segments):
    """For each point: distance to the closest wall, and index of this wall."""
    distances = np.zeros((len(points), len(segments)))
    for k, (start, end) in enumerate(segments):
        along = end - start
        s = np.clip((points - start) @ along / (along @ along), 0, 1)
        closest = start + s.reshape(-1, 1) * along
        distances[:, k] = np.linalg.norm(points - closest, axis=1)
    return distances.min(axis=1), distances.argmin(axis=1)


def localize(points, guess, segments):
    """Pose that puts the points of the scan on the walls, starting from the pose given by the odometry.

    Least squares on the distances between the points and their closest wall
    (Gauss-Newton). The odometry is kept along the directions that the walls do
    not measure, such as the axis of a long corridor.
    """
    along = segments[:, 1] - segments[:, 0]
    normals = np.column_stack([-along[:, 1], along[:, 0]])
    normals = normals / np.linalg.norm(normals, axis=1).reshape(-1, 1)

    pose = guess.copy()
    for match_distance in MATCH_DISTANCES:
        in_map = transform(pose, points)
        distance, wall = closest_walls(in_map, segments)
        used = distance < match_distance
        if used.sum() < 20:
            return guess
        in_map, wall = in_map[used], wall[used]
        normal = normals[wall]
        error = np.sum(normal * (in_map - segments[wall, 0]), axis=1)

        # derivative of the error with respect to x, y and theta
        arm = in_map - pose[:2]
        jacobian = np.column_stack([normal, normal[:, 1] * arm[:, 0] - normal[:, 0] * arm[:, 1]])

        change = pose - guess
        change[2] = wrap(change[2])
        hessian = jacobian.T @ jacobian / LIDAR_STD ** 2 + np.eye(3) / ODOMETRY_STD ** 2
        gradient = jacobian.T @ error / LIDAR_STD ** 2 + change / ODOMETRY_STD ** 2
        pose = pose - np.linalg.solve(hessian, gradient)
    pose[2] = wrap(pose[2])
    return pose


# ---------------------------------------------------------------- detection

def split_clusters(points, gap):
    """Cut a list of points, sorted by angle, where two consecutive points are far from each other."""
    clusters = []
    for point in points:
        if len(clusters) > 0 and np.linalg.norm(point - clusters[-1][-1]) < gap:
            clusters[-1].append(point)
        else:
            clusters.append([point])
    # the first and the last points of the scan are neighbors
    if len(clusters) > 1 and np.linalg.norm(clusters[0][0] - clusters[-1][-1]) < gap:
        clusters[0] = clusters.pop() + clusters[0]
    return [np.array(cluster) for cluster in clusters]


def detect_robots(points, static_map):
    """Centers of the objects that are not walls. points: scan in the map, sorted by angle.

    The lidars are at the same height, so a TurtleBot 3 only sees the lidar of the others: 6 cm, a
    single point beyond 2 m. One point is enough here, and the tracker ignores the isolated errors.
    """
    xmin, ymin, xmax, ymax = static_map.bounds
    inside = (points[:, 0] > xmin) & (points[:, 0] < xmax) & (points[:, 1] > ymin) & (points[:, 1] < ymax)
    distance, _ = closest_walls(points, static_map.segments)
    points = points[inside & (distance > WALL_DISTANCE)]

    centers = []
    for cluster in split_clusters(points, CLUSTER_GAP):
        size = np.linalg.norm(cluster.max(axis=0) - cluster.min(axis=0))
        if size >= ROBOT_SIZE:   # two robots side by side: cut the cluster across its longest direction
            centered = cluster - cluster.mean(axis=0)
            longest_direction = np.linalg.svd(centered)[2][0]
            side = centered @ longest_direction > 0
            centers.append(cluster[side].mean(axis=0))
            centers.append(cluster[~side].mean(axis=0))
        else:
            centers.append(cluster.mean(axis=0))
    return centers


# ---------------------------------------------------------------- tracking

class Track:
    """Position and velocity of a detected robot."""

    def __init__(self, id, p, t):
        self.id = id
        self.p = p
        self.v = np.zeros(2)
        self.t = t        # time of the last detection
        self.hits = 1     # number of detections

    def position_at(self, t):
        return self.p + (t - self.t) * self.v

    def update(self, detection, t, v_max):
        predicted = self.position_at(t)
        error = detection - predicted
        self.p = predicted + POSITION_GAIN * error
        self.v = self.v + VELOCITY_GAIN / max(t - self.t, 1e-3) * error
        speed = np.linalg.norm(self.v)
        if speed > v_max:
            self.v = self.v * v_max / speed
        self.t = t
        self.hits += 1


class Tracker:
    """Follows the detected robots from one scan to the next."""

    def __init__(self, v_max):
        self.v_max = v_max
        self.tracks = []
        self.next_id = 0

    def update(self, detections, t):
        pairs = []
        for track in self.tracks:
            for k, detection in enumerate(detections):
                distance = np.linalg.norm(detection - track.position_at(t))
                if distance < ASSOCIATION_DISTANCE:
                    pairs.append((distance, track, k))
        pairs.sort(key=lambda pair: pair[0])   # the closest pairs first

        updated = set()
        used = set()
        for _, track, k in pairs:
            if track.id not in updated and k not in used:
                track.update(detections[k], t, self.v_max)
                updated.add(track.id)
                used.add(k)

        for k, detection in enumerate(detections):
            if k not in used:
                self.tracks.append(Track(self.next_id, detection, t))
                self.next_id += 1
        self.tracks = [track for track in self.tracks if t - track.t < MAX_AGE]

    def robots(self):
        """Tracks seen often enough to be trusted."""
        return [track for track in self.tracks if track.hits >= MIN_HITS]

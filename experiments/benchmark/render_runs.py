"""3D pictures of the runs recorded in Gazebo with four robots (Blender 5, meshes of turtlebot3_description).

    python render_runs.py [--test] [large] [small]    # -> video/render/<view>_<scenario>__<planner>/00000.png ...

Continues where it stopped; a second process with --reverse shares the work. make_media.py makes the video and the GIFs from these pictures.
"""

import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import yaml

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILMS, MESHES, RENDER = ROOT / "video" / "rec", ROOT / "video" / "assets" / "tb3", ROOT / "video" / "render"
LOGS = HERE / "results" / "gazebo_logs"
BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
PLANNERS = ["naive", "prioritized", "orca", "mpc_cv", "ibr_mpc", "mpc_cbf"]
SCENARIOS = ["tb3_doorway_4", "tb3_hallway_4", "tb3_intersection_4"]
COLORS = [(0, 114, 178), (213, 94, 0), (0, 158, 115), (204, 121, 167)]   # as in Gazebo (colors.py)
SPEED = 4   # times the simulated time
FPS = 30
AFTER = 3   # [s] simulated time shown after the last arrival
# view: size of the picture; camera: target, pitch [deg], distance [m]
SIZES = {"large": (1920, 1080), "small": (624, 468)}
CAMERAS = {
    "large": {"tb3_doorway_4": ((0, -0.05), 52, 6.6), "tb3_hallway_4": ((0, -0.1), 60, 8.4),
              "tb3_intersection_4": ((0, 0.1), 58, 10.4)},
    "small": {"tb3_doorway_4": ((0, -0.05), 62, 6.9), "tb3_hallway_4": ((0, -0.05), 64, 8.6),
              "tb3_intersection_4": ((0, -0.1), 64, 8.0)},
}


def arrivals(scenario, planner):
    return np.load(LOGS / f"{scenario}__{planner}__s0.npz")["arrival_time"]


def duration(scenario, view):
    """[s] simulated time shown: until the last arrival of the runs that are visible."""
    shown = [arrivals(scenario, p) for p in (PLANNERS if view == "small" else ["mpc_cbf"])]
    return max(a.max() for a in shown if not np.isnan(a).any()) + AFTER


def load_run(scenario, planner):
    """Poses of the robots and angles of their wheels on a common clock, 0 at the start of the run."""
    data = np.load(FILMS / f"gz_{scenario}__{planner}.npz")
    truths = [data[f"truth_{i}"] for i in range(len(COLORS))]
    start = data["start"][0]
    t = np.arange(0, min(truth[-1, 0] for truth in truths) - start, 0.02)
    run = {"t": t}
    for i, truth in enumerate(truths):
        clock, theta = truth[:, 0] - start, np.unwrap(truth[:, 3])
        pose = np.stack([np.interp(t, clock, v) for v in (truth[:, 1], truth[:, 2], theta)], axis=1)
        d = np.diff(pose, axis=0, prepend=pose[:1])
        forward = d[:, 0] * np.cos(pose[:, 2]) + d[:, 1] * np.sin(pose[:, 2])
        run[f"pose_{i}"] = pose
        run[f"wheels_{i}"] = np.cumsum(np.stack([forward - 0.08 * d[:, 2], forward + 0.08 * d[:, 2]], axis=1), axis=0) / 0.033
    return run


def make_job(view, scenario, planner, test):
    description = yaml.safe_load((ROOT / "scenarios" / f"{scenario}.yaml").read_text(encoding="utf-8"))
    xmin, ymin, xmax, ymax = description["map"]["bounds"]
    border = [[xmin - 0.1, ymin - 0.1, xmax + 0.1, ymin], [xmin - 0.1, ymax, xmax + 0.1, ymax + 0.1],
              [xmin - 0.1, ymin, xmin, ymax], [xmax, ymin, xmax + 0.1, ymax]]
    name = f"{view}_{scenario}__{planner}"
    poses = RENDER / f"{name}.npz"
    if not poses.exists():
        np.savez(poses, **load_run(scenario, planner))
    frames = list(range(int(duration(scenario, view) / SPEED * FPS)))
    if test:
        frames = [int(0.45 * len(frames))]
    target, pitch, distance = CAMERAS[view][scenario]
    return {"output": str(RENDER / ("test" if test else "") / name), "poses": str(poses), "frames": frames,
            "times": [k * SPEED / FPS for k in frames], "size": SIZES[view], "target": target, "pitch": pitch,
            "distance": distance, "bounds": description["map"]["bounds"], "rects": description["map"]["rects"] + border,
            "colors": [[c / 255 for c in color] for color in COLORS], "goals": [r["goal"] for r in description["robots"]]}


def main():
    test = "--test" in sys.argv
    RENDER.mkdir(exist_ok=True)
    views = [view for view in SIZES if view in sys.argv] or list(SIZES)
    jobs = [make_job(view, scenario, planner, test) for view in views for scenario in SCENARIOS
            for planner in (PLANNERS if view == "small" and not test else ["mpc_cbf"])]
    if "--reverse" in sys.argv:   # second process that starts from the other end
        jobs.reverse()
    config = RENDER / f"jobs_{'_'.join(views)}{'_reverse' * ('--reverse' in sys.argv)}.json"
    config.write_text(json.dumps({"meshes": str(MESHES), "jobs": jobs}))
    # own profile: the reset of the scene must not touch the add-ons and preferences of the user
    profile = RENDER / "blender_profile"
    profile.mkdir(exist_ok=True)
    subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(HERE / "render_blender.py"),
                    "--", str(config)], check=True, env={**os.environ, "BLENDER_USER_RESOURCES": str(profile)})


if __name__ == "__main__":
    main()

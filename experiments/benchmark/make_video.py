"""Video of the benchmark: the planners side by side in each TurtleBot3 scenario, from the saved logs.

    python make_video.py          # -> results/benchmark_results.mp4 (needs results/logs and ffmpeg)
    python make_video.py --four   # with 4 robots -> results/benchmark_results_4_robots.mp4
"""

import pathlib
import subprocess
import sys
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE.parents[1] / "src" / "simulator"))

import scenario as scenario_module  # noqa: E402
import viz  # noqa: E402

PLANNERS = ["naive", "prioritized", "orca", "mpc_cv", "ibr_mpc", "mpc_cbf"]
# scenario: title, view (xmin, xmax, ymin, ymax), duration shown [s]
PARTS = {"tb3_doorway": ("Doorway, 0.5 m wide", (-2.3, 2.3, -1.35, 1.35), 60),
         "tb3_hallway": ("Hallway, 1 m wide", (-2.3, 2.3, -0.8, 0.8), 24),
         "tb3_intersection": ("Intersection, arms of 1.6 m", (-2.3, 2.3, -2.3, 2.3), 24)}
PARTS_4 = {"tb3_doorway_4": ("Doorway, 0.5 m wide", (-2.3, 2.3, -1.6, 1.6), 60),
           "tb3_hallway_4": ("Hallway, 1 m wide", (-2.9, 2.9, -0.8, 0.8), 28),
           "tb3_intersection_4": ("Intersection, arms of 1.6 m", (-2.3, 2.3, -2.3, 2.3), 64)}
SEED = 0
SPEED = 4   # times real time
FPS = 30
GREEN = "#2a7f3f"


def load(name, planner):
    data = np.load(RESULTS / "logs" / f"{name}__{planner}__s{SEED}.npz")
    log = SimpleNamespace(**{key: data[key] for key in data.files})
    log.static_map = scenario_module.load(name).static_map
    return log


def render(name, video):
    """Send the pictures of one scenario to ffmpeg. Only the moving parts are drawn again each time."""
    title, view, duration = {**PARTS, **PARTS_4}[name]
    number = "four" if name in PARTS_4 else "two"
    table = pd.read_csv(RESULTS / "benchmark.csv")
    table = table[table.scenario == name]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=120)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.83, bottom=0.03, wspace=0.05, hspace=0.25)
    fig.text(0.02, 0.94, f"{title}: {number} TurtleBot3", fontsize=26)
    clock = fig.text(0.98, 0.94, "", fontsize=20, ha="right")
    runs, labels = [], []
    for ax, planner in zip(axes.flat, PLANNERS):
        log = load(name, planner)
        runs.append(viz.AnimatedRun(ax, log))
        ax.set_xlim(view[0], view[1])
        ax.set_ylim(view[2], view[3])
        rows = table[table.planner == planner]
        ax.set_title(f"{planner}   ({rows.success.sum()}/{len(rows)} runs succeed)", fontsize=17, pad=26)
        labels.append(ax.text(0.5, 1.03, "", transform=ax.transAxes, ha="center", fontsize=14))

    dt = 0.1
    n_frames = int(duration / SPEED * FPS)

    def update(frame):
        t = min(frame * SPEED / FPS, duration)
        clock.set_text(f"t = {t:4.1f} s   (x{SPEED}, seed {SEED})")
        for run, label in zip(runs, labels):
            log = run.log
            run.update(int(round(t / dt)))
            hit = len(log.collisions) > 0 and log.collisions[0][0] <= t
            if hit:
                label.set(text="collision", color=viz.COLLISION_COLOR)
            elif np.all(log.arrival_time <= t):
                label.set(text=f"arrived in {log.arrival_time.max():.1f} s", color=GREEN)
            elif frame >= n_frames and np.isnan(log.arrival_time).any():
                label.set(text="blocked", color=viz.COLLISION_COLOR)

    moving = [clock] + labels
    for run in runs:
        moving += run.trails + run.discs + [run.crosses]
    for artist in moving:
        artist.set_animated(True)
    fig.canvas.draw()
    background = fig.canvas.copy_from_bbox(fig.bbox)
    for frame in range(n_frames + 2 * FPS):   # the last picture stays 2 s
        update(frame)
        fig.canvas.restore_region(background)
        for artist in moving:
            fig.draw_artist(artist)
        video.stdin.write(bytes(fig.canvas.buffer_rgba()))
    plt.close(fig)


def main():
    four = "--four" in sys.argv
    output = RESULTS / ("benchmark_results_4_robots.mp4" if four else "benchmark_results.mp4")
    video = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "1920x1080",
         "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "18", str(output)], stdin=subprocess.PIPE)
    for name in (PARTS_4 if four else PARTS):
        render(name, video)
    video.stdin.close()
    if video.wait() != 0:
        sys.exit("ffmpeg failed")
    print("saved", output)


if __name__ == "__main__":
    main()

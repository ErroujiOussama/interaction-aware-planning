"""Video of the benchmark in Gazebo: the planners side by side, from the films of the overhead camera.

    python make_gazebo_video.py           # -> results/benchmark_gazebo.mp4 (needs ffmpeg and OpenCV)
    python make_gazebo_video.py --four    # with 4 robots -> results/benchmark_gazebo_4_robots.mp4

Films: video/rec/gz_<scenario>__<planner>.mp4/.npz (video/capture/gazebo_cam.launch.py).
Results of the runs: results/gazebo_logs.
"""

import json
import pathlib
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
FILMS = HERE.parents[1] / "video" / "rec"
PLANNERS = ["naive", "prioritized", "orca", "mpc_cv", "ibr_mpc", "mpc_cbf"]
TITLES = {"tb3_doorway": "Doorway, 0.5 m wide", "tb3_hallway": "Hallway, 1 m wide",
          "tb3_intersection": "Intersection, arms of 1.6 m"}
SPEED = 4   # times the simulated time
FPS = 30
HOLD = 2    # [s] the last picture stays
PANEL = (608, 456)
LABEL = 38   # [px] line above each picture
# rows and columns of the film (1280 x 960) that are shown
CROPS = {name: (slice(90, 870), slice(130, 1170)) for name in ("tb3_doorway", "tb3_doorway_4")}
WHOLE = (slice(None), slice(None))
RED, GREEN, INK = (193, 18, 31), (32, 120, 60), (25, 25, 25)


def font(size):
    return ImageFont.truetype("arial.ttf", size)


class Film:
    """Film of one run. at(t) is the picture at the time t after the start."""

    def __init__(self, name, planner):
        self.video = cv2.VideoCapture(str(FILMS / f"gz_{name}__{planner}.mp4"))
        data = np.load(FILMS / f"gz_{name}__{planner}.npz")
        self.times = data["frames"] - data["start"][0]
        self.crop = CROPS.get(name, WHOLE)
        self.next = 0
        self.picture = None
        log = np.load(RESULTS / "gazebo_logs" / f"{name}__{planner}__s0.npz")
        self.arrival = log["arrival_time"]
        self.collisions = log["collisions"]   # (t, i, j)
        self.planner = planner
        self.metrics = json.loads((RESULTS / "gazebo_logs" / f"{name}__{planner}__s0.json").read_text())["metrics"]

    def at(self, t):
        while self.picture is None or (self.next < len(self.times) and self.times[self.next] <= t):
            ok, frame = self.video.read()
            if not ok:
                break
            self.next += 1
            self.picture = cv2.resize(cv2.cvtColor(frame[self.crop], cv2.COLOR_BGR2RGB), PANEL, interpolation=cv2.INTER_AREA)
        return self.picture

    def state(self, t, end):
        if len(self.collisions) > 0 and self.collisions[0][0] <= t:
            return "collision", RED
        if np.all(self.arrival <= t):   # false with nan
            return f"arrived in {self.arrival.max():.1f} s", GREEN
        if end and np.isnan(self.arrival).any():
            return "blocked", RED
        return "", INK


def render(name, video):
    films = [Film(name, planner) for planner in PLANNERS]
    arrivals = [film.arrival.max() for film in films if not np.isnan(film.arrival).any()]
    duration = max(arrivals, default=60) + 4
    title = TITLES[name.removesuffix("_4")]
    number = "four" if name.endswith("_4") else "two"
    n_frames = int(duration / SPEED * FPS)
    for k in range(n_frames + HOLD * FPS):
        t = min(k * SPEED / FPS, duration)
        page = Image.new("RGB", (1920, 1080), (250, 250, 250))
        draw = ImageDraw.Draw(page)
        draw.text((24, 14), f"{title}: {number} TurtleBot3 in Gazebo", font=font(40), fill=INK)
        draw.text((1896, 22), f"t = {t:4.1f} s   (x{SPEED})", font=font(30), fill=INK, anchor="ra")
        for i, film in enumerate(films):
            x, y = 24 + (i % 3) * (PANEL[0] + 24), 80 + (i // 3) * (PANEL[1] + LABEL + 6)
            page.paste(Image.fromarray(film.at(t)), (x, y + LABEL))
            draw.text((x, y + 4), film.planner, font=font(26), fill=INK)
            text, color = film.state(t, k >= n_frames)
            draw.text((x + PANEL[0], y + 4), text, font=font(26), fill=color, anchor="ra")
        video.stdin.write(page.tobytes())


def main():
    four = "--four" in sys.argv
    names = [name + "_4" if four else name for name in TITLES]
    output = RESULTS / ("benchmark_gazebo_4_robots.mp4" if four else "benchmark_gazebo.mp4")
    video = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080",
         "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "18", str(output)], stdin=subprocess.PIPE)
    for name in names:
        render(name, video)
    video.stdin.close()
    if video.wait() != 0:
        sys.exit("ffmpeg failed")
    print("saved", output)


if __name__ == "__main__":
    main()

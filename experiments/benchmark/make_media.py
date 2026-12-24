"""Video and GIFs of the README, from the 3D pictures of render_runs.py.

    python make_media.py            # -> docs/media/*.gif and docs/media/four_robots.mp4 (needs ffmpeg)
    python make_media.py --check    # only a few pictures of the video -> video/render/check.png
"""

import subprocess
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from render_runs import FPS, HERE, LOGS, PLANNERS, RENDER, ROOT, SCENARIOS, SIZES, SPEED, duration

MEDIA = ROOT / "docs" / "media"
TITLES = {"tb3_doorway_4": "Doorway, 0.5 m wide", "tb3_hallway_4": "Hallway, 1 m wide",
          "tb3_intersection_4": "Intersection"}
W, H = SIZES["large"]
PAPER, INK, SOFT = (247, 248, 249), (28, 34, 43), (105, 114, 126)
RED, GREEN, BLUE = (190, 30, 45), (20, 125, 75), (0, 114, 178)
STILL = 7   # [0-255]
SOURCE = "Poses recorded in Gazebo, rendered in Blender"


def font(size, bold=False):
    return ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)


class Run:
    def __init__(self, view, scenario, planner):
        self.folder = RENDER / f"{view}_{scenario}__{planner}"
        log = np.load(LOGS / f"{scenario}__{planner}__s0.npz")
        self.arrival, self.collisions = log["arrival_time"], log["collisions"]   # (t, i, j)
        self.planner = planner

    def picture(self, k):
        with Image.open(self.folder / f"{k:05d}.png") as image:
            return image.convert("RGB")

    def state(self, t, end):
        """Result known at the time t. A run that never ends is called blocked on the last picture."""
        if len(self.collisions) and self.collisions[0][0] <= t:
            return "collision", RED
        if np.all(self.arrival <= t):   # false with nan
            return f"all arrived, {self.arrival.max():.1f} s", GREEN
        if end and len(self.collisions):
            return f"collision at {self.collisions[0][0]:.0f} s", RED   # after the part that is shown
        if end and np.isnan(self.arrival).any():
            return "blocked", RED
        return "", INK


def n_pictures(scenario, view):
    return int(duration(scenario, view) / SPEED * FPS)


def badge(draw, x, y, text, color, size):
    """Text on a coloured rounded rectangle, with its top right corner at (x, y)."""
    if not text:
        return
    f = font(size, True)
    width, height = draw.textlength(text, font=f) + size, int(1.55 * size)
    left = x - width
    draw.rounded_rectangle((left, y, left + width, y + height), height // 2, fill=color)
    draw.text((left + width / 2, y + height / 2 - size * 0.06), text, font=f, fill="white", anchor="mm")


def large_page(scenario, k):
    """One run of mpc_cbf on the whole picture."""
    last = n_pictures(scenario, "large") - 1
    run, t = Run("large", scenario, "mpc_cbf"), min(k, last) * SPEED / FPS
    page = run.picture(min(k, last))
    draw = ImageDraw.Draw(page, "RGBA")
    draw.rectangle((0, 0, W, 92), fill=(*PAPER, 235))
    draw.text((40, 44), TITLES[scenario], font=font(44, True), fill=INK, anchor="lm")
    x = 40 + draw.textlength(TITLES[scenario], font=font(44, True)) + 28
    draw.text((x, 47), "mpc_cbf, four TurtleBot3", font=font(34), fill=SOFT, anchor="lm")
    draw.text((W - 40, 46), f"{t:4.1f} s   x{SPEED}", font=font(34), fill=INK, anchor="rm")
    text, color = run.state(t, False)
    badge(draw, W - 290, 19, text, color, 34)
    return page


def grid_page(scenario, k):
    """The six planners from the same start."""
    last = n_pictures(scenario, "small") - 1
    end, t = k >= last, min(k, last) * SPEED / FPS
    page = Image.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(page)
    draw.text((24, 38), f"{TITLES[scenario]}: six planners, same start", font=font(36, True), fill=INK, anchor="lm")
    draw.text((W - 24, 40), f"{t:4.1f} s   x{SPEED}", font=font(30), fill=INK, anchor="rm")
    width, height = SIZES["small"]
    for i, planner in enumerate(PLANNERS):
        run = Run("small", scenario, planner)
        x, y = 12 + (i % 3) * (width + 12), 74 + (i // 3) * (height + 34)
        page.paste(run.picture(min(k, last)), (x, y + 30))
        draw.text((x + 4, y + 14), planner, font=font(25, True), fill=BLUE if planner == "mpc_cbf" else INK, anchor="lm")
        text, color = run.state(t, end)
        badge(draw, x + width, y - 3, text, color, 20)
    return page


def success_table():
    """Successful runs out of 10 in the 2D simulator (results/benchmark.csv)."""
    data = pd.read_csv(HERE / "results" / "benchmark.csv")
    return {(s, p): (int(d.success.sum()), len(d)) for (s, p), d in data.groupby(["scenario", "planner"])}


def table_page():
    results, page = success_table(), Image.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(page)
    draw.text((120, 130), "Four robots: successful runs out of 10", font=font(56, True), fill=INK, anchor="lm")
    draw.text((120, 200), "2D simulator, ten different starts per scenario", font=font(34), fill=SOFT, anchor="lm")
    for j, scenario in enumerate(SCENARIOS):
        draw.text((820 + 400 * j, 310), TITLES[scenario].split(",")[0], font=font(38, True), fill=INK, anchor="mm")
    for i, planner in enumerate(PLANNERS):
        y = 400 + 98 * i
        if planner == "mpc_cbf":
            draw.rounded_rectangle((90, y - 46, W - 90, y + 46), 18, fill=(221, 236, 246))
        draw.text((120, y), planner, font=font(40, planner == "mpc_cbf"), fill=INK, anchor="lm")
        for j, scenario in enumerate(SCENARIOS):
            good, total = results[scenario, planner]
            assert total == 10
            x = 660 + 400 * j
            draw.rounded_rectangle((x, y - 11, x + 240, y + 11), 11, fill=(222, 226, 230))
            if good:
                draw.rounded_rectangle((x, y - 11, x + 24 * good, y + 11), 11, fill=BLUE if good == total else SOFT)
            draw.text((x + 262, y - 2), str(good), font=font(38, True), fill=INK, anchor="lm")
    return page


def title_page():
    page = Image.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(page)
    draw.text((W / 2, 450), "Interaction-aware multi-robot planning", font=font(78, True), fill=INK, anchor="mm")
    draw.text((W / 2, 555), "Four TurtleBot3 robots with lidar share a doorway, a hallway and an intersection",
              font=font(38), fill=SOFT, anchor="mm")
    draw.text((W / 2, 1000), SOURCE, font=font(30), fill=SOFT, anchor="mm")
    return page


def encode(size, fps, arguments, output):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                             f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", *arguments, str(output)], stdin=subprocess.PIPE)


def close(process, output):
    process.stdin.close()
    if process.wait() != 0:
        sys.exit("ffmpeg failed")
    print(f"saved {output} ({output.stat().st_size / 1e6:.1f} MB)", flush=True)


def make_video():
    output = MEDIA / "four_robots.mp4"
    video = encode((W, H), FPS, ["-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", "21",
                                 "-movflags", "+faststart"], output)
    video.stdin.write(title_page().tobytes() * int(2.5 * FPS))
    for view, make_page, hold in (("large", large_page, 1), ("small", grid_page, 2.5)):
        for scenario in SCENARIOS:
            for k in range(n_pictures(scenario, view)):
                picture = make_page(scenario, k).tobytes()
                video.stdin.write(picture)
            video.stdin.write(picture * int(hold * FPS))
    video.stdin.write(table_page().tobytes() * 5 * FPS)
    close(video, output)


def make_gif(name, make_page, scenarios, view, width, step, colors, hold=2.5):
    """step: one picture out of step is kept."""
    output, fps = MEDIA / f"{name}.gif", FPS / step
    size = (width, round(width * H / W))
    palette = (f"split[a][b];[a]palettegen=max_colors={colors}:stats_mode=full[p];"
               "[b][p]paletteuse=dither=none:diff_mode=rectangle")
    gif = encode(size, fps, ["-filter_complex", palette], output)
    for scenario in scenarios:
        last = n_pictures(scenario, view) - 1

        def page(k):
            return np.array(make_page(scenario, k).resize(size, Image.LANCZOS))

        # what does not move, exactly the same in all the pictures: small file, no trace of the noise of the rendering
        fixed = np.median([page(int(k)) for k in np.linspace(0, last, 15)], axis=0).astype(np.uint8)
        for k in [*range(0, last, step), last]:
            picture = page(k)
            still = np.abs(picture.astype(int) - fixed).max(axis=2) <= STILL
            picture[still] = fixed[still]
            gif.stdin.write(picture.tobytes())
        gif.stdin.write(picture.tobytes() * int(hold * fps))
    close(gif, output)


def check():
    pages = [title_page(), table_page()]
    for view, make_page in (("large", large_page), ("small", grid_page)):
        for scenario in SCENARIOS:
            n = n_pictures(scenario, view)
            pages += [make_page(scenario, k) for k in (n // 3, n - 1)]
    sheet = Image.new("RGB", (4 * 960, 4 * 540), "white")
    for i, page in enumerate(pages):
        sheet.paste(page.resize((960, 540)), (i % 4 * 960, i // 4 * 540))
    sheet.save(RENDER / "check.png")


def main():
    if "--check" in sys.argv:
        return check()
    MEDIA.mkdir(parents=True, exist_ok=True)
    tasks = {"doorway": lambda: make_gif("doorway", large_page, SCENARIOS[:1], "large", 840, 2, 96),
             "passages": lambda: make_gif("hallway_intersection", large_page, SCENARIOS[1:], "large", 840, 2, 96),
             "comparison": lambda: make_gif("comparison_doorway", grid_page, SCENARIOS[:1], "small", 1100, 3, 96),
             "video": make_video}
    for name, task in tasks.items():
        if name in sys.argv or len(sys.argv) == 1:
            task()


if __name__ == "__main__":
    main()

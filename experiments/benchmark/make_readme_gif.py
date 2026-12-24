"""Animation of the README: one planner with four robots in Gazebo, in the three benchmark scenarios.

    python make_readme_gif.py [planner]    # -> docs/media/benchmark_gazebo.gif (needs the films, see make_gazebo_video.py)
"""

import pathlib
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

from make_gazebo_video import INK, SPEED, Film, font

OUTPUT = pathlib.Path(__file__).resolve().parents[2] / "docs" / "media" / "benchmark_gazebo.gif"
TITLES = {"tb3_doorway_4": "Doorway", "tb3_hallway_4": "Hallway", "tb3_intersection_4": "Intersection"}
FPS = 10
WIDTH, HEIGHT, LABEL = 400, 300, 34


def main():
    planner = sys.argv[1] if len(sys.argv) > 1 else "mpc_cbf"
    films = [Film(name, planner) for name in TITLES]
    duration = max(np.nanmax(film.arrival) for film in films) + 6
    size = (3 * WIDTH + 20, HEIGHT + LABEL)
    gif = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
         "-r", str(FPS), "-i", "-", "-filter_complex",
         "split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=none:diff_mode=rectangle", str(OUTPUT)],
        stdin=subprocess.PIPE)
    for k in range(int(duration / SPEED * FPS)):
        page = Image.new("RGB", size, (250, 250, 250))
        draw = ImageDraw.Draw(page)
        for i, (film, title) in enumerate(zip(films, TITLES.values())):
            x = i * (WIDTH + 10)
            t = k * SPEED / FPS
            page.paste(Image.fromarray(film.at(t)).resize((WIDTH, HEIGHT)), (x, LABEL))
            text, color = film.state(t, False)
            draw.text((x + 4, 5), title, font=font(20), fill=INK)
            draw.text((x + WIDTH - 4, 5), text, font=font(20), fill=color, anchor="ra")
        gif.stdin.write(page.tobytes())
    gif.stdin.close()
    if gif.wait() != 0:
        sys.exit("ffmpeg failed")
    print("saved", OUTPUT)


if __name__ == "__main__":
    main()

"""Drawing of the runs: style of the figures, trajectories and animations.

The sizes are those of a two-column article (IEEE): text in 8 pt, width of 3.5 in
for one column and 7.16 in for the whole page.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.patches import Circle, Polygon, Rectangle

COLUMN_WIDTH = 3.5   # [in]
PAGE_WIDTH = 7.16    # [in]

INK = "#222222"
GRAY = "#767676"
WALL_COLOR = "#d9d9d9"
COLLISION_COLOR = "#c1121f"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": "#e3e3e3",
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.2,
    "legend.frameon": False,
    "pdf.fonttype": 42,          # editable text in the pdf files
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def robot_colors(n):
    return plt.cm.viridis(np.linspace(0.0, 0.85, n))


def draw_map(ax, static_map):
    """Walls of the map, without axes."""
    xmin, ymin, xmax, ymax = static_map.bounds
    for polygon in static_map.polygons:
        ax.add_patch(Polygon(polygon, facecolor=WALL_COLOR, edgecolor="none"))
    ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fill=False, edgecolor=GRAY, linewidth=0.6))
    ax.set_xlim(xmin - 0.1, xmax + 0.1)
    ax.set_ylim(ymin - 0.1, ymax + 0.1)
    ax.set_aspect("equal")
    ax.axis("off")


def collision_points(log):
    """List of (step, position) of the collisions."""
    points = []
    for t, i, j in log.collisions:
        step = int(round(t / (log.t[1] - log.t[0])))
        position = log.pos[step, int(i)]
        if j >= 0:
            position = (position + log.pos[step, int(j)]) / 2
        points.append((step, position))
    return points


def draw_run(ax, log, period=2.0):
    """Trajectories of a run.

    Circle: start. Full disc: final position. Light discs: positions every `period` seconds.
    Red crosses: collisions.
    """
    draw_map(ax, log.static_map)
    every = int(round(period / (log.t[1] - log.t[0])))
    for i, color in enumerate(robot_colors(len(log.radii))):
        radius = log.radii[i]
        for position in log.pos[every:-1:every, i]:
            ax.add_patch(Circle(position, radius, facecolor=color, edgecolor="none", alpha=0.25))
        ax.plot(log.pos[:, i, 0], log.pos[:, i, 1], color=color, linewidth=0.9, solid_capstyle="round")
        ax.add_patch(Circle(log.starts[i], radius, facecolor="white", edgecolor=color, linewidth=0.7, zorder=3))
        ax.add_patch(Circle(log.pos[-1, i], 0.7 * radius, facecolor=color, edgecolor="none", zorder=4))
    for _, (x, y) in collision_points(log):
        ax.plot(x, y, "x", color="white", markersize=4.5, markeredgewidth=1.8, zorder=5)
        ax.plot(x, y, "x", color=COLLISION_COLOR, markersize=4, markeredgewidth=0.9, zorder=6)


def plot_trajectories(log, path):
    """Image of the trajectories of one run (.pdf or .png)."""
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, COLUMN_WIDTH))
    draw_run(ax, log)
    ax.set_title(f"{log.scenario}, {log.planner}, seed {log.seed}")
    fig.savefig(path)
    plt.close(fig)


class AnimatedRun:
    """Moving picture of one run in the axes ax. update(step) shows the run at a given step."""

    def __init__(self, ax, log):
        self.log = log
        self.collisions = collision_points(log)
        self.discs = []
        self.trails = []
        draw_map(ax, log.static_map)
        for i, color in enumerate(robot_colors(len(log.radii))):
            goal_x, goal_y = log.goals[i]
            ax.plot(goal_x, goal_y, "+", color=color, markersize=6, markeredgewidth=1.2)
            self.trails.append(ax.plot([], [], color=color, linewidth=1.0)[0])
            disc = Circle(log.pos[0, i], log.radii[i], facecolor=color, edgecolor="white", linewidth=0.5, zorder=3)
            self.discs.append(ax.add_patch(disc))
        self.crosses = ax.plot([], [], "x", color=COLLISION_COLOR, markersize=6, markeredgewidth=1.4, zorder=4)[0]

    def update(self, step):
        step = min(step, len(self.log.t) - 1)   # the robots stay in place at the end of the run
        for i in range(len(self.discs)):
            self.discs[i].center = self.log.pos[step, i]
            self.trails[i].set_data(self.log.pos[:step + 1, i, 0], self.log.pos[:step + 1, i, 1])
        past = [position for collision_step, position in self.collisions if collision_step <= step]
        self.crosses.set_data([x for x, _ in past], [y for _, y in past])


def animate(log, save=None, show=True):
    """Animation of one run, in real time. save: name of a .gif or .mp4 file."""
    fig, ax = plt.subplots(figsize=(5, 5), dpi=120)
    run = AnimatedRun(ax, log)

    def update(step):
        run.update(step)
        ax.set_title(f"{log.scenario}, {log.planner}, seed {log.seed}        t = {log.t[step]:.1f} s")

    fps = int(round(1 / log.dt))
    anim = animation.FuncAnimation(fig, update, frames=len(log.t), interval=1000 / fps, repeat=False)
    if save:
        writer = "pillow" if str(save).endswith(".gif") else "ffmpeg"
        anim.save(save, writer=writer, fps=fps)
    if show:
        plt.show()
    plt.close(fig)

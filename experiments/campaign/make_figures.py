"""Figures, LaTeX table and animations of the comparison.

    python make_figures.py            # everything -> figures/
    python make_figures.py --no-gif   # without the animations, which are slow

Inputs: results/campaign.csv, results/ablation.csv and results/logs (see run_campaign.py).
In all the plots, the marker is the median of the seeds and the bar or the band
goes from the first to the third quartile. The light dots are the seeds.
"""

import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
sys.path.insert(0, str(HERE.parents[1] / "src" / "simulator"))

import scenario as scenario_module  # noqa: E402
import viz  # noqa: E402

METHODS = ["naive", "prioritized", "orca", "mpc_cv", "ibr_mpc"]
COMPARED = ["prioritized", "orca", "mpc_cv", "ibr_mpc"]   # without the naive method, which always collides
METHOD_NAMES = {"naive": "Naïf", "prioritized": "Priorisée", "orca": "ORCA", "mpc_cv": "MPC-CV",
                "ibr_mpc": "IBR-MPC"}
COLORS = {"prioritized": "#E69F00", "orca": "#0072B2", "mpc_cv": "#009E73", "ibr_mpc": "#D55E00"}
MARKERS = {"prioritized": "s", "orca": "o", "mpc_cv": "^", "ibr_mpc": "D"}

SCENARIOS = ["corridor_2", "crossing_4", "doorway_4", "circle_swap_4", "circle_swap_8", "circle_swap_16"]
SCENARIO_NAMES = {"corridor_2": "Couloir", "crossing_4": "Carrefour", "doorway_4": "Porte",
                  "circle_swap_4": "Cercle-4", "circle_swap_8": "Cercle-8", "circle_swap_16": "Cercle-16"}
DRAWN_SCENARIOS = ["corridor_2", "crossing_4", "doorway_4", "circle_swap_8"]

TIME_STEP_MS = 100   # duration of a control step
TIMEOUT = 40         # [s]


# ---------------------------------------------------------------- tools

class SavedLog:
    """Log of a run, read from results/logs."""

    def __init__(self, scenario, method, seed):
        data = np.load(RESULTS / "logs" / f"{scenario}__{method}__s{seed}.npz")
        self.t = data["t"]
        self.pos = data["pos"]
        self.radii = data["radii"]
        self.starts = data["starts"]
        self.goals = data["goals"]
        self.arrival_time = data["arrival_time"]
        self.collisions = data["collisions"]
        self.static_map = scenario_module.load(scenario).static_map


def save_figure(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)
    print("saved", name)


def french(number, decimals):
    """1.25 -> "1,2" (decimal comma)"""
    return f"{number:.{decimals}f}".replace(".", ",")


def french_axis(ax, decimals):
    ax.yaxis.set_major_formatter(lambda value, position: french(value, decimals).replace("-", "−"))


def select(data, scenario, method):
    return data[(data.scenario == scenario) & (data.planner == method)]


def quartiles(values):
    return np.percentile(values, [25, 50, 75])


def time_step_line(ax=None):
    """Dashed line at the duration of a control step, or only its legend if ax is None."""
    style = {"color": viz.GRAY, "linewidth": 0.8, "linestyle": (0, (4, 3))}
    if ax is not None:
        ax.axhline(TIME_STEP_MS, **style)
    return Line2D([], [], label=f"pas de commande ({TIME_STEP_MS} ms)", **style)


def method_legend(fig, with_time_step=False):
    handles = []
    for method in COMPARED:
        handles.append(Line2D([], [], color=COLORS[method], marker=MARKERS[method], markersize=4.5,
                              linewidth=1.2, label=METHOD_NAMES[method]))
    if with_time_step:
        handles.append(time_step_line())
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles))


# ---------------------------------------------------------------- trajectories

def run_caption(log):
    """Short result of a run: duration, or number of collisions, or robots that did not arrive."""
    n_missing = int(np.isnan(log.arrival_time).sum())
    n_collisions = len(log.collisions)
    if n_collisions > 0:
        return f"{n_collisions} collision" + ("s" if n_collisions > 1 else "")
    if n_missing > 0:
        return f"{n_missing} robot" + ("s bloqués" if n_missing > 1 else " bloqué")
    return f"{french(log.t[-1], 1)} s"


def trajectory_axes(width):
    """One row per scenario and one column per method, with the right proportions."""
    ratios = []
    for scenario in DRAWN_SCENARIOS:
        xmin, ymin, xmax, ymax = scenario_module.load(scenario).static_map.bounds
        ratios.append((ymax - ymin) / (xmax - xmin))
    height = width / len(METHODS) * sum(ratios) + 0.16 * len(DRAWN_SCENARIOS)
    fig, axes = plt.subplots(len(DRAWN_SCENARIOS), len(METHODS), figsize=(width, height), height_ratios=ratios)
    fig.subplots_adjust(left=0.03, right=0.99, bottom=0.04, top=0.96, hspace=0.12, wspace=0.05)

    for row, scenario in enumerate(DRAWN_SCENARIOS):
        axes[row, 0].text(-0.03, 0.5, SCENARIO_NAMES[scenario], transform=axes[row, 0].transAxes,
                          rotation=90, ha="right", va="center")
    for column, method in enumerate(METHODS):
        axes[0, column].set_title(METHOD_NAMES[method], fontweight="bold")
    return fig, axes


def figure_trajectories(seed=0):
    fig, axes = trajectory_axes(viz.PAGE_WIDTH)
    for row, scenario in enumerate(DRAWN_SCENARIOS):
        for column, method in enumerate(METHODS):
            log = SavedLog(scenario, method, seed)
            ax = axes[row, column]
            viz.draw_run(ax, log)
            color = viz.COLLISION_COLOR if len(log.collisions) > 0 else viz.INK
            ax.text(0.5, -0.01, run_caption(log), transform=ax.transAxes, ha="center", va="top",
                    fontsize=7, color=color)

    robot = viz.robot_colors(4)[1]
    handles = [
        Line2D([], [], linestyle="", marker="o", markersize=6, markerfacecolor="white", markeredgecolor=robot,
               label="départ"),
        Line2D([], [], linestyle="", marker="o", markersize=4.5, color=robot, label="position finale"),
        Line2D([], [], linestyle="", marker="o", markersize=6, color=robot, alpha=0.25, markeredgewidth=0,
               label="position toutes les 2 s"),
        Line2D([], [], linestyle="", marker="x", markersize=4.5, color=viz.COLLISION_COLOR, label="collision"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.025), ncol=len(handles))
    save_figure(fig, "fig_trajectories")


# ---------------------------------------------------------------- metrics

def plot_success(ax, data):
    """Table of the success rates, one color per value."""
    rates = np.zeros((len(METHODS), len(SCENARIOS)))
    for row, method in enumerate(METHODS):
        for column, scenario in enumerate(SCENARIOS):
            rates[row, column] = 100 * select(data, scenario, method).success.mean()

    ax.imshow(rates, cmap="Blues", vmin=0, vmax=130, aspect="auto")   # 130: the darkest blue is not used
    for row in range(len(METHODS)):
        for column in range(len(SCENARIOS)):
            color = "white" if rates[row, column] > 70 else viz.INK
            ax.text(column, row, f"{rates[row, column]:.0f}", ha="center", va="center", color=color)

    # white lines between the cells
    ax.set_xticks(np.arange(len(SCENARIOS) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(METHODS) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set_xticks(range(len(SCENARIOS)), [SCENARIO_NAMES[scenario] for scenario in SCENARIOS])
    ax.set_yticks(range(len(METHODS)), [METHOD_NAMES[method] for method in METHODS])


def plot_distribution(ax, data, metric):
    """For each scenario and method: the seeds, the median and the quartiles."""
    spacing = 0.19
    for m, method in enumerate(COMPARED):
        for s, scenario in enumerate(SCENARIOS):
            x = s + spacing * (m - (len(COMPARED) - 1) / 2)
            values = select(data, scenario, method)[metric].to_numpy(dtype=float)
            q1, median, q3 = quartiles(values)
            ax.plot(np.full(len(values), x), values, ".", color=COLORS[method], alpha=0.3, markersize=4,
                    markeredgewidth=0)
            ax.plot([x, x], [q1, q3], color=COLORS[method], linewidth=1.6, solid_capstyle="butt")
            ax.plot(x, median, MARKERS[method], color=COLORS[method], markersize=4.2, markeredgecolor="white",
                    markeredgewidth=0.5)
    for s in range(1, len(SCENARIOS)):
        ax.axvline(s - 0.5, color="#e3e3e3", linewidth=0.5)
    ax.grid(axis="y")
    ax.set_xlim(-0.5, len(SCENARIOS) - 0.5)
    ax.set_xticks(range(len(SCENARIOS)), [SCENARIO_NAMES[scenario] for scenario in SCENARIOS])
    ax.tick_params(axis="x", length=0)


def horizontal_limit(ax, y, text, x=0.99, below=False):
    """Dashed line with its name."""
    ax.axhline(y, color=viz.GRAY, linewidth=0.7, linestyle=(0, (4, 3)))
    ax.annotate(text, (x, y), xycoords=("axes fraction", "data"), xytext=(0, -2 if below else 2),
                textcoords="offset points", ha="right", va="top" if below else "bottom", fontsize=7, color=viz.GRAY)


def figure_metrics(data):
    fig, axes = plt.subplots(2, 2, figsize=(viz.PAGE_WIDTH, 4.1), layout="constrained")
    plot_success(axes[0, 0], data)
    axes[0, 0].set_title("(a) Taux de succès (%)", loc="left")

    plot_distribution(axes[0, 1], data, "makespan")
    axes[0, 1].set_ylabel("Makespan (s)")
    axes[0, 1].set_ylim(0, 44)
    horizontal_limit(axes[0, 1], TIMEOUT, "durée maximale")
    axes[0, 1].set_title("(b) Arrivée du dernier robot", loc="left")

    plot_distribution(axes[1, 0], data, "jain_fairness")
    axes[1, 0].set_ylabel("Indice de Jain")
    axes[1, 0].set_ylim(top=1.02)
    french_axis(axes[1, 0], 1)
    axes[1, 0].set_title("(c) Équité des retards", loc="left")

    plot_distribution(axes[1, 1], data, "solve_ms_mean")
    axes[1, 1].set_ylabel("Temps de calcul (ms)")
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_ylim(top=1000)
    time_step_line(axes[1, 1])
    axes[1, 1].set_title("(d) Calcul par robot et par pas", loc="left")

    method_legend(fig, with_time_step=True)
    save_figure(fig, "fig_metrics")


def figure_safety(data):
    fig, axes = plt.subplots(1, 2, figsize=(viz.PAGE_WIDTH, 2.1), layout="constrained")
    plot_distribution(axes[0], data, "collisions_robot")
    axes[0].set_yscale("symlog", linthresh=1)   # linear between 0 and 1, then logarithmic
    axes[0].set_ylim(-0.15, 150)
    axes[0].set_yticks([0, 1, 10, 100], ["0", "1", "10", "100"])
    axes[0].set_ylabel("Collisions")
    axes[0].set_title("(a) Collisions entre robots, par exécution", loc="left")

    plot_distribution(axes[1], data, "min_clearance")
    horizontal_limit(axes[1], 0, "contact", x=0.1, below=True)
    axes[1].set_ylabel("Distance minimale (m)")
    french_axis(axes[1], 1)
    axes[1].set_title("(b) Plus petite distance entre deux robots", loc="left")

    method_legend(fig)
    save_figure(fig, "fig_safety")


# ---------------------------------------------------------------- effect of the number of robots

def figure_scaling(data):
    sizes = {"circle_swap_4": 4, "circle_swap_8": 8, "circle_swap_16": 16}
    fig, axes = plt.subplots(1, 3, figsize=(viz.PAGE_WIDTH, 2.0), layout="constrained")

    for m, method in enumerate(COMPARED):
        x = np.array(list(sizes.values())) * 1.03 ** (m - 1.5)   # small shift, to see all the markers
        style = {"color": COLORS[method], "marker": MARKERS[method], "markersize": 4.5,
                 "markeredgecolor": "white", "markeredgewidth": 0.5}

        success = [100 * select(data, scenario, method).success.mean() for scenario in sizes]
        axes[0].plot(x, success, **style)

        for ax, metric in [(axes[1], "makespan"), (axes[2], "solve_ms_mean")]:
            q1, median, q3 = np.array([quartiles(select(data, scenario, method)[metric]) for scenario in sizes]).T
            ax.plot(x, median, **style)
            ax.fill_between(x, q1, q3, color=COLORS[method], alpha=0.15, linewidth=0)

    axes[0].set_ylabel("Succès (%)")
    axes[0].set_ylim(-5, 105)
    axes[0].set_title("(a) Taux de succès", loc="left")
    axes[1].set_ylabel("Makespan (s)")
    axes[1].set_ylim(bottom=0)
    axes[1].set_title("(b) Arrivée du dernier robot", loc="left")
    axes[2].set_ylabel("Temps de calcul (ms)")
    axes[2].set_yscale("log")
    axes[2].set_ylim(top=1000)
    time_step_line(axes[2])
    axes[2].set_title("(c) Calcul par robot et par pas", loc="left")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(list(sizes.values()), list(sizes.values()))
        ax.minorticks_off()
        ax.set_xlabel("Nombre de robots")
        ax.grid(axis="y")

    method_legend(fig, with_time_step=True)
    save_figure(fig, "fig_scaling")


# ---------------------------------------------------------------- effect of K and H

def figure_ablation(data):
    styles = {"crossing_4": ("#222222", "o", "-"), "doorway_4": ("#767676", "s", "--"),
              "circle_swap_8": ("#4a6fa5", "^", "-.")}
    labels = {"K": "Nombre d'itérations $K$", "H": "Horizon $H$ (pas)"}
    fig, axes = plt.subplots(2, 3, figsize=(viz.PAGE_WIDTH, 3.5), layout="constrained", sharey="col")

    for row, parameter in enumerate(["K", "H"]):
        runs = data[data.parameter == parameter]
        values = sorted(runs.value.unique())
        for scenario, (color, marker, linestyle) in styles.items():
            groups = [runs[(runs.scenario == scenario) & (runs.value == value)] for value in values]
            style = {"color": color, "marker": marker, "linestyle": linestyle, "markersize": 4.5,
                     "markeredgecolor": "white", "markeredgewidth": 0.5, "label": SCENARIO_NAMES[scenario]}

            axes[row, 0].plot(values, [100 * group.success.mean() for group in groups], **style)
            for ax, metric in [(axes[row, 1], "makespan"), (axes[row, 2], "solve_ms_mean")]:
                q1, median, q3 = np.array([quartiles(group[metric]) for group in groups]).T
                ax.plot(values, median, **style)
                ax.fill_between(values, q1, q3, color=color, alpha=0.12, linewidth=0)

        for ax in axes[row]:
            ax.set_xticks(values)
            ax.set_xlabel(labels[parameter])
            ax.grid(axis="y")
        axes[row, 0].set_ylabel("Succès (%)")
        axes[row, 1].set_ylabel("Makespan (s)")
        axes[row, 2].set_ylabel("Temps de calcul (ms)")
        time_step_line(axes[row, 2])

    axes[0, 0].set_ylim(-5, 105)
    axes[0, 1].set_ylim(0, 44)
    axes[0, 2].set_ylim(bottom=0)
    for ax, letter in zip(axes.flat, "abcdef"):
        ax.set_title(f"({letter})", loc="left")
    handles = axes[0, 0].get_lines() + [time_step_line()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles), handlelength=2.8)
    save_figure(fig, "fig_ablation")


# ---------------------------------------------------------------- LaTeX table

# metric, title, factor, decimals, is a large value better
TABLE_COLUMNS = [
    ("success", "Succès (\\%)", 100, 0, True),
    ("collisions_robot", "Coll.", 1, 1, False),
    ("min_clearance", "$d_{\\min}$ (m)", 1, 2, True),
    ("makespan", "Makespan (s)", 1, 1, False),
    ("delay_mean", "Retard (s)", 1, 2, False),
    ("jain_fairness", "Jain", 1, 2, True),
    ("solve_ms_mean", "Calcul (ms)", 1, 1, False),
]


def best_means(data, scenario):
    """Best rounded mean of each metric, among the methods that succeed in at least half of the runs."""
    reliable = [method for method in COMPARED if select(data, scenario, method).success.mean() >= 0.5]
    best = {}
    for metric, _, factor, decimals, large_is_better in TABLE_COLUMNS:
        means = [round(factor * select(data, scenario, method)[metric].mean(), decimals) for method in reliable]
        if len(means) > 0:
            best[metric] = max(means) if large_is_better else min(means)
    return reliable, best


def write_table(data):
    """Mean and standard deviation over the seeds. The best mean of each scenario is in bold."""
    lines = ["\\begin{tabular}{@{}ll" + "r" * len(TABLE_COLUMNS) + "@{}}", "\\toprule"]
    lines.append("Scénario & Méthode & " + " & ".join(column[1] for column in TABLE_COLUMNS) + "\\\\")
    for scenario in SCENARIOS:
        lines.append("\\midrule")
        reliable, best = best_means(data, scenario)
        for method in METHODS:
            cells = [SCENARIO_NAMES[scenario] if method == METHODS[0] else "", METHOD_NAMES[method]]
            for metric, _, factor, decimals, _ in TABLE_COLUMNS:
                values = factor * select(data, scenario, method)[metric].astype(float)
                cell = french(values.mean(), decimals)
                if metric != "success":
                    cell += " $\\pm$ " + french(values.std(), decimals)
                cell = cell.replace(",", "{,}")
                if method in reliable and round(values.mean(), decimals) == best[metric]:
                    cell = "\\textbf{" + cell + "}"
                cells.append(cell)
            lines.append(" & ".join(cells) + "\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (FIGURES / "results_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved results_table.tex")


# ---------------------------------------------------------------- animations

def save_animation(fig, runs, name, speed=2, fps=10):
    """Play several runs together, `speed` times faster than real time."""
    n_steps = max(len(run.log.t) for run in runs)
    clock = fig.text(0.5, 0.01, "", ha="center", va="bottom")

    def update(step):
        for run in runs:
            run.update(step)
        clock.set_text(f"t = {french(step * TIME_STEP_MS / 1000, 1)} s   (vitesse ×{speed})")

    steps = range(0, n_steps + speed, speed)
    (FIGURES / "gifs").mkdir(exist_ok=True)
    anim = animation.FuncAnimation(fig, update, frames=steps)
    anim.save(FIGURES / "gifs" / f"{name}.gif", writer="pillow", fps=fps)
    plt.close(fig)
    print("saved", name + ".gif")


def animate_all(seed=0):
    fig, axes = trajectory_axes(1.4 * viz.PAGE_WIDTH)
    fig.set_dpi(110)
    runs = []
    for row, scenario in enumerate(DRAWN_SCENARIOS):
        for column, method in enumerate(METHODS):
            runs.append(viz.AnimatedRun(axes[row, column], SavedLog(scenario, method, seed)))
    save_animation(fig, runs, "trajectories")


def animate_scenario(scenario, seed=0):
    xmin, ymin, xmax, ymax = scenario_module.load(scenario).static_map.bounds
    width = 12
    height = width / len(METHODS) * (ymax - ymin) / (xmax - xmin) + 0.7
    fig, axes = plt.subplots(1, len(METHODS), figsize=(width, height), dpi=100)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.3 / height, top=1 - 0.3 / height, wspace=0.04)
    runs = []
    for ax, method in zip(axes, METHODS):
        runs.append(viz.AnimatedRun(ax, SavedLog(scenario, method, seed)))
        ax.set_title(METHOD_NAMES[method], fontweight="bold", fontsize=11)
    save_animation(fig, runs, scenario)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-gif", action="store_true", help="do not make the animations")
    args = parser.parse_args()
    FIGURES.mkdir(exist_ok=True)

    data = pd.read_csv(RESULTS / "campaign.csv")
    figure_trajectories()
    figure_metrics(data)
    figure_safety(data)
    figure_scaling(data)
    write_table(data)
    if (RESULTS / "ablation.csv").exists():
        figure_ablation(pd.read_csv(RESULTS / "ablation.csv"))
    if not args.no_gif:
        animate_all()
        for scenario in DRAWN_SCENARIOS:
            animate_scenario(scenario)


if __name__ == "__main__":
    main()

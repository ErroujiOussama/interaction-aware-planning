"""Run several scenarios, planners and seeds, and print a table of metrics.

    python compare.py                                       # everything, seed 0
    python compare.py --planners orca mpc_cv --seeds 0 1 2 --plots ../../experiments/plots
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")

import metrics  # noqa: E402
import scenario as scenario_module  # noqa: E402
import viz  # noqa: E402
from planners import PLANNERS  # noqa: E402
from simulation import simulate  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenarios", nargs="+", default=scenario_module.available())
    parser.add_argument("--planners", nargs="+", default=list(PLANNERS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--model", help="replace the kinematic model of the scenarios")
    parser.add_argument("--plots", help="folder of the trajectory figures")
    parser.add_argument("--out", help="folder of the logs and metrics")
    args = parser.parse_args()

    if args.plots:
        pathlib.Path(args.plots).mkdir(parents=True, exist_ok=True)

    print(metrics.table_header())
    for scenario in args.scenarios:
        for planner in args.planners:
            for seed in args.seeds:
                log = simulate(scenario, planner, seed, args.model)
                results = metrics.compute(log)
                print(metrics.table_row(f"{scenario}/{planner}/s{seed}", results), flush=True)
                if args.out:
                    log.save(args.out, results)
                if args.plots:
                    viz.plot_trajectories(log, f"{args.plots}/{log.scenario}__{planner}__s{seed}.png")


if __name__ == "__main__":
    main()

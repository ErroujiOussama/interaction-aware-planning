"""Run one scenario with one planner.

    python run.py --list
    python run.py --scenario corridor_2 --planner naive
    python run.py --scenario doorway_4 --planner ibr_mpc --param K=2
    python run.py --scenario crossing_4 --planner orca --save crossing.gif --no-show
"""

import argparse
import json

import matplotlib

import metrics
import scenario as scenario_module
from planners import PLANNERS
from robot import MODELS
from simulation import simulate


def read_params(items):
    """["K=2", "margin=0.1"] -> {"K": 2, "margin": 0.1}"""
    params = {}
    for item in items:
        key, value = item.split("=")
        params[key] = json.loads(value)
    return params


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", default="corridor_2", help="name in scenarios/ or path of a .yaml file")
    parser.add_argument("--planner", default="naive", choices=list(PLANNERS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", choices=MODELS, help="replace the kinematic model of the scenario")
    parser.add_argument("--param", action="append", default=[], metavar="KEY=VALUE", help="planner parameter")
    parser.add_argument("--save", help="save the animation (.gif or .mp4)")
    parser.add_argument("--plot", help="save the figure of the trajectories (.pdf or .png)")
    parser.add_argument("--out", help="folder where the log and the metrics are saved")
    parser.add_argument("--no-show", action="store_true", help="do not open a window")
    parser.add_argument("--list", action="store_true", help="list the scenarios and the planners")
    args = parser.parse_args()

    if args.list:
        print("scenarios:", ", ".join(scenario_module.available()))
        for name, planner_class in PLANNERS.items():
            print(f"planner {name:<12} {planner_class.defaults}")
        return

    if args.no_show:
        matplotlib.use("Agg")
    import viz   # imported after the choice of the display

    log = simulate(args.scenario, args.planner, args.seed, args.model, read_params(args.param))
    results = metrics.compute(log)
    print(metrics.table_header())
    print(metrics.table_row(f"{log.scenario}/{log.planner}/s{log.seed}", results))

    if args.out:
        print("log saved to", log.save(args.out, results))
    if args.plot:
        viz.plot_trajectories(log, args.plot)
    if args.save or not args.no_show:
        viz.animate(log, save=args.save, show=not args.no_show)


if __name__ == "__main__":
    main()

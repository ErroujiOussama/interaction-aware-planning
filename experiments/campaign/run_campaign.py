"""Comparison campaign: all the scenarios, planners and seeds, run in parallel.

    python run_campaign.py                # comparison of the planners     -> results/campaign.csv
    python run_campaign.py --planners mpc_cv   # only some planners, the others are kept
    python run_campaign.py --ablation     # effect of K and H on IBR-MPC   -> results/ablation.csv
    python run_campaign.py --plan-time    # offline planning (prioritized) -> results/plan_time.csv

The comparison also saves the log of each run in results/logs, for the figures.
"""

import argparse
import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ["OMP_NUM_THREADS"] = "1"   # one core per run, so that the computation times are comparable

import pandas as pd  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE.parents[1] / "src" / "simulator"))

import metrics  # noqa: E402
import scenario as scenario_module  # noqa: E402
from simulation import create_planners, simulate  # noqa: E402

SCENARIOS = ["corridor_2", "crossing_4", "doorway_4", "circle_swap_4", "circle_swap_8", "circle_swap_16"]
PLANNERS = ["naive", "prioritized", "orca", "mpc_cv", "ibr_mpc", "mpc_cbf"]

ABLATION_SCENARIOS = ["crossing_4", "doorway_4", "circle_swap_8"]
ABLATION_VALUES = {"K": [1, 2, 3, 5], "H": [10, 20, 30]}


def run_comparison(job):
    """One run of the comparison. Returns a row of campaign.csv."""
    scenario, planner, seed = job
    log = simulate(scenario, planner, seed)
    results = metrics.compute(log)
    log.save(RESULTS / "logs", results)
    row = {"scenario": scenario, "planner": planner, "seed": seed, "n_robots": len(log.radii)}
    row.update(results)
    return row


def run_ablation(job):
    """One run of IBR-MPC with one modified parameter. Returns a row of ablation.csv."""
    scenario, parameter, value, seed = job
    log = simulate(scenario, "ibr_mpc", seed, params={parameter: value})
    row = {"scenario": scenario, "parameter": parameter, "value": value, "seed": seed}
    row.update(metrics.compute(log))
    return row


def run_all(function, jobs, workers):
    """Run all the jobs in parallel and return the table of their results."""
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for job, row in zip(jobs, pool.map(function, jobs)):
            rows.append(row)
            print(f"[{len(rows):4d}/{len(jobs)}] {str(job):<45} success={row['success']!s:<6} "
                  f"collisions={row['collisions_robot']:<4} makespan={row['makespan']:.1f}", flush=True)
    return pd.DataFrame(rows)


def measure_plan_time(scenario_name, seed):
    """Time to plan for the whole fleet before the departure, with the prioritized planner."""
    scenario = scenario_module.load(scenario_name)
    world = scenario.build_world(seed)
    start_time = time.perf_counter()
    create_planners(world, "prioritized", None, scenario.t_max)
    duration = time.perf_counter() - start_time
    return {"scenario": scenario_name, "seed": seed, "n_robots": len(world.robots), "plan_time_s": duration}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=10, help="number of seeds")
    parser.add_argument("--workers", type=int, default=6, help="number of runs in parallel")
    parser.add_argument("--planners", nargs="+", default=PLANNERS,
                        help="planners of the comparison; the rows of the others are kept in campaign.csv")
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--plan-time", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)

    if args.plan_time:
        rows = []
        for scenario in SCENARIOS:
            for seed in range(args.seeds):
                rows.append(measure_plan_time(scenario, seed))
        table = pd.DataFrame(rows)
        file = RESULTS / "plan_time.csv"

    elif args.ablation:
        jobs = []
        for scenario in ABLATION_SCENARIOS:
            for parameter, values in ABLATION_VALUES.items():
                for value in values:
                    for seed in range(args.seeds):
                        jobs.append((scenario, parameter, value, seed))
        table = run_all(run_ablation, jobs, args.workers)
        file = RESULTS / "ablation.csv"

    else:
        jobs = []
        for scenario in SCENARIOS:
            for planner in args.planners:
                for seed in range(args.seeds):
                    jobs.append((scenario, planner, seed))
        table = run_all(run_comparison, jobs, args.workers)
        file = RESULTS / "campaign.csv"
        if file.exists() and set(args.planners) != set(PLANNERS):
            old = pd.read_csv(file)
            table = pd.concat([old[~old.planner.isin(args.planners)], table])

    table.to_csv(file, index=False)
    print("saved", file)


if __name__ == "__main__":
    main()

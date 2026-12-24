"""Social Mini-Games benchmark: our planners in the doorway, hallway and intersection.

    python run_benchmark.py              # all the runs -> results/benchmark.csv, then the tables
    python run_benchmark.py --scenarios tb3_doorway_4   # only some scenarios, the others are kept
    python run_benchmark.py --tables     # only the tables, from the saved results

The published values (published.csv) are the table 3 of Chandra et al., "Deadlock-free, Safe, and
Decentralized Multi-Robot Navigation in Social Mini-Games" (arXiv 2308.10966).
"""

import argparse
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ["OMP_NUM_THREADS"] = "1"

import pandas as pd  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE.parents[1] / "src" / "simulator"))

import benchmark  # noqa: E402
import metrics  # noqa: E402
import scenario as scenario_module  # noqa: E402
from simulation import simulate  # noqa: E402

# smg: SMGLib geometry; tb3: TurtleBot3 in the dimensions of the paper, with 2 and 4 robots
SCENARIOS = ["smg_doorway", "smg_hallway", "smg_intersection",
             "tb3_doorway", "tb3_hallway", "tb3_intersection",
             "tb3_doorway_4", "tb3_hallway_4", "tb3_intersection_4"]
PLANNERS = ["naive", "prioritized", "orca", "mpc_cv", "ibr_mpc", "mpc_cbf"]


def run_one(job):
    """One run, and the runs of each robot alone. Returns a row of benchmark.csv."""
    name, planner, seed = job
    scenario = scenario_module.load(name)
    log = simulate(scenario, planner, seed)
    results = metrics.compute(log)
    results.update(benchmark.compute(log, benchmark.solo_runs(scenario, planner, log), scenario.gap_width))
    log.save(RESULTS / "logs", results)
    return dict({"scenario": name, "planner": planner, "seed": seed}, **results)


def mean_std(values, digits):
    if values.notna().sum() == 0:
        return "-"
    return f"{values.mean():.{digits}f} ± {values.std(ddof=0):.{digits}f}"


def print_tables(table):
    """One table per scenario. The benchmark metrics are averaged over the successful runs."""
    published = pd.read_csv(HERE / "published.csv")
    for name in SCENARIOS:
        rows = table[table.scenario == name]
        if len(rows) > 0:
            print(f"\n### {name}\n")
            print("| Method | Success | Collision | Deadlock | Avg ΔV [m/s] | Path deviation [m] "
                  "| Makespan ratio | Flow rate [1/(m s)] | Delay [s] |")
            print("|---|---|---|---|---|---|---|---|---|")
            for planner in PLANNERS:
                runs = rows[rows.planner == planner]
                if len(runs) == 0:
                    continue
                good = runs[runs.success]
                collision = ((runs.collisions_robot + runs.collisions_wall) > 0).mean()
                stuck = (runs.arrived_rate < 1).mean()
                print(f"| `{planner}` | {runs.success.sum()}/{len(runs)} | {collision:.0%} | {stuck:.0%} "
                      f"| {mean_std(good.delta_v_avg, 3)} | {mean_std(good.path_deviation, 3)} "
                      f"| {mean_std(good.makespan_ratio, 3)} | {mean_std(good.flow_rate, 3)} "
                      f"| {mean_std(good.delay_solo, 2)} |")
    print("\n### Published (table 3 of the paper, 2 robots)\n")
    print("| Game | Method | Collision | Deadlock | Avg ΔV | Path deviation [m] | Makespan ratio |")
    print("|---|---|---|---|---|---|---|")
    for _, row in published.iterrows():
        values = ["-" if pd.isna(row[key]) else f"{row[key]:.3f}"
                  for key in ("delta_v", "path_deviation", "makespan_ratio")]
        print(f"| {row.game} | {row.method} | {row.collision_pct}% | {row.deadlock_pct}% | {' | '.join(values)} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    parser.add_argument("--planners", nargs="+", default=PLANNERS)
    parser.add_argument("--missing", action="store_true", help="keep the saved runs, only do the missing ones")
    parser.add_argument("--tables", action="store_true", help="only print the tables of the saved results")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    file = RESULTS / "benchmark.csv"

    if not args.tables:
        RESULTS.mkdir(exist_ok=True)
        jobs = [(name, planner, seed)
                for seed in range(args.seeds) for name in args.scenarios for planner in args.planners]
        old = pd.read_csv(file) if file.exists() else pd.DataFrame(columns=["scenario"])
        if args.missing:
            done = set(zip(old.scenario, old.planner, old.seed))
            jobs = [job for job in jobs if job not in done]
        else:
            old = old[~(old.scenario.isin(args.scenarios) & old.planner.isin(args.planners))]
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for job, row in zip(jobs, pool.map(run_one, jobs)):
                rows.append(row)
                print(f"[{len(rows):3d}/{len(jobs)}] {str(job):<45} success={row['success']}", flush=True)
                pd.concat([old, pd.DataFrame(rows)] if len(old) > 0 else [pd.DataFrame(rows)]).to_csv(file, index=False)
    print_tables(pd.read_csv(file))


if __name__ == "__main__":
    main()

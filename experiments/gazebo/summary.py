"""Table of the runs made in Gazebo: python3 summary.py"""

import json
from pathlib import Path

LOGS = Path(__file__).resolve().parent / "results" / "logs"

header = (f"{'scenario':<16}{'planner':<13}{'runs':>5}{'success':>9}{'robot hits':>12}{'wall hits':>11}"
          f"{'clearance':>11}{'makespan':>10}{'solve ms':>10}{'speed':>8}")
print(header)
print("-" * len(header))

groups = {}
for file in sorted(LOGS.glob("*.json")):
    run = json.loads(file.read_text())
    groups.setdefault((run["scenario"], run["planner"]), []).append(run["metrics"])

for (scenario, planner), runs in groups.items():
    def mean(key):
        return sum(run[key] for run in runs) / len(runs)

    clearance = min(run["min_clearance"] for run in runs)
    print(f"{scenario:<16}{planner:<13}{len(runs):>5}{mean('success'):>9.0%}{mean('collisions_robot'):>12.1f}"
          f"{mean('collisions_wall'):>11.1f}{clearance:>11.3f}{mean('makespan'):>10.1f}{mean('solve_ms_mean'):>10.1f}{mean('real_time_factor'):>8.2f}")

"""Metrics of the Social Mini-Games benchmark (SMGLib), next to the ones of metrics.py.

Definitions: Chandra et al., "Multi-Robot Navigation in Social Mini-Games", section 2.5
(arXiv 2508.13459), and the code of https://github.com/CRAL-UVA/SMGLib (commit 2e901ae).

    delta_v_sum     sum of |change of speed| along the run, mean over the robots [m/s] (SMGLib code)
    delta_v_avg     the same divided by the number of time steps [m/s] (paper)
    makespan_ratio  time of the last robot / time of the first one
    path_deviation  Hausdorff distance between the path of a robot and its path when it is
                    alone in the scenario with the same planner, mean over the robots [m]
    delay_solo      arrival time - arrival time when alone, mean over the robots [s]
    flow_rate       N / (z * makespan), with z the width of the gap [1/(m s)]

The values that need every robot at its goal are nan when one of them did not arrive.
"""

import copy

import numpy as np
from scipy.spatial.distance import directed_hausdorff

from simulation import simulate

KEYS = ["delta_v_sum", "delta_v_avg", "makespan_ratio", "path_deviation", "delay_solo", "flow_rate"]


def until_arrival(log, i):
    """Index of the last state of robot i before it stops at its goal."""
    if np.isnan(log.arrival_time[i]):
        return len(log.t) - 1
    return int(np.argmin(np.abs(log.t - log.arrival_time[i])))


def hausdorff(a, b):
    """Symmetric Hausdorff distance between two paths."""
    return float(max(directed_hausdorff(a, b)[0], directed_hausdorff(b, a)[0]))


def solo_runs(scenario, planner_name, log, params=None):
    """Run each robot alone, from the same start as in `log`. Returns one RunLog per robot."""
    logs = []
    for i, entry in enumerate(scenario.robots):
        alone = copy.copy(scenario)
        alone.noise = {}
        alone.robots = [dict(entry, start=log.starts[i], goal=log.goals[i])]
        logs.append(simulate(alone, planner_name, log.seed, log.model, params))
    return logs


def compute(log, solo_logs, gap_width):
    """Dictionary of the benchmark metrics of a run."""
    n = len(log.radii)
    all_arrived = not np.isnan(log.arrival_time).any()
    speed = np.linalg.norm(log.vel, axis=2)   # (T+1, N)

    sums, averages, deviations, delays = [], [], [], []
    for i in range(n):
        end = until_arrival(log, i)
        changes = np.abs(np.diff(speed[:end + 1, i]))
        sums.append(changes.sum())
        averages.append(changes.mean() if changes.size > 0 else 0.0)

        solo = solo_logs[i]
        solo_end = until_arrival(solo, 0)
        deviations.append(hausdorff(log.pos[:end + 1, i], solo.pos[:solo_end + 1, 0]))
        delays.append(log.arrival_time[i] - solo.arrival_time[0])   # nan if one of them did not arrive

    makespan = log.arrival_time.max()
    return {
        "delta_v_sum": float(np.mean(sums)),
        "delta_v_avg": float(np.mean(averages)),
        "makespan_ratio": float(makespan / log.arrival_time.min()) if all_arrived else np.nan,
        "path_deviation": float(np.mean(deviations)),
        "delay_solo": float(np.mean(delays)),
        "flow_rate": float(n / (gap_width * makespan)) if all_arrived else np.nan,
    }

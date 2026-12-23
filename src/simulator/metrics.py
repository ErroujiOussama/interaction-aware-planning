"""Metrics of one run, computed from its RunLog."""

import numpy as np

TABLE_KEYS = ["success", "collisions_robot", "collisions_wall", "min_clearance", "makespan",
              "delay_mean", "jain_fairness", "deadlock_rate", "solve_ms_mean"]

DEADLOCK_WINDOW = 3.0   # [s]
DEADLOCK_SPEED = 0.05   # [m/s]


def jain(x):
    """Jain fairness index (sum x)^2 / (n sum x^2): 1 if all values are equal, 1/n at worst."""
    x = np.array(x, dtype=float)
    sum_of_squares = np.sum(x ** 2)
    if sum_of_squares < 1e-12:
        return 1.0
    return float(np.sum(x) ** 2 / (len(x) * sum_of_squares))


def compute(log):
    """Dictionary of metrics of a run."""
    n = len(log.radii)
    arrived = ~np.isnan(log.arrival_time)
    robot_collisions = [c for c in log.collisions if c[2] >= 0]
    wall_collisions = [c for c in log.collisions if c[2] < 0]

    # a robot that never arrived is counted with the duration of the run
    travel_time = np.where(arrived, log.arrival_time, log.t[-1])
    distance = np.linalg.norm(log.goals - log.starts, axis=1)
    delay = np.maximum(travel_time - distance / log.v_max, 0.0)

    step_length = np.linalg.norm(np.diff(log.pos, axis=0), axis=2)   # (T, N)
    path_length = step_length.sum(axis=0)

    # deadlock: not arrived and almost not moving at the end of the run
    window = max(int(round(DEADLOCK_WINDOW / log.dt)), 1)
    final_speed = step_length[-window:].sum(axis=0) / (window * log.dt)
    deadlocked = ~arrived & (final_speed < DEADLOCK_SPEED)

    control_change = np.linalg.norm(np.diff(log.u, axis=0), axis=2)
    solve_ms = 1000 * log.solve_time[~np.isnan(log.solve_time)]

    return {
        "success": bool(arrived.all() and len(log.collisions) == 0),
        "arrived_rate": float(arrived.mean()),
        "collisions_robot": len(robot_collisions),
        "collisions_wall": len(wall_collisions),
        "min_clearance": float(log.clearance.min()) if n > 1 else np.nan,
        "travel_time_mean": float(travel_time.mean()),
        "makespan": float(travel_time.max()),
        "delay_mean": float(delay.mean()),
        "jain_fairness": jain(delay),
        "path_length_mean": float(path_length.mean()),
        "path_ratio_mean": float(np.mean(path_length / np.maximum(distance, 1e-9))),
        "smoothness_mean_du": float(control_change.mean()) if control_change.size > 0 else 0.0,
        "deadlock_rate": float(deadlocked.mean()),
        "solve_ms_mean": float(solve_ms.mean()) if solve_ms.size > 0 else 0.0,
        "solve_ms_p95": float(np.percentile(solve_ms, 95)) if solve_ms.size > 0 else 0.0,
        "solve_ms_max": float(solve_ms.max()) if solve_ms.size > 0 else 0.0,
    }


def table_header():
    line = f"{'run':<34}"
    for key in TABLE_KEYS:
        line += f"{key[:12]:>13}"
    return line + "\n" + "-" * len(line)


def table_row(label, values):
    line = f"{label:<34}"
    for key in TABLE_KEYS:
        if isinstance(values[key], float):
            line += f"{values[key]:>13.3f}"
        else:
            line += f"{str(values[key]):>13}"
    return line

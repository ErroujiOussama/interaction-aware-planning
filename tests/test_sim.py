"""Tests of the simulator. Run with `python -m pytest tests` or `python tests/test_sim.py`."""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src" / "simulator"))

import benchmark  # noqa: E402
import metrics  # noqa: E402
import scenario  # noqa: E402
from planners import PLANNERS  # noqa: E402
from planners.mpc_cbf import MpcCbfPlanner  # noqa: E402
from planners.mpc_core import MpcSolver, constant_velocity, straight_plan  # noqa: E402
from planners.mpc_cv import MpcCvPlanner  # noqa: E402
from planners.template import TemplatePlanner  # noqa: E402
from robot import MODELS, Robot, RobotSpec  # noqa: E402
from simulation import create_planners, simulate  # noqa: E402


# known failures: the first robot planned takes the middle of the hallway; two robots that
# arrive at a door from the same side have no priority between them
KNOWN_FAILURES = {("tb3_hallway", "prioritized"), ("tb3_hallway_4", "prioritized"),
                  ("tb3_intersection_4", "prioritized"),
                  ("tb3_doorway", "mpc_cbf"), ("tb3_doorway_4", "mpc_cbf")}


def run(scenario_name, planner, seed=0):
    return metrics.compute(simulate(scenario_name, planner, seed))


# ---------------------------------------------------------------- simulator

def test_scenarios_load():
    expected = {"corridor_2": 2, "crossing_4": 4, "doorway_4": 4,
                "circle_swap_4": 4, "circle_swap_8": 8, "circle_swap_16": 16,
                "smg_doorway": 2, "smg_hallway": 2, "smg_intersection": 2,
                "tb3_doorway": 2, "tb3_hallway": 2, "tb3_intersection": 2,
                "tb3_doorway_4": 4, "tb3_hallway_4": 4, "tb3_intersection_4": 4}
    for name, n_robots in expected.items():
        assert len(scenario.load(name).build_world().robots) == n_robots


def test_unicycle_clipping_and_motion():
    robot = Robot(0, RobotSpec(model="unicycle", v_max=1.0, w_max=1.0), [0, 0], [5, 0])
    u = robot.step([5.0, 0.0], dt=0.1)
    assert np.allclose(u, [1.0, 0.0])
    assert np.allclose(robot.p, [0.1, 0.0])


def test_same_seed_gives_same_run():
    a = simulate("circle_swap_8", "naive", seed=3)
    b = simulate("circle_swap_8", "naive", seed=3)
    assert np.allclose(a.pos, b.pos)


def test_jain():
    assert metrics.jain([1, 1, 1]) == 1.0
    assert np.isclose(metrics.jain([1, 0, 0]), 1 / 3)


def test_benchmark_metrics():
    sc = scenario.load("smg_hallway")
    log = simulate(sc, "naive")   # straight lines at full speed, the robots ignore each other
    results = benchmark.compute(log, benchmark.solo_runs(sc, "naive", log), sc.gap_width)
    assert results["path_deviation"] == 0 and results["delay_solo"] == 0
    assert np.isclose(results["delta_v_sum"], 2.0)   # 0 -> 1 m/s, then 1 -> 0 m/s
    assert np.isclose(results["makespan_ratio"], log.arrival_time.max() / log.arrival_time.min())
    assert np.isclose(results["flow_rate"], 2 / (4.0 * log.arrival_time.max()))
    assert np.isclose(benchmark.hausdorff(np.array([[0, 0], [1, 0]]), np.array([[0, 0], [1, 2]])), 2.0)


# ---------------------------------------------------------------- planners

def test_every_planner_runs_on_every_scenario():
    PLANNERS["template"] = TemplatePlanner
    for name in scenario.available():
        sc = scenario.load(name)
        sc.t_max = 0.5   # short run: only checks that nothing fails
        for planner in PLANNERS:
            for model in MODELS:
                log = simulate(sc, planner, seed=0, model=model)
                assert log.pos.shape[1] == len(sc.robots)
    del PLANNERS["template"]


def test_naive_collides():
    results = run("corridor_2", "naive")
    assert results["collisions_robot"] == 1
    assert results["collisions_wall"] == 0
    assert results["arrived_rate"] == 1.0
    assert run("crossing_4", "naive")["collisions_robot"] > 0


def test_prioritized_succeeds_everywhere():
    for name in scenario.available():
        if (name, "prioritized") not in KNOWN_FAILURES:
            assert run(name, "prioritized")["success"]


def test_orca_succeeds():
    for name in ("corridor_2", "crossing_4", "circle_swap_8"):
        assert run(name, "orca")["success"]


def test_mpc_planners_succeed_in_corridor():
    for planner in ("mpc_cv", "ibr_mpc"):
        assert run("corridor_2", planner)["success"]


def test_mpc_cbf_succeeds_everywhere():
    for name in scenario.available():
        if (name, "mpc_cbf") in KNOWN_FAILURES:
            continue
        results = run(name, "mpc_cbf")
        assert results["success"]
        assert results["min_clearance"] >= MpcCbfPlanner.defaults["margin"] - 1e-3


def test_mpc_cbf_finds_narrow_passages():
    for name, n_gates in {"doorway_4": 1, "corridor_2": 0, "crossing_4": 0, "circle_swap_8": 0}.items():
        sc = scenario.load(name)
        for planner in create_planners(sc.build_world(), "mpc_cbf", None, sc.t_max):
            assert len(planner.gates) == n_gates


def test_ibr_with_one_round_is_mpc_cv():
    a = simulate("crossing_4", "mpc_cv", seed=1)
    b = simulate("crossing_4", "ibr_mpc", seed=1, params={"K": 1})
    assert np.array_equal(a.pos, b.pos)


# ---------------------------------------------------------------- MPC

def test_mpc_respects_dynamics_and_avoids_obstacle():
    horizon, dt, v_max, safe_dist = 20, 0.1, 1.0, 0.6
    solver = MpcSolver(horizon, dt, 1, 1, MpcCvPlanner.defaults)
    p, v, target = np.zeros(2), np.zeros(2), np.array([2.0, 0.0])
    obstacle = constant_velocity(np.array([1.0, 0.05]), np.zeros(2), horizon, dt)
    plan = solver.solve(p, v, target, v_max, [(obstacle, safe_dist)], [],
                        straight_plan(p, target, v_max, horizon, dt))

    assert np.allclose(np.diff(plan.positions, axis=0), dt * plan.velocities, atol=1e-3)
    assert np.linalg.norm(plan.velocities, axis=1).max() <= v_max + 1e-3
    assert np.linalg.norm(plan.positions - obstacle, axis=1).min() >= safe_dist - 1e-2


if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_"):
            function()
            print("ok ", name)

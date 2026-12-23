"""Run one episode: one scenario, one planner, one seed."""

import time

import scenario as scenario_module
from logger import RunLog
from planners import PlannerContext, make_planner


def create_planners(world, planner_name, params, t_max):
    """One planner per robot, ready to run."""
    fleet = []
    for robot in world.robots:
        fleet.append({"id": robot.id, "start": robot.start.copy(), "goal": robot.goal.copy(), "spec": robot.spec})

    shared = {}
    planners = []
    for robot in world.robots:
        planner = make_planner(planner_name, params)
        planner.reset(PlannerContext(
            robot_id=robot.id, spec=robot.spec, start=robot.start.copy(), goal=robot.goal.copy(),
            static_map=world.map, dt=world.dt, fleet=fleet, shared=shared, t_max=t_max))
        planners.append(planner)
    return planners


def simulate(scenario, planner_name, seed=0, model=None, params=None):
    """Simulate until every robot has arrived or the timeout is reached.

    scenario: a Scenario, or the name of a scenario file
    Returns the RunLog of the episode.
    """
    if isinstance(scenario, str):
        scenario = scenario_module.load(scenario)
    world = scenario.build_world(seed, model)
    planners = create_planners(world, planner_name, params, scenario.t_max)
    log = RunLog(scenario.name, planner_name, seed, world, scenario.t_max)

    n_steps = int(round(scenario.t_max / world.dt))
    for step in range(n_steps):
        if world.all_arrived:
            break

        # all the robots decide from the same state, then they all move together
        controls = {}
        solve_times = {}
        for robot in world.robots:
            if not robot.arrived:
                obs = world.observe(robot.id)
                start_time = time.perf_counter()
                controls[robot.id] = planners[robot.id].compute_control(obs)
                solve_times[robot.id] = time.perf_counter() - start_time

        applied = world.step(controls)
        log.record_step(applied, solve_times)
        log.record_state(world)

    for i, planner in enumerate(planners):
        if planner.path_to_draw is not None:
            log.paths[i] = planner.path_to_draw
    log.finish(world)
    return log

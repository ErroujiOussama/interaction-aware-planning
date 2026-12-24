# Social Mini-Games benchmark

Base of comparison with published methods: the doorway, hallway and intersection of
[SMGLib](https://github.com/CRAL-UVA/SMGLib) (Chandra et al., survey: arXiv 2508.13459, Autonomous Robots 2026).

    python run_benchmark.py             # 9 scenarios x 6 planners x 10 seeds -> results/benchmark.csv
    python run_benchmark.py --tables    # only the tables, with the published values

## Scenarios (`scenarios/`, 2 robots unless noted)

| Scenario | Geometry | Robot |
|---|---|---|
| `smg_doorway`, `smg_hallway`, `smg_intersection` | released code of SMGLib (commit 2e901ae): 4 m wide passages, same starts and goals | 0.3 m, 1 m/s |
| `tb3_doorway` | DT-CBF paper (arXiv 2308.10966, section 6.2): 0.5 m door, both robots 1.8 m away on the same side | TurtleBot3, 0.22 m/s |
| `tb3_intersection` | same paper: arms between 1.5 and 2 m (1.6 m here) | TurtleBot3 |
| `tb3_hallway` | 1 m wide. **Our choice**, the papers give no width | TurtleBot3 |
| `tb3_doorway_4`, `tb3_hallway_4`, `tb3_intersection_4` | the same with 4 robots: two per side, two per direction, one per arm | TurtleBot3 |

The disc of the TurtleBot3 (0.195 m) contains the whole robot around the control point of the ROS 2 node.

## Metrics (`src/simulator/benchmark.py`)

Success, collision and deadlock rates, average ΔV, path deviation (Hausdorff distance to the path of the
robot alone), makespan ratio (last / first), flow rate N / (z T), and the delay compared with the robot alone.
The metrics of `metrics.py` do not change.

## Limits of the comparison with the published table

- The published values are the table 3 of the DT-CBF paper. It does not give the size, the speed nor the exact
  starts of its simulated robots: compare the orders of magnitude, not the decimals.
- Makespan ratio and success do not depend on the scale. ΔV depends on the speed and on the time step.
- The table has a makespan ratio of 0.71 (GBPPlanner, intersection), impossible with last / first: that value
  was computed in another way.
- The flow rate printed by SMGLib uses z = 0.8 for its doorway and its intersection, and 1.0 for its hallway,
  while the passages of its code are 4 m wide. We use the real width, so do not compare with that number.
- The methods of SMGLib were not run here.

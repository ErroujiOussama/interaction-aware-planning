# Comparison campaign (2D simulator)

## Experiment grid

| Factor | Values |
|---|---|
| Method | naive (sanity check), prioritized, orca, mpc_cv, ibr_mpc, mpc_cbf |
| Scenario | corridor_2, crossing_4, doorway_4, circle_swap_{4,8,16} |
| Seeds | 10 per cell (noise on the start positions) |
| Ablation (IBR-MPC) | K ∈ {1, 2, 3, 5} with H = 20; H ∈ {10, 20, 30} with K = 3; on crossing_4, doorway_4, circle_swap_8 |

6 methods × 6 scenarios × 10 seeds = 360 runs, plus 210 runs for the ablation.
Single integrator, default parameters of the planners, timeout 40 s.

## Run

```
python run_campaign.py               # comparison -> results/campaign.csv and results/logs
python run_campaign.py --plan-time   # offline planning time of prioritized -> results/plan_time.csv
python run_campaign.py --ablation    # K and H of IBR-MPC -> results/ablation.csv
python make_figures.py               # figures/, results_table.tex, figures/gifs (add --no-gif to skip the animations)
```

`--workers` sets the number of runs in parallel (default 6; the last campaign used 10 on 12 cores).
Computation times are measured with runs in parallel, so they are higher than for a single run.

## Metrics (see `src/simulator/metrics.py`)

Success rate · collisions + minimum distance · travel time (mean, makespan) · delay vs straight line · **Jain fairness index** on delays · computation time per step (mean, p95, max) · smoothness · deadlock rate.

## Outputs

- `results/campaign.csv`, `ablation.csv`, `plan_time.csv`: one row per run; `results/logs`: log of each comparison run
- the figures do not show `mpc_cbf` yet
- `figures/fig_trajectories`: seed 0 of each method on 4 scenarios
- `figures/fig_metrics`, `fig_safety`, `fig_scaling`, `fig_ablation`: median and quartiles over the seeds
- `figures/results_table.tex`: mean ± std, used by the report

## Main results (last campaign, 10 seeds)

- prioritized: 100 % success everywhere, no collision, but slow in the corridor (22.6 s against 12.2 s for the MPC planners) and unfair in the corridor and the crossing (Jain 0.51 and 0.58).
- orca: no collision; stuck in the doorway in 4 runs out of 10; under 1 ms per step.
- mpc_cv, ibr_mpc: 100 % in the doorway since they only aim at visible points (20 % before, 23 Dec 2026); one collision for mpc_cv in circle_swap_8; collisions with 16 robots.
- mpc_cbf: 100 % success everywhere, no collision, 4 to 6 ms per step.
- ibr_mpc: 53–356 ms per step, above the 100 ms step everywhere except the corridor.

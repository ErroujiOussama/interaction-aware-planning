#!/bin/bash
# Run every planner in every scenario, without any window, then print the metrics.
#
#   ./run_all.sh            seed 0
#   ./run_all.sh 0 1 2      several seeds
#
# The runs that already have a log are skipped.

cd "$(dirname "$(realpath "$0")")"
seeds=${@:-0}
mkdir -p results/logs

for seed in $seeds; do
    for scenario in corridor_2 crossing_4 doorway_4 circle_swap_4 circle_swap_8; do
        for planner in naive prioritized orca mpc_cv ibr_mpc mpc_cbf; do
            if [ -f "results/logs/${scenario}__${planner}__s${seed}.json" ]; then
                continue
            fi
            echo "$scenario $planner seed $seed"
            ros2 launch multi_robot_nav multi_robot.launch.py gui:=false \
                scenario:=$scenario planner:=$planner seed:=$seed > results/last_run.txt 2>&1
            pkill -9 -f "gz sim" || true   # no simulator must remain for the next run
        done
    done
done

python3 summary.py

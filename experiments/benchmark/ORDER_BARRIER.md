# Order barrier: passing order at a narrow passage for MPC-CBF

Addition to `mpc_cbf` (`src/simulator/planners/mpc_cbf.py`, parameter `order`). It removes the deadlock of
robots that arrive at a door **from the same side**, without communication.

## Problem

With the safety constraint alone, two robots that push towards the same door stop each other: each one respects
its half of the barrier, zero velocity becomes the solution of both problems, and nobody enters.
Chandra et al. (arXiv:2308.10966) break this symmetry by scaling the velocities (`v1 >= zeta v2`), and give the
scaling for three robots empirically. Here the order is on the **position**, for any number of robots.

## Method

`G` is the part of the path that is too narrow for two robots, `d_i` the distance of robot `i` to `G`.

1. **Order.** `i` is before `j` if `d_i < d_j`. Ties: on the same side (difference below `tie`) the coordinates in
   the common map decide; between the two sides (below `side_tie`) the direction of travel decides, because noise
   cannot change it. Each robot computes the order from the positions that it measures, without memory: a version
   that remembered the first decision could keep two leaders that disagree face to face.
2. **Order barrier.** For each robot `i` before it on its side, robot `j` keeps
   `h_ij = d_j - d_i - order_gap >= 0` with one linear constraint on its next velocity,
   where `n_j` is the direction from `j` to `G`:

       n_j . u_j <= gamma max(h_ij, 0) / (2 dt)

3. **Waiting places.** The robots that wait for the other side form two lines beside the exit.
4. **Horizon margin.** Where two robots can pass each other, the margin of the horizon is reduced to what the
   width allows, otherwise the prediction asks for an impossible distance and a robot reverses.

## Properties

Single integrator, exact measurements, all the robots use the method, `0 < gamma <= 1`, `G` convex.

**1. Always feasible.** `u = 0` satisfies the speed, wall, safety and order constraints of the first step, and the
constraints of the horizon between robots have a slack. So the order barrier never makes the problem infeasible.

**2. Safety is unchanged.** The order barrier only adds constraints. With `s = |p_i - p_j| - (r_i + r_j + margin)`
and each robot limited to `gamma s / (2 dt)` towards the other, projecting the motion on the line between them gives
`s[k+1] >= (1 - gamma) s[k]`: if `s >= 0` at the start, it stays so.

**3. The order is kept.** `d_j` is a convex function, so `d_j[k+1] >= d_j[k] - dt n_j . u_j >= d_j[k] - gamma h/2`
when `h = h_ij[k] >= 0`. If the robot in front moves back by at most `gamma h/2` in the step, then
`h[k+1] >= (1 - gamma) h[k] >= 0`. The set `h_ij >= 0` is forward invariant: the order cannot be reversed.
This is per robot in front; the order itself can change when a robot goes away from the door.
When `h < 0` at the start (robots side by side), robot `j` cannot come closer to `G`, and `h` grows as `i` advances.

**4. Everybody passes (sketch, under assumptions).** Assume that (a) all the robots find the same order, (b) the
waiting robots stay farther than `r_i + r_j + margin + epsilon` from the way of the first robot, and (c) no robot stops for good in
the way. Then the first robot always has a speed limit of at least `gamma epsilon / (2 dt)` along its path, so it
passes in finite time. The number of robots that have not passed decreases by one; by induction, `N` robots pass in
finite time.

This is not a complete proof of liveness: (b) comes from the choice of the waiting places and is checked in
simulation only. With noise, two robots may disagree on the order near the limit of a tie; the safety constraint does
not depend on the order.

## Results

2D simulator, seeds not used to design the method (100-105 without the order, 200-209 with it):

| Scenario | without order | with order | last robot |
|---|---|---|---|
| `tb3_doorway` | 0/6 | 10/10 | 22.9 s |
| `tb3_doorway_4` | 1/6 | 10/10 | 42.4 s |
| `tb3_hallway_4` | 5/6 | 10/10 | 20.9 s |
| `tb3_hallway`, `tb3_intersection`, `tb3_intersection_4` | - | 30/30 | |
| `tb3_doorway_6` | - | 2/2 | 53.3 s |

No collision, and the nine other scenarios still succeed (2 seeds each). With unicycles, noise on the neighbors (0.02 m, 0.03 m/s,
different for each robot) and a delay of 0.2 s: 12/12 on seeds 200-203 of the two doorways and the 4-robot hallway.

Gazebo, TurtleBot3 with lidar (the robots only see each other with their sensors), time of the last robot:

| Scenario | Success | Time |
|---|---|---|
| `tb3_doorway` | 4/4 | 21.3 to 22.2 s |
| `tb3_doorway_4` | 4/4 | 41.0 to 53.4 s |
| `tb3_hallway`, `tb3_hallway_4` | 1/1 each | 16.5 s, 19.9 s |
| `tb3_intersection`, `tb3_intersection_4` | 1/1 each | 18.9 s, 19.3 s |

Before this change, the single run of `tb3_doorway_4` in Gazebo also succeeded, in 47.3 s: with so few runs, Gazebo
shows that the method works with real sensing, not that it is faster.

## Limits

- In the slowest Gazebo run (53.4 s), a waiting robot hesitates near the exit for about 12 s.
- It needs the common map, and robots that all follow the same rule.
- A robot parked at its goal in a passage blocks it for good.
- Liveness is not proven (see property 4).

## Related work

A passing order combined with barrier functions is not new. This is an adaptation to robots in free space.

- W. Xiao, C. G. Cassandras, *Decentralized optimal merging control for connected and automated vehicles on curved roads*,
  CDC 2021: first-in-first-out order at a merging point, and safety kept by barrier functions on the distances along the lanes.
  A coordinator gives the order and the vehicles communicate. Here each robot finds the order from what it measures.
- G. Rostomyan, K. Savla, P. A. Ioannou, *A coupled control barrier function approach to deadlock-free multi-robot conflict
  resolution*, [arXiv:2611.16218](https://arxiv.org/abs/2611.16218), 2026: yielding preferences in the cost of a QP, without
  a fixed order, and conditions that exclude deadlocks for N robots on given corridor routes.
- R. Chandra et al., [arXiv:2308.10966](https://arxiv.org/abs/2308.10966): order obtained by scaling the velocities.
- J. Grover, C. Liu, K. Sycara, *Deadlock analysis and resolution for multi-robot systems*,
  [arXiv:1911.09146](https://arxiv.org/abs/1911.09146): analysis of the deadlocks of barrier functions for two and three robots.

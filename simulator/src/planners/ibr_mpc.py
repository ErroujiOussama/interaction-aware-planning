"""IBR-MPC: iterated best response between MPC robots (decentralized, without communication).

MPC-CV supposes that the neighbors ignore the robot. Here, the robot supposes
that its closest neighbors also plan with an MPC and react to it. They play a
game, solved by iterated best response:

    round 1:       the neighbors keep their velocity, and the robot plans against them (= MPC-CV)
    rounds 2 to K: each player plans against the latest plans of the others,
                   then the robot plans against the new plans of the players

The robot solves the MPC of its neighbors itself. It does not know their goals:
it supposes that they want to continue in their current direction.

References: Spica et al. 2018, Wang et al. 2019.
"""

import numpy as np

from planners.mpc_core import straight_plan
from planners.mpc_cv import MpcCvPlanner


class IbrMpcPlanner(MpcCvPlanner):
    defaults = dict(MpcCvPlanner.defaults)
    defaults["K"] = 3          # number of rounds
    defaults["n_game"] = 2     # number of neighbors that play; the others keep their velocity
    defaults["alpha"] = 0.7    # part of the new plan when a player updates its plan
    defaults["tol"] = 0.05     # [m] stop when no plan moves more than this

    def reset(self, ctx):
        super().reset(ctx)
        self.player_plans = {}   # last plan of each player, to start the next search

    def player_target(self, nb, v_max):
        """Point in front of a neighbor, at one horizon of distance."""
        speed = np.linalg.norm(nb.v)
        if speed < 0.1:
            return nb.p
        return nb.p + nb.v / speed * v_max * self.params["H"] * self.ctx.dt

    def plan_player(self, obs, player, neighbors, positions):
        """Best response of a neighbor to the latest positions planned by all the others."""
        margin = self.params["margin"]
        obstacles = [(positions[obs.robot_id], player.radius + obs.spec.radius + margin)]
        for nb in neighbors:
            if nb.id != player.id:
                obstacles.append((positions[nb.id], player.radius + nb.radius + margin))

        v_max = obs.spec.v_max   # the neighbors are supposed to be as fast as the robot
        target = self.player_target(player, v_max)
        guess = self.player_plans.get(player.id)
        if guess is None:
            guess = straight_plan(player.p, target, v_max, self.params["H"], self.ctx.dt)
        plan = self.solver.solve(player.p, player.v, target, v_max, obstacles,
                                 self.halfplanes(player.p, player.radius), guess)
        if plan is not None:
            self.player_plans[player.id] = plan
        return plan

    def compute_control(self, obs):
        target = self.local_target(obs)
        neighbors = self.close_neighbors(obs)
        players = neighbors[:self.params["n_game"]]
        alpha = self.params["alpha"]

        # the plans of the previous time step are moved by one step; those of the old players are forgotten
        player_ids = [player.id for player in players]
        self.player_plans = {i: plan.shifted() for i, plan in self.player_plans.items() if i in player_ids}

        # round 1: same as MPC-CV
        positions = {nb.id: self.predict(nb) for nb in neighbors}
        plan = self.plan_robot(obs, target, neighbors, positions, self.first_guess(obs, target))

        for round_number in range(2, self.params["K"] + 1):
            if plan is None or len(players) == 0:
                break
            positions[obs.robot_id] = plan.positions
            largest_change = 0.0

            for player in players:
                player_plan = self.plan_player(obs, player, neighbors, positions)
                if player_plan is not None:
                    old = positions[player.id]
                    new = (1 - alpha) * old + alpha * player_plan.positions
                    positions[player.id] = new
                    largest_change = max(largest_change, np.abs(new - old).max())

            new_plan = self.plan_robot(obs, target, neighbors, positions, plan)
            if new_plan is None:
                break
            largest_change = max(largest_change, np.abs(new_plan.positions - plan.positions).max())
            plan = new_plan
            if largest_change < self.params["tol"]:
                break

        return self.apply(obs, plan)

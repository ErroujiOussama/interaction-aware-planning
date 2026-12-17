"""Template of a planner: follows the A* path and ignores the other robots.

To write a new planner: copy this file, rename the class, add the avoidance of
the neighbors in compute_control, then add the class to planners/__init__.py.
"""

import numpy as np

from planners.base import Planner
from planners.common import GlobalPath, track_point
from robot import SINGLE_INTEGRATOR


class TemplatePlanner(Planner):
    defaults = {
        "lookahead": 1.0,   # [m] distance of the local target on the A* path
    }

    def reset(self, ctx):
        super().reset(ctx)
        self.path = GlobalPath(ctx.static_map, ctx.start, ctx.goal, ctx.spec.radius)
        self.path_to_draw = self.path.points

    def compute_control(self, obs):
        target = self.path.lookahead(obs.p, self.params["lookahead"])
        direction = target - obs.p
        v_pref = obs.spec.v_max * direction / max(np.linalg.norm(direction), 1e-9)

        # TODO: use obs.neighbors (id, p, v, radius) to choose a safe velocity
        v_new = v_pref

        if obs.spec.model == SINGLE_INTEGRATOR:
            return v_new
        return track_point(obs, obs.p + v_new, slow_down=False)

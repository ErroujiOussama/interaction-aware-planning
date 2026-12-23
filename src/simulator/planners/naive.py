"""Naive planner: straight to the goal, without looking at the walls or at the other robots.

It is the sanity check of the simulator: two robots in corridor_2 must collide once.
"""

from planners.base import Planner
from planners.common import track_point


class NaivePlanner(Planner):

    def compute_control(self, obs):
        return track_point(obs, obs.goal)

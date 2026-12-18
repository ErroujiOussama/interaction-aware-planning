"""List of the planners. To add one: copy template.py, then add its class here."""

from planners.base import Planner, PlannerContext  # noqa: F401
from planners.ibr_mpc import IbrMpcPlanner
from planners.mpc_cbf import MpcCbfPlanner
from planners.mpc_cv import MpcCvPlanner
from planners.naive import NaivePlanner
from planners.orca import OrcaPlanner
from planners.prioritized import PrioritizedPlanner

PLANNERS = {
    "naive": NaivePlanner,
    "prioritized": PrioritizedPlanner,
    "orca": OrcaPlanner,
    "mpc_cv": MpcCvPlanner,
    "ibr_mpc": IbrMpcPlanner,
    "mpc_cbf": MpcCbfPlanner,
}


def make_planner(name, params=None):
    if name not in PLANNERS:
        raise KeyError(f"unknown planner {name!r}. Available: {', '.join(PLANNERS)}")
    return PLANNERS[name](params)

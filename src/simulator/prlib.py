"""Access to the PythonRobotics library (git submodule in third_party).

PythonRobotics is a collection of scripts, not an installable package: its
folder is added to the Python path and the parts used here are imported.

- AStarPlanner             PathPlanning/AStar (path on a grid)
- Grid, Position           PathPlanning/TimeBasedPathPlanning (reservation table)
- SafeIntervalPathPlanner  PathPlanning/TimeBasedPathPlanning (search in space and time)
- PathFinderController     PathTracking/move_to_pose (unicycle tracking)
- angle_mod                utils/angle.py
"""

import contextlib
import io
import pathlib
import sys

PR_ROOT = pathlib.Path(__file__).resolve().parents[2] / "third_party" / "PythonRobotics"

if not (PR_ROOT / "PathPlanning").is_dir():
    raise ImportError(
        f"PythonRobotics not found at {PR_ROOT}.\n"
        "Run:  git submodule update --init third_party/PythonRobotics"
    )
sys.path.insert(0, str(PR_ROOT))

from PathPlanning.AStar import a_star  # noqa: E402
from PathPlanning.AStar.a_star import AStarPlanner  # noqa: E402, F401
from PathPlanning.TimeBasedPathPlanning.GridWithDynamicObstacles import Grid, Position  # noqa: E402, F401
from PathPlanning.TimeBasedPathPlanning.SafeInterval import SafeIntervalPathPlanner  # noqa: E402, F401
from PathTracking.move_to_pose.move_to_pose import PathFinderController  # noqa: E402, F401
from utils.angle import angle_mod  # noqa: E402, F401

a_star.show_animation = False


def quiet():
    """Hide the messages printed by the library:  with quiet(): ..."""
    return contextlib.redirect_stdout(io.StringIO())

"""Access to the code of the 2D simulator (planners, scenarios, metrics).

The folder is found from the position of this file in the project. It can also
be given with the environment variable SIMULATOR_2D.
"""

import os
import pathlib
import sys

PROJECT = pathlib.Path(__file__).resolve().parents[3]
SIMULATOR = pathlib.Path(os.environ.get("SIMULATOR_2D", PROJECT / "src" / "simulator"))

if not (SIMULATOR / "simulation.py").exists():
    raise ImportError(f"2D simulator not found in {SIMULATOR}. Build the package with "
                      "'colcon build --symlink-install', or set the variable SIMULATOR_2D.")
sys.path.insert(0, str(SIMULATOR))

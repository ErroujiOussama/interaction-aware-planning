"""Colour of each robot, the same in Gazebo (LED and goal flag) and in RViz."""

# Okabe-Ito palette, readable by colour-blind people
COLORS = [(0, 114, 178), (213, 94, 0), (0, 158, 115), (204, 121, 167),
          (230, 159, 0), (86, 180, 233), (120, 94, 240), (90, 90, 90)]


def robot_color(i):
    """(r, g, b) of robot i, each in [0, 1]."""
    return tuple(c / 255 for c in COLORS[i % len(COLORS)])


def rviz_color(i):
    """Colour of robot i in the format of RViz, for example "0; 114; 178"."""
    return "; ".join(str(c) for c in COLORS[i % len(COLORS)])

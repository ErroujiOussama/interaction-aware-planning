"""Banner of the README, drawn as vectors: four robots on the two sides of a narrow door.

    python make_banner.py    # -> banner_light.svg, banner_dark.svg (needs NumPy, SciPy and Matplotlib)
"""

import math
import pathlib

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from matplotlib.textpath import TextPath
from scipy.spatial import ConvexHull

HERE = pathlib.Path(__file__).resolve().parent
W, H = 1600, 560
SCALE, CENTER = 146, (1072, 318)               # [px/m], place of the middle of the door
YAW, PITCH = math.radians(-17), math.radians(37)
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]   # the robots of the animations
THEMES = {
    "light": dict(back="#F6F8FA", floor="#FFFFFF", side="#D5DBE2", grid="#E6EAEE", ink="#1C222B", soft="#5B6572",
                  top="#5A6878", face="#465262", end="#37414F", shadow="#1C222B", dark="#20252C", tint=0.80),
    "dark": dict(back="#0D1117", floor="#1B222C", side="#10151C", grid="#2A333F", ink="#F0F3F6", soft="#9BA6B2",
                 top="#8593A3", face="#67758A", end="#515D70", shadow="#000000", dark="#0B0E12", tint=0.62),
}


def project(points):
    """World (x, y, z) in metres to the picture: orthographic view from above, turned by YAW."""
    x, y, z = np.atleast_2d(np.asarray(points, float)).T
    u, depth = x * math.cos(YAW) - y * math.sin(YAW), x * math.sin(YAW) + y * math.cos(YAW)
    return np.stack([CENTER[0] + SCALE * u, CENTER[1] - SCALE * (depth * math.sin(PITCH) + z * math.cos(PITCH))], axis=1)


def mix(a, b, t):
    """Colour between a (t = 0) and b (t = 1)."""
    a, b = ([int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in (a, b))
    return "#" + "".join(f"{round(p + t * (q - p)):02X}" for p, q in zip(a, b))


def path(points, close=True):
    return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points) + ("Z" if close else "")


def shape(points, fill, extra=""):
    return f'<path d="{path(points)}" fill="{fill}" {extra}/>'


def circle(x, y, z, r, n=72):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([x + r * np.cos(a), y + r * np.sin(a), np.full(n, z)], axis=1)


def hull(points):
    p = project(points)
    return p[ConvexHull(p).vertices]


def cylinder(x, y, z0, z1, r, side, top):
    return shape(hull(np.vstack([circle(x, y, z0, r), circle(x, y, z1, r)])), side) + shape(project(circle(x, y, z1, r)), top)


def box(x0, y0, x1, y1, z1, t):
    """Wall: the three faces that are seen from this side."""
    top = [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    front = [(x0, y0, 0), (x1, y0, 0), (x1, y0, z1), (x0, y0, z1)]
    x = x0 if YAW < 0 else x1
    side = [(x, y0, 0), (x, y1, 0), (x, y1, z1), (x, y0, z1)]
    return shape(project(side), t["face"]) + shape(project(front), t["end"]) + shape(project(top), t["top"])


def wheel(x, y, heading, side, t):
    """Vertical disc on one side of the robot (side = 1: left)."""
    r, width, a = 0.105, 0.07, np.linspace(0, 2 * np.pi, 40, endpoint=False)
    forward, left = np.array([math.cos(heading), math.sin(heading)]), np.array([-math.sin(heading), math.cos(heading)])
    faces = []
    for offset in (0.215, 0.215 + width):
        xy = np.array([x, y]) + side * offset * left + r * np.cos(a)[:, None] * forward
        faces.append(np.column_stack([xy, r + r * np.sin(a)]))
    seen = faces[1] if side * (left[0] * math.sin(YAW) + left[1] * math.cos(YAW)) < 0 else faces[0]
    hub = seen.mean(axis=0) + 0.45 * (seen - seen.mean(axis=0))
    return (shape(hull(np.vstack(faces)), t["dark"]) + shape(project(seen), mix(t["dark"], "#FFFFFF", 0.16))
            + shape(project(hub), mix(t["dark"], "#FFFFFF", 0.38)))


def robot(x, y, heading, color, t):
    """TurtleBot3 Burger, simplified: three plates on posts, two wheels, lidar."""
    left = np.array([-math.sin(heading), math.cos(heading)])
    far = 1 if left[0] * math.sin(YAW) + left[1] * math.cos(YAW) > 0 else -1
    parts = [shape(project(circle(x + 0.07, y - 0.03, 0, 0.31)), t["shadow"], 'opacity="0.16"')]
    parts.append(wheel(x, y, heading, far, t))
    light, deep = mix(color, "#FFFFFF", 0.22), mix(color, "#000000", 0.22)
    levels = [0.07, 0.235, 0.40, 0.565]
    for k, z in enumerate(levels):
        parts.append(cylinder(x, y, z, z + 0.035, 0.22, deep, light if k == len(levels) - 1 else color))
        if k < len(levels) - 1:
            for a in sorted(np.arange(4) * math.pi / 2 + math.pi / 4 + heading, key=lambda a: -math.sin(a + YAW)):   # posts
                parts.append(cylinder(x + 0.165 * math.cos(a), y + 0.165 * math.sin(a), z + 0.035, levels[k + 1], 0.02,
                                      t["dark"], t["dark"]))
    parts.append(wheel(x, y, heading, -far, t))
    parts.append(cylinder(x, y, 0.60, 0.72, 0.115, t["dark"], mix(t["dark"], "#FFFFFF", 0.25)))
    front = np.array([x, y]) + 0.155 * np.array([math.cos(heading), math.sin(heading)])   # where it looks
    parts.append(shape(project(circle(*front, 0.601, 0.032)), "#FFFFFF"))
    return "".join(parts)


def bezier(points, n=60):
    p, s = np.asarray(points, float), np.linspace(0, 1, n)[:, None]
    return (1 - s) ** 3 * p[0] + 3 * (1 - s) ** 2 * s * p[1] + 3 * (1 - s) * s ** 2 * p[2] + s ** 3 * p[3]


def route(start, goal, lane):
    """From the robot to its goal, through the door."""
    way = np.sign(goal[0])
    a = bezier([start, (start[0] + way * 0.75, start[1]), (-way * 0.75, lane), (0, lane)])
    b = bezier([(0, lane), (way * 2.3, lane), (way * 1.75, goal[1] * 0.75), goal])
    return np.vstack([a, b[1:]])


def goal_mark(x, y, color, t):
    pale = mix(color, t["floor"], t["tint"])
    flag = [(x, y, 0.62), (x + 0.30, y, 0.53), (x, y, 0.44)]
    pole = project([(x, y, 0), (x, y, 0.64)])
    return (shape(project(circle(x, y, 0, 0.27)), pale, f'stroke="{color}" stroke-width="3"')
            + f'<path d="{path(pole, False)}" stroke="{t["soft"]}" stroke-width="4" stroke-linecap="round"/>'
            + shape(project(flag), color, f'stroke="{color}" stroke-width="2" stroke-linejoin="round"'))


def text(x, y, string, size, color, weight="normal", middle=False):
    """Text as outlines: the same on every computer."""
    outline = TextPath((0, 0), string, size=size, prop=FontProperties(family="Segoe UI", weight=weight))
    if middle:
        x -= outline.get_extents().x0 + outline.get_extents().width / 2
    d, points = [], iter(zip(outline.vertices, outline.codes))
    for v, code in points:
        if code == Path.CLOSEPOLY:
            d.append("Z")
            continue
        n = {Path.CURVE3: 1, Path.CURVE4: 2}.get(code, 0)
        control = [v] + [next(points)[0] for _ in range(n)]
        letter = {Path.MOVETO: "M", Path.LINETO: "L", Path.CURVE3: "Q", Path.CURVE4: "C"}[code]
        d.append(letter + " ".join(f"{x + p[0]:.2f} {y - p[1]:.2f}" for p in control))
    return f'<path d="{"".join(d)}" fill="{color}"/>'


def banner(t):
    X, Y, GAP, THICK, WALL = 3.15, 1.45, 0.36, 0.07, 0.62
    starts = [(-1.25, 0.72), (-1.25, -0.72), (1.25, 0.72), (1.25, -0.72)]
    goals = [(2.7, 1.02), (2.7, -1.02), (-2.7, 1.02), (-2.7, -1.02)]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" '
           'aria-label="Four robots, two on each side of a narrow door">',
           f'<rect width="{W}" height="{H}" rx="18" fill="{t["back"]}"/>']
    corners = np.array([(-X, -Y), (X, -Y), (X, Y), (-X, Y)])
    out.append(shape(hull([(x, y, z) for x, y in corners for z in (0, -0.12)]), t["side"]))
    out.append(shape(project([(x, y, 0) for x, y in corners]), t["floor"]))
    lines = [[(k, -Y, 0), (k, Y, 0)] for k in np.arange(-3, 3.1, 0.5)] + [[(-X, k, 0), (X, k, 0)] for k in np.arange(-1, 1.1, 0.5)]
    out += [f'<path d="{path(project(line), False)}" stroke="{t["grid"]}" stroke-width="1.5"/>' for line in lines]
    out += [goal_mark(*goals[i], COLORS[i], t) for i in (0, 2)]
    for i, lane in enumerate((0.13, -0.13, 0.05, -0.05)):
        points = route(starts[i], goals[i], lane)
        line = project(np.column_stack([points, np.zeros(len(points))]))
        out.append(f'<path d="{path(line, False)}" fill="none" stroke="{COLORS[i]}" stroke-width="4.5" '
                   'stroke-dasharray="11 9" stroke-linecap="round"/>')
    out += [goal_mark(*goals[i], COLORS[i], t) for i in (1, 3)]
    heading = [math.atan2(-y * 0.55, -x) for x, y in starts]
    # from the back to the front; the left face of the wall is seen, so the robots of the left are in front of it
    out.append(robot(*starts[2], heading[2], COLORS[2], t))
    out.append(box(-THICK, GAP, THICK, Y, WALL, t))
    out.append(robot(*starts[0], heading[0], COLORS[0], t))
    out.append(robot(*starts[3], heading[3], COLORS[3], t))
    out.append(box(-THICK, -Y, THICK, -GAP, WALL, t))
    out.append(robot(*starts[1], heading[1], COLORS[1], t))
    x, y = project([(0, 0, 1.12)])[0]
    out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="34" fill="{t["ink"]}"/>')
    out.append(f'<path d="M{x - 11:.1f} {y + 30:.1f}L{x + 11:.1f} {y + 30:.1f}L{x:.1f} {y + 50:.1f}Z" fill="{t["ink"]}"/>')
    out.append(text(x, y + 17, "?", 48, t["back"], "bold", middle=True))
    for k, line in enumerate(("Interaction-aware", "multi-robot", "planning")):
        out.append(text(64, 234 + 66 * k, line, 60, t["ink"], "bold"))
    return "\n".join(out + ["</svg>\n"])


for name, theme in THEMES.items():
    (HERE / f"banner_{name}.svg").write_text(banner(theme), encoding="utf-8", newline="\n")
    print("saved", f"banner_{name}.svg")

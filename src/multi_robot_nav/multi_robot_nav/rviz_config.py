"""RViz configuration for any number of robots."""

import yaml

from multi_robot_nav.colors import rviz_color


def topic(name, latched=False):
    return {"Value": name, "Depth": 5, "History Policy": "Keep Last",
            "Durability Policy": "Transient Local" if latched else "Volatile",
            "Reliability Policy": "Reliable"}


def robot_displays(i):
    """Model, lidar, plan and detected neighbors of one robot."""
    color = rviz_color(i)
    name = f"robot_{i}"
    scan_topic = topic(f"/{name}/scan")
    scan_topic["Reliability Policy"] = "Best Effort"
    return {
        "Class": "rviz_common/Group", "Name": name, "Enabled": True,
        "Displays": [
            {"Class": "rviz_default_plugins/RobotModel", "Name": "Model", "Enabled": True,
             "Description Source": "Topic", "Description Topic": topic(f"/{name}/robot_description", latched=True)},
            {"Class": "rviz_default_plugins/LaserScan", "Name": "Lidar", "Enabled": True, "Topic": scan_topic,
             "Color Transformer": "FlatColor", "Color": color, "Style": "Flat Squares", "Size (m)": 0.04},
            {"Class": "rviz_default_plugins/Path", "Name": "Plan", "Enabled": True, "Topic": topic(f"/{name}/plan"),
             "Color": color, "Line Style": "Billboards", "Line Width": 0.04},
            {"Class": "rviz_default_plugins/MarkerArray", "Name": "Detected robots", "Enabled": i == 0,
             "Topic": topic(f"/{name}/detected_robots")},
        ],
    }


def make_rviz_config(n_robots, bounds):
    """Content of the .rviz file. The detected robots are only shown for robot 0 at first."""
    xmin, ymin, xmax, ymax = bounds
    displays = [{"Class": "rviz_default_plugins/MarkerArray", "Name": "Map", "Enabled": True,
                 "Topic": topic("/fleet/map", latched=True)}]
    displays += [robot_displays(i) for i in range(n_robots)]
    config = {
        "Panels": [{"Class": "rviz_common/Displays", "Name": "Displays"}],
        "Visualization Manager": {
            "Class": "",
            "Displays": displays,
            "Global Options": {"Fixed Frame": "map", "Background Color": "245; 245; 245", "Frame Rate": 30},
            "Tools": [{"Class": "rviz_default_plugins/MoveCamera"}],
            "Views": {"Current": {
                "Class": "rviz_default_plugins/Orbit", "Name": "Current View",
                "Distance": 1.5 * max(xmax - xmin, ymax - ymin), "Pitch": 1.2, "Yaw": -1.5708,
                "Focal Point": {"X": (xmin + xmax) / 2, "Y": (ymin + ymax) / 2, "Z": 0.0}}},
        },
        "Window Geometry": {"Width": 1200, "Height": 800},
    }
    return yaml.safe_dump(config, sort_keys=False)

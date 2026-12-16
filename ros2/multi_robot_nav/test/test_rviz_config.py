"""Test of the generated RViz configuration."""

import yaml

from multi_robot_nav.rviz_config import make_rviz_config


def test_one_group_per_robot():
    config = yaml.safe_load(make_rviz_config(3, (-1.0, -2.0, 3.0, 2.0)))
    displays = config["Visualization Manager"]["Displays"]
    assert [display["Name"] for display in displays] == ["Map", "robot_0", "robot_1", "robot_2"]

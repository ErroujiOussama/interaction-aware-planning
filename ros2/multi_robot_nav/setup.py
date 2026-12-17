from glob import glob

from setuptools import setup

package_name = "multi_robot_nav"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/urdf", glob("urdf/*.xacro")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="multi_robot_nav maintainers",
    maintainer_email="maintainers@example.com",
    description="Fleet of TurtleBot 2 with lidar in Gazebo, driven by the planners of the 2D simulator.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "robot_node = multi_robot_nav.robot_node:main",
            "monitor_node = multi_robot_nav.monitor_node:main",
        ],
    },
)

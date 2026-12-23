"""Conversion of a scenario of the 2D simulator into a Gazebo world."""

import numpy as np

from multi_robot_nav.colors import robot_color

WALL_HEIGHT = 0.6      # [m], higher than the lidar (0.18 m)
BORDER = 0.1           # [m] thickness of the walls around the arena

WORLD = """<?xml version="1.0"?>
<sdf version="1.9">
  <world name="fleet">
    <physics name="default" type="dart">
      <max_step_size>0.002</max_step_size>
      <real_time_factor>{real_time_factor}</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>

    <gui>
      <plugin filename="MinimalScene" name="3D View">
        <gz-gui>
          <property type="bool" key="showTitleBar">false</property>
          <property type="string" key="state">docked</property>
        </gz-gui>
        <engine>ogre2</engine>
        <scene>scene</scene>
        <ambient_light>0.6 0.6 0.6</ambient_light>
        <background_color>0.9 0.9 0.9</background_color>
        <camera_pose>{camera_x} {camera_y} {camera_z} 0 1.2 1.5708</camera_pose>
      </plugin>
      <plugin filename="GzSceneManager" name="Scene Manager">
        <gz-gui>
          <property type="bool" key="showTitleBar">false</property>
          <property type="string" key="state">floating</property>
          <property type="double" key="width">5</property>
          <property type="double" key="height">5</property>
        </gz-gui>
      </plugin>
      <plugin filename="InteractiveViewControl" name="Mouse">
        <gz-gui>
          <property type="bool" key="showTitleBar">false</property>
          <property type="string" key="state">floating</property>
          <property type="double" key="width">5</property>
          <property type="double" key="height">5</property>
        </gz-gui>
      </plugin>
      <plugin filename="WorldStats" name="Statistics">
        <gz-gui>
          <property type="bool" key="showTitleBar">false</property>
          <property type="string" key="state">floating</property>
          <property type="double" key="width">290</property>
          <property type="double" key="height">110</property>
          <anchors target="3D View">
            <line own="right" target="right"/>
            <line own="bottom" target="bottom"/>
          </anchors>
        </gz-gui>
        <sim_time>true</sim_time>
        <real_time_factor>true</real_time_factor>
      </plugin>
    </gui>

    <scene>
      <ambient>0.6 0.6 0.6 1</ambient>
      <background>0.9 0.9 0.9 1</background>
      <shadows>false</shadows>
    </scene>
    <light name="sun" type="directional">
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse>
      <specular>0.1 0.1 0.1 1</specular>
      <direction>-0.4 0.2 -0.9</direction>
    </light>

    <model name="ground">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>50 50</size></plane></geometry>
        </collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>50 50</size></plane></geometry>
          <material><ambient>0.85 0.85 0.83 1</ambient><diffuse>0.85 0.85 0.83 1</diffuse></material>
        </visual>
      </link>
    </model>
{walls}
  </world>
</sdf>
"""

WALL = """
    <model name="{name}">
      <static>true</static>
      <pose>{x:.4f} {y:.4f} {z:.4f} 0 0 {yaw:.5f}</pose>
      <link name="link">
        <collision name="collision">
          <geometry><box><size>{length:.4f} {width:.4f} {height:.4f}</size></box></geometry>
        </collision>
        <visual name="visual">
          <geometry><box><size>{length:.4f} {width:.4f} {height:.4f}</size></box></geometry>
          <material><ambient>0.45 0.5 0.55 1</ambient><diffuse>0.45 0.5 0.55 1</diffuse></material>
        </visual>
      </link>
    </model>"""


# Goal of a robot: arrival disc, pole and flag in the colour of the robot. Visibility flag 2: seen by the
# GUI only, the lidars have the visibility mask 1.
FLAG = """
    <model name="goal_{i}">
      <static>true</static>
      <pose>{x:.4f} {y:.4f} 0 0 0 0</pose>
      <link name="link">
        <visual name="disc">
          <pose>0 0 0.002 0 0 0</pose>
          <geometry><cylinder><radius>{radius:.3f}</radius><length>0.004</length></cylinder></geometry>
          <material><ambient>{color} 1</ambient><diffuse>{color} 1</diffuse><emissive>{glow} 1</emissive></material>
          <transparency>0.4</transparency>
          <visibility_flags>2</visibility_flags>
        </visual>
        <visual name="pole">
          <pose>0 0 0.45 0 0 0</pose>
          <geometry><cylinder><radius>0.015</radius><length>0.9</length></cylinder></geometry>
          <material><ambient>0.3 0.3 0.3 1</ambient><diffuse>0.3 0.3 0.3 1</diffuse></material>
          <visibility_flags>2</visibility_flags>
        </visual>
        <visual name="flag">
          <pose>0.165 0 0.78 0 0 0</pose>
          <geometry><box><size>0.3 0.01 0.2</size></box></geometry>
          <material><ambient>{color} 1</ambient><diffuse>{color} 1</diffuse><emissive>{glow} 1</emissive></material>
          <visibility_flags>2</visibility_flags>
        </visual>
      </link>
    </model>"""


def flag(i, goal, color, radius):
    return FLAG.format(i=i, x=goal[0], y=goal[1], radius=radius, color=sdf_color(color), glow=sdf_color(color, 0.6))


def sdf_color(color, scale=1.0):
    """"r g b" for SDF, with the components multiplied by scale."""
    return " ".join(f"{scale * c:.3f}" for c in color)


def wall(name, center, length, width, yaw=0.0):
    return WALL.format(name=name, x=center[0], y=center[1], z=WALL_HEIGHT / 2, yaw=yaw,
                       length=length, width=width, height=WALL_HEIGHT)


def arena_walls(bounds):
    """Four walls just outside the arena."""
    xmin, ymin, xmax, ymax = bounds
    x, y = (xmin + xmax) / 2, (ymin + ymax) / 2
    length, width = xmax - xmin + 2 * BORDER, ymax - ymin
    return [
        wall("wall_south", (x, ymin - BORDER / 2), length, BORDER),
        wall("wall_north", (x, ymax + BORDER / 2), length, BORDER),
        wall("wall_west", (xmin - BORDER / 2, y), BORDER, width),
        wall("wall_east", (xmax + BORDER / 2, y), BORDER, width),
    ]


def rectangle_wall(name, polygon):
    low, high = polygon.min(axis=0), polygon.max(axis=0)
    corners = np.array([[low[0], low[1]], [high[0], low[1]], [high[0], high[1]], [low[0], high[1]]])
    if not np.allclose(polygon, corners):
        raise ValueError("only the obstacles given as 'rects' can be converted to Gazebo")
    return wall(name, (low + high) / 2, high[0] - low[0], high[1] - low[1])


def make_world(static_map, real_time_factor=1.0, goals=(), goal_radius=0.25):
    """Content of the SDF file. goals: list of the goals of the robots, one flag each."""
    walls = arena_walls(static_map.bounds)
    for k, polygon in enumerate(static_map.polygons):
        walls.append(rectangle_wall(f"obstacle_{k}", polygon))
    for i, goal in enumerate(goals):
        walls.append(flag(i, goal, robot_color(i), goal_radius))

    xmin, ymin, xmax, ymax = static_map.bounds
    size = max(xmax - xmin, ymax - ymin)
    return WORLD.format(real_time_factor=real_time_factor, walls="".join(walls),
                        camera_x=(xmin + xmax) / 2, camera_y=(ymin + ymax) / 2 - 0.45 * size, camera_z=1.1 * size)

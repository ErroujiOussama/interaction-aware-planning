"""3D pictures of runs recorded in Gazebo. Started by render_runs.py, inside Blender:

    blender -b -P render_blender.py -- jobs.json

The poses are the exact ones published by Gazebo and the robots are the meshes of turtlebot3_description.
Only the look changes: colours, light, camera, and walls drawn lower than the 0.6 m of the simulation.
"""

import json
import math
import os
import pathlib
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector

WALL_HEIGHT = 0.12   # [m]
TRAIL = 12.0         # [s] length of the trail behind each robot
TRAIL_WIDTH = 0.05   # [m]
FLOOR, WALL, DARK = (0.80, 0.81, 0.82), (0.23, 0.28, 0.35), (0.025, 0.027, 0.03)


def linear(color):
    """sRGB to the linear colours of Blender."""
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in color)


def material(name, color, roughness=0.6, emission=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    shader = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = (*linear(color), 1)
    shader.inputs["Roughness"].default_value = roughness
    if emission:
        shader.inputs["Emission Color"].default_value = (*linear(color), 1)
        shader.inputs["Emission Strength"].default_value = emission
    return m


def trail_material(name, color):
    """Flat colour, lighter along the trail (attribute 'fade' of the mesh)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    nodes.clear()
    fade, mix = nodes.new("ShaderNodeAttribute"), nodes.new("ShaderNodeMix")
    fade.attribute_name = "fade"
    mix.data_type = "RGBA"
    colors = [socket for socket in mix.inputs if socket.type == "RGBA"]
    colors[0].default_value, colors[1].default_value = (*linear(FLOOR), 1), (*linear(color), 1)
    flat, out = nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeOutputMaterial")
    links.new(fade.outputs["Fac"], mix.inputs[0])
    links.new(next(socket for socket in mix.outputs if socket.type == "RGBA"), flat.inputs["Color"])
    links.new(flat.outputs[0], out.inputs["Surface"])
    return m


def add(obj, mat=None, parent=None, location=(0, 0, 0)):
    if obj.name not in bpy.context.scene.collection.all_objects:
        bpy.context.scene.collection.objects.link(obj)
    obj.location = location
    obj.parent = parent
    if mat is not None:
        if not obj.data.materials:
            obj.data.materials.append(None)
        obj.material_slots[0].link = "OBJECT"   # the robots share the meshes, not the colours
        obj.material_slots[0].material = mat
    return obj


def box(name, low, high, mat, bevel=0.0):
    mesh = bpy.data.meshes.new(name)
    b = bmesh.new()
    bmesh.ops.create_cube(b, size=1)
    for v in b.verts:
        v.co = Vector([(l + h) / 2 + c * (h - l) for l, h, c in zip(low, high, v.co)])
    b.to_mesh(mesh)
    b.free()
    obj = add(bpy.data.objects.new(name, mesh), mat)
    if bevel:
        modifier = obj.modifiers.new("bevel", "BEVEL")
        modifier.width, modifier.segments = bevel, 3
    return obj


def ring(name, inner, outer, z, mat, n=96):
    """Flat ring, or disc if inner is 0."""
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    points = [(r * math.cos(a), r * math.sin(a), 0) for r in (inner, outer) for a in angles]
    faces = [(i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n)] if inner else [tuple(range(n, 2 * n))]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    return add(bpy.data.objects.new(name, mesh), mat, location=(0, 0, z))


def load_mesh(path):
    bpy.ops.wm.stl_import(filepath=str(path), global_scale=0.001)
    obj = bpy.context.selected_objects[0]
    mesh = obj.data
    mesh.transform(obj.matrix_basis)   # the importer keeps the scale in the object
    bpy.data.objects.remove(obj)
    return mesh


class Robot:
    def __init__(self, i, color, meshes, parts):
        self.root = add(bpy.data.objects.new(f"robot_{i}", None))
        paint = material(f"paint_{i}", color, 0.45)
        add(bpy.data.objects.new(f"base_{i}", meshes["burger_base"]), paint, self.root, (-0.032, 0, 0.010))
        add(bpy.data.objects.new(f"lidar_{i}", meshes["lds"]), parts["dark"], self.root, (-0.032, 0, 0.182))
        self.wheels = [add(bpy.data.objects.new(f"{side}_{i}", meshes[f"{side}_tire"]), parts["dark"], self.root,
                           (0, y, 0.033)) for side, y in (("left", 0.08), ("right", -0.08))]
        self.trail = add(bpy.data.objects.new(f"trail_{i}", bpy.data.meshes.new(f"trail_{i}")))
        self.trail_material = trail_material(f"trail_{i}", color)
        self.height = 0.003 + 0.002 * i   # so that crossing trails do not flicker

    def place(self, t, times, poses, wheels):
        x, y = np.interp(t, times, poses[:, 0]), np.interp(t, times, poses[:, 1])
        self.root.location = (x, y, 0)
        self.root.rotation_euler = (0, 0, np.interp(t, times, poses[:, 2]))
        for wheel, angle in zip(self.wheels, wheels.T):
            wheel.rotation_euler = (0, np.interp(t, times, angle), 0)
        self.draw_trail(t, times, poses)

    def draw_trail(self, t, times, poses):
        s = np.arange(max(0.0, t - TRAIL), t + 1e-9, 0.1)
        window = np.linspace(-0.6, 0.6, 13)   # [s] mean over 1.2 s: the heading oscillates when a robot waits
        around = np.clip(s[:, None] + window, 0, t)
        points = np.stack([np.interp(around, times, poses[:, k]).mean(axis=1) for k in (0, 1)], axis=1)
        keep = [0]
        for k in range(1, len(points)):   # a robot that waits adds nothing
            if np.linalg.norm(points[k] - points[keep[-1]]) > 0.02:
                keep.append(k)
        old = self.trail.data
        mesh = bpy.data.meshes.new("trail")
        if len(keep) > 2:
            p, new = points[keep], 1 - (t - s[keep]) / TRAIL   # new: 1 at the robot, 0 at the end of the trail
            d = np.gradient(p, axis=0)
            normal = np.stack([-d[:, 1], d[:, 0]], axis=1) / np.linalg.norm(d, axis=1, keepdims=True).clip(1e-9)
            half = TRAIL_WIDTH / 2 * np.sqrt(new.clip(0, 1))[:, None]
            sides = np.stack([p + half * normal, p - half * normal], axis=1)
            mesh.from_pydata([(x, y, self.height + 0.0015 * n) for pair, n in zip(sides, new) for x, y in pair], [],
                             [(2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2) for k in range(len(p) - 1)])
            fade = mesh.attributes.new("fade", "FLOAT", "POINT")
            fade.data.foreach_set("value", np.repeat(0.25 + 0.5 * new, 2).astype(np.float32))
            mesh.materials.append(self.trail_material)
        self.trail.data = mesh
        bpy.data.meshes.remove(old)


def set_camera(job):
    scene = bpy.context.scene
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.lens = 50
    pitch, distance = math.radians(job["pitch"]), job["distance"]
    x, y = job["target"]
    camera.location = (x, y - distance * math.cos(pitch), distance * math.sin(pitch))
    camera.rotation_euler = (math.pi / 2 - pitch, 0, 0)
    scene.render.resolution_x, scene.render.resolution_y = job["size"]


def set_light():
    scene = bpy.context.scene
    world = bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    background = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    background.inputs["Color"].default_value = (0.9, 0.95, 1.0, 1)
    background.inputs["Strength"].default_value = 0.55
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy, sun.angle, sun.color = 2.6, math.radians(6), (1.0, 0.97, 0.92)
    obj = bpy.data.objects.new("sun", sun)
    obj.rotation_euler = (math.radians(38), math.radians(-24), 0)
    scene.collection.objects.link(obj)


def build(job, meshes_folder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = job.get("samples", 24)
    scene.eevee.use_raytracing = True   # ambient occlusion under the robots
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.compression = 15
    set_light()
    set_camera(job)
    parts = {"dark": material("dark", DARK, 0.5)}
    wall, line = material("wall", WALL, 0.7), material("line", (0.72, 0.735, 0.75), 0.9)
    box("floor", (-30, -30, -0.1), (30, 30, 0), material("floor", FLOOR, 0.9))
    xmin, ymin, xmax, ymax = job["bounds"]
    for k in np.arange(math.ceil(2 * xmin) / 2, xmax + 1e-6, 0.5):   # tiles of 0.5 m
        box("line", (k - 0.004, ymin, 0), (k + 0.004, ymax, 0.001), line)
    for k in np.arange(math.ceil(2 * ymin) / 2, ymax + 1e-6, 0.5):
        box("line", (xmin, k - 0.004, 0), (xmax, k + 0.004, 0.001), line)
    for x0, y0, x1, y1 in job["rects"]:
        box("wall", (x0, y0, 0), (x1, y1, WALL_HEIGHT), wall, 0.008)
    meshes = {name: load_mesh(pathlib.Path(meshes_folder) / f"{name}.stl")
              for name in ("burger_base", "lds", "left_tire", "right_tire")}
    robots = []
    for i, (color, goal) in enumerate(zip(job["colors"], job["goals"])):
        soft = tuple(0.45 * c + 0.55 * f for c, f in zip(color, FLOOR))
        ring("disc", 0, 0.24, 0.0015, material("disc", soft, 0.9)).location[:2] = goal
        ring("edge", 0.24, 0.265, 0.002, material("edge", color, 0.9)).location[:2] = goal
        robots.append(Robot(i, color, meshes, parts))
    return scene, robots


def main():
    config = json.loads(pathlib.Path(sys.argv[sys.argv.index("--") + 1]).read_text())
    for job in config["jobs"]:
        scene, robots = build(job, config["meshes"])
        runs = np.load(job["poses"])
        folder = pathlib.Path(job["output"])
        folder.mkdir(parents=True, exist_ok=True)
        for k, t in zip(job["frames"], job["times"]):
            path = folder / f"{k:05d}.png"
            if path.exists():
                continue
            for i, robot in enumerate(robots):
                robot.place(t, runs["t"], runs[f"pose_{i}"], runs[f"wheels_{i}"])
            part = folder / f"part_{os.getpid()}.png"   # renamed when complete: two processes can share the work
            scene.render.filepath = str(part)
            bpy.ops.render.render(write_still=True)
            part.replace(path)
        print("rendered", folder.name, len(job["frames"]), flush=True)


main()

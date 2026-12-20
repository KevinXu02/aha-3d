"""Fit recessed luminaires into 128 mm openings before room batching."""

import math

import bpy
from mathutils import Vector

from common import transform, xyz


def luminaire(spec):
    # Radius and height in millimetres relative to the plaster underside.
    profile = [(83, 0), (80, -3), (61, -3), (58, 12), (54, 14), (49, 34)]
    n = 24
    circle = [(math.cos(i * math.tau / n), math.sin(i * math.tau / n)) for i in range(n)]
    vertices = [(r * x / 1000, r * y / 1000, z / 1000) for r, z in profile for x, y in circle]
    center = len(vertices)
    vertices.append((0, 0, profile[-1][1] / 1000))
    faces = []
    for ring in range(len(profile)):
        for i in range(n):
            a, b = ring * n + i, ring * n + (i + 1) % n
            if ring == len(profile) - 1:
                faces.append((center, b, a))
            else:
                faces.append((a, a + n, b + n, b))
    mesh = bpy.data.meshes.new("Downlight")
    mesh.from_pydata(vertices, [], faces)
    for key in ("bezel", "baffle", "lens"):
        mesh.materials.append(bpy.data.materials[spec[key]])
    for face in mesh.polygons:
        face.material_index = 0 if face.index < 2 * n else 1 if face.index < 5 * n else 2
    mesh.update()
    return mesh


def add_downlights(cfg):
    for room in cfg["rooms"]:
        for spec in room.get("downlights", []):
            mesh = luminaire(spec)
            local = transform(room).inverted()
            for center in spec["centers"]:
                obj = bpy.data.objects.new("Downlight", mesh)
                obj.location = local @ Vector(xyz(center))
                bpy.data.collections[room["collection"]].objects.link(obj)

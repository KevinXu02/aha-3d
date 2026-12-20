"""Fit oriented planes from evaluated triangles and check the closed assembly."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).parent))
from common import arguments, transform, xyz


def geometry(room, names):
    graph = bpy.context.evaluated_depsgraph_get()
    vertices, faces = [], []
    for name in names:
        obj = bpy.data.objects[name].evaluated_get(graph)
        mesh = obj.to_mesh()
        mesh.calc_loop_triangles()
        matrix = transform(room) @ obj.matrix_world
        offset = len(vertices)
        faces.extend(tuple(offset + i for i in t.vertices) for t in mesh.loop_triangles)
        vertices.extend(matrix @ v.co for v in mesh.vertices)
        obj.to_mesh_clear()
    tree = BVHTree.FromPolygons(vertices, faces, all_triangles=True)
    return tree, np.array(vertices), np.array(faces)


def plane(tree, origin, direction, triangles):
    hit, normal, _, _ = tree.ray_cast(origin, direction)
    if hit is None:
        raise ValueError("Missing cavity face along " + str(direction))
    # Fit all triangles within a millimetre of this face, independent of winding.
    distances = (triangles - hit[:]) @ normal[:]
    points = triangles[(np.abs(distances) <= 0.001).all(axis=1)].reshape(-1, 3)
    center = points.mean(0)
    _, _, axes = np.linalg.svd(points - center, full_matrices=False)
    outward = axes[-1]
    if outward @ direction[:] < 0:
        outward = -outward
    return outward, center


def measure(room, cavity):
    walls, vertices, indices = geometry(room, cavity["walls"])
    insert, points, _ = geometry(room, cavity["insert"])
    origin = Vector(xyz(cavity["center"]))
    triangles = vertices[indices]
    # One inward seed point and two approximate directions suffice even for yawed boxes.
    front = Vector(xyz(cavity.get("front", [0, 0, 1])))
    up = Vector(xyz(cavity.get("up", [0, 1, 0])))
    z = Vector(plane(walls, origin, front, triangles)[0])
    x = up.cross(z).normalized()
    y = z.cross(x)
    faces = []
    for direction in (x, -x, y, -y, z, -z):
        normal, center = plane(walls, origin, direction, triangles)
        if normal @ direction[:] < 0.9:
            raise ValueError("Check cavity center, front and up directions")
        gap = ((center - points) @ normal).min()
        faces.append({"normal": [float(normal[0]), float(normal[2]), -float(normal[1])],
                      "offset": float(center @ normal), "gap": float(gap)})
    intersections = len(walls.overlap(insert))
    minimum = min(f["gap"] for f in faces)
    return {"id": cavity["id"], "planes": faces, "intersections": intersections,
            "minimum": minimum, "ok": not intersections and minimum >= cavity.get("clearance", 0.006)}


if __name__ == "__main__":
    args = arguments()
    rooms = {room["id"]: room for room in args.cfg["rooms"]}
    results = [measure(rooms[c["room"]], c) for c in args.cfg["cavities"]]
    (args.out / "cavity_clearance.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results))
    if any(not r["ok"] for r in results):
        raise ValueError("Inspect cavity_clearance.json for failed clearances")

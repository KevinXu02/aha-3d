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
    if not names:
        raise ValueError("Expected at least one mesh")
    graph = bpy.context.evaluated_depsgraph_get()
    vertices, faces = [], []
    for name in names:
        obj = bpy.data.objects[name].evaluated_get(graph)
        if obj.type != "MESH":
            raise ValueError(f"Expected mesh: {name}")
        mesh = obj.to_mesh()
        mesh.calc_loop_triangles()
        matrix = transform(room) @ obj.matrix_world
        points = np.array([matrix @ v.co for v in mesh.vertices])
        indices = np.array([t.vertices[:] for t in mesh.loop_triangles])
        obj.to_mesh_clear()
        if not len(indices) or not np.isfinite(points).all():
            raise ValueError(f"Empty or invalid mesh: {name}")
        a, b, c = points[indices].transpose(1, 0, 2)
        if not np.cross(b - a, c - a).any():
            raise ValueError(f"Degenerate mesh: {name}")
        faces.extend(indices + len(vertices))
        vertices.extend(points)
    tree = BVHTree.FromPolygons(vertices, faces, all_triangles=True)
    return tree, np.array(vertices), np.array(faces)


def plane(tree, origin, direction, triangles, insert):
    if not direction.length:
        return None
    hit, normal, _, _ = tree.ray_cast(origin, direction)
    if hit is None:
        return None
    # Fit all triangles within a millimetre of this face, independent of winding.
    distances = (triangles - hit[:]) @ normal[:]
    points = triangles[(np.abs(distances) <= 0.001).all(axis=1)].reshape(-1, 3)
    if len(points) < 3:
        return None
    center = points.mean(0)
    try:
        _, singular, axes = np.linalg.svd(points - center, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if singular[1] <= singular[2]:
        return None
    # A tangent facet on a curved wall may fit perfectly but cover only a strip.
    patch = points @ axes[:2].T
    footprint = insert @ axes[:2].T
    if (footprint.min(0) < patch.min(0) - 0.001).any() or (footprint.max(0) > patch.max(0) + 0.001).any():
        return None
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
    seed = plane(walls, origin, front, triangles, points)
    z = Vector(seed[0]) if seed is not None else front.normalized()
    x = up.cross(z).normalized()
    y = z.cross(x)
    faces, warnings = [], []
    for direction in (x, -x, y, -y, z, -z):
        fit = plane(walls, origin, direction, triangles, points)
        if fit is None or fit[0] @ direction[:] < 0.9:
            warnings.append(f"Uncertain cavity plane along {direction}")
            continue
        normal, center = fit
        gap = ((center - points) @ normal).min()
        faces.append({"normal": [float(normal[0]), float(normal[2]), -float(normal[1])],
                      "offset": float(center @ normal), "gap": float(gap)})
    intersections = len(walls.overlap(insert))
    minimum = min((f["gap"] for f in faces), default=None)
    status = "measured" if len(faces) == 6 else "uncertain"
    target = cavity.get("clearance", 0.006)
    if minimum is not None and minimum < target:
        warnings.append(f"Minimum fitted clearance {minimum:.6g} m below {target:g} m")
    if intersections:
        status = "suspected_intersection"
        warnings.append(f"Suspected intersection: {intersections} overlapping triangle pairs")
    return {"id": cavity["id"], "planes": faces, "intersections": intersections,
            "minimum": minimum, "status": status, "warnings": warnings, "ok": not warnings}


if __name__ == "__main__":
    args = arguments()
    rooms = {room["id"]: room for room in args.cfg["rooms"]}
    results = [measure(rooms[c["room"]], c) for c in args.cfg["cavities"]]
    report = json.dumps(results, indent=2, allow_nan=False)
    (args.out / "cavity_clearance.json").write_text(report)
    print(report)

"""Measure evaluated bulb bounding spheres against shade triangles in world space."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import arguments, transform, xyz


def audit(a):
    graph = bpy.context.evaluated_depsgraph_get()
    rooms = {r["id"]: r for r in a.cfg["rooms"]}

    def geometry(name):
        obj = bpy.data.objects[name].evaluated_get(graph)
        mesh = obj.to_mesh()
        mat = transform(rooms[f["room"]]) @ obj.matrix_world
        vertices = [mat @ v.co for v in mesh.vertices]
        faces = [list(p.vertices) for p in mesh.polygons]
        obj.to_mesh_clear()
        return vertices, faces

    results = []
    for f in a.cfg["fixtures"]:
        for b in f.get("bulbs", []):
            vertices, _ = geometry(b["bulb"])
            tree = BVHTree.FromPolygons(*geometry(b["shade"]))
            center = Vector([(min(c) + max(c)) / 2 for c in zip(*vertices)])
            radius = max((v - center).length for v in vertices)
            gap = tree.find_nearest(center)[3] - radius
            socket, rim = [Vector(xyz(b[k])) for k in ("socket", "rim")]
            axis = (rim - socket).normalized()
            recess = (rim - center).dot(axis) - radius
            depth = (center - socket).dot(axis)
            # A positive distance alone also accepts bulbs outside a shade.
            # Test the cross section through the center in two perpendicular directions.
            radial = axis.orthogonal().normalized()
            tangent = axis.cross(radial)
            enclosed = all(
                tree.ray_cast(center, d)[0] is not None
                for d in (radial, -radial, tangent, -tangent)
            )
            results.append(
                {
                    "fixture": f["id"],
                    "bulb": b["bulb"],
                    "shade": b["shade"],
                    "radius": radius,
                    "clearance": gap,
                    "recess": recess,
                    "depth": depth,
                    "enclosed": enclosed,
                    "ok": enclosed and min(gap, recess, depth) > 0,
                }
            )
    (a.out / "bulb_audit.json").write_text(json.dumps(results, indent=2))
    if any(not r["ok"] for r in results):
        raise ValueError("Inspect bulb_audit.json for failed clearances")


if __name__ == "__main__":
    args = arguments()
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    audit(args)

"""Report hidden print backs, mount clearance and unbound glazing before export."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).parent))
from common import arguments
from measure_cavity_clearance import geometry


def measure(room, art, glass):
    wall, _, _ = geometry(room, art["walls"])
    graph = bpy.context.evaluated_depsgraph_get()
    backs = {}
    gap = float("inf")
    for name in art["prints"] + art.get("mount", []):
        mesh, points, indices = geometry(room, [name])
        # Orient the supporting plane toward the print regardless of wall winding.
        center = Vector(points.mean(0))
        hit, normal, _, _ = wall.find_nearest(center)
        if (center - hit).dot(normal) < 0:
            normal.negate()
        distance = ((points - hit[:]) @ normal[:]).min()
        gap = min(gap, float(distance))
        if wall.overlap(mesh):
            gap = min(gap, 0)
        if name in art["prints"]:
            a, b, c = points[indices].transpose(1, 0, 2)
            normals = np.cross(b - a, c - a)
            if bpy.data.objects[name].evaluated_get(graph).matrix_world.is_negative:
                normals *= -1
            hidden = normals @ normal[:] < -0.95 * np.linalg.norm(normals, axis=1)
            if hidden.any():
                backs[name] = int(hidden.sum())
    materials = {
        slot.name for name in art.get("glazing", [])
        for slot in bpy.data.objects[name].evaluated_get(graph).material_slots
    }
    missing = sorted(materials.difference(glass))
    return {"id": art["id"], "backfaces": backs, "clearance": gap,
            "unboundGlazing": missing, "ok": not backs and gap >= 0.008 and not missing}


if __name__ == "__main__":
    args = arguments()
    rooms = {room["id"]: room for room in args.cfg["rooms"]}
    results = [measure(rooms[a["room"]], a, args.cfg.get("transmissive", []))
               for a in args.cfg["artwork"]]
    (args.out / "zfight_audit.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results))

"""Measure evaluated bulb bounding spheres against shade triangles in world space."""

import json
import sys
from pathlib import Path

import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).parent))
from common import arguments, xyz
from measure_cavity_clearance import geometry


def audit(a):
    rooms = {r["id"]: r for r in a.cfg["rooms"]}
    results = []
    for f in a.cfg["fixtures"]:
        for b in f.get("bulbs", []):
            room = rooms[f["room"]]
            _, vertices, _ = geometry(room, [b["bulb"]])
            tree, _, _ = geometry(room, [b["shade"]])
            center = (vertices.min(0) + vertices.max(0)) / 2
            radius = float(np.linalg.norm(vertices - center, axis=1).max())
            center = Vector(center)
            gap = tree.find_nearest(center)[3] - radius
            socket, rim = [Vector(xyz(b[k])) for k in ("socket", "rim")]
            axis = (rim - socket).normalized()
            if not axis.length:
                raise ValueError(f"Coincident socket and rim for {b['bulb']}")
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
            warnings = []
            for label, value in (("clearance", gap), ("recess", recess), ("depth", depth)):
                if value <= 0:
                    warnings.append(f"Non-positive {label}: {value:.6g} m")
            if not enclosed:
                warnings.append("Shade missed by one or more of the four radial rays")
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
                    "warnings": warnings,
                    "ok": not warnings,
                }
            )
    report = json.dumps(results, indent=2, allow_nan=False)
    (a.out / "bulb_audit.json").write_text(report)
    print(report)


if __name__ == "__main__":
    audit(arguments())

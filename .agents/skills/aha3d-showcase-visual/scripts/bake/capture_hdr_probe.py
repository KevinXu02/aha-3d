"""Capture linear reflection maps from the assembled packed file."""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import arguments, cycles, xyz


def capture(a):
    s = cycles(a.cfg)
    s.cycles.samples = a.cfg["samples"]["probe"]
    cam = bpy.data.objects.new("Reflection", bpy.data.cameras.new("Panorama"))
    s.collection.objects.link(cam)
    s.camera = cam
    cam.data.type = "PANO"
    cam.data.panorama_type = "EQUIRECTANGULAR"
    cam.rotation_euler = (math.pi / 2, 0, -math.pi / 2)
    r = s.render
    r.resolution_percentage = 100
    r.resolution_x = a.cfg.get("probeWidth", 1536)
    r.resolution_y = r.resolution_x // 2
    r.use_compositing = r.use_sequencer = r.film_transparent = False
    r.image_settings.file_format = "HDR"
    for o in s.objects:
        if o.type == "LIGHT" and o.data.type == "SUN":
            o.hide_render = True
    for room in a.cfg["rooms"]:
        rid = room["id"]
        points = np.array(
            [p[:] for o in s.objects if o.get("room") == rid for p in o.bound_box]
        )
        points = points[:, [0, 2, 1]] * [1, 1, -1]
        lo, hi = points.min(0), points.max(0)
        center = room.get("probe", ((lo + hi) / 2).tolist())
        cam.location = xyz(center)
        r.filepath = str(a.assets / (rid + ".hdr"))
        bpy.ops.render.render(write_still=True)
        (a.assets / (rid + ".json")).write_text(
            json.dumps({"center": center, "min": lo.tolist(), "max": hi.tolist()})
        )


if __name__ == "__main__":
    args = arguments()
    import bpy

    capture(args)

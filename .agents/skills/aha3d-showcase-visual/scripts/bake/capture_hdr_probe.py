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
    # Denoise the linear panorama before RGBE quantization, never the data bakes.
    s.cycles.use_denoising = True
    s.cycles.denoiser = "OPENIMAGEDENOISE"
    s.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    s.cycles.denoising_prefilter = "ACCURATE"
    bpy.context.view_layer.cycles.use_denoising = True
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
    world = s.world
    day = a.cfg["day"]
    fixtures = {f["id"]: f for f in a.cfg["fixtures"]}
    lights = [o for o in s.objects if o.type == "LIGHT"]
    emitters = {name for src in [day, *fixtures.values()] for name in src.get("emitters", [])}
    strengths = []
    for material in bpy.data.materials:
        if material.name not in emitters or not material.node_tree:
            continue
        for node in material.node_tree.nodes:
            if node.type in {"BSDF_PRINCIPLED", "EMISSION"}:
                socket = node.inputs["Strength" if node.type == "EMISSION" else "Emission Strength"]
                links = [link for link in socket.links if not link.is_muted]
                strengths.append((material.name, socket, socket.default_value, links))
    for room in a.cfg["rooms"]:
        rid = room["id"]
        outside = {pack["id"] for pack in room.get("propPacks", []) if pack.get("exterior")}
        points = np.array([
            p[:] for o in s.objects if o.get("room") == rid and o.get("atlas") not in outside
            for p in o.bound_box
        ])
        points = points[:, [0, 2, 1]] * [1, 1, -1]
        lo, hi = points.min(0), points.max(0)
        center = room.get("probe", ((lo + hi) / 2).tolist())
        cam.location = xyz(center)
        sources = [("", None)]
        if "probeFixture" in room:
            sources = [("", day), ("-fixture", fixtures[room["probeFixture"]])]
        for suffix, source in sources:
            s.world = world if source is None or source is day else None
            for light in lights:
                light.hide_render = light.data.type == "SUN" or (
                    source is not None and light["source"] not in source.get("lights", [])
                )
            for name, socket, strength, links in strengths:
                active = source is None or name in source.get("emitters", [])
                socket.default_value = strength if active else 0
                for link in links:
                    link.is_muted = not active
            r.filepath = str(a.assets / (rid + suffix + ".hdr"))
            bpy.ops.render.render(write_still=True)
        (a.assets / (rid + ".json")).write_text(
            json.dumps({"center": center, "min": lo.tolist(), "max": hi.tolist()})
        )


if __name__ == "__main__":
    args = arguments()
    import bpy

    capture(args)

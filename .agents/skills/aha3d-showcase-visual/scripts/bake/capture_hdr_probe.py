"""Capture linear reflection maps from the assembled packed file."""

import json
import math
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import arguments, cycles, xyz


def mute_emission(tree, copies, restore):
    for node in tree.nodes:
        if node.type == "GROUP" and node.node_tree:
            # Only muted materials share the temporary, recursively muted copy.
            group = node.node_tree
            if group not in copies:
                copies[group] = group.copy()
                restore.callback(bpy.data.node_groups.remove, copies[group])
                mute_emission(copies[group], copies, restore)
            restore.callback(setattr, node, "node_tree", group)
            node.node_tree = copies[group]
        elif node.type in {"BSDF_PRINCIPLED", "EMISSION"}:
            socket = node.inputs["Strength" if node.type == "EMISSION" else "Emission Strength"]
            restore.callback(setattr, socket, "default_value", socket.default_value)
            socket.default_value = 0
            for link in socket.links:
                if not link.is_muted:
                    restore.callback(setattr, link, "is_muted", False)
                    link.is_muted = True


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
    materials = [m for m in bpy.data.materials if m.name in emitters and m.node_tree]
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
            with ExitStack() as restore:
                if source is not None and source is not day:
                    restore.callback(setattr, s, "world", world)
                    s.world = None
                for light in lights:
                    restore.callback(setattr, light, "hide_render", light.hide_render)
                    light.hide_render = light.data.type == "SUN" or (
                        source is not None and light["source"] not in source.get("lights", [])
                    )
                if source is not None:
                    copies = {}
                    for material in materials:
                        if material.name not in source.get("emitters", []):
                            mute_emission(material.node_tree, copies, restore)
                r.filepath = str(a.assets / (rid + suffix + ".hdr"))
                bpy.ops.render.render(write_still=True)
        (a.assets / (rid + ".json")).write_text(
            json.dumps({"center": center, "min": lo.tolist(), "max": hi.tolist()})
        )


if __name__ == "__main__":
    args = arguments()
    import bpy

    capture(args)

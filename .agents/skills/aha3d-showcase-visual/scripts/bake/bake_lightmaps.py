"""Run on packed.blend. One atomic checkpoint per receiver and source."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import arguments, cycles, passes


def connect(tree, source, target):
    if source.is_linked:
        tree.links.new(source.links[0].from_socket, target)
    else:
        target.default_value = source.default_value


def material(original, image, kind, emitters, distance):
    m = original.copy()
    if not m.node_tree:
        m.use_nodes = True
    t = m.node_tree
    out = next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
    bs = next(
        (n for n in t.nodes if n.type in {"BSDF_PRINCIPLED", "BSDF_DIFFUSE"}), None
    )
    if kind == "ao":
        ao = t.nodes.new("ShaderNodeAmbientOcclusion")
        ao.inputs["Distance"].default_value = distance
        node = t.nodes.new("ShaderNodeEmission")
        t.links.new(ao.outputs["AO"], node.inputs[0])
    elif kind == "base" or original.name not in emitters:
        node = t.nodes.new(
            "ShaderNodeEmission" if kind == "base" else "ShaderNodeBsdfDiffuse"
        )
        if bs:
            connect(
                t,
                bs.inputs["Base Color" if bs.type == "BSDF_PRINCIPLED" else "Color"],
                node.inputs[0],
            )
        else:
            node.inputs[0].default_value = m.diffuse_color
    else:
        node = None
    if node:
        t.links.new(node.outputs[0], out.inputs["Surface"])
    tex = t.nodes.new("ShaderNodeTexImage")
    tex.image = image
    t.nodes.active = tex
    return m


def bake(a, s, receiver, kind, f, path):
    cfg = a.cfg
    size = cfg["size"]
    src = cfg["day"] if kind == "day" else f or {}
    if kind != "day":
        s.world = None
    for o in s.objects:
        if o.type == "LIGHT":
            o.hide_render = o.data.type == "SUN" or o["source"] not in src.get(
                "lights", []
            )
        if o.type == "MESH":
            o.hide_render = kind == "spill" and o["part"] == receiver["spill"][f["id"]]
            o.select_set(o["room"] == receiver["id"] and not o.hide_render)
    bpy.context.view_layer.objects.active = bpy.context.selected_objects[0]
    im = bpy.data.images.new(
        "Pass", width=size, height=size, float_buffer=True, alpha=True
    )
    im.colorspace_settings.name = "Non-Color"
    copies = {}
    slots = []
    for o in s.objects:
        if o.type != "MESH":
            continue
        for slot in o.material_slots:
            m = slot.material
            if m not in copies:
                copies[m] = material(
                    m,
                    im,
                    kind,
                    src.get("emitters", []) + cfg.get("transmissive", []),
                    cfg.get("aoDistance", 0.32),
                )
            slots.append((slot, m))
            slot.material = copies[m]
    s.cycles.samples = cfg["samples"][kind]
    options = {} if kind in ("base", "ao") else {"pass_filter": {"DIRECT", "INDIRECT"}}
    bpy.ops.object.bake(
        type="DIFFUSE" if options else "EMIT",
        margin=0,
        use_clear=True,
        uv_layer="LightUV",
        **options,
    )
    data = np.empty((size, size, 4), "f")
    im.pixels.foreach_get(data.reshape(-1))
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, data[::-1])
    tmp.replace(path)
    for slot, m in slots:
        slot.material = m
    for m in copies.values():
        bpy.data.materials.remove(m)
    bpy.data.images.remove(im)


if __name__ == "__main__":
    a = arguments(True)
    import bpy

    scene = cycles(a.cfg)
    scene.render.bake.use_selected_to_active = False
    world = scene.world
    if world and world.node_tree:
        for node in world.node_tree.nodes:
            if node.type == "TEX_SKY" and hasattr(node, "sun_disc"):
                node.sun_disc = False
    for room in a.cfg["rooms"]:
        for kind, name, fixture in passes(a.cfg, room):
            path = a.out / (room["id"] + "-" + name + ".npy")
            if kind in a.passes.split(",") and not path.exists():
                scene.world = world
                bake(a, scene, room, kind, fixture, path)

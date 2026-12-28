"""Run on packed.blend. One atomic checkpoint per receiver and source."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import arguments, atlases, cycles, passes, pose_prefix, xyz
import bpy
from mathutils import Matrix, Vector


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
    elif kind == "normal":
        geometry = t.nodes.new("ShaderNodeNewGeometry")
        remap = t.nodes.new("ShaderNodeVectorMath")
        remap.operation = "MULTIPLY_ADD"
        t.links.new(geometry.outputs["Normal"], remap.inputs[0])
        remap.inputs[1].default_value = remap.inputs[2].default_value = (0.5,) * 3
        node = t.nodes.new("ShaderNodeEmission")
        t.links.new(remap.outputs[0], node.inputs[0])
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


def pose(cfg, scene, opening):
    for prop in cfg["props"]:
        if prop["id"] not in opening:
            continue
        amount = opening[prop["id"]]
        if "angle" in prop:
            pivot = Vector(xyz(prop["pivot"]))
            axis = xyz(prop.get("axis", [0, 1, 0]))
            rotation = Matrix.Rotation(amount * prop["angle"], 4, axis)
            motion = Matrix.Translation(pivot) @ rotation @ Matrix.Translation(-pivot)
        else:
            motion = Matrix.Translation(amount * Vector(xyz(prop["displacement"])))
        for obj in scene.objects:
            if obj.get("part") == prop["id"]:
                obj.matrix_world = motion


def receiver_groups(cfg, scene, room, key, opened):
    leaves = {
        p["id"] for p in cfg["props"]
        if ("angle" in p or "displacement" in p) and not p.get("fixture")
        and p["kind"] not in {"motor", "player"}
    }
    groups = {}
    for obj in scene.objects:
        if obj.get("atlas") != key:
            continue
        part = obj["part"]
        if part in leaves:
            # Moving drawer walls follow their own front even in a shared bay.
            opening = {part: 1}
        elif "enclosure" in obj:
            opening = room["enclosures"][obj["enclosure"]]["open"]
        elif opened:
            continue
        else:
            opening = {}
        groups.setdefault(tuple(opening.items()), []).append(obj)
    return groups


def bake(a, s, receiver, groups, opened, kind, f, path):
    cfg = a.cfg
    size = receiver["size"]
    src = cfg["day"] if kind == "day" else f or {}
    if kind != "day":
        s.world = None
    for o in s.objects:
        if o.type == "LIGHT":
            o.hide_render = o.data.type == "SUN" or o["source"] not in src.get(
                "lights", []
            )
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
    s.cycles.samples = 1 if kind == "normal" else cfg["samples"][kind]
    options = {} if kind in ("base", "normal", "ao") else {"pass_filter": {"DIRECT", "INDIRECT"}}
    data = np.zeros((size, size, 4), "f")
    door = receiver["spill"][f["id"]] if kind == "spill" else None
    leaf = [o for o in s.objects if o.get("part") == door] if door else []
    batches = {}
    for owners, targets in groups.items():
        # Remove the occluder for ordinary spill, but bake the leaf itself in situ.
        opening = dict(owners)
        hide_leaf = door is not None and door not in opening
        if not opened:
            opening = dict.fromkeys(opening, 0)
        if kind == "day":
            opening = receiver.get("dayOpen", {}) | opening
        # Every pass starts closed. Drop zeroes only after overriding dayOpen.
        motion = tuple(sorted((part, amount) for part, amount in opening.items() if amount))
        batches.setdefault((motion, hide_leaf), []).extend(targets)
    for (motion, hide_leaf), targets in batches.items():
        opening = dict(motion)
        for obj in leaf:
            obj.hide_render = hide_leaf
        pose(cfg, s, opening)
        bpy.ops.object.select_all(action="DESELECT")
        for obj in targets:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = targets[0]
        bpy.ops.object.bake(
            type="DIFFUSE" if options else "EMIT",
            margin=0, use_clear=True, uv_layer="LightUV", **options,
        )
        layer = np.empty_like(data)
        im.pixels.foreach_get(layer.reshape(-1))
        # Cycles EMIT clears alpha to one. Its unused RGB is zero and charts are disjoint.
        valid = layer[:, :, 3] > 0.5 if options else layer[:, :, :3].any(axis=2)
        data[valid] = layer[valid]
        print(json.dumps({"checkpoint": path.name, "pose": opening,
                          "texels": int(valid.sum()),
                          "black": int(np.count_nonzero(valid & (layer[:, :, :3].max(2) <= 0)))}))
        pose(cfg, s, dict.fromkeys(opening, 0))
    for obj in leaf:
        obj.hide_render = False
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

    scene = cycles(a.cfg)
    scene.render.bake.use_selected_to_active = False
    world = scene.world
    if world and world.node_tree:
        for node in world.node_tree.nodes:
            if node.type == "TEX_SKY" and hasattr(node, "sun_disc"):
                node.sun_disc = False
    for room in a.cfg["rooms"]:
        for key in atlases(room):
            for opened in (False, True):
                groups = receiver_groups(a.cfg, scene, room, key, opened)
                if not groups:
                    continue
                for kind, name, fixture in passes(a.cfg, room, opened):
                    path = a.out / (pose_prefix(key, opened) + name + ".npy")
                    if kind in a.passes.split(",") and not path.exists():
                        scene.world = world
                        bake(a, scene, room, groups, opened, kind, fixture, path)

"""Flatten evaluated room collections into static and articulated batches."""

from collections import Counter
import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import arguments, transform, atlases
from batch_and_decimate_props import batch, ensure_corner_normals, triangle_data, vectors, warn
from downlights import add_downlights
import bmesh
import bpy


def select(objects):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        o.select_set(True)
    # Cleanup can leave an empty batch, which cannot drive UV projection.
    bpy.context.view_layer.objects.active = next((o for o in objects if o.data.polygons), objects[0])


def export_glb(path, compression, lod):
    with TemporaryDirectory(dir=path.parent) as tmp:
        raw = Path(tmp) / "atlas.gltf" if lod else Path(tmp) / "atlas.glb"
        packed = lod or compression == "meshopt"
        bpy.ops.export_scene.gltf(
            filepath=str(raw if packed else path),
            export_draco_mesh_compression_enable=not lod and compression == "draco",
            export_format="GLTF_SEPARATE" if lod else "GLB",
            use_selection=True,
            export_texcoords=True,
            export_yup=True,
            export_extras=True,
            export_materials="EXPORT",
        )
        if lod:
            helper = Path(__file__).with_name("export_lod.mjs")
            subprocess.run(["node", str(helper), str(raw), str(path), str(lod)], check=True)
        elif packed:
            subprocess.run(["gltfpack", "-i", str(raw), "-o", str(path),
                            "-c", "-kv", "-kn", "-km", "-ke", "-noq"], check=True)


def inspect_islands(m, name, stats):
    bm = bmesh.new()
    bm.from_mesh(m)
    conflicts = sum(e.is_manifold and not e.is_contiguous for e in bm.edges)
    if conflicts:
        warn(name, f"{conflicts} inconsistent paired edges", stats)
    remaining = set(bm.faces)
    negative = 0
    while remaining:
        stack = [remaining.pop()]
        island = []
        closed = True
        while stack:
            face = stack.pop()
            island.append(face)
            for edge in face.edges:
                if edge.tag:
                    continue
                edge.tag = True
                if not edge.is_contiguous:
                    closed = False
                for other in edge.link_faces:
                    if other in remaining:
                        remaining.remove(other)
                        stack.append(other)
        # Two coincident sides of a card enclose no volume.
        if not closed or len(island) < 3:
            continue
        origin = island[0].verts[0].co
        # Signed tetrahedra in a local frame. Inward rooms and cavities are intentional.
        volume6 = math.fsum(
            (f.verts[0].co - origin).dot((f.verts[i].co - origin).cross(f.verts[i + 1].co - origin))
            for f in island for i in range(1, len(f.verts) - 1)
        )
        negative += volume6 < 0
    bm.free()
    if negative:
        warn(name, f"{negative} closed islands with negative signed volume (check visible side)", stats)


def inspect_corners(o, stats):
    m = o.data
    loops, cross, degenerate, normals, invalid, opposed = triangle_data(m)
    bad = invalid.copy()
    reversed_loops = np.unique(loops[opposed])
    if invalid.any() or (m.has_custom_normals and len(reversed_loops)):
        # Let Blender compute the clean fans with the original flat faces and sharp edges.
        if m.has_custom_normals:
            clean = m.copy()
            clean.attributes.remove(clean.attributes["custom_normal"])
            clean.update()
            fans = vectors(clean.corner_normals, "vector")
            bpy.data.meshes.remove(clean)
        else:
            fans = normals.copy()
        # Only an effectively inverted custom fan is unambiguous. Leave oblique
        # opposition (e.g. weighted bevels) for visual review.
        alignment = np.einsum("ij,ij->i", normals, fans)
        bad[reversed_loops] |= alignment[reversed_loops] < -0.999
        usable = np.isfinite(fans).all(axis=1) & (np.linalg.norm(fans, axis=1) > 1e-6)
        # Opposite faces of a smooth card can cancel out the entire fan.
        rows, cols = np.nonzero((invalid & ~usable)[loops] & ~degenerate[:, None])
        if len(rows):
            targets = loops[rows, cols]
            fans[targets] = cross[rows] / np.linalg.norm(cross[rows], axis=1)[:, None]
            usable[targets] = True
        bad &= usable
        if bad.any():
            normals[bad] = fans[bad]
            ensure_corner_normals(m, normals)
    stats["invalid"] += int(invalid.sum())
    stats["repaired"] += int(bad.sum())
    stats["degenerate"] += int(degenerate.sum())
    stats["opposed"] += int(opposed.sum())
    if degenerate.any() or invalid.any() or opposed.any():
        warn(o.name, f"{degenerate.sum()} degenerate triangles, {invalid.sum()} invalid and "
             f"{opposed.sum()} opposed corners, {bad.sum()} repaired", stats)
    return loops


def atlas(objects, room, cfg, path, preserve, is_pack, stats=None):
    if stats is None:
        stats = Counter()
    select(objects)
    size = room["size"]
    margin = cfg["gutter"] / size
    if cfg["gutter"] < 4:
        raise ValueError("Use at least four pixels of gutter")
    if not preserve and bpy.context.object.data.polygons:
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.reveal()
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.quads_convert_to_tris()
        bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0)
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.average_islands_scale()
        bpy.ops.uv.pack_islands(
            margin_method="FRACTION", margin=margin, rotate=True,
            shape_method="AABB" if is_pack else "CONVEX",
        )
        bpy.ops.object.mode_set(mode="OBJECT")
    triangles = []
    plaster = []
    for o in objects:
        m = o.data
        loops = inspect_corners(o, stats)
        uv = np.empty((len(m.loops), 2), "f")
        m.uv_layers[1].data.foreach_get("uv", uv.reshape(-1))
        if not preserve:
            uv = margin + (1 - 2 * margin) * uv
            m.uv_layers[1].data.foreach_set("uv", uv.reshape(-1))
        m.uv_layers.active_index = 0
        m.uv_layers[0].active_render = True
        uv[:, 1] = 1 - uv[:, 1]
        triangles.append(uv[loops])
        flags = [mat.name in room.get("plaster", []) for mat in m.materials]
        plaster.extend(flags[p.material_index] for p in m.loop_triangles)
    np.savez(
        path,
        uv=np.concatenate(triangles),
        plaster=plaster,
        size=size,
        gutter=cfg["gutter"],
    )


def prepare_mesh(o, ev, matrix, preserve, default, stats=None):
    m = bpy.data.meshes.new_from_object(
        ev,
        preserve_all_data_layers=True,
        depsgraph=bpy.context.evaluated_depsgraph_get(),
    )
    if not len(m.polygons):
        return
    # Keep the active render UV even if an editor had a different layer selected.
    source = next((u for u in m.uv_layers if u.active_render), m.uv_layers.active)
    light = m.uv_layers["LightUV"] if preserve else None
    if preserve and (light == source or m.uv_layers[1] != light or m.uv_layers[0] != source):
        raise ValueError(f"{o.name} requires render UV first and LightUV second")
    for u in list(m.uv_layers)[::-1]:
        if u != source and u != light:
            m.uv_layers.remove(u)
    if not m.uv_layers:
        m.uv_layers.new(name="SourceUV")
    m.uv_layers[0].name = "SourceUV"
    if not preserve:
        m.uv_layers.new(name="LightUV", do_init=False)
    m.uv_layers.active_index = 1
    m.uv_layers[0].active_render = True
    for i, slot in enumerate(o.material_slots):
        m.materials[i] = slot.material or default
    if not m.materials:
        m.materials.append(default)
    local = np.empty(len(m.vertices) * 3, "f")
    m.vertices.foreach_get("co", local)
    m.attributes.new("SourcePosition", "FLOAT_VECTOR", "POINT").data.foreach_set(
        "vector", local
    )
    ensure_corner_normals(m)
    m.transform(matrix)
    if matrix.is_negative:
        m.flip_normals()
    inspect_islands(m, o.name, stats)
    return bpy.data.objects.new(o.name + "_evaluated", m)


def main(a):
    cfg = a.cfg
    default = bpy.data.materials.new("Default diffuse")
    default.use_nodes = True
    scene = bpy.context.scene
    add_downlights(cfg)
    graph = bpy.context.evaluated_depsgraph_get()
    originals = list(scene.objects)
    bindings = {
        name: p["id"] for p in cfg["props"] + cfg["seats"] for name in p["objects"]
    }
    frames = {name: p["id"] for p in cfg["props"] for name in p.get("frame", [])}
    batches = {}
    summaries = {}
    trim = {}
    lights = []
    for room in cfg["rooms"]:
        rid = room["id"]
        packs = {name: p["id"] for p in room.get("propPacks", []) for name in p["objects"]}
        interiors = {name: i for i, e in enumerate(room.get("enclosures", []))
                     for name in e["interior"]}
        joinery = set(room.get("joinery", []))
        groups = batches[rid] = {key: {} for key in atlases(room)}
        for key in groups:
            summaries[key] = Counter(warnings=0, repaired=0, opposed=0, degenerate=0, fallbacks=0)
        for o in bpy.data.collections[room["collection"]].all_objects:
            if o.hide_render:
                continue
            ev = o.evaluated_get(graph)
            matrix = transform(room) @ ev.matrix_world
            if o.type == "LIGHT":
                lamp = bpy.data.objects.new(o.name + "_evaluated", ev.data.copy())
                lamp.matrix_world = matrix
                lamp["source"] = o.name
                lights.append(lamp)
            elif o.type in {"MESH", "CURVE", "SURFACE", "FONT"}:
                key = packs.get(o.name, rid)
                obj = prepare_mesh(o, ev, matrix, key == rid and room.get("preserveAtlas"),
                                   default, summaries[key])
                if obj:
                    if o.name in room.get("trim", {}) and not (key == rid and room.get("preserveAtlas")):
                        trim[obj] = room["trim"][o.name]
                    source = o.name if o.name in room.get("shared", []) else ""
                    batch_id = (bindings.get(o.name, ""), interiors.get(o.name, -1),
                                source, frames.get(o.name), o.name in joinery)
                    groups[key].setdefault(batch_id, []).append(obj)
    # Only change this in-memory copy. Preserve the original material graphs for export.
    for o in originals:
        bpy.data.objects.remove(o, do_unlink=True)
    for lamp in lights:
        scene.collection.objects.link(lamp)
    for mat in {
        mat
        for room_batches in batches.values()
        for groups in room_batches.values()
        for group in groups.values()
        for obj in group
        for mat in obj.data.materials
    }:
        if not mat.node_tree:
            continue
        tree = mat.node_tree
        for n in list(tree.nodes):
            if n.type == "UVMAP":
                n.uv_map = "SourceUV"
            if n.type == "TEX_COORD" and not n.object and n.outputs["Object"].is_linked:
                attr = tree.nodes.new("ShaderNodeAttribute")
                attr.attribute_name = "SourcePosition"
                for link in list(n.outputs["Object"].links):
                    tree.links.new(attr.outputs["Vector"], link.to_socket)
    for room in cfg["rooms"]:
        rid = room["id"]
        packs = {p["id"]: p for p in room.get("propPacks", [])}
        for key, groups in batches[rid].items():
            stats = summaries[key]
            objects = []
            for (part, enclosure, source, frame, fixed_door), group in groups.items():
                obj = batch(group, packs.get(key), trim, stats)
                obj["room"], obj["atlas"], obj["part"] = rid, key, part
                if enclosure >= 0:
                    obj["enclosure"] = enclosure
                if source:
                    obj["source"] = source
                if frame:
                    obj["frame"] = frame
                if fixed_door:
                    obj["joinery"] = True
                suffix = frame + "_frame" if frame else "joinery" if fixed_door else "static"
                obj.name = key + "_" + (part or source or suffix)
                objects.append(obj)
            atlas(objects, room, cfg, a.out / (key + ".npz"),
                  key == rid and room.get("preserveAtlas"), is_pack=key != rid, stats=stats)
            export_glb(a.assets / (key + ".glb"), cfg.get("compression"), room.get("lod"))
            print(json.dumps({"atlas": key, "batches": len(objects), "mesh": stats,
                              "triangles": sum(len(o.data.loop_triangles) for o in objects)}))
    path = a.out / "packed.blend"
    if path == Path(bpy.data.filepath):
        raise ValueError("Choose a fresh output directory")
    bpy.ops.wm.save_as_mainfile(filepath=str(path), copy=True, relative_remap=True)


if __name__ == "__main__":
    main(arguments())

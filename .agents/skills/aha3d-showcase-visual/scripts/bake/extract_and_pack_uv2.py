"""Flatten evaluated room collections into static and articulated batches."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import arguments, transform


def select(objects):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]


def export_glb(path):
    bpy.ops.export_scene.gltf(
        filepath=str(path),
        export_format="GLB",
        use_selection=True,
        export_texcoords=True,
        export_yup=True,
        export_extras=True,
        export_materials="EXPORT",
    )


def atlas(objects, room, cfg, path):
    select(objects)
    size = cfg["size"]
    margin = cfg["gutter"] / size
    if not 3 <= cfg["gutter"] <= 5:
        raise ValueError("Use a 3–5 pixel gutter")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.reveal()
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.quads_convert_to_tris()
    bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0)
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    bpy.ops.uv.pack_islands(
        margin_method="FRACTION", margin=margin, shape_method="CONVEX", rotate=True
    )
    bpy.ops.object.mode_set(mode="OBJECT")
    triangles = []
    plaster = []
    for o in objects:
        m = o.data
        uv = np.empty((len(m.loops), 2), "f")
        m.uv_layers[1].data.foreach_get("uv", uv.reshape(-1))
        uv = margin + (1 - 2 * margin) * uv
        m.uv_layers[1].data.foreach_set("uv", uv.reshape(-1))
        m.uv_layers.active_index = 0
        m.uv_layers[0].active_render = True
        uv[:, 1] = 1 - uv[:, 1]
        triangles.append(uv.reshape(-1, 3, 2))
        flags = [mat.name in room.get("plaster", []) for mat in m.materials]
        plaster.extend(flags[p.material_index] for p in m.polygons)
    np.savez(
        path,
        uv=np.concatenate(triangles),
        plaster=plaster,
        size=size,
        gutter=cfg["gutter"],
    )


def prepare_mesh(o, ev, matrix):
    m = bpy.data.meshes.new_from_object(
        ev,
        preserve_all_data_layers=True,
        depsgraph=bpy.context.evaluated_depsgraph_get(),
    )
    if not len(m.polygons):
        return
    # Keep the active render UV even if an editor had a different layer selected.
    source = next((u for u in m.uv_layers if u.active_render), m.uv_layers.active)
    for u in list(m.uv_layers)[::-1]:
        if u != source:
            m.uv_layers.remove(u)
    if not m.uv_layers:
        m.uv_layers.new(name="SourceUV")
    m.uv_layers[0].name = "SourceUV"
    m.uv_layers.new(name="LightUV", do_init=False)
    m.uv_layers.active_index = 1
    m.uv_layers[0].active_render = True
    for i, slot in enumerate(ev.material_slots):
        m.materials[i] = slot.material or default
    if not m.materials:
        m.materials.append(default)
    local = np.empty(len(m.vertices) * 3, "f")
    m.vertices.foreach_get("co", local)
    m.attributes.new("SourcePosition", "FLOAT_VECTOR", "POINT").data.foreach_set(
        "vector", local
    )
    m.transform(matrix)
    if matrix.is_negative:
        m.flip_normals()
    return bpy.data.objects.new(o.name + "_evaluated", m)


def main(a):
    cfg = a.cfg
    scene = bpy.context.scene
    graph = bpy.context.evaluated_depsgraph_get()
    originals = list(scene.objects)
    bindings = {
        name: p["id"] for p in cfg["props"] + cfg["seats"] for name in p["objects"]
    }
    batches = {}
    lights = []
    for room in cfg["rooms"]:
        rid = room["id"]
        groups = batches[rid] = {}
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
                obj = prepare_mesh(o, ev, matrix)
                if obj:
                    groups.setdefault(bindings.get(o.name, ""), []).append(obj)
    # Only change this in-memory copy. Preserve the original material graphs for export.
    for o in originals:
        bpy.data.objects.remove(o, do_unlink=True)
    for lamp in lights:
        scene.collection.objects.link(lamp)
    for mat in {
        mat
        for groups in batches.values()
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
        objects = []
        for part, group in batches[rid].items():
            for obj in group:
                scene.collection.objects.link(obj)
            select(group)
            if len(group) > 1:
                bpy.ops.object.join()
            obj = group[0]
            obj["room"] = rid
            obj["part"] = part
            obj.name = rid + "_" + (part or "static")
            objects.append(obj)
        atlas(objects, room, cfg, a.out / (rid + ".npz"))
        export_glb(a.assets / (rid + ".glb"))
    path = a.out / "packed.blend"
    if path == Path(bpy.data.filepath):
        raise ValueError("Choose a fresh output directory")
    bpy.ops.wm.save_as_mainfile(filepath=str(path), copy=True, relative_remap=True)


if __name__ == "__main__":
    args = arguments()
    import bpy

    default = bpy.data.materials.new("Default diffuse")
    default.use_nodes = True
    main(args)

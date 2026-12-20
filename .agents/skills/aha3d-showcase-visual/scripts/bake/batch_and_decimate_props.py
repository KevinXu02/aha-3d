"""Reduce static packs on evaluated copies before joining and packing LightUV."""

import math

import bpy


def simplify(obj, ratio):
    # Retain trim, material borders, primary UV seams and hard silhouette edges.
    dissolve = obj.modifiers.new("Planar", "DECIMATE")
    dissolve.decimate_type = "DISSOLVE"
    dissolve.angle_limit = math.radians(1.5)
    dissolve.delimit = {"MATERIAL", "SHARP", "SEAM", "UV", "NORMAL"}
    bpy.ops.object.modifier_apply(modifier=dissolve.name)
    if ratio >= 1:
        return
    import bmesh

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    protected = {
        v.index
        for e in mesh.edges
        if not e.is_manifold or e.seam or not e.smooth
        or e.calc_face_angle() > math.radians(25)
        or e.link_faces[0].material_index != e.link_faces[1].material_index
        for v in e.verts
    }
    mesh.free()
    if len(protected) == len(obj.data.vertices):
        return
    weights = obj.vertex_groups.new(name="Interior")
    weights.add(list(set(range(len(obj.data.vertices))) - protected), 1, "REPLACE")
    collapse = obj.modifiers.new("Interior", "DECIMATE")
    name = weights.name
    collapse.vertex_group = weights.name
    collapse.vertex_group_factor = 1000
    collapse.ratio = ratio
    bpy.ops.object.modifier_apply(modifier=collapse.name)
    obj.vertex_groups.remove(obj.vertex_groups[name])


def batch(group, pack, trim):
    """One joined mesh per motion/culling group, one primitive per material."""
    for obj in group:
        bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        if (pack or obj in trim) and len(obj.data.polygons) > 3:
            simplify(obj, trim.get(obj, (pack or {}).get("ratio", 1)))
    bpy.ops.object.select_all(action="DESELECT")
    for obj in group:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = group[0]
    if len(group) > 1:
        bpy.ops.object.join()
    bpy.ops.object.material_slot_remove_unused()
    return group[0]

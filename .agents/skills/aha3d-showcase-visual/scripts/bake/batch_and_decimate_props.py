"""Reduce static packs on evaluated copies before joining and packing LightUV."""

from collections import Counter

import bmesh
import bpy
import numpy as np


def warn(name, message, stats):
    print(f"Mesh warning [{name}] {message}")
    if stats is not None:
        stats["warnings"] += 1


def vectors(items, field, dtype="f"):
    result = np.empty((len(items), 3), dtype)
    items.foreach_get(field, result.ravel())
    return result


def ensure_corner_normals(m, normals=None):
    # Decode packed fan-relative directions before changing their reference frames.
    # Blender also expands POINT and FACE vectors when reading corner_normals.
    custom = m.attributes.get("custom_normal")
    ready = custom and custom.data_type == "FLOAT_VECTOR" and custom.domain == "CORNER"
    if normals is None:
        if not custom or ready:
            return
        normals = vectors(m.corner_normals, "vector")
    if not ready:
        if custom:
            m.attributes.remove(custom)
        custom = m.attributes.new("custom_normal", "FLOAT_VECTOR", "CORNER")
    custom.data.foreach_set("vector", normals.ravel())
    m.update()


def triangle_data(m):
    # Loop triangles also cover preserved n-gons without changing their indices.
    loops = vectors(m.loop_triangles, "loops", "i")
    vertices = vectors(m.loop_triangles, "vertices", "i")
    points = vectors(m.vertices, "co").astype(float)[vertices]
    u, v = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
    cross = np.cross(u, v)
    # Relative area keeps uniformly tiny details distinct from collapsed triangles.
    scale = np.maximum((u * u).sum(axis=1), (v * v).sum(axis=1))
    degenerate = np.linalg.norm(cross, axis=1) <= 1e-12 * scale
    normals = vectors(m.corner_normals, "vector")
    invalid = ~np.isfinite(normals).all(axis=1) | (np.linalg.norm(normals, axis=1) < 1e-6)
    opposed = np.einsum("ij,ikj->ik", cross, normals[loops]) < 0
    opposed &= ~degenerate[:, None] & ~invalid[loops]
    return loops, cross, degenerate, normals, invalid, opposed


def defects(m, bm):
    # Compare locations as well as counts so a removed defect cannot mask a new one.
    issues = Counter()
    for e in bm.edges:
        if e.is_manifold and not e.is_contiguous:
            issues["winding", tuple(sorted(tuple(v.co) for v in e.verts))] += 1
    loops, cross, collapsed, _, invalid, opposed = triangle_data(m)
    for i in np.flatnonzero(collapsed | (opposed | invalid[loops]).any(axis=1)):
        tri = tuple(tuple(m.vertices[j].co) for j in m.loop_triangles[i].vertices)
        if collapsed[i]:
            issues["collapsed", tri] += 1
        for j in np.flatnonzero(opposed[i] | invalid[loops[i]]):
            issues["shading", tri, j] += 1
    return issues, cross


def corner_signature(m, corners):
    # Use exact stored values, including every UV set, custom normal and color.
    values = []
    for attr in m.attributes:
        if attr.domain != "CORNER":
            continue
        data = attr.data
        field = next((k for k in ("value", "vector", "color") if hasattr(data[0], k)), None)
        if not field:
            return corners  # Unknown layer: keep distinct faces.
        values.extend(np.asarray(getattr(data[i], field)).tobytes() for i in corners)
    return tuple(values)


def clean_faces(m, bm, cross):
    # A folded polygon can have zero net area while containing real triangles.
    live = {t.polygon_index for t, nonzero in zip(m.loop_triangles, cross.any(axis=1)) if nonzero}
    seen, remove = {}, []
    for face in bm.faces:
        if face.index not in live:
            remove.append(face)
            continue
        verts = tuple(v.index for v in face.verts)
        start = verts.index(min(verts))
        key = (verts[start:] + verts[:start], face.material_index, face.smooth)
        corners = tuple(l.index for l in face.loops)
        corners = corners[start:] + corners[:start]
        # Only materialize attribute keys for coincident faces.
        if key not in seen:
            seen[key] = corners
            continue
        signatures = seen[key]
        if isinstance(signatures, tuple):
            signatures = seen[key] = {corner_signature(m, signatures)}
        signature = corner_signature(m, corners)
        if signature in signatures:
            remove.append(face)
        else:
            signatures.add(signature)
    if remove:
        bmesh.ops.delete(bm, geom=remove, context="FACES")
        bm.normal_update()
    return bool(remove)


def interior(bm):
    uvs = list(bm.loops.layers.uv.values())

    def planar(e):
        if not e.is_contiguous or e.seam or not e.smooth:
            return False
        a, b = e.link_faces
        if (a.material_index != b.material_index or a.smooth != b.smooth
                or (a.normal - b.normal).length > 1e-6):
            return False
        left, right = e.link_loops
        return all(x[layer].uv[:] == y[layer].uv[:] for layer in uvs
                   for x, y in ((left, right.link_loop_next), (left.link_loop_next, right)))

    protected = {v for e in bm.edges if not planar(e) for v in e.verts}
    return {v for v in bm.verts if v.is_manifold and v not in protected}


def simplify(obj, ratio, stats=None):
    if ratio >= 1:
        return
    original = obj.data
    ensure_corner_normals(original)
    bm = bmesh.new()
    bm.from_mesh(original)
    before, cross = defects(original, bm)
    changed = clean_faces(original, bm, cross)
    eligible = interior(bm)
    if not changed and not any(all(v in eligible for v in e.verts) for e in bm.edges):
        bm.free()
        return
    bm.verts.index_update()
    indices = [v.index for v in eligible]
    obj.data = original.copy()
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    if indices and len(obj.data.polygons) > 3:
        weights = obj.vertex_groups.new(name="Interior")
        weights.add(indices, 1, "REPLACE")
        collapse = obj.modifiers.new("Interior", "DECIMATE")
        name = weights.name
        collapse.vertex_group = name
        collapse.vertex_group_factor = 1000
        collapse.ratio = ratio
        bpy.ops.object.modifier_apply(modifier=collapse.name)
        obj.vertex_groups.remove(obj.vertex_groups[name])

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    after, _ = defects(obj.data, bm)
    introduced = after - before
    bm.free()
    if introduced:
        rejected = obj.data
        obj.data = original
        bpy.data.meshes.remove(rejected)
        counts = Counter()
        for (kind, *_), n in introduced.items():
            counts[kind] += n
        warn(obj.name, f"reduction discarded {dict(counts)}", stats)
        if stats is not None:
            stats["fallbacks"] += 1
    elif not original.users:
        bpy.data.meshes.remove(original)


def batch(group, pack, trim, stats=None):
    """One joined mesh per motion/culling group, one primitive per material."""
    for obj in group:
        bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        if pack or obj in trim:
            simplify(obj, trim.get(obj, (pack or {}).get("ratio", 1)), stats)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in group:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = group[0]
    if len(group) > 1:
        # Evaluated objects already share world space. Join appends in scene order.
        custom = any(o.data.has_custom_normals for o in group)
        if custom:
            for obj in group:
                ensure_corner_normals(obj.data)
            normals = np.concatenate([vectors(o.data.corner_normals, "vector") for o in group])
        bpy.ops.object.join()
        joined = group[0].data
        if custom and not np.array_equal(normals, vectors(joined.corner_normals, "vector")):
            ensure_corner_normals(joined, normals)
    bpy.ops.object.material_slot_remove_unused()
    return group[0]

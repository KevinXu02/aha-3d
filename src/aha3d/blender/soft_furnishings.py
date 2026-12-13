"""Artist-manner closed-manifold pillows and draped fabrics with BVH surface settling."""
import math
import os
from pathlib import Path
import random
import re
from types import SimpleNamespace

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from aha3d.blender.semantics import descendants, surface_slots, tag_root, tag_surface

PILLOW_KINDS = ('throw_pillow', 'bed_pillow', 'lumbar', 'seat_pad', 'bolster')
CLOTH_KINDS = ('curtain', 'duvet', 'bedspread', 'throw', 'tablecloth', 'runner')
DEFAULT_PILLOW_CLASS = dict(
    throw_pillow='pillow', bed_pillow='pillow', lumbar='pillow',
    seat_pad='cushion', bolster='bolster',
)
DEFAULT_CLOTH_THICKNESS = dict(
    curtain=0.002, bedspread=0.005, duvet=0.036,
    throw=0.005, tablecloth=0.002, runner=0.003,
)
CLEARANCE_M = 0.0022
_PILLOW_SUPPORT_DEFECT_STATUSES = ('unknown', 'missing', 'gap')
_CLOTH_MAX_SUPPORT_GAP_M = 0.0045


def _context(ctx=None, layout_path=None):
    if ctx is not None and hasattr(ctx, 'scene'):
        return ctx
    scene = bpy.context.scene
    world_from_room = None
    working_up = None
    if isinstance(ctx, dict):
        scene = ctx.get('scene', scene)
        world_from_room = ctx.get('world_from_room')
        working_up = ctx.get('working_up')
        layout_path = layout_path or ctx.get('layout_path')
    if layout_path:
        from aha3d.io import read
        from aha3d.video_input.fixed_runner import room_frame
        basis = room_frame(read(layout_path))
        world_from_room = Matrix(basis['world_from_room'])
        working_up = Vector(basis['working_up'])
    return SimpleNamespace(scene=scene, world_from_room=world_from_room, working_up=working_up)


def _scale(scene):
    s = float(scene.unit_settings.scale_length or 1.0)
    if not math.isfinite(s) or s <= 0:
        raise ValueError('Invalid scene unit scale')
    return s


def _to_world_point(pt_m, frame_name, ctx):
    p = np.asarray(pt_m, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError('Expected finite 3D metre point')
    if frame_name == 'room':
        if getattr(ctx, 'world_from_room', None) is None:
            raise ValueError('frame="room" requires ctx.world_from_room or layout_path')
        s = _scale(ctx.scene)
        m = np.asarray(ctx.world_from_room, dtype=float)
        return (m[:3, :3] @ (p / s) + m[:3, 3]) * s
    if frame_name != 'world':
        raise ValueError('frame must be "world" or "room"')
    return p


def _to_world_dir(vec, frame_name, ctx):
    v = np.asarray(vec, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-8:
        raise ValueError('Expected nonzero finite 3D axis')
    if frame_name == 'room':
        if getattr(ctx, 'world_from_room', None) is None:
            raise ValueError('frame="room" requires ctx.world_from_room or layout_path')
        m = np.asarray(ctx.world_from_room, dtype=float)
        v = m[:3, :3] @ v
    return v / np.linalg.norm(v)


def _working_up(ctx):
    up = getattr(ctx, 'working_up', None)
    if up is not None:
        v = np.asarray(up, dtype=float)
        if v.shape == (3,) and np.isfinite(v).all() and np.linalg.norm(v) > 1e-8:
            return v / np.linalg.norm(v)
    return np.array([0.0, 0.0, 1.0])


def _gravity_frame(ctx):
    """Right-handed orthonormal world_from_gravity 3x3 basis R_up with R_up[:, 2] == working_up (identity when Z-up)."""
    up = _working_up(ctx)
    z_world = np.array([0.0, 0.0, 1.0])
    if np.allclose(up, z_world, atol=1e-7):
        return z_world, np.eye(3, dtype=float), True
    ref = np.array([1.0, 0.0, 0.0]) if abs(float(up[0])) < 0.85 else np.array([0.0, 1.0, 0.0])
    e1 = ref - float(np.dot(ref, up)) * up
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    e2 /= np.linalg.norm(e2)
    return up, np.column_stack((e1, e2, up)), False


def _rotate_collider_entries(entries, r_up, is_z_up):
    if is_z_up:
        return entries
    out = []
    for e in entries:
        entry = _make_collider_entry(
            e['root_id'], e['mesh'], e['role'], e['v'] @ r_up, e['f'],
            surface_role=e.get('surface_role', ''),
        )
        if entry is not None:
            out.append(entry)
    return out


def _normalize_selector(sel):
    if sel is None or sel is False:
        return None
    if isinstance(sel, str):
        return dict(root_id=sel, mesh=None)
    if isinstance(sel, dict) and isinstance(sel.get('root_id'), str) and sel['root_id'].strip():
        return dict(root_id=sel['root_id'].strip(), mesh=sel.get('mesh'))
    raise ValueError('Selector must be a root_id string or {"root_id": ..., "mesh"?: ...}')


def _find_root(scene, root_id):
    matches = [o for o in scene.objects if o.get('instance_id') == root_id]
    if len(matches) > 1:
        raise ValueError(f'Duplicate instance_id: {root_id}')
    return matches[0] if matches else None


def _resolve_materials(material_spec, trim_spec, fallback_name, existing_mats=()):
    """Resolve [primary_mat, optional_trim_mat] BEFORE mutating any existing object."""
    def one(spec, default_name):
        if isinstance(spec, bpy.types.Material):
            return spec
        if isinstance(spec, str) and spec.strip():
            mat = bpy.data.materials.get(spec.strip())
            if mat is None:
                raise ValueError(f'Material not found in scene: {spec}')
            return mat
        if isinstance(spec, dict):
            from aha3d.core.author import make_material
            return make_material(spec.get('name', default_name), spec)
        return None

    primary = one(material_spec, fallback_name)
    if primary is None:
        if existing_mats:
            primary = existing_mats[0]
        else:
            from aha3d.core.author import make_material
            primary = make_material(fallback_name, {'color': [0.76, 0.73, 0.69], 'roughness': 0.84})

    trim = one(trim_spec, fallback_name + '_trim')
    if trim is None and material_spec is None and len(existing_mats) >= 2 and existing_mats[1] != primary:
        trim = existing_mats[1]
    return [primary, trim] if trim is not None else [primary]


def _pose_basis(pose, frame_name, ctx, *, upright_default=False, back_normal=None):
    if not isinstance(pose, dict) or 'origin_m' not in pose:
        raise ValueError('pose requires origin_m')
    origin = _to_world_point(pose['origin_m'], frame_name, ctx)
    if 'x_axis' in pose or 'y_axis' in pose:
        x = _to_world_dir(pose.get('x_axis', [1.0, 0.0, 0.0]), frame_name, ctx)
        y_raw = _to_world_dir(pose.get('y_axis', [0.0, 1.0, 0.0]), frame_name, ctx)
        y = y_raw - np.dot(y_raw, x) * x
        if np.linalg.norm(y) < 0.12:
            raise ValueError('pose x_axis and y_axis are nearly parallel')
        y /= np.linalg.norm(y)
        z = np.cross(x, y)
        z /= np.linalg.norm(z)
        return origin, x, y, z

    yaw = math.radians(float(pose.get('yaw_deg', 0.0)))
    roll = math.radians(float(pose.get('roll_deg', 0.0)))
    has_lean = 'lean_deg' in pose
    lean_deg = float(pose.get('lean_deg', 22.0 if upright_default else 0.0))
    up_w, r_up, is_z_up = _gravity_frame(ctx)

    def _horiz_dir(local_xy):
        if frame_name == 'room':
            return _to_world_dir(local_xy, 'room', ctx)
        return (local_xy if is_z_up else (r_up @ local_xy)) / np.linalg.norm(local_xy)

    if not upright_default and not has_lean:
        x = _horiz_dir(np.array([math.cos(yaw), math.sin(yaw), 0.0]))
        y = _horiz_dir(np.array([-math.sin(yaw), math.cos(yaw), 0.0]))
        y -= np.dot(y, x) * x
        y /= np.linalg.norm(y)
        z = np.cross(x, y)
        z /= np.linalg.norm(z)
    else:
        up = up_w.copy()
        if back_normal is not None and 'yaw_deg' not in pose:
            bn = np.asarray(back_normal, dtype=float)
            front_h = bn - float(np.dot(bn, up)) * up
            norm_f = float(np.linalg.norm(front_h))
            front_h = front_h / norm_f if norm_f > 1e-6 else _horiz_dir(np.array([0.0, -1.0, 0.0]))
            x = np.cross(up, -front_h)
            x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else _horiz_dir(np.array([1.0, 0.0, 0.0]))
        else:
            x = _horiz_dir(np.array([math.cos(yaw), math.sin(yaw), 0.0]))
            front_h = _horiz_dir(np.array([math.sin(yaw), -math.cos(yaw), 0.0]))
            up = np.cross(front_h, x)
            if float(np.dot(up, up_w)) < 0.0:
                up = -up
            up /= np.linalg.norm(up)
        lean = math.radians(lean_deg)
        y = math.cos(lean) * up - math.sin(lean) * front_h
        y -= np.dot(y, x) * x
        y /= np.linalg.norm(y)
        z = np.cross(x, y)
        z /= np.linalg.norm(z)

    if abs(roll) > 1e-7:
        c, s = math.cos(roll), math.sin(roll)
        x, y = c * x + s * y, -s * x + c * y
    return origin, x, y, z


def _make_collider_entry(rid, mesh_name, role, v, f, *, surface_role=''):
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    raw_n = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(raw_n, axis=1)
    valid = areas > 1e-12
    if not np.any(valid):
        return None
    f = f[valid]
    normals = raw_n[valid] / (2.0 * areas[valid, None])
    tree = BVHTree.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)
    return dict(
        root_id=rid, mesh=mesh_name, role=role, surface_role=surface_role,
        v=v, f=f, normals=normals, areas=areas[valid],
        lo=v.min(0), hi=v.max(0), tree=tree,
    )


def _collection_render_objects(col, cache, visiting=None):
    cid = id(col)
    cached = cache.get(cid)
    if cached is not None:
        return cached
    if col is None or col.hide_render:
        cache[cid] = frozenset()
        return cache[cid]
    if visiting is None:
        visiting = set()
    if cid in visiting:
        return frozenset()
    visiting.add(cid)
    objs = set()
    for o in col.objects:
        if o.hide_render:
            continue
        objs.add(o.name)
        if o.instance_type == 'COLLECTION' and o.instance_collection is not None:
            objs |= _collection_render_objects(o.instance_collection, cache, visiting)
    for ch_col in col.children:
        objs |= _collection_render_objects(ch_col, cache, visiting)
    visiting.remove(cid)
    res = frozenset(objs)
    cache[cid] = res
    return res


def _scene_colliders(scene, exclude_roots=()):
    """Collect render-visible mesh triangles in world metres grouped by root_id and mesh name."""
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    s = _scale(scene)
    excluded = set(exclude_roots)
    vl_src = bpy.context.view_layer if scene == bpy.context.scene else scene.view_layers[0]

    allowed = set()
    def visit(layer):
        if layer.exclude or layer.collection.hide_render:
            return
        allowed.update(o.name for o in layer.collection.objects)
        for c in layer.children:
            visit(c)
    visit(vl_src.layer_collection)

    def ancestry(o):
        while o:
            yield o
            o = o.parent

    col_cache = {}
    entries = []
    for inst in dg.object_instances:
        obj = inst.object
        original = obj.original
        if inst.is_instance and inst.parent:
            ic = getattr(inst.parent.original, 'instance_collection', None)
            if ic is not None and (ic.hide_render or original.name not in _collection_render_objects(ic, col_cache)):
                continue
        anchor = inst.parent.original if inst.is_instance and inst.parent else original
        if anchor.name not in allowed or anchor.hide_render or original.hide_render:
            continue
        if obj.type not in {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'}:
            continue
        chain = list(ancestry(anchor))
        root = next((a for a in chain if a.get('instance_id')), chain[-1])
        rid = str(root.get('instance_id') or 'object:' + root.name)
        if rid in excluded:
            continue
        mesh = obj.to_mesh()
        try:
            if not mesh or not mesh.vertices:
                continue
            mesh.calc_loop_triangles()
            if not len(mesh.loop_triangles):
                continue
            v = np.array([p.co[:] for p in mesh.vertices], dtype=float)
            m = np.asarray(inst.matrix_world, dtype=float)
            v = (v @ m[:3, :3].T + m[:3, 3]) * s
            f = np.array([t.vertices[:] for t in mesh.loop_triangles], dtype=int)
            if np.linalg.det(m[:3, :3]) < 0.0:
                f = f[:, [0, 2, 1]]
            srole = str(original.get('surface_role', '')).strip().lower()
            if not srole:
                slots = surface_slots(original)
                if slots:
                    srole = str(next(iter(slots.values()), '')).strip().lower()
            sem_cls = str(root.get('semantic_class', '')).strip().lower()
            entry = _make_collider_entry(rid, original.name, sem_cls, v, f, surface_role=srole)
            if entry is not None:
                entries.append(entry)
        finally:
            obj.to_mesh_clear()
    return entries


def _select_entries(entries, selector):
    if selector is None:
        return []
    rid = selector['root_id']
    mesh_name = selector.get('mesh')
    matched = [e for e in entries if e['root_id'] == rid and (mesh_name is None or e['mesh'] == mesh_name)]
    if not matched:
        available = sorted({e['mesh'] for e in entries if e['root_id'] == rid})
        if available and mesh_name:
            raise ValueError(f'Mesh {mesh_name!r} not found under root {rid!r}; available: {available}')
        raise ValueError(f'Support/target root {rid!r} has no visible geometry in scene')
    return matched


def _raycast_entries(entries, origin, direction, max_dist=3.0, min_normal_dot=None, align_vec=None):
    best = None
    o_vec = Vector(origin)
    d_vec = Vector(direction)
    for e in entries:
        loc, normal, idx, dist = e['tree'].ray_cast(o_vec, d_vec, max_dist)
        if loc is None:
            continue
        true_n = e['normals'][idx]
        if min_normal_dot is not None and align_vec is not None:
            if float(np.dot(true_n, align_vec)) < min_normal_dot:
                continue
        if best is None or dist < best['dist']:
            best = dict(point=np.array([loc.x, loc.y, loc.z], dtype=float),
                        normal=true_n, dist=float(dist),
                        root_id=e['root_id'], mesh=e['mesh'], role=e['role'])
    return best


def _nonadjacent_self_intersection_pairs(v_world, faces):
    if not len(v_world) or not len(faces) or not np.isfinite(v_world).all():
        return []
    tree = BVHTree.FromPolygons(v_world.tolist(), faces.tolist(), all_triangles=True)
    crossings = []
    for i, j in tree.overlap(tree):
        if i >= j:
            continue
        ti, tj = faces[i], faces[j]
        if (ti[0] == tj[0] or ti[0] == tj[1] or ti[0] == tj[2]
                or ti[1] == tj[0] or ti[1] == tj[1] or ti[1] == tj[2]
                or ti[2] == tj[0] or ti[2] == tj[1] or ti[2] == tj[2]):
            continue
        crossings.append((int(i), int(j)))
    return crossings


def _untangle_self_intersections(v_world, polys, tris, max_passes=64):
    """Localized 2-ring Laplacian untangling whenever any non-adjacent triangle pair crosses."""
    pairs = _nonadjacent_self_intersection_pairs(v_world, tris)
    if not pairs:
        return v_world
    adj = [set() for _ in range(len(v_world))]
    for poly in polys:
        m_p = len(poly)
        for k_p in range(m_p):
            u_i, v_i = int(poly[k_p]), int(poly[(k_p + 1) % m_p])
            adj[u_i].add(v_i)
            adj[v_i].add(u_i)
    adj_lists = [list(s_a) for s_a in adj]
    cur = v_world.copy()
    for _ in range(max_passes):
        bad_v = set()
        for fi, fj in pairs:
            bad_v.update(int(x) for x in tris[fi])
            bad_v.update(int(x) for x in tris[fj])
        ring = set(bad_v)
        for vi in list(bad_v):
            ring.update(adj_lists[vi])
        for vi in list(ring):
            ring.update(adj_lists[vi])
        nxt = cur.copy()
        for vi in ring:
            nbrs = adj_lists[vi]
            if nbrs:
                lam = 0.42 if vi in bad_v else 0.24
                nxt[vi] = (1.0 - lam) * cur[vi] + lam * cur[nbrs].mean(0)
        cur = nxt
        pairs = _nonadjacent_self_intersection_pairs(cur, tris)
        if not pairs:
            break
    return cur


def _mesh_topology_metrics(v_world, faces):
    if v_world is None or faces is None or not len(v_world) or not len(faces):
        return dict(
            vertex_count=0, triangle_count=0, watertight=False,
            consistent_winding=False, outward_oriented=False, self_intersections=0,
            volume_m3=0.0, convex_hull_volume_m3=0.0, convex_volume_ratio=0.0,
            com_world_m=[0.0, 0.0, 0.0],
        )
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges_sorted = np.sort(edges, axis=1)
    _, edge_inv, counts = np.unique(edges_sorted, axis=0, return_inverse=True, return_counts=True)
    watertight = bool(counts.size and np.all(counts == 2))
    _, dir_counts = np.unique(edges, axis=0, return_counts=True)
    consistent_winding = bool(watertight and dir_counts.size == len(edges) and np.all(dir_counts == 1))
    self_intersections = len(_nonadjacent_self_intersection_pairs(v_world, faces))
    origin = v_world.mean(0)
    q = v_world - origin
    signed = np.einsum('ij,ij->i', q[faces[:, 0]], np.cross(q[faces[:, 1]], q[faces[:, 2]])) / 6.0
    total_signed = float(signed.sum())
    volume = abs(total_signed)
    com = (origin + (signed[:, None] * (q[faces[:, 0]] + q[faces[:, 1]] + q[faces[:, 2]]) / 4.0).sum(0) / total_signed
           if abs(total_signed) > 1e-12 else origin)

    # Every edge-connected surface shell must be strictly outward-oriented (prevents a large positive shell masking a small inverted shell)
    n_e = int(len(counts))
    ep = list(range(n_e))
    tri_edges = edge_inv.reshape(3, len(faces)).T
    for e0, e1, e2 in tri_edges.tolist():
        r0 = e0
        while ep[r0] != r0:
            ep[r0] = ep[ep[r0]]
            r0 = ep[r0]
        r1 = e1
        while ep[r1] != r1:
            ep[r1] = ep[ep[r1]]
            r1 = ep[r1]
        if r0 != r1:
            ep[r1] = r0
        r2 = e2
        while ep[r2] != r2:
            ep[r2] = ep[ep[r2]]
            r2 = ep[r2]
        if r0 != r2:
            ep[r2] = r0
    comp_vols = {}
    for t_idx, e0 in enumerate(edge_inv[:len(faces)].tolist()):
        r0 = e0
        while ep[r0] != r0:
            r0 = ep[r0]
        comp_vols[r0] = comp_vols.get(r0, 0.0) + float(signed[t_idx])
    all_shells_outward = bool(comp_vols) and all(v_c > 1e-12 for v_c in comp_vols.values())

    bm = bmesh.new()
    try:
        for pt in q:
            bm.verts.new(pt)
        bmesh.ops.convex_hull(bm, input=list(bm.verts), use_existing_faces=False)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        hull_vol = abs(float(bm.calc_volume(signed=True)))
    finally:
        bm.free()
    ratio = float(volume / hull_vol) if hull_vol > 1e-12 else 0.0
    return dict(
        vertex_count=int(len(v_world)),
        triangle_count=int(len(faces)),
        watertight=watertight,
        consistent_winding=consistent_winding,
        outward_oriented=bool(total_signed > 1e-12 and all_shells_outward),
        self_intersections=int(self_intersections),
        volume_m3=round(volume, 7),
        convex_hull_volume_m3=round(hull_vol, 7),
        convex_volume_ratio=round(ratio, 5),
        com_world_m=[round(float(c), 5) for c in com],
    )


def _quintic_c2(t):
    """C2 quintic falloff: 1 at t<=0, 0 at t>=1, zero 1st & 2nd derivatives at both endpoints."""
    u = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
    return np.clip(1.0 - u * u * u * (10.0 - u * (15.0 - 6.0 * u)), 0.0, 1.0)


def _smoothstep01(a, b, x):
    u = np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _clustered_grid(n, edge_power=1.38):
    t = np.linspace(-1.0, 1.0, n + 1)
    return np.sign(t) * (1.0 - (1.0 - np.abs(t)) ** edge_power)


def _build_sewn_pillow_local(kind, size_m, seed=0, upright=False):
    """Build a watertight plush stuffed-fabric pillow with rounded border roll, soft corners, and continuous dome loft."""
    w, h, thickness = map(float, size_m)
    rng = random.Random(int(seed))
    nu, nv, nb = 28, 28, 6
    su = _clustered_grid(nu, 1.36)
    sv = _clustered_grid(nv, 1.36)

    if kind == 'seat_pad':
        gusset_frac, dome_pow = 0.48, 0.38
        waist_x, waist_y, ear_flare, corner_k = 0.004, 0.004, 0.0, 0.36
        chop, belly_shift, loft_boost = 0.0, 0.0, 1.00
    elif kind == 'bed_pillow':
        gusset_frac, dome_pow = 0.115, 0.47
        waist_x, waist_y, ear_flare, corner_k = 0.018, 0.018, 0.008, 0.58
        chop = 0.008 if upright else 0.0
        belly_shift = 0.15 if upright else 0.0
        loft_boost = 1.28
    elif kind == 'lumbar':
        gusset_frac, dome_pow = 0.150, 0.49
        waist_x, waist_y, ear_flare, corner_k = 0.016, 0.020, 0.008, 0.56
        chop = 0.007 if upright else 0.0
        belly_shift = 0.13 if upright else 0.0
        loft_boost = 1.24
    else:  # throw_pillow: plush rounded border roll, flat stable lower edge + soft crowned upper edge
        gusset_frac, dome_pow = 0.185, 0.50
        waist_x, waist_y, ear_flare, corner_k = 0.022, 0.022, 0.010, 0.52
        chop = 0.010 if upright else 0.0
        belly_shift = 0.16 if upright else 0.0
        loft_boost = 1.30

    phase1 = rng.uniform(0.0, 2.0 * math.pi)
    phase2 = rng.uniform(0.0, 2.0 * math.pi)
    chop_u0 = rng.uniform(-0.08, 0.08)
    corner_phases = [rng.uniform(0.0, 2.0 * math.pi) for _ in range(4)]
    ear_asym = [rng.uniform(-0.004, 0.004) for _ in range(4)]
    amp = 0.0075 * thickness if kind != 'seat_pad' else 0.0020 * thickness
    d_seam_norm = math.sqrt(2.020)

    def panel_point(u, v, side_sign):
        rc = abs(u) * abs(v)
        # Smooth C^inf superellipse corner rounding eliminates 90-degree crisp paper spikes
        s_corner = 1.0 / ((1.0 + corner_k * (u * u) * (v * v)) ** 0.25)
        c_quad = (0 if u < 0 else 1) + (0 if v < 0 else 2)
        ear = 1.0 + (ear_flare + ear_asym[c_quad]) * (u * u) * (v * v)
        # Keep lower bearing edge (v < 0) non-rocking while giving upper crown (v > 0) soft outward stuffed fullness
        top_crown_y = (-0.016 * max(0.0, v)) if (upright and kind != 'seat_pad') else 0.0
        eff_wy = waist_y * (1.0 - 0.85 * max(0.0, v)) + top_crown_y
        wx = (1.0 - waist_x * (1.0 - v * v)) * ear * s_corner
        wy = (1.0 - eff_wy * (1.0 - u * u)) * ear * s_corner
        px = 0.5 * w * u * wx
        chop_dent = chop * math.exp(-((u - chop_u0) / 0.40) ** 2) * ((0.5 * (1.0 + v)) ** 5.0)
        py = 0.5 * h * (v * wy - chop_dent)

        a_u = max(0.0, 1.0 - u * u)
        b_v = max(0.0, 1.0 - v * v)
        edge_env = a_u * b_v
        d_seam = min(1.0, ((a_u * b_v) / math.sqrt(a_u * a_u + b_v * b_v + 0.020)) * d_seam_norm)
        # Blend ellipsoidal shoulder fullness near the border with continuous center-to-edge 3D pillow dome
        w_sh = 0.44 if kind == 'throw_pillow' else 0.52
        crown = w_sh * (d_seam ** dome_pow) + (1.0 - w_sh) * (edge_env ** 0.80)
        belly = 1.0 - belly_shift * v
        if upright and kind != 'seat_pad':
            py -= 0.009 * h * edge_env
        slouch_fwd = (0.014 * thickness * 0.5 * (1.0 - v) * crown) if (upright and kind != 'seat_pad') else 0.0
        ear_curl = (0.006 * thickness * (u * u) * (v * v) * v) if kind != 'seat_pad' else 0.0

        gathers = 0.0
        if kind != 'seat_pad':
            for c_idx, (su_c, sv_c) in enumerate(((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))):
                r_d = 0.5 * ((1.0 - su_c * u) + (1.0 - sv_c * v))
                q_d = 0.5 * ((1.0 - su_c * u) - (1.0 - sv_c * v))
                phi = corner_phases[c_idx] + (0.0 if side_sign > 0 else 1.15)
                gathers += 0.0018 * math.exp(-((r_d - 0.22) / 0.16) ** 2 - (q_d / 0.12) ** 2) * math.cos(
                    2.0 * math.pi * q_d / 0.13 + phi
                )

        ripple = 0.0 if (not upright and side_sign < 0) else amp * (edge_env ** 1.3) * (
            0.65 * math.sin(1.7 * u + 1.3 * v + phase1) + 0.35 * math.cos(2.3 * u - 1.5 * v + phase2)
        )
        corner_pinch = 1.0 - (0.24 if kind != 'seat_pad' else 0.10) * (rc ** 1.3)
        eff_t = thickness * loft_boost
        half_g = 0.5 * gusset_frac * thickness * corner_pinch
        half_dome = 0.5 * (eff_t - gusset_frac * thickness)
        pz = slouch_fwd + ear_curl + side_sign * (half_g + half_dome * crown * belly + crown * gathers + ripple)
        return (px, py, pz)

    def _panel_side_val(d_ring, sign):
        return sign * (0.25 + 0.75 * float(_smoothstep01(0.0, 4.0, float(d_ring))))

    ring_stiff = {0: 1.0, 1: 0.55, 2: 0.22, 3: 0.06}
    verts, uv_coords, seam_weights, panel_sides = [], [], [], []
    front_idx = np.zeros((nu + 1, nv + 1), dtype=int)
    for j, v in enumerate(sv):
        for i, u in enumerate(su):
            front_idx[i, j] = len(verts)
            verts.append(panel_point(u, v, +1.0))
            uv_coords.append((float(u), float(v)))
            d_ring = min(i, nu - i, j, nv - j)
            seam_weights.append(ring_stiff.get(d_ring, 0.0))
            panel_sides.append(_panel_side_val(d_ring, +1.0))

    perim_uv = (
        [(i, 0) for i in range(nu)]
        + [(nu, j) for j in range(nv)]
        + [(i, nv) for i in range(nu, 0, -1)]
        + [(0, j) for j in range(nv, 0, -1)]
    )
    n_perim = len(perim_uv)
    front_ring = [int(front_idx[i, j]) for i, j in perim_uv]

    back_idx = np.zeros((nu + 1, nv + 1), dtype=int)
    for j in range(1, nv):
        for i in range(1, nu):
            back_idx[i, j] = len(verts)
            verts.append(panel_point(su[i], sv[j], -1.0))
            uv_coords.append((float(su[i]), float(sv[j])))
            d_ring = min(i, nu - i, j, nv - j)
            seam_weights.append(ring_stiff.get(d_ring, 0.0))
            panel_sides.append(_panel_side_val(d_ring, -1.0))
    for i, j in perim_uv:
        back_idx[i, j] = len(verts)
        verts.append(panel_point(su[i], sv[j], -1.0))
        uv_coords.append((float(su[i]), float(sv[j])))
        seam_weights.append(1.0)
        panel_sides.append(-0.25)
    back_ring = [int(back_idx[i, j]) for i, j in perim_uv]

    seam_rings = [front_ring]
    if kind == 'seat_pad':
        bead_base = 0.0025
    elif kind == 'bed_pillow':
        bead_base = min(0.0050, max(0.0036, 0.028 * thickness))
    else:
        bead_base = max(0.0045, 0.044 * thickness)
    for k in range(1, nb):
        frac = k / nb
        angle = math.pi * frac
        ps_ring = 0.25 * math.cos(angle)
        ring = []
        for p_i, (ii, jj) in enumerate(perim_uv):
            pf = np.asarray(verts[front_ring[p_i]], dtype=float)
            pb = np.asarray(verts[back_ring[p_i]], dtype=float)
            rc = abs(su[ii]) * abs(sv[jj])
            bulge = bead_base * (1.0 - (0.28 if kind != 'seat_pad' else 0.10) * (rc ** 1.3)) * math.sin(angle)
            xy = (1.0 - frac) * pf[:2] + frac * pb[:2]
            n_xy = xy / max(np.linalg.norm(xy), 1e-8)
            z_val = 0.5 * (pf[2] - pb[2]) * math.cos(angle) + 0.5 * (pf[2] + pb[2])
            ring.append(len(verts))
            verts.append((float(xy[0] + bulge * n_xy[0]), float(xy[1] + bulge * n_xy[1]), float(z_val)))
            uv_coords.append((float(su[ii]), float(sv[jj])))
            seam_weights.append(1.0)
            panel_sides.append(ps_ring)
        seam_rings.append(ring)
    seam_rings.append(back_ring)

    quads, quad_uvs, trim_slots = [], [], []
    for j in range(nv):
        for i in range(nu):
            quads.append((int(front_idx[i, j]), int(front_idx[i + 1, j]),
                          int(front_idx[i + 1, j + 1]), int(front_idx[i, j + 1])))
            quad_uvs.append([
                (0.02 + 0.46 * (0.5 * (su[ii] + 1.0)), 0.02 + 0.80 * (0.5 * (sv[jj] + 1.0)))
                for ii, jj in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
            ])
            trim_slots.append(0)

    for j in range(nv):
        for i in range(nu):
            quads.append((int(back_idx[i, j]), int(back_idx[i, j + 1]),
                          int(back_idx[i + 1, j + 1]), int(back_idx[i + 1, j])))
            quad_uvs.append([
                (0.52 + 0.46 * (0.5 * (su[ii] + 1.0)), 0.02 + 0.80 * (0.5 * (sv[jj] + 1.0)))
                for ii, jj in ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))
            ])
            trim_slots.append(0)

    for k in range(nb):
        r0, r1 = seam_rings[k], seam_rings[k + 1]
        v0, v1 = 0.85 + 0.13 * (k / nb), 0.85 + 0.13 * ((k + 1) / nb)
        for p in range(n_perim):
            pn = (p + 1) % n_perim
            quads.append((r0[p], r1[p], r1[pn], r0[pn]))
            u0, u1 = 0.02 + 0.96 * (p / n_perim), 0.02 + 0.96 * ((p + 1) / n_perim)
            quad_uvs.append([(u0, v0), (u0, v1), (u1, v1), (u1, v0)])
            trim_slots.append(1)

    return (
        np.asarray(verts, dtype=float),
        quads,
        quad_uvs,
        trim_slots,
        np.asarray(uv_coords, dtype=float),
        np.asarray(seam_weights, dtype=float),
        np.asarray(panel_sides, dtype=float),
    )


def _build_bolster_local(size_m, seed=0):
    """Build a watertight cylindrical bolster pillow along local X (length=W, diameters=H, T)."""
    length, diam_y, diam_z = map(float, size_m)
    n_theta, n_x, n_cap = 36, 26, 5
    sx = _clustered_grid(n_x, 1.35)
    verts, rings = [], []

    for ux in sx:
        shoulder = max(0.28, (1.0 - 0.50 * (abs(ux) ** 4.0))) ** 0.45
        crown = 1.0 + 0.030 * (1.0 - ux * ux)
        x = 0.5 * length * ux
        ring = []
        for it in range(n_theta):
            ang = 2.0 * math.pi * it / n_theta
            pleat = 1.0 + 0.004 * math.cos(12.0 * ang) * (abs(ux) ** 2.0)
            y = 0.5 * diam_y * shoulder * crown * pleat * math.cos(ang)
            z = 0.5 * diam_z * shoulder * crown * pleat * math.sin(ang)
            ring.append(len(verts))
            verts.append((x, y, z))
        rings.append(ring)

    polys, poly_uvs, trim_slots = [], [], []
    for ix in range(n_x):
        r0, r1 = rings[ix], rings[ix + 1]
        u0, u1 = 0.02 + 0.72 * (ix / n_x), 0.02 + 0.72 * ((ix + 1) / n_x)
        is_trim = 1 if ix in (0, n_x - 1) else 0
        for it in range(n_theta):
            itn = (it + 1) % n_theta
            polys.append((r0[it], r0[itn], r1[itn], r1[it]))
            v0, v1 = 0.02 + 0.96 * (it / n_theta), 0.02 + 0.96 * ((it + 1) / n_theta)
            poly_uvs.append([(u0, v0), (u0, v1), (u1, v1), (u1, v0)])
            trim_slots.append(is_trim)

    for end_sign, base_ring, uv_cx in ((-1.0, rings[0], 0.87), (+1.0, rings[-1], 0.87)):
        uv_cy = 0.25 if end_sign < 0 else 0.75
        cap_rings = [base_ring]
        base_pts = np.asarray([verts[k] for k in base_ring], dtype=float)
        center_yz = base_pts[:, 1:].mean(0)
        base_x = float(base_pts[:, 0].mean())
        for ic in range(1, n_cap):
            frac = 1.0 - ic / n_cap
            dome_x = base_x + end_sign * 0.020 * min(diam_y, diam_z) * math.sin(0.5 * math.pi * (1.0 - frac))
            ring = []
            for it in range(n_theta):
                yz = center_yz + frac * (base_pts[it, 1:] - center_yz)
                ring.append(len(verts))
                verts.append((dome_x, float(yz[0]), float(yz[1])))
            cap_rings.append(ring)
        tip_idx = len(verts)
        verts.append((base_x + end_sign * 0.018 * min(diam_y, diam_z), float(center_yz[0]), float(center_yz[1])))

        for ic in range(n_cap - 1):
            r_out, r_in = cap_rings[ic], cap_rings[ic + 1]
            ro_uv, ri_uv = 0.11 * (1.0 - ic / n_cap), 0.11 * (1.0 - (ic + 1) / n_cap)
            for it in range(n_theta):
                itn = (it + 1) % n_theta
                a0, a1 = 2.0 * math.pi * it / n_theta, 2.0 * math.pi * (it + 1) / n_theta
                if end_sign > 0:
                    polys.append((r_out[it], r_out[itn], r_in[itn], r_in[it]))
                    poly_uvs.append([
                        (uv_cx + ro_uv * math.cos(a0), uv_cy + ro_uv * math.sin(a0)),
                        (uv_cx + ro_uv * math.cos(a1), uv_cy + ro_uv * math.sin(a1)),
                        (uv_cx + ri_uv * math.cos(a1), uv_cy + ri_uv * math.sin(a1)),
                        (uv_cx + ri_uv * math.cos(a0), uv_cy + ri_uv * math.sin(a0)),
                    ])
                else:
                    polys.append((r_out[it], r_in[it], r_in[itn], r_out[itn]))
                    poly_uvs.append([
                        (uv_cx + ro_uv * math.cos(a0), uv_cy + ro_uv * math.sin(a0)),
                        (uv_cx + ri_uv * math.cos(a0), uv_cy + ri_uv * math.sin(a0)),
                        (uv_cx + ri_uv * math.cos(a1), uv_cy + ri_uv * math.sin(a1)),
                        (uv_cx + ro_uv * math.cos(a1), uv_cy + ro_uv * math.sin(a1)),
                    ])
                trim_slots.append(0)
        last_ring = cap_rings[-1]
        ri_uv = 0.11 / n_cap
        for it in range(n_theta):
            itn = (it + 1) % n_theta
            a0, a1 = 2.0 * math.pi * it / n_theta, 2.0 * math.pi * (it + 1) / n_theta
            if end_sign > 0:
                polys.append((last_ring[it], last_ring[itn], tip_idx))
                poly_uvs.append([
                    (uv_cx + ri_uv * math.cos(a0), uv_cy + ri_uv * math.sin(a0)),
                    (uv_cx + ri_uv * math.cos(a1), uv_cy + ri_uv * math.sin(a1)),
                    (uv_cx, uv_cy),
                ])
            else:
                polys.append((last_ring[it], tip_idx, last_ring[itn]))
                poly_uvs.append([
                    (uv_cx + ri_uv * math.cos(a0), uv_cy + ri_uv * math.sin(a0)),
                    (uv_cx, uv_cy),
                    (uv_cx + ri_uv * math.cos(a1), uv_cy + ri_uv * math.sin(a1)),
                ])
            trim_slots.append(0)
    return np.asarray(verts, dtype=float), polys, poly_uvs, trim_slots


def _diffeo_clearance(d, eps, band):
    """Strictly monotonic C1 smooth clearance map: f(d) >= max(d, eps) and f'(d) >= 0.17 > 0 (never flattens 3D layers)."""
    d = np.asarray(d, dtype=float)
    d_min = float(d.min()) if d.size else float(eps)
    if d_min >= eps - 1e-9:
        return d.copy()
    depth = float(eps) - d_min
    b = max(float(band), 1.90 * depth, 1e-4)
    span = b + depth
    out = d.copy()
    mask = d < float(eps) + b
    if np.any(mask):
        u = np.clip((d[mask] - d_min) / span, 0.0, 1.0)
        m0 = 0.26 * b
        alpha = (span - m0) / (b - m0)
        out[mask] = float(eps) + m0 * u + (b - m0) * (u ** alpha)
    return out


def _polygons_to_triangles(polys):
    tris = []
    for p in polys:
        if len(p) == 3:
            tris.append((p[0], p[1], p[2]))
        elif len(p) == 4:
            tris.append((p[0], p[1], p[2]))
            tris.append((p[0], p[2], p[3]))
        else:
            for k in range(1, len(p) - 1):
                tris.append((p[0], p[k], p[k + 1]))
    return np.asarray(tris, dtype=int)


def _hull_2d_margin(points_xy, query_xy):
    if len(points_xy) < 3:
        return -1.0, 0.0
    from mathutils.geometry import convex_hull_2d
    pts = np.asarray(points_xy, dtype=float)
    idx = convex_hull_2d([Vector((float(x), float(y))) for x, y in pts])
    if len(idx) < 3:
        return -1.0, 0.0
    hull = pts[idx]
    area2 = sum(hull[i, 0] * hull[(i + 1) % len(hull), 1] - hull[(i + 1) % len(hull), 0] * hull[i, 1]
                for i in range(len(hull)))
    if area2 < 0:
        hull = hull[::-1]
    if abs(area2) < 1e-8:
        return -1.0, 0.0
    q = np.asarray(query_xy, dtype=float)
    margins = []
    for i in range(len(hull)):
        a, b = hull[i], hull[(i + 1) % len(hull)]
        edge = b - a
        elen = float(np.linalg.norm(edge))
        if elen < 1e-8:
            continue
        inward = np.array([-edge[1], edge[0]]) / elen
        margins.append(float(np.dot(q - a, inward)))
    return float(min(margins)) if margins else -1.0, 0.5 * abs(float(area2))


def _find_back_plane(origin, x_ax, y_ax, z_ax, max_dim, n_seat, candidate_back, rear_pillows=()):
    """Multi-angle & outer-envelope backrest finder; prioritizes declared backrest unless a rear pillow sits directly behind."""
    if not candidate_back and not rear_pillows:
        return None, None, x_ax, z_ax, None

    z_h = np.array([z_ax[0], z_ax[1], 0.0])
    if np.linalg.norm(z_h) < 1e-4:
        z_h = np.array([-y_ax[0], -y_ax[1], 0.0])
    if np.linalg.norm(z_h) > 1e-4:
        z_h /= np.linalg.norm(z_h)
    else:
        z_h = np.array([0.0, -1.0, 0.0])

    # Check if an already-placed rear sham sits DIRECTLY behind pillow center (never let a side-neighbor hijack backrest!)
    if rear_pillows:
        center_hits = []
        for deg in (0.0, -8.0, 8.0):
            ang = math.radians(deg)
            c, s = math.cos(ang), math.sin(ang)
            probe_dir = np.array([c * (-z_h[0]) - s * (-z_h[1]), s * (-z_h[0]) + c * (-z_h[1]), 0.0])
            for u_off in np.linspace(-0.08 * max_dim, 0.08 * max_dim, 3):
                for z_off in np.linspace(-0.06 * max_dim, 0.16 * max_dim, 3):
                    start = origin + u_off * x_ax + np.array([0.0, 0.0, z_off]) - 0.06 * max_dim * probe_dir
                    hit = _raycast_entries(
                        rear_pillows, start, probe_dir, max_dist=0.38 * max_dim,
                        min_normal_dot=0.55, align_vec=-probe_dir,
                    )
                    if hit is not None and abs(float(np.dot(hit['normal'], n_seat))) <= 0.82:
                        center_hits.append(hit)
        if len(center_hits) >= 5:
            r_pts = np.asarray([b['point'] for b in center_hits])
            n_b = np.asarray([b['normal'] for b in center_hits]).mean(0)
            n_b /= max(np.linalg.norm(n_b), 1e-8)
            s_front = float(np.percentile(r_pts @ n_b, 92))
            q_b = origin + (s_front - float(origin @ n_b)) * n_b
            return q_b, n_b, x_ax, z_ax, center_hits[0]['root_id']

    if not candidate_back:
        return None, None, x_ax, z_ax, None

    # Search angular fan around -z_h (rear) first, then +z_h (if front/back was flipped)
    best_hits = []
    best_flip = False
    reach = 0.85 * max_dim
    for sign, flipped in ((-1.0, False), (+1.0, True)):
        base_dir = sign * z_h
        for deg in (0.0, -20.0, 20.0, -42.0, 42.0):
            ang = math.radians(deg)
            c, s = math.cos(ang), math.sin(ang)
            probe_dir = np.array([c * base_dir[0] - s * base_dir[1], s * base_dir[0] + c * base_dir[1], 0.0])
            found = []
            for u_off in np.linspace(-0.30 * max_dim, 0.30 * max_dim, 5):
                for z_off in np.linspace(-0.12 * max_dim, 0.28 * max_dim, 5):
                    start = origin + u_off * x_ax + np.array([0.0, 0.0, z_off]) - 0.14 * max_dim * probe_dir
                    hit = _raycast_entries(
                        candidate_back, start, probe_dir, max_dist=reach,
                        min_normal_dot=0.25, align_vec=-probe_dir,
                    )
                    if hit is not None and abs(float(np.dot(hit['normal'], n_seat))) <= 0.88:
                        found.append(hit)
            if len(found) > len(best_hits):
                best_hits = found
                best_flip = flipped
        if len(best_hits) >= 3:
            break

    if len(best_hits) < 3:
        near_candidates = []
        for e in candidate_back:
            if np.any(e['hi'] < origin - 0.75 * max_dim) or np.any(e['lo'] > origin + 0.75 * max_dim):
                continue
            loc, _, f_idx, dist = e['tree'].find_nearest(Vector(origin))
            if loc is not None and dist <= 0.65 * max_dim:
                fn = e['normals'][f_idx]
                if abs(float(np.dot(fn, n_seat))) <= 0.88:
                    pt = np.array([loc.x, loc.y, loc.z], dtype=float)
                    to_origin = origin - pt
                    if np.linalg.norm(to_origin) > 1e-5 and float(np.dot(fn, to_origin)) < 0:
                        fn = -fn
                    near_candidates.append((dist, pt, fn, e['root_id']))
        if near_candidates:
            near_candidates.sort(key=lambda r: r[0])
            _, q_b, n_b, rid_b = near_candidates[0]
            if float(np.dot(z_ax, n_b)) < 0:
                x_ax, z_ax = -x_ax, -z_ax
            return q_b, n_b / np.linalg.norm(n_b), x_ax, z_ax, rid_b
        return None, None, x_ax, z_ax, None

    if best_flip:
        x_ax, z_ax = -x_ax, -z_ax
    back_pts = np.asarray([b['point'] for b in best_hits])
    back_normals = np.asarray([b['normal'] for b in best_hits])
    n_b = back_normals.mean(0)
    n_b /= np.linalg.norm(n_b)
    proj_b = back_pts @ n_b
    # Use the 96th-percentile frontmost envelope so protruding tufts/frames never poke inside the pillow
    s_front = float(np.percentile(proj_b, 96))
    q_b = origin + (s_front - float(origin @ n_b)) * n_b
    return q_b, n_b, x_ax, z_ax, best_hits[0]['root_id']


def _collider_parts(entry):
    if 'parts' not in entry:
        from aha3d.blender.placement_check import geometry_parts
        parts = geometry_parts(entry['v'], entry['f'])
        for p in parts:
            pv, pf = p['v'], p['f']
            raw_n = np.cross(pv[pf[:, 1]] - pv[pf[:, 0]], pv[pf[:, 2]] - pv[pf[:, 0]])
            lens = np.linalg.norm(raw_n, axis=1, keepdims=True)
            p['normals'] = np.where(lens > 1e-12, raw_n / np.maximum(lens, 1e-12), np.array([0.0, 0.0, 1.0]))
        entry['parts'] = parts
    return entry['parts']


def _seat_heightfield(seat_pts, fallback_z, sigma=0.065):
    """Smooth 2D Gaussian Nadaraya-Watson heightfield evaluator over raycast seat surface hits."""
    pts_xy = np.asarray(seat_pts[:, :2], dtype=float)
    pts_z = np.asarray(seat_pts[:, 2], dtype=float)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)

    def eval_z(query_xy):
        q = np.asarray(query_xy, dtype=float)
        single = (q.ndim == 1)
        if single:
            q = q[None, :]
        d2 = np.sum((q[:, None, :] - pts_xy[None, :, :]) ** 2, axis=-1)
        d2_min = d2.min(axis=1, keepdims=True)
        w = np.exp(-(d2 - d2_min) * inv_2s2)
        w_sum = np.maximum(w.sum(axis=1), 1e-12)
        z_out = (w @ pts_z) / w_sum
        z_out = np.where(d2_min[:, 0] <= 0.35 ** 2, z_out, fallback_z)
        return float(z_out[0]) if single else z_out

    return eval_z


def _smooth_seat_conform(v_w, uv_coords, z_seat_fn, *, seam_weights=None, clear_m=0.00115, band_m=0.052,
                         kind='throw_pillow', upright=True):
    """2D lower-envelope diffeomorphic seat conform: flush broad bottom contact patch AND dz'/dz > 0 (zero layer collapse)."""
    out = v_w.copy()
    z_surf = z_seat_fn(out[:, :2])
    ear_lift = np.zeros(len(out), dtype=float)
    if uv_coords is not None and len(uv_coords) == len(out) and kind != 'seat_pad':
        u_abs = np.abs(uv_coords[:, 0])
        if upright:
            bot_corner = _smoothstep01(0.68, 1.0, u_abs) * _smoothstep01(-0.68, -1.0, uv_coords[:, 1])
            ear_lift = 0.0055 * (bot_corner ** 1.35)
        else:
            all_corner = _smoothstep01(0.68, 1.0, u_abs) * _smoothstep01(0.68, 1.0, np.abs(uv_coords[:, 1]))
            ear_lift = 0.0045 * (all_corner ** 1.35)

    target_floor = z_surf + clear_m + ear_lift
    if np.all(out[:, 2] >= target_floor - 1e-7):
        return out

    z_med = float(np.percentile(out[:, 2], 45))
    low_src = out[out[:, 2] <= z_med + 0.025]
    if not len(low_src):
        low_src = out
    elif len(low_src) > 480:
        low_src = low_src[::max(1, len(low_src) // 480)]
    dxy2 = np.sum((out[:, None, :2] - low_src[None, :, :2]) ** 2, axis=-1)
    sigma_xy = 0.016
    tau_z = 0.0015
    score = -dxy2 / (2.0 * sigma_xy * sigma_xy) - (low_src[None, :, 2] - float(low_src[:, 2].min())) / tau_z
    score -= score.max(axis=1, keepdims=True)
    w_sm = np.exp(score)
    z_bot_xy = (w_sm @ low_src[:, 2]) / np.maximum(w_sm.sum(axis=1), 1e-12)

    lift_xy = np.maximum(0.0, target_floor - z_bot_xy)
    h_above_bot = np.maximum(0.0, out[:, 2] - z_bot_xy)
    eff_band = np.maximum(float(band_m), 2.65 * lift_xy)
    phi = _quintic_c2(h_above_bot / np.maximum(eff_band, 1e-4))
    dz = lift_xy * phi
    rem_d = (out[:, 2] + dz) - target_floor
    if float(rem_d.min()) < -1e-7:
        dz = dz + (_diffeo_clearance(rem_d, 0.0, 0.018) - rem_d)

    mask = dz > 1e-7
    if np.any(mask):
        out[mask, 2] += dz[mask]
        c_xy = 0.5 * (out[:, :2].min(0) + out[:, :2].max(0))
        rad = out[mask, :2] - c_xy[None, :]
        r_len = np.linalg.norm(rad, axis=1, keepdims=True)
        r_dir = np.where(r_len > 1e-5, rad / np.maximum(r_len, 1e-5), 0.0)
        sw = seam_weights[mask] if (seam_weights is not None and len(seam_weights) == len(out)) else np.zeros(int(mask.sum()))
        puff = (0.06 * (1.0 - 0.5 * sw)) * np.minimum(dz[mask], 0.025)
        out[mask, :2] += puff[:, None] * r_dir
    return out


def _panel_side_gate(panel_sides, s_k):
    """Smooth C1 contact deformation gate so back-panel contacts never bleed onto front panel without edge step folds."""
    if panel_sides is None or abs(float(s_k)) < 0.20:
        return 1.0
    signed = np.sign(float(s_k)) * np.asarray(panel_sides, dtype=float)
    return _smoothstep01(-0.55, 0.35, signed)


def _find_pillow_collider_violation(v_w, tris, entries, seat_id_set, clearance, panel_sides=None):
    """BVH-overlap + full-containment query returning deepest (sample_pt, push_vec, deficit, panel_side_k, rigid_full)."""
    from aha3d.blender.placement_check import geometry_parts, inside

    lo_p = v_w.min(0) - clearance
    hi_p = v_w.max(0) + clearance
    c_pil = 0.5 * (lo_p + hi_p)
    pil_tree = BVHTree.FromPolygons(v_w.tolist(), tris.tolist(), all_triangles=True)
    pil_closed_parts = None
    best = None

    for e in entries:
        if any(k in e['role'] for k in ('rug', 'carpet', 'floor')):
            continue
        if np.any(e['hi'] < lo_p) or np.any(e['lo'] > hi_p):
            continue
        is_seat = id(e) in seat_id_set
        for part in _collider_parts(e):
            if np.any(part['hi'] < lo_p) or np.any(part['lo'] > hi_p):
                continue

            def orient_push(n_out):
                if not is_seat and n_out[2] < -0.05:
                    n_h = np.array([n_out[0], n_out[1], 0.0])
                    if np.linalg.norm(n_h) > 1e-5:
                        return n_h / np.linalg.norm(n_h)
                elif is_seat and n_out[2] < 0.20:
                    v_up = np.array([0.35 * n_out[0], 0.35 * n_out[1], 1.0])
                    return v_up / np.linalg.norm(v_up)
                return n_out

            pairs = pil_tree.overlap(part['tree'])
            if not pairs:
                # Check complete containment in either direction when triangle surfaces do not cross!
                if part['closed'] and np.all(v_w.min(0) >= part['lo']) and np.all(v_w.max(0) <= part['hi']):
                    probe_pt = v_w[0]
                    if inside(part, probe_pt) or inside(part, c_pil):
                        loc, _, f_idx, dist = part['tree'].find_nearest(Vector(c_pil))
                        if loc is not None:
                            near = np.array([loc.x, loc.y, loc.z], dtype=float)
                            fn = part['normals'][f_idx]
                            vec = near - c_pil
                            vlen = float(np.linalg.norm(vec))
                            n_out = vec / vlen if vlen > 1e-6 else fn.copy()
                            if float(np.dot(n_out, fn)) < 0.0:
                                n_out = fn.copy()
                            span_along = float((v_w @ n_out).max() - (v_w @ n_out).min())
                            deficit = float(dist) + 0.5 * span_along + clearance + 0.002
                            if best is None or deficit > best[2]:
                                best = (c_pil.copy(), deficit * orient_push(n_out), deficit, 0.0, True)
                if np.all(part['lo'] >= v_w.min(0)) and np.all(part['hi'] <= v_w.max(0)) and len(part['v']):
                    if pil_closed_parts is None:
                        pil_closed_parts = [pp for pp in geometry_parts(v_w, tris) if pp['closed']]
                    cpt = part['v'][0]
                    for pp in pil_closed_parts:
                        if inside(pp, cpt):
                            loc, _, _, dist = pil_tree.find_nearest(Vector(cpt))
                            if loc is not None:
                                q_p = np.array([loc.x, loc.y, loc.z], dtype=float)
                                vec = c_pil - cpt
                                n_out = vec / max(float(np.linalg.norm(vec)), 1e-6)
                                span_p = float((part['v'] @ n_out).max() - (part['v'] @ n_out).min())
                                deficit = float(dist) + span_p + clearance + 0.002
                                if best is None or deficit > best[2]:
                                    best = (q_p, deficit * orient_push(n_out), deficit, 0.0, True)
                continue

            pil_f = np.unique([a for a, _ in pairs])
            col_f = np.unique([b for _, b in pairs])
            pil_sub_tris = v_w[tris[pil_f]]
            col_sub_tris = part['v'][part['f'][col_f]]
            ov_lo = np.minimum(pil_sub_tris.reshape(-1, 3).min(0), col_sub_tris.reshape(-1, 3).min(0)) - 0.025
            ov_hi = np.maximum(pil_sub_tris.reshape(-1, 3).max(0), col_sub_tris.reshape(-1, 3).max(0)) + 0.025
            cand_v_idx = np.flatnonzero(
                np.all((v_w >= np.maximum(ov_lo, part['lo'] - clearance))
                       & (v_w <= np.minimum(ov_hi, part['hi'] + clearance)), axis=1)
            )
            col_cand_v = part['v'][np.unique(part['f'][col_f])]

            for vi_idx in cand_v_idx:
                pt = v_w[vi_idx]
                loc, _, f_idx, dist = part['tree'].find_nearest(Vector(pt))
                if loc is None or dist > 0.085:
                    continue
                near = np.array([loc.x, loc.y, loc.z], dtype=float)
                fn = part['normals'][f_idx]
                is_in = bool(inside(part, pt)) if part['closed'] else (
                    is_seat and dist <= 0.030 and fn[2] > 0.35 and float(np.dot(pt - near, fn)) < 0.0
                )
                if not is_in:
                    continue
                deficit = min(clearance + float(dist), 0.022)
                vec = near - pt
                vlen = float(np.linalg.norm(vec))
                n_out = vec / vlen if vlen > 1e-6 else fn.copy()
                if float(np.dot(n_out, c_pil - near)) < -0.15 and not is_seat:
                    n_out = fn if float(np.dot(fn, c_pil - near)) >= 0 else -fn
                sk = float(panel_sides[vi_idx]) if (panel_sides is not None and len(panel_sides) == len(v_w)) else 0.0
                if best is None or deficit > best[2]:
                    best = (pt.copy(), deficit * orient_push(n_out), deficit, sk, False)

            for fi in pil_f:
                t_ids = tris[fi]
                pt = v_w[t_ids].mean(0)
                loc, _, f_idx, dist = part['tree'].find_nearest(Vector(pt))
                if loc is None or dist > 0.085:
                    continue
                near = np.array([loc.x, loc.y, loc.z], dtype=float)
                fn = part['normals'][f_idx]
                if part['closed'] and inside(part, pt):
                    deficit = min(clearance + float(dist), 0.022)
                    vec = near - pt
                    vlen = float(np.linalg.norm(vec))
                    n_out = vec / vlen if vlen > 1e-6 else fn.copy()
                    sk = float(panel_sides[t_ids].mean()) if (panel_sides is not None and len(panel_sides) == len(v_w)) else 0.0
                    if best is None or deficit > best[2]:
                        best = (pt.copy(), deficit * orient_push(n_out), deficit, sk, False)

            if len(col_cand_v) and (best is None or best[2] < 0.0025):
                c_in_box = col_cand_v[np.all((col_cand_v >= v_w.min(0)) & (col_cand_v <= v_w.max(0)), axis=1)]
                if len(c_in_box):
                    if pil_closed_parts is None:
                        pil_closed_parts = [pp for pp in geometry_parts(v_w, tris) if pp['closed']]
                    for pp in pil_closed_parts:
                        for cpt in c_in_box[:64]:
                            if np.all(cpt >= pp['lo']) and np.all(cpt <= pp['hi']) and inside(pp, cpt):
                                loc, _, f_pil_idx, dist = pil_tree.find_nearest(Vector(cpt))
                                if loc is not None and dist <= 0.085:
                                    q_p = np.array([loc.x, loc.y, loc.z], dtype=float)
                                    deficit = min(clearance + float(dist), 0.022)
                                    vec = q_p - cpt
                                    vlen = float(np.linalg.norm(vec))
                                    n_out = vec / vlen if vlen > 1e-6 else (c_pil - cpt) / max(np.linalg.norm(c_pil - cpt), 1e-6)
                                    sk = (float(panel_sides[tris[f_pil_idx]].mean())
                                          if (panel_sides is not None and len(panel_sides) == len(v_w)) else 0.0)
                                    if best is None or deficit > best[2]:
                                        best = (q_p, deficit * orient_push(n_out), deficit, sk, False)

            if pairs and best is None:
                fi0, cj0 = pairs[0]
                t_ids = tris[fi0]
                pt_m = v_w[t_ids].mean(0)
                fn = part['normals'][cj0]
                n_out = fn if float(np.dot(fn, c_pil - pt_m)) >= 0 else -fn
                sk = float(panel_sides[t_ids].mean()) if (panel_sides is not None and len(panel_sides) == len(v_w)) else 0.0
                def_g = max(float(clearance), 0.0020)
                best = (pt_m, def_g * orient_push(n_out), def_g, sk, False)
    return best


def _smooth_depenetrate_pillow(v_w, tris, entries, *, clearance=0.0021, seat_id_set=(),
                               z_seat_fn=None, uv_coords=None, seam_weights=None, panel_sides=None,
                               kind='throw_pillow', upright=True, fine_tail=False, polys=None):
    """Same-panel-gated broad-cushion C2 quintic contact clearance with full-containment rescue & zero self-intersections."""
    out = v_w.copy()
    schedules = (
        ((0.145, 18, 0.0012), (0.075, 18, 0.0005), (0.032, 18, 0.00020))
        if fine_tail else
        ((0.155, 20, 0.0012), (0.090, 20, 0.0005), (0.048, 18, 0.00022), (0.030, 16, 0.00018))
    )
    for radius, max_iters, stop_deficit in schedules:
        for _ in range(max_iters):
            viol = _find_pillow_collider_violation(out, tris, entries, seat_id_set, clearance, panel_sides=panel_sides)
            if viol is None or viol[2] <= stop_deficit:
                break
            pt_k, push_vec, _, sk, rigid_full = viol
            if not (np.isfinite(pt_k).all() and np.isfinite(push_vec).all()):
                break
            if rigid_full:
                out = out + push_vec[None, :]
                continue
            dists = np.linalg.norm(out - pt_k[None, :], axis=1)
            weights = _quintic_c2(dists / radius) * _panel_side_gate(panel_sides, sk)
            active = weights > 1e-6
            if np.any(active):
                out[active] += weights[active, None] * push_vec[None, :]
        if z_seat_fn is not None:
            out = _smooth_seat_conform(
                out, uv_coords, z_seat_fn, seam_weights=seam_weights,
                clear_m=0.00115, band_m=0.026, kind=kind, upright=upright)
    if polys is not None:
        out = _untangle_self_intersections(out, polys, tris)
    return out if np.isfinite(out).all() else v_w.copy()


def _settle_pillow_world(v_local, uv_coords, seam_weights, panel_sides, polys, origin, x_ax, y_ax, z_ax, size_m, kind,
                         seat_entries, back_entries, obstacle_entries, use_relax=True):
    """Settle an artist pillow onto curved 3D seat+backrest+corner supports with general gravity stabilization."""
    w, h, t = map(float, size_m)
    max_dim = max(w, h, t)
    world_up = np.array([0.0, 0.0, 1.0])
    tris = _polygons_to_triangles(polys)

    seat_lo = np.min([e['lo'] for e in seat_entries], axis=0)
    seat_hi = np.max([e['hi'] for e in seat_entries], axis=0)
    layered_covers = [
        e for e in obstacle_entries
        if any(k in e['role'] for k in ('duvet', 'bedspread', 'quilt', 'blanket', 'throw', 'cover', 'sheet', 'cushion', 'pad'))
        and not (np.any(e['hi'][:2] < seat_lo[:2] - 0.1) or np.any(e['lo'][:2] > seat_hi[:2] + 0.1))
        and e['hi'][2] <= seat_hi[2] + 0.14
    ]
    effective_seat = list(seat_entries) + layered_covers
    other_colliders = [e for e in obstacle_entries if id(e) not in {id(c) for c in layered_covers}]

    # 1. Sample 3D curved seat surface heightfield beneath requested pose
    seat_hits = []
    span_xy = 0.58 * max(w, h, t)
    ray_top_z = max(origin[2] + 0.6 * max_dim, max(e['hi'][2] for e in effective_seat) + 0.20)
    for dx in np.linspace(-span_xy, span_xy, 13):
        for dy in np.linspace(-span_xy, span_xy, 13):
            hit = _raycast_entries(
                effective_seat, (origin[0] + dx, origin[1] + dy, ray_top_z), (0.0, 0.0, -1.0),
                max_dist=ray_top_z - min(e['lo'][2] for e in effective_seat) + 0.8,
                min_normal_dot=0.42, align_vec=world_up,
            )
            if hit is not None:
                seat_hits.append(hit)
    if not seat_hits:
        for dx in np.linspace(-0.80 * max_dim, 0.80 * max_dim, 15):
            for dy in np.linspace(-0.80 * max_dim, 0.80 * max_dim, 15):
                hit = _raycast_entries(
                    effective_seat, (origin[0] + dx, origin[1] + dy, ray_top_z), (0.0, 0.0, -1.0),
                    max_dist=ray_top_z - min(e['lo'][2] for e in effective_seat) + 0.8,
                    min_normal_dot=0.38, align_vec=world_up,
                )
                if hit is not None:
                    seat_hits.append(hit)
    if not seat_hits:
        raise ValueError(f'No upward-facing support patch found on {seat_entries[0]["root_id"]!r} near pose {origin.tolist()}')

    seat_pts = np.asarray([h_item['point'] for h_item in seat_hits])
    dists_xy = np.linalg.norm(seat_pts[:, :2] - origin[:2], axis=1)
    near_order = np.argsort(dists_xy)
    seed_z = float(np.median(seat_pts[near_order[:min(14, len(near_order))], 2]))
    in_band = np.abs(seat_pts[:, 2] - seed_z) <= max(0.085, 0.42 * t)
    seat_pts = seat_pts[in_band] if np.any(in_band) else seat_pts
    z_seat_ref = float(np.percentile(seat_pts[:, 2], 78))
    z_seat_fn = _seat_heightfield(seat_pts, z_seat_ref, sigma=0.042)
    n_seat = np.array([0.0, 0.0, 1.0])

    # 2. Whole-support backrest & L-corner/U-chair discovery
    upright = abs(float(np.dot(z_ax, world_up))) < 0.80 and kind != 'seat_pad'
    support_rids = {e['root_id'] for e in (*seat_entries, *back_entries)}
    seat_entry_ids = {id(e) for e in effective_seat}
    sibling_backs = [
        e for e in other_colliders
        if e['root_id'] in support_rids and id(e) not in seat_entry_ids and e['hi'][2] > z_seat_ref + 0.06
    ]
    candidate_back = list(back_entries) + [e for e in sibling_backs if id(e) not in {id(b) for b in back_entries}]
    if not candidate_back and upright:
        candidate_back = list(effective_seat)
    explicit_pillow_back = any(any(k in e['role'] for k in ('pillow', 'cushion', 'bolster')) for e in back_entries)
    rear_pillows = (
        [e for e in back_entries if any(k in e['role'] for k in ('pillow', 'cushion', 'bolster'))]
        if explicit_pillow_back
        else ([e for e in other_colliders if any(k in e['role'] for k in ('pillow', 'cushion', 'bolster'))] if not back_entries else [])
    )

    q_back, n_back, x_ax, z_ax, back_rid = _find_back_plane(
        origin, x_ax, y_ax, z_ax, max_dim, n_seat, candidate_back, rear_pillows=rear_pillows)
    back_slope_deg = 0.0
    if n_back is not None:
        back_slope_deg = math.degrees(math.asin(float(np.clip(n_back[2], 0.0, 0.70))))
        n_bh_raw = np.array([n_back[0], n_back[1], 0.0])
        if np.linalg.norm(n_bh_raw) > 0.25:
            n_back = n_bh_raw / np.linalg.norm(n_bh_raw)

    back_horiz_spread = 0.0
    if n_back is not None and upright and candidate_back:
        b_nh = []
        for u_off in np.linspace(-0.30 * max_dim, 0.30 * max_dim, 5):
            for z_off in np.linspace(-0.10 * max_dim, 0.24 * max_dim, 4):
                st_p = origin + u_off * x_ax + np.array([0.0, 0.0, z_off]) + 0.16 * max_dim * n_back
                bh = _raycast_entries(candidate_back, st_p, -n_back, max_dist=0.85 * max_dim, min_normal_dot=0.25, align_vec=n_back)
                if bh is not None:
                    nh_v = np.array([bh['normal'][0], bh['normal'][1], 0.0])
                    if np.linalg.norm(nh_v) > 0.2:
                        b_nh.append(nh_v / np.linalg.norm(nh_v))
        if len(b_nh) >= 3:
            back_horiz_spread = 1.0 - float(np.linalg.norm(np.mean(b_nh, axis=0)))

    # Distinguish one-sided L-corner/armrest (turn gently into corner bisector) vs two-sided U-chair (align straight with chair axis!)
    is_u_cavity = False
    u_avail_w = None
    u_shift_xy = np.zeros(3, dtype=float)
    if n_back is not None and upright and candidate_back:
        side_dir_h = np.cross(world_up, n_back)
        side_dir_h /= max(np.linalg.norm(side_dir_h), 1e-8)
        probe_o = np.array([origin[0], origin[1], z_seat_ref + 0.085])
        u_probe_dist = max(0.38, 0.60 * w + 0.09)
        hit_neg = _raycast_entries(candidate_back, probe_o, -side_dir_h, max_dist=u_probe_dist, min_normal_dot=0.20, align_vec=side_dir_h)
        hit_pos = _raycast_entries(candidate_back, probe_o, +side_dir_h, max_dist=u_probe_dist, min_normal_dot=0.20, align_vec=-side_dir_h)
        valid_neg = hit_neg is not None and abs(float(np.dot(hit_neg['normal'], world_up))) < 0.70
        valid_pos = hit_pos is not None and abs(float(np.dot(hit_pos['normal'], world_up))) < 0.70
        if valid_neg and valid_pos:
            # Symmetric U-shaped barrel chair / armchair: center horizontally & face straight along n_back!
            is_u_cavity = True
            u_avail_w = float(hit_neg['dist'] + hit_pos['dist'])
            u_shift_xy = float(np.clip(0.5 * (hit_pos['dist'] - hit_neg['dist']), -0.050, 0.050)) * side_dir_h
        elif valid_neg ^ valid_pos:
            # Twist into corner bisector ONLY for a full-height L-corner backrest OR an off-center curved barrel shell (never a low sofa armrest!)
            hit_side = hit_neg if valid_neg else hit_pos
            side_gate_dist = u_probe_dist if back_horiz_spread >= 0.012 else (0.58 * w + 0.08)
            if float(hit_side['dist']) <= side_gate_dist:
                s_dir = -side_dir_h if valid_neg else +side_dir_h
                probe_hi = np.array([origin[0], origin[1], z_seat_ref + max(0.23, 0.70 * h)])
                hit_hi = _raycast_entries(candidate_back, probe_hi, s_dir, max_dist=0.58 * w + 0.10, min_normal_dot=0.20, align_vec=-s_dir)
                is_tall_corner = hit_hi is not None and abs(float(np.dot(hit_hi['normal'], world_up))) < 0.70
                if is_tall_corner or back_horiz_spread >= 0.012:
                    n_s = np.array([hit_side['normal'][0], hit_side['normal'][1], 0.0])
                    if np.linalg.norm(n_s) > 0.25:
                        n_s /= np.linalg.norm(n_s)
                        if -0.25 <= float(np.dot(n_s, n_back)) <= 0.65:
                            w_c = 0.55 if back_horiz_spread >= 0.012 else 0.32
                            n_corner = n_back + w_c * n_s
                            n_corner /= np.linalg.norm(n_corner)
                            n_back = n_corner
                            if back_horiz_spread >= 0.012:
                                # Re-probe lateral cavity walls along corrected symmetry axis of an off-center curved barrel chair!
                                sd2 = np.cross(world_up, n_back)
                                sd2 /= max(np.linalg.norm(sd2), 1e-8)
                                hn2 = _raycast_entries(candidate_back, probe_o, -sd2, max_dist=u_probe_dist + 0.05, min_normal_dot=0.15, align_vec=sd2)
                                hp2 = _raycast_entries(candidate_back, probe_o, +sd2, max_dist=u_probe_dist + 0.05, min_normal_dot=0.15, align_vec=-sd2)
                                vn2 = hn2 is not None and abs(float(np.dot(hn2['normal'], world_up))) < 0.70
                                vp2 = hp2 is not None and abs(float(np.dot(hp2['normal'], world_up))) < 0.70
                                if vn2 and vp2:
                                    is_u_cavity = True
                                    u_avail_w = float(hn2['dist'] + hp2['dist'])
                                    u_shift_xy = float(np.clip(0.5 * (hp2['dist'] - hn2['dist']), -0.060, 0.060)) * sd2
                elif float(hit_side['dist']) < 0.45 * w:
                    # Low side armrest next to flat sofa backrest: shift gently inward along backrest so lower corner never embeds & crumples
                    away_arm = +side_dir_h if valid_neg else -side_dir_h
                    u_shift_xy = min(0.052, 0.45 * w - float(hit_side['dist'])) * away_arm

    # General artist gravity pose stabilizer:
    # 1) Broad-face alignment to backrest (|yaw_off| <= 18 deg, or 6 deg inside U-chair, so raw edge-on axes never stand on a knife edge!)
    # 2) Smooth roll damping (15 deg * tanh(roll / 18 deg)) so extreme 35-45 deg spinning-top diamond poses seat stably!
    # 3) Natural reclining lean floor (>= 23 deg on sofas/beds so raw 15-18 deg vertical boards recline organically)
    if n_back is not None and upright:
        if float(np.dot(z_ax, n_back)) < 0:
            x_ax, z_ax = -x_ax, -z_ax
        z_h = np.array([z_ax[0], z_ax[1], 0.0])
        if np.linalg.norm(z_h) > 0.15:
            z_h /= np.linalg.norm(z_h)
            yaw_err = math.atan2(
                float(n_back[0] * z_h[1] - n_back[1] * z_h[0]),
                float(np.clip(np.dot(n_back[:2], z_h[:2]), -1.0, 1.0)),
            )
            curved_allowance_deg = 10.0 * float(_smoothstep01(0.009, 0.014, back_horiz_spread))
            max_yaw_rad = math.radians(6.0 if is_u_cavity else (8.0 + curved_allowance_deg))
            if abs(yaw_err) > max_yaw_rad:
                corr = math.copysign(abs(yaw_err) - max_yaw_rad, -yaw_err)
                rot_yaw = np.asarray(Matrix.Rotation(corr, 3, 'Z'), dtype=float)
                x_ax, y_ax, z_ax = rot_yaw @ x_ax, rot_yaw @ y_ax, rot_yaw @ z_ax

        y_ax = np.cross(z_ax, x_ax)
        y_ax /= max(np.linalg.norm(y_ax), 1e-8)
        u_horiz = np.cross(world_up, z_ax)
        uh_len = float(np.linalg.norm(u_horiz))
        if uh_len > 1e-5:
            u_horiz /= uh_len
            v_up_plane = np.cross(z_ax, u_horiz)
            v_up_plane /= max(np.linalg.norm(v_up_plane), 1e-8)
            raw_roll_deg = math.degrees(math.atan2(float(np.dot(x_ax, v_up_plane)), float(np.dot(x_ax, u_horiz))))
            while raw_roll_deg > 90.0:
                raw_roll_deg -= 180.0
            while raw_roll_deg < -90.0:
                raw_roll_deg += 180.0
            max_roll = 8.0 if is_u_cavity else 15.0
            damped_roll_deg = max_roll * math.tanh(raw_roll_deg / 18.0)
            rr = math.radians(damped_roll_deg)
            x_ax = math.cos(rr) * u_horiz + math.sin(rr) * v_up_plane
            y_ax = -math.sin(rr) * u_horiz + math.cos(rr) * v_up_plane

        cur_lean = math.degrees(math.asin(float(np.clip(z_ax[2], -1.0, 1.0))))
        if is_u_cavity:
            min_lean = 27.0 if kind in ('throw_pillow', 'bed_pillow', 'lumbar') else 16.0
        else:
            min_lean = 23.0 if kind in ('throw_pillow', 'bed_pillow', 'lumbar') else 14.0
            if back_slope_deg > 18.0:
                min_lean = max(min_lean, min(38.0, back_slope_deg + 1.5))
        target_lean = min(max(cur_lean, min_lean), 52.0)
        if abs(target_lean - cur_lean) > 0.5:
            tilt_axis = np.cross(z_ax, world_up)
            ta_len = float(np.linalg.norm(tilt_axis))
            if ta_len > 1e-6:
                tilt_axis /= ta_len
                d_rad = math.radians(target_lean - cur_lean)
                rot_tilt = np.asarray(Matrix.Rotation(d_rad, 3, Vector(tilt_axis)), dtype=float)
                x_ax = rot_tilt @ x_ax
                y_ax = rot_tilt @ y_ax
                z_ax = rot_tilt @ z_ax
    y_ax = np.cross(z_ax, x_ax)
    y_ax /= max(np.linalg.norm(y_ax), 1e-8)

    pos = origin.copy() + u_shift_xy
    v_local_work = v_local.copy()
    if is_u_cavity and u_avail_w is not None and w > u_avail_w - 0.035 and uv_coords is not None:
        squeeze = max(0.74, (u_avail_w - 0.032) / max(w, 1e-4))
        u_c = uv_coords[:, 0]
        v_local_work[:, 0] *= squeeze
        v_local_work[:, 2] += 0.12 * (1.0 - squeeze) * w * (u_c * u_c)

    rot = np.column_stack((x_ax, y_ax, z_ax))
    v_rot = v_local_work @ rot.T
    span_z_proj = float(v_rot[:, 2].max() - v_rot[:, 2].min())

    # 3. Initial gentle seat & raycast-verified backrest placement
    if kind == 'bolster':
        delta_seat = 0.18 * t
    elif upright:
        delta_seat = min(0.024, 0.068 * span_z_proj)
    else:
        delta_seat = 0.11 * t if kind != 'seat_pad' else 0.04 * t
    delta_seat = min(max(delta_seat, 0.012), 0.030)

    v_w = v_rot + pos
    z_under = z_seat_fn(v_w[:, :2])
    d_s = float((v_w[:, 2] - z_under).min())
    pos[2] += (-delta_seat - d_s)
    v_w = v_rot + pos

    active_back = False
    settled_pillows = [e for e in other_colliders if any(k in e['role'] for k in ('pillow', 'cushion', 'bolster'))]
    # Only treat settled pillows as primary rear stops when explicitly declared OR covering >=55% of rear center
    # (never let a 5 cm side-neighbor edge stop a wide pillow 14 cm out in midair away from its sofa backrest!)
    use_pillow_stop = explicit_pillow_back
    if not use_pillow_stop and settled_pillows and n_back is not None:
        c_hits = 0
        for u_c_off in (-0.10 * w, 0.0, 0.10 * w):
            for z_c_off in (0.06, 0.14):
                ps = pos + u_c_off * x_ax + np.array([0.0, 0.0, (z_seat_ref + z_c_off) - pos[2]]) + 0.25 * n_back
                if _raycast_entries(settled_pillows, ps, -n_back, max_dist=0.45, min_normal_dot=0.25, align_vec=n_back) is not None:
                    c_hits += 1
        use_pillow_stop = (c_hits >= 4)

    back_targets = list(candidate_back) + ([e for e in settled_pillows if id(e) not in {id(b) for b in candidate_back}] if use_pillow_stop else [])
    if n_back is not None and back_targets:
        # Include BOTH rear panel AND perimeter seam (panel_sides <= 0.05) so upper leaning seams on vertical headboards
        # and outer side seams in curved barrel chairs stop cleanly at first contact (min(gaps))!
        if panel_sides is not None and len(panel_sides) == len(v_w):
            rear_mask = (panel_sides <= 0.05) & (v_w[:, 2] > z_seat_ref + 0.025)
            rear_sample_v = v_w[rear_mask]
        else:
            rear_sample_v = v_w[v_w[:, 2] > z_seat_ref + 0.025]
        if len(rear_sample_v) > 96:
            rear_sample_v = rear_sample_v[::max(1, len(rear_sample_v) // 96)]
        gaps = []
        hit_pts = []
        for vr in rear_sample_v:
            p_start = vr + 0.32 * n_back
            rh = _raycast_entries(back_targets, p_start, -n_back, max_dist=0.58, min_normal_dot=0.22, align_vec=n_back)
            if rh is not None:
                gaps.append(float(rh['dist']) - 0.32)
                hit_pts.append(rh['point'])
        if gaps:
            min_gap_s = float(np.min(gaps))
            best_k = int(np.argmin(gaps))
            q_back = hit_pts[best_k].copy()
            max_tuck = 0.055 if is_u_cavity else 0.175
            if -0.14 <= min_gap_s <= max_tuck:
                delta_back = 0.0016 if is_u_cavity else min(0.0018, 0.018 * t)
                shift_b = float(np.clip(-delta_back - min_gap_s, -max_tuck, 0.14))
                pos += shift_b * n_back
                v_w = v_rot + pos
                active_back = True
                d_s2 = float((v_w[:, 2] - z_seat_fn(v_w[:, :2])).min())
                pos[2] += (-delta_seat - d_s2)
                v_w = v_rot + pos

    # 4. World-gravity lower-region drape: prevents rolled/diamond pillows from hovering on one corner
    if upright and kind not in ('seat_pad', 'bolster'):
        z_surf_now = z_seat_fn(v_w[:, :2])
        h_above = v_w[:, 2] - z_surf_now
        z_rel = np.clip((v_w[:, 2] - float(v_w[:, 2].min())) / max(span_z_proj, 0.10), 0.0, 1.0)
        w_grav = _quintic_c2(z_rel / 0.38)
        if uv_coords is not None and len(uv_coords) == len(v_w):
            w_seam_low = _quintic_c2((uv_coords[:, 1] + 1.0) / 0.72) * (1.0 - 0.35 * _smoothstep01(0.70, 1.0, np.abs(uv_coords[:, 0])))
            w_drape = np.maximum(w_grav, 0.80 * w_seam_low)
            ear_allowance = 0.006 * (_smoothstep01(0.68, 1.0, np.abs(uv_coords[:, 0])) ** 1.4)
        else:
            w_drape = w_grav
            ear_allowance = 0.0
        excess_hover = np.maximum(0.0, h_above - ear_allowance)
        v_w[:, 2] -= 0.78 * w_drape * np.minimum(excess_hover, 0.105)

        rear_dir = -n_back if n_back is not None else np.array([-z_ax[0], -z_ax[1], 0.0])
        rear_h = np.array([rear_dir[0], rear_dir[1], 0.0])
        if np.linalg.norm(rear_h) > 1e-6:
            rear_h /= np.linalg.norm(rear_h)
            w_crease = (_quintic_c2(z_rel / 0.42) ** 1.2)
            if uv_coords is not None:
                w_crease *= (1.0 - 0.55 * (uv_coords[:, 0] ** 2))
            v_w += (0.20 * t) * w_crease[:, None] * (0.85 * rear_h - 0.25 * world_up)[None, :]

    # 5. Soft curved 3D seat conform + 2D rear-envelope diffeomorphic backrest conform (broad flush patch, zero folding)
    v_w = _smooth_seat_conform(
        v_w, uv_coords, z_seat_fn, seam_weights=seam_weights,
        clear_m=0.00115, band_m=min(0.052, 0.34 * t), kind=kind, upright=upright)

    if n_back is not None and active_back:
        d_back_v = (v_w - q_back[None, :]) @ n_back
        if float(d_back_v.min()) < 0.0018 - 1e-7:
            ref_a = np.array([0.0, 0.0, 1.0]) if abs(float(n_back[2])) < 0.85 else np.array([1.0, 0.0, 0.0])
            b_u1 = np.cross(ref_a, n_back)
            b_u1 /= max(float(np.linalg.norm(b_u1)), 1e-8)
            b_u2 = np.cross(n_back, b_u1)
            b_u2 /= max(float(np.linalg.norm(b_u2)), 1e-8)
            uv_b = np.column_stack(((v_w - q_back[None, :]) @ b_u1, (v_w - q_back[None, :]) @ b_u2))
            d_b_med = float(np.percentile(d_back_v, 45))
            rear_mask_env = d_back_v <= d_b_med + 0.025
            src_uv = uv_b[rear_mask_env] if np.any(rear_mask_env) else uv_b
            src_d = d_back_v[rear_mask_env] if np.any(rear_mask_env) else d_back_v
            if len(src_uv) > 480:
                st = max(1, len(src_uv) // 480)
                src_uv, src_d = src_uv[::st], src_d[::st]
            duv2 = np.sum((uv_b[:, None, :] - src_uv[None, :, :]) ** 2, axis=-1)
            sc_b = -duv2 / (2.0 * 0.020 * 0.020) - (src_d[None, :] - float(src_d.min())) / 0.0018
            sc_b -= sc_b.max(axis=1, keepdims=True)
            wb_sm = np.exp(sc_b)
            d_rear_env = (wb_sm @ src_d) / np.maximum(wb_sm.sum(axis=1), 1e-12)
            push_env = np.maximum(0.0, 0.0018 - d_rear_env)
            h_front = np.maximum(0.0, d_back_v - d_rear_env)
            eff_b_band = np.maximum(min(0.048, 0.30 * t), 2.65 * push_env)
            db_push = push_env * _quintic_c2(h_front / np.maximum(eff_b_band, 1e-4))
            s_gate = _panel_side_gate(panel_sides, -1.0)
            if not np.isscalar(s_gate):
                db_push = db_push * s_gate
            b_mask = db_push > 1e-7
            if np.any(b_mask):
                v_w[b_mask] += db_push[b_mask, None] * n_back[None, :]

    for _eq_it in range(3):
        metrics = _mesh_topology_metrics(v_w, tris)
        com_xy = np.asarray(metrics['com_world_m'][:2])
        h_seat_cur = v_w[:, 2] - z_seat_fn(v_w[:, :2])
        seat_patch_pts = v_w[h_seat_cur <= 0.0055]
        com_margin, _ = _hull_2d_margin(seat_patch_pts[:, :2], com_xy)
        if com_margin >= 0.018 or len(seat_patch_pts) < 3:
            break
        patch_c = seat_patch_pts[:, :2].mean(0)
        to_com = com_xy - patch_c
        d_len = float(np.linalg.norm(to_com))
        if d_len > 1e-5:
            dir2 = to_com / d_len
            need = min(0.036, max(0.012, (0.020 - com_margin) * 1.45))
            z_rel = _quintic_c2((v_w[:, 2] - float(v_w[:, 2].min())) / max(0.085, 0.44 * span_z_proj))
            side_w = np.clip(((v_w[:, :2] - patch_c) @ dir2) / max(0.08, 0.26 * max_dim) + 0.50, 0.0, 1.15)
            flare = z_rel * side_w
            v_w[:, 0] += need * dir2[0] * flare
            v_w[:, 1] += need * dir2[1] * flare
            v_w[:, 2] -= 0.010 * flare
            v_w = _smooth_seat_conform(
                v_w, uv_coords, z_seat_fn, seam_weights=seam_weights,
                clear_m=0.00115, band_m=0.030, kind=kind, upright=upright)

    all_nearby_colliders = []
    seen_cid = set()
    for e in (*effective_seat, *back_entries, *sibling_backs, *other_colliders):
        if id(e) not in seen_cid:
            seen_cid.add(id(e))
            all_nearby_colliders.append(e)
    seat_id_set = {id(e) for e in effective_seat}

    use_fine_tail = bool(is_u_cavity or kind == 'bed_pillow')
    v_w = _smooth_depenetrate_pillow(
        v_w, tris, all_nearby_colliders, clearance=0.0021,
        seat_id_set=seat_id_set, z_seat_fn=z_seat_fn, uv_coords=uv_coords,
        seam_weights=seam_weights, panel_sides=panel_sides, kind=kind, upright=upright,
        fine_tail=use_fine_tail, polys=polys)

    # 6. Default fast headless Blender Cloth pressure + gravity micro-settle onto local 3D colliders (with fiberfill core loft preservation)
    relax_info = dict(requested=bool(use_relax), applied=False)
    if use_relax:
        pre_vol = float(_mesh_topology_metrics(v_w, tris)['volume_m3'])
        relaxed = _relax_pillow_cloth(
            v_w, polys, tris, seam_weights, uv_coords, all_nearby_colliders,
            panel_sides=panel_sides, front_dir=z_ax, steps=12)
        if relaxed is not None:
            relaxed = _smooth_depenetrate_pillow(
                relaxed, tris, all_nearby_colliders, clearance=0.0021,
                seat_id_set=seat_id_set, z_seat_fn=z_seat_fn, uv_coords=uv_coords,
                seam_weights=seam_weights, panel_sides=panel_sides, kind=kind, upright=upright,
                fine_tail=use_fine_tail, polys=polys)
            rmetrics = _mesh_topology_metrics(relaxed, tris)
            if (rmetrics['watertight'] and rmetrics['outward_oriented']
                    and rmetrics['self_intersections'] == 0
                    and float(rmetrics['volume_m3']) >= 0.93 * max(pre_vol, 1e-6)):
                v_w = relaxed
                relax_info['applied'] = True

    v_w = _untangle_self_intersections(v_w, polys, tris)

    # Exact raycast bottom-contact snap keeps broad bottom patch in [1.0, 2.0] mm (< 3.0 mm hard_contact_m)
    z_surf_final = z_seat_fn(v_w[:, :2])
    h_seat_chk = v_w[:, 2] - z_surf_final
    low_cand = v_w[h_seat_chk <= 0.014]
    if len(low_cand):
        ray_gaps = []
        for p in low_cand[::max(1, len(low_cand) // 48)]:
            rh = _raycast_entries(effective_seat, (p[0], p[1], p[2] + 0.025), (0.0, 0.0, -1.0), max_dist=0.055)
            if rh is not None:
                ray_gaps.append(float(p[2] - rh['point'][2]))
        if ray_gaps:
            min_rg = min(ray_gaps)
            if 0.0014 < min_rg < 0.016:
                drop_s = min_rg - 0.0011
                v_w[:, 2] -= drop_s
                pos[2] -= drop_s
                h_seat_chk = v_w[:, 2] - z_surf_final
    if not upright:
        # Subtle 1.1 mm center arch inside the bottom contact ring prevents single-apex inverted-pendulum wobble on flat tables/seats
        c_xy = 0.5 * (v_w[:, :2].min(0) + v_w[:, :2].max(0))
        half_xy = np.maximum(0.5 * (v_w[:, :2].max(0) - v_w[:, :2].min(0)), 0.05)
        r_sq = ((v_w[:, 0] - c_xy[0]) / half_xy[0]) ** 2 + ((v_w[:, 1] - c_xy[1]) / half_xy[1]) ** 2
        center_arch = 0.0011 * np.maximum(0.0, 1.0 - r_sq / 0.72)
        v_w[:, 2] += center_arch * _quintic_c2(np.maximum(0.0, h_seat_chk - 0.0011) / 0.018)

    metrics = _mesh_topology_metrics(v_w, tris)
    back_target_rid = back_rid or (back_entries[0]['root_id'] if back_entries else seat_entries[0]['root_id'])
    contact_state = dict(
        origin_g=origin.copy(),
        seat_root_id=seat_entries[0]['root_id'],
        effective_seat=effective_seat,
        active_back=bool(n_back is not None and active_back),
        n_back=(n_back.copy() if n_back is not None else None),
        q_back=(q_back.copy() if (n_back is not None and active_back) else None),
        back_root_id=back_target_rid,
        back_targets=back_targets,
    )
    contacts = _measure_pillow_contacts(v_w, metrics, pos, z_seat_fn, contact_state)
    return v_w, pos, rot, metrics, contacts, z_seat_fn, seat_id_set, all_nearby_colliders, relax_info, contact_state


def _measure_pillow_contacts(v_w, metrics, center_g, z_seat_fn, cstate, r_up=None):
    """Measure final seat and backrest contact vertices, support polygon margin, and world pose_shift_m."""
    effective_seat = cstate['effective_seat']
    com_xy = np.asarray(metrics['com_world_m'][:2])
    h_seat_final = v_w[:, 2] - z_seat_fn(v_w[:, :2])
    bottom_band = v_w[h_seat_final <= 0.022]
    seat_contact_pts = []
    by_seat_root = {}
    for p in bottom_band:
        hit = _raycast_entries(effective_seat, (p[0], p[1], p[2] + 0.022), (0.0, 0.0, -1.0), max_dist=0.048)
        if hit is not None and abs(p[2] - hit['point'][2]) <= 0.0045:
            seat_contact_pts.append(p)
            srid = hit['root_id']
            by_seat_root[srid] = by_seat_root.get(srid, 0) + 1
    seat_contact_pts = (
        np.asarray(seat_contact_pts, dtype=float)
        if len(seat_contact_pts)
        else np.empty((0, 3), dtype=float)
    )
    if len(seat_contact_pts) >= 3:
        com_margin, patch_area = _hull_2d_margin(seat_contact_pts[:, :2], com_xy)
    else:
        com_margin, patch_area = 0.0, 0.0
    seat_spans = (
        (seat_contact_pts[:, :2].max(0) - seat_contact_pts[:, :2].min(0)).tolist()
        if len(seat_contact_pts) >= 2 else [0.0, 0.0]
    )
    shift_g = center_g - cstate['origin_g']
    shift_w = (shift_g @ r_up.T) if r_up is not None else shift_g
    primary_srid = cstate['seat_root_id']
    dom_srid = max(by_seat_root, key=lambda r: (by_seat_root[r], r == primary_srid)) if by_seat_root else primary_srid
    contacts = [dict(
        role='seat',
        root_id=dom_srid,
        contact_vertices=int(len(seat_contact_pts)),
        contact_vertices_by_root={r: int(by_seat_root[r]) for r in sorted(by_seat_root)},
        bottom_band_vertices=int(len(bottom_band)),
        sample_contact_fraction=round(float(len(seat_contact_pts) / max(len(bottom_band), 1)), 4),
        projected_area_m2=round(float(patch_area), 5),
        spans_xy_m=[round(float(s_v), 4) for s_v in seat_spans],
        com_inward_margin_m=round(float(com_margin), 5),
        pose_shift_m=[round(float(d), 4) for d in shift_w],
    )]
    if cstate['active_back'] and cstate['n_back'] is not None:
        n_b = cstate['n_back']
        b_targets = cstate.get('back_targets') or ()
        by_back_root = {}
        if b_targets:
            for pb in v_w:
                bh = _raycast_entries(b_targets, pb + 0.015 * n_b, -n_b, max_dist=0.026)
                if bh is not None and abs(float(bh['dist']) - 0.015) <= 0.009:
                    brid_hit = bh['root_id']
                    by_back_root[brid_hit] = by_back_root.get(brid_hit, 0) + 1
        primary_brid = cstate['back_root_id']
        if by_back_root:
            ordered_rids = ([primary_brid] if primary_brid in by_back_root else []) + sorted(
                r for r in by_back_root if r != primary_brid
            )
            for rid_hit in ordered_rids:
                contacts.append(dict(
                    role='back',
                    root_id=rid_hit,
                    contact_vertices=int(by_back_root[rid_hit]),
                ))
        else:
            contacts.append(dict(
                role='back',
                root_id=primary_brid,
                contact_vertices=0,
            ))
    return contacts


def _separate_pillow_batch(records):
    """Two-stage scene-agnostic neighbor resolution with full-containment detection, Bullet-margin clearance, and final contact refresh."""
    from aha3d.blender.placement_check import geometry_parts, inside

    n = len(records)
    if n < 2:
        return
    pair_clear = 0.0024

    def _pair_enclosed(vi, ti, lo_i, hi_i, vj, tj, lo_j, hi_j):
        if np.all(lo_j >= lo_i) and np.all(hi_j <= hi_i):
            for p in geometry_parts(vi, ti):
                if p['closed'] and inside(p, vj[0]):
                    return True
        if np.all(lo_i >= lo_j) and np.all(hi_i <= hi_j):
            for p in geometry_parts(vj, tj):
                if p['closed'] and inside(p, vi[0]):
                    return True
        return False

    def _stays_on_seat(rec, shift_vec):
        if float(np.linalg.norm(shift_vec[:2])) < 1e-5:
            return True
        seat_ents = rec.get('support_footprint_entries') or [e for e in rec['furniture_colliders'] if id(e) in rec['seat_id_set']]
        if not seat_ents:
            return True
        vw_cand = rec['v_w'] + shift_vec[None, :]
        c_cand = vw_cand.mean(0)
        z_top = float(vw_cand[:, 2].max()) + 0.04
        max_d = float(vw_cand[:, 2].max() - vw_cand[:, 2].min()) + 0.16
        dir_h = np.array([shift_vec[0], shift_vec[1], 0.0])
        dir_h /= max(float(np.linalg.norm(dir_h)), 1e-6)
        z_fwd_h = np.array([rec['rot_w'][0, 2], rec['rot_w'][1, 2], 0.0])
        zf_len = float(np.linalg.norm(z_fwd_h))
        fwd_align = max(0.0, float(np.dot(dir_h, z_fwd_h / zf_len))) if zf_len > 0.15 else 0.0
        lead_frac = 0.62 - 0.36 * fwd_align
        proj = (vw_cand - c_cand[None, :]) @ dir_h
        lead_span = max(0.04, float(proj.max()))
        up_v = np.array([0.0, 0.0, 1.0])
        hit_c = _raycast_entries(
            seat_ents, (c_cand[0], c_cand[1], z_top), (0.0, 0.0, -1.0),
            max_dist=max_d, min_normal_dot=0.68, align_vec=up_v,
        )
        if hit_c is None:
            return False
        z_ref_c = float(hit_c['point'][2])
        for frac in (0.5 * lead_frac, lead_frac):
            probe = c_cand + (frac * lead_span) * dir_h
            hp = _raycast_entries(
                seat_ents, (probe[0], probe[1], z_top), (0.0, 0.0, -1.0),
                max_dist=max_d, min_normal_dot=0.68, align_vec=up_v,
            )
            if hp is None or float(hp['point'][2]) < z_ref_c - 0.022:
                return False
        non_seat = [
            e for e in rec['furniture_colliders']
            if id(e) not in rec['seat_id_set'] and not any(k in e['role'] for k in ('rug', 'carpet', 'floor'))
        ]
        if non_seat:
            lo_c, hi_c = vw_cand.min(0), vw_cand.max(0)
            cand_tree = None
            for e in non_seat:
                if np.any(e['hi'] < lo_c) or np.any(e['lo'] > hi_c):
                    continue
                if cand_tree is None:
                    cand_tree = BVHTree.FromPolygons(vw_cand.tolist(), rec['tris'].tolist(), all_triangles=True)
                if cand_tree.overlap(e['tree']):
                    return False
                for part in _collider_parts(e):
                    if part['closed'] and np.all(lo_c >= part['lo']) and np.all(hi_c <= part['hi']) and inside(part, vw_cand[0]):
                        return False
        return True

    # Stage 1: Gentle rigid tangential/shingle slide for deep (> 1.2 cm) or enclosed neighbor overlaps, clamped to seat footprint
    for _slide_it in range(12):
        moved = False
        for i in range(n):
            vi, ti = records[i]['v_w'], records[i]['tris']
            lo_i, hi_i = vi.min(0), vi.max(0)
            for j in range(i + 1, n):
                vj, tj = records[j]['v_w'], records[j]['tris']
                lo_j, hi_j = vj.min(0), vj.max(0)
                if np.any(hi_i < lo_j) or np.any(lo_i > hi_j):
                    continue
                tree_i = BVHTree.FromPolygons(vi.tolist(), ti.tolist(), all_triangles=True)
                tree_j = BVHTree.FromPolygons(vj.tolist(), tj.tolist(), all_triangles=True)
                has_surface_ov = bool(tree_i.overlap(tree_j))
                is_enclosed = (not has_surface_ov) and _pair_enclosed(vi, ti, lo_i, hi_i, vj, tj, lo_j, hi_j)
                if not has_surface_ov and not is_enclosed:
                    continue
                ci, cj = vi.mean(0), vj.mean(0)
                diff_h = np.array([cj[0] - ci[0], cj[1] - ci[1], 0.0])
                if np.linalg.norm(diff_h) < 1e-4:
                    diff_h = np.array([records[i]['rot_w'][0, 0], records[i]['rot_w'][1, 0], 0.0])
                zi_h = np.array([records[i]['rot_w'][0, 2], records[i]['rot_w'][1, 2], 0.0])
                zj_h = np.array([records[j]['rot_w'][0, 2], records[j]['rot_w'][1, 2], 0.0])
                w_i_share, w_j_share = 0.5, 0.5
                if np.linalg.norm(zi_h) > 0.2 and np.linalg.norm(zj_h) > 0.2:
                    zi_h /= np.linalg.norm(zi_h)
                    zj_h /= np.linalg.norm(zj_h)
                    if float(np.dot(zi_h, zj_h)) > 0.60:
                        n_shared = 0.5 * (zi_h + zj_h)
                        n_shared /= np.linalg.norm(n_shared)
                        df_signed = float(np.dot(diff_h, n_shared))
                        tang = diff_h - df_signed * n_shared
                        if abs(df_signed) > 0.028:
                            f_sign = 1.0 if df_signed > 0 else -1.0
                            diff_h = 0.35 * tang + f_sign * max(abs(df_signed), 0.05) * n_shared
                            w_i_share, w_j_share = (0.0, 1.0) if df_signed > 0 else (1.0, 0.0)
                        elif np.linalg.norm(tang) > 0.03:
                            diff_h = tang + 0.15 * df_signed * n_shared
                sep_dir = diff_h / max(float(np.linalg.norm(diff_h)), 1e-6)
                ov_depth = float((vi @ sep_dir).max() - (vj @ sep_dir).min())
                if ov_depth > 0.012 or is_enclosed:
                    max_step = 0.085 if is_enclosed else 0.042
                    step = min(0.75 * max(ov_depth - 0.004, 0.020 if is_enclosed else 0.0), max_step)
                    zi_u = zi_h / np.linalg.norm(zi_h) if np.linalg.norm(zi_h) > 0.2 else None
                    zj_u = zj_h / np.linalg.norm(zj_h) if np.linalg.norm(zj_h) > 0.2 else None
                    has_bi = any(c.get('role') == 'back' for c in records[i].get('contacts', ()))
                    has_bj = any(c.get('role') == 'back' for c in records[j].get('contacts', ()))

                    def _clamp_back(vec, z_u, has_b):
                        if has_b and z_u is not None:
                            bk = float(np.dot(vec, z_u))
                            if bk < 0.0:
                                vec = vec - bk * z_u
                        return vec

                    cand_i_half = _clamp_back(-(w_i_share * step) * sep_dir, zi_u, has_bi)
                    cand_j_half = _clamp_back(+(w_j_share * step) * sep_dir, zj_u, has_bj)
                    cand_i_full = _clamp_back(-step * sep_dir, zi_u, has_bi)
                    cand_j_full = _clamp_back(+step * sep_dir, zj_u, has_bj)

                    ok_i = (w_i_share <= 1e-4) or _stays_on_seat(records[i], cand_i_half)
                    ok_j = (w_j_share <= 1e-4) or _stays_on_seat(records[j], cand_j_half)
                    move_i, move_j = cand_i_half, cand_j_half
                    if not ok_i and ok_j and _stays_on_seat(records[j], cand_j_full):
                        move_i, move_j = np.zeros(3), cand_j_full
                    elif not ok_j and ok_i and _stays_on_seat(records[i], cand_i_full):
                        move_i, move_j = cand_i_full, np.zeros(3)
                    elif not ok_i or not ok_j:
                        if zj_u is not None and _stays_on_seat(records[j], +(0.65 * step) * zj_u):
                            move_i, move_j = np.zeros(3), +(0.65 * step) * zj_u
                        elif zi_u is not None and _stays_on_seat(records[i], +(0.65 * step) * zi_u):
                            move_i, move_j = +(0.65 * step) * zi_u, np.zeros(3)
                        else:
                            continue
                    vi = vi + move_i[None, :]
                    vj = vj + move_j[None, :]
                    records[i]['center_w'] = records[i]['center_w'] + move_i
                    records[j]['center_w'] = records[j]['center_w'] + move_j
                    records[i]['v_w'] = vi
                    records[j]['v_w'] = vj
                    lo_i, hi_i = vi.min(0), vi.max(0)
                    moved = True
        if not moved:
            break

    # Stage 2: Vertically-stretched horizontal C2 reciprocal pillow-on-pillow compression (zero upward hem notches or side hooks)
    for radius, n_passes in ((0.140, 12), (0.075, 12), (0.032, 10)):
        for _ in range(n_passes):
            any_push = False
            for i in range(n):
                vi, ti = records[i]['v_w'], records[i]['tris']
                lo_i, hi_i = vi.min(0), vi.max(0)
                for j in range(i + 1, n):
                    vj, tj = records[j]['v_w'], records[j]['tris']
                    lo_j, hi_j = vj.min(0), vj.max(0)
                    if np.any(hi_i < lo_j - pair_clear) or np.any(lo_i > hi_j + pair_clear):
                        continue
                    tree_i = BVHTree.FromPolygons(vi.tolist(), ti.tolist(), all_triangles=True)
                    tree_j = BVHTree.FromPolygons(vj.tolist(), tj.tolist(), all_triangles=True)
                    pairs = tree_i.overlap(tree_j)
                    if not pairs and not _pair_enclosed(vi, ti, lo_i, hi_i, vj, tj, lo_j, hi_j):
                        continue

                    parts_i = [p for p in geometry_parts(vi, ti) if p['closed']]
                    parts_j = [p for p in geometry_parts(vj, tj) if p['closed']]
                    if not parts_i or not parts_j:
                        continue
                    pi, pj = parts_i[0], parts_j[0]

                    best = None
                    samples_j = np.concatenate((vj, vj[tj].mean(1)), axis=0)
                    cand_j = np.flatnonzero(np.all((samples_j >= lo_i - pair_clear) & (samples_j <= hi_i + pair_clear), axis=1))
                    for idx in cand_j:
                        pt = samples_j[idx]
                        if inside(pi, pt):
                            loc, _, _, dist = pi['tree'].find_nearest(Vector(pt))
                            if loc is not None:
                                near = np.array([loc.x, loc.y, loc.z], dtype=float)
                                deficit = pair_clear + float(dist)
                                vec = near - pt
                                vlen = float(np.linalg.norm(vec))
                                n_raw = vec / vlen if vlen > 1e-6 else (vj.mean(0) - vi.mean(0))
                                n_raw /= max(float(np.linalg.norm(n_raw)), 1e-6)
                                if best is None or deficit > best[2]:
                                    best = (pt.copy(), n_raw, deficit)

                    samples_i = np.concatenate((vi, vi[ti].mean(1)), axis=0)
                    cand_i = np.flatnonzero(np.all((samples_i >= lo_j - pair_clear) & (samples_i <= hi_j + pair_clear), axis=1))
                    for idx in cand_i:
                        pt = samples_i[idx]
                        if inside(pj, pt):
                            loc, _, _, dist = pj['tree'].find_nearest(Vector(pt))
                            if loc is not None:
                                near = np.array([loc.x, loc.y, loc.z], dtype=float)
                                deficit = pair_clear + float(dist)
                                vec = pt - near
                                vlen = float(np.linalg.norm(vec))
                                n_raw = vec / vlen if vlen > 1e-6 else (vj.mean(0) - vi.mean(0))
                                n_raw /= max(float(np.linalg.norm(n_raw)), 1e-6)
                                if best is None or deficit > best[2]:
                                    best = (pt.copy(), n_raw, deficit)

                    if best is None and pairs:
                        fi0, fj0 = pairs[0]
                        pt_m = 0.5 * (vi[ti[fi0]].mean(0) + vj[tj[fj0]].mean(0))
                        diff = vj.mean(0) - vi.mean(0)
                        n_raw = np.array([diff[0], diff[1], 0.15 * diff[2]])
                        n_raw /= max(float(np.linalg.norm(n_raw)), 1e-6)
                        best = (pt_m, n_raw, pair_clear)

                    if best is not None and best[2] > 0.0004:
                        pt_k, n_raw, deficit = best
                        if not (np.isfinite(pt_k).all() and np.isfinite(n_raw).all() and math.isfinite(float(deficit))):
                            continue
                        deficit = min(float(deficit), 0.016)
                        both_upright = bool(records[i].get('upright') and records[j].get('upright'))
                        same_sup = (records[i].get('support_id') == records[j].get('support_id'))
                        h_vec = np.array([n_raw[0], n_raw[1], 0.0])
                        h_norm2 = float(np.dot(h_vec, h_vec))
                        is_side_pair = same_sup and both_upright and h_norm2 >= 0.36
                        if is_side_pair:
                            h_len = math.sqrt(h_norm2)
                            dir_sep = min(1.35, 1.0 / h_len) * (h_vec / h_len)
                            rz_i = max(radius, 0.55 * float(vi[:, 2].max() - vi[:, 2].min()))
                            rz_j = max(radius, 0.55 * float(vj[:, 2].max() - vj[:, 2].min()))
                            ri = vi - pt_k[None, :]
                            rj = vj - pt_k[None, :]
                            di = np.sqrt((ri[:, 0] ** 2 + ri[:, 1] ** 2) / (radius ** 2) + (ri[:, 2] / rz_i) ** 2)
                            dj = np.sqrt((rj[:, 0] ** 2 + rj[:, 1] ** 2) / (radius ** 2) + (rj[:, 2] / rz_j) ** 2)
                        else:
                            dir_sep = np.array([n_raw[0], n_raw[1], 0.25 * n_raw[2]])
                            dir_sep /= max(float(np.linalg.norm(dir_sep)), 1e-6)
                            di = np.linalg.norm(vi - pt_k[None, :], axis=1) / radius
                            dj = np.linalg.norm(vj - pt_k[None, :], axis=1) / radius
                        fwd_ij = float(np.dot(records[i]['rot_w'][:, 2], vj.mean(0) - vi.mean(0)))
                        sk_i = +1.0 if fwd_ij > 0.015 else (-1.0 if fwd_ij < -0.015 else 0.0)
                        sk_j = -sk_i
                        wi = _quintic_c2(di) * _panel_side_gate(records[i]['panel_sides'], sk_i)
                        wj = _quintic_c2(dj) * _panel_side_gate(records[j]['panel_sides'], sk_j)
                        share_i, share_j = (0.60, 0.40) if fwd_ij > 0.02 else ((0.40, 0.60) if fwd_ij < -0.02 else (0.50, 0.50))
                        ci0, cj0 = vi.mean(0), vj.mean(0)
                        vi = vi - (share_i * deficit) * wi[:, None] * dir_sep[None, :]
                        vj = vj + (share_j * deficit) * wj[:, None] * dir_sep[None, :]
                        vi = _smooth_seat_conform(
                            vi, records[i]['uv_coords'], records[i]['z_seat_fn'], seam_weights=records[i]['seam_weights'],
                            clear_m=0.00115, band_m=0.026, kind=records[i]['kind'], upright=records[i]['upright'])
                        vj = _smooth_seat_conform(
                            vj, records[j]['uv_coords'], records[j]['z_seat_fn'], seam_weights=records[j]['seam_weights'],
                            clear_m=0.00115, band_m=0.026, kind=records[j]['kind'], upright=records[j]['upright'])
                        records[i]['center_w'] = records[i]['center_w'] + (vi.mean(0) - ci0)
                        records[j]['center_w'] = records[j]['center_w'] + (vj.mean(0) - cj0)
                        records[i]['v_w'] = vi
                        records[j]['v_w'] = vj
                        lo_i, hi_i = vi.min(0), vi.max(0)
                        any_push = True
            if not any_push:
                break

    for rec in records:
        seat_ents = [e for e in rec['furniture_colliders'] if id(e) in rec['seat_id_set']]
        shift_xy_norm = float(np.linalg.norm((rec['center_w'] - rec['contact_state']['origin_g'])[:2]))
        if seat_ents and shift_xy_norm > 0.012:
            # Refresh seat heightfield at the post-slide XY footprint and seat onto sloped covers before fine clearance!
            lo_xy, hi_xy = rec['v_w'][:, :2].min(0), rec['v_w'][:, :2].max(0)
            cast_top = max(float(rec['v_w'][:, 2].max()) + 0.15, max(float(e['hi'][2]) for e in seat_ents) + 0.15)
            cast_bot = min(float(e['lo'][2]) for e in seat_ents) - 0.20
            fresh_pts = []
            for gx in np.linspace(float(lo_xy[0]), float(hi_xy[0]), 11):
                for gy in np.linspace(float(lo_xy[1]), float(hi_xy[1]), 11):
                    fh = _raycast_entries(
                        seat_ents, (gx, gy, cast_top), (0.0, 0.0, -1.0),
                        max_dist=cast_top - cast_bot, min_normal_dot=0.38, align_vec=np.array([0.0, 0.0, 1.0]),
                    )
                    if fh is not None:
                        fresh_pts.append(fh['point'])
            if len(fresh_pts) >= 6:
                fp_arr = np.asarray(fresh_pts)
                rec['z_seat_fn'] = _seat_heightfield(fp_arr, float(np.percentile(fp_arr[:, 2], 78)), sigma=0.038)
                h_fresh = rec['v_w'][:, 2] - rec['z_seat_fn'](rec['v_w'][:, :2])
                p12_hover = float(np.percentile(h_fresh, 12))
                if -0.004 < p12_hover < 0.055:
                    pre_drop = min(max(0.0, p12_hover + 0.006), 0.028)
                    if pre_drop > 0.0004:
                        rec['v_w'][:, 2] -= pre_drop
                        rec['center_w'] = rec['center_w'] - np.array([0.0, 0.0, pre_drop])
                    c_pre_sc = rec['v_w'].mean(0)
                    rec['v_w'] = _smooth_seat_conform(
                        rec['v_w'], rec['uv_coords'], rec['z_seat_fn'], seam_weights=rec['seam_weights'],
                        clear_m=0.00115, band_m=0.032, kind=rec['kind'], upright=rec['upright'],
                    )
                    span_z_cur = max(0.10, float(rec['v_w'][:, 2].max() - rec['v_w'][:, 2].min()))
                    max_d_cur = max(0.20, float((rec['v_w'][:, :2].max(0) - rec['v_w'][:, :2].min(0)).max()))
                    for _eq_p in range(3):
                        m_cur = _mesh_topology_metrics(rec['v_w'], rec['tris'])
                        com_xy_cur = np.asarray(m_cur['com_world_m'][:2])
                        sp_pts = rec['v_w'][(rec['v_w'][:, 2] - rec['z_seat_fn'](rec['v_w'][:, :2])) <= 0.0055]
                        cm_cur, _ = _hull_2d_margin(sp_pts[:, :2], com_xy_cur)
                        if cm_cur >= 0.018 or len(sp_pts) < 3:
                            break
                        pc_cur = sp_pts[:, :2].mean(0)
                        to_c = com_xy_cur - pc_cur
                        dl_c = float(np.linalg.norm(to_c))
                        if dl_c <= 1e-5:
                            break
                        d2_c = to_c / dl_c
                        need_c = min(0.032, max(0.010, (0.020 - cm_cur) * 1.40))
                        zr_c = _quintic_c2((rec['v_w'][:, 2] - float(rec['v_w'][:, 2].min())) / max(0.085, 0.44 * span_z_cur))
                        sw_c = np.clip(((rec['v_w'][:, :2] - pc_cur) @ d2_c) / max(0.08, 0.26 * max_d_cur) + 0.50, 0.0, 1.15)
                        fl_c = zr_c * sw_c
                        rec['v_w'][:, 0] += need_c * d2_c[0] * fl_c
                        rec['v_w'][:, 1] += need_c * d2_c[1] * fl_c
                        rec['v_w'][:, 2] -= 0.008 * fl_c
                        rec['v_w'] = _smooth_seat_conform(
                            rec['v_w'], rec['uv_coords'], rec['z_seat_fn'], seam_weights=rec['seam_weights'],
                            clear_m=0.00115, band_m=0.030, kind=rec['kind'], upright=rec['upright'],
                        )
                    rec['center_w'] = rec['center_w'] + (rec['v_w'].mean(0) - c_pre_sc)

        v_prev_c = rec['v_w'].mean(0)
        rec['v_w'] = _smooth_depenetrate_pillow(
            rec['v_w'], rec['tris'], rec['furniture_colliders'], clearance=0.0022,
            seat_id_set=rec['seat_id_set'], z_seat_fn=rec['z_seat_fn'],
            uv_coords=rec['uv_coords'], seam_weights=rec['seam_weights'], panel_sides=rec['panel_sides'],
            kind=rec['kind'], upright=rec['upright'],
            fine_tail=True, polys=rec['polys'],
        )
        rec['v_w'] = _untangle_self_intersections(rec['v_w'], rec['polys'], rec['tris'])
        rec['center_w'] = rec['center_w'] + (rec['v_w'].mean(0) - v_prev_c)
        # Settle any local bottom hover (e.g. pillow straddling a turned-back duvet cuff step) onto true raycast support
        if seat_ents:
            for _snap_it in range(3):
                vw_cur = rec['v_w']
                low_mask = vw_cur[:, 2] <= float(vw_cur[:, 2].min()) + 0.020
                low_idx = np.flatnonzero(low_mask)
                if not len(low_idx):
                    break
                rgs = []
                pts_low = []
                for vi_l in low_idx:
                    p = vw_cur[vi_l]
                    rh = _raycast_entries(seat_ents, (p[0], p[1], p[2] + 0.025), (0.0, 0.0, -1.0), max_dist=0.065)
                    if rh is not None:
                        rgs.append(float(p[2] - rh['point'][2]))
                        pts_low.append((vi_l, p, float(p[2] - rh['point'][2])))
                if not rgs:
                    break
                mrg = min(rgs)
                if not (0.0016 < mrg < 0.030):
                    break
                chk_ents = [
                    e for e in rec['furniture_colliders']
                    if not any(k in e['role'] for k in ('rug', 'carpet', 'floor'))
                ]
                drop_z = mrg - 0.0011
                rigid_ok = False
                for _ in range(5):
                    cand_vw = rec['v_w'].copy()
                    cand_vw[:, 2] -= drop_z
                    cand_tree = BVHTree.FromPolygons(cand_vw.tolist(), rec['tris'].tolist(), all_triangles=True)
                    if not any(cand_tree.overlap(e['tree']) for e in chk_ents):
                        rec['v_w'] = cand_vw
                        rec['center_w'] = rec['center_w'] - np.array([0.0, 0.0, drop_z])
                        rigid_ok = True
                        break
                    drop_z *= 0.5
                if not rigid_ok and pts_low:
                    # Rigid drop blocked by stepped cover ramp: smoothly drape the hovering lower zone down onto support!
                    best_vi, best_pt, best_g = min(pts_low, key=lambda t_item: t_item[2])
                    local_drop = best_g - 0.0012
                    if local_drop > 0.0004:
                        d_loc = np.linalg.norm(vw_cur - best_pt[None, :], axis=1)
                        w_loc = _quintic_c2(d_loc / 0.11)
                        # Cap each vertex's drop by its own true downward raycast clearance so nothing crosses the ramp
                        max_allow = np.full(len(vw_cur), local_drop, dtype=float)
                        active_l = np.flatnonzero(w_loc > 1e-4)
                        for ai in active_l:
                            pa = vw_cur[ai]
                            rha = _raycast_entries(seat_ents, (pa[0], pa[1], pa[2] + 0.025), (0.0, 0.0, -1.0), max_dist=0.075)
                            if rha is not None:
                                max_allow[ai] = max(0.0, min(local_drop, float(pa[2] - rha['point'][2]) - 0.0011))
                        cand_vw = vw_cur.copy()
                        cand_vw[:, 2] -= np.minimum(local_drop * w_loc, max_allow)
                        cand_vw = _untangle_self_intersections(cand_vw, rec['polys'], rec['tris'])
                        cand_tree = BVHTree.FromPolygons(cand_vw.tolist(), rec['tris'].tolist(), all_triangles=True)
                        if not any(cand_tree.overlap(e['tree']) for e in chk_ents):
                            c_old = rec['v_w'].mean(0)
                            rec['v_w'] = cand_vw
                            rec['center_w'] = rec['center_w'] + (cand_vw.mean(0) - c_old)
                        else:
                            break
        rec['metrics'] = _mesh_topology_metrics(rec['v_w'], rec['tris'])

    # Refresh final contact measurements (including updated neighbor back colliders & final world pose_shift_m)
    final_entries = {
        rec['id']: _make_collider_entry(rec['id'], f"{rec['id']}_body", rec['semantic_class'].lower(), rec['v_w'], rec['tris'])
        for rec in records
    }
    for rec in records:
        cstate = dict(rec['contact_state'])
        brid = cstate.get('back_root_id')
        if brid in final_entries and final_entries[brid] is not None:
            cstate['back_targets'] = [final_entries[brid]] + [
                e for e in (cstate.get('back_targets') or ()) if e['root_id'] != brid
            ]
        rec['contacts'] = _measure_pillow_contacts(
            rec['v_w'], rec['metrics'], rec['center_w'], rec['z_seat_fn'], cstate, r_up=rec.get('r_up'),
        )


def _relax_pillow_cloth(v_w, polys, tris, seam_weights, uv_coords, collider_entries,
                        panel_sides=None, front_dir=None, steps=12):
    """Fast cropped-collider Blender Cloth volume-preserving inflation + gravity settle without seam-only buckling."""
    init_vol = max(float(_mesh_topology_metrics(v_w, tris)['volume_m3']), 1e-5)
    sim = bpy.data.scenes.new('SoftFurnishingRelax')
    original = bpy.context.window.scene
    made_objs, made_meshes = [], []
    col_collection = bpy.data.collections.new('RelaxColliders')
    sim.collection.children.link(col_collection)
    try:
        bpy.context.window.scene = sim
        sim.gravity = (0.0, 0.0, -3.8)
        sim.frame_start, sim.frame_end = 1, steps
        p_lo, p_hi = v_w.min(0) - 0.06, v_w.max(0) + 0.06
        seen_ent = set()
        for e in collider_entries:
            if id(e) in seen_ent or any(k in e['role'] for k in ('rug', 'carpet', 'floor')):
                continue
            if np.any(e['hi'] < p_lo) or np.any(e['lo'] > p_hi):
                continue
            seen_ent.add(id(e))
            # Crop collider triangles to local neighborhood of this pillow so Cloth runs in ~0.2s!
            ev, ef = e['v'], e['f']
            tri_v = ev[ef]
            t_lo = tri_v.min(axis=1)
            t_hi = tri_v.max(axis=1)
            keep = np.all((t_hi >= p_lo) & (t_lo <= p_hi), axis=1)
            if not np.any(keep):
                continue
            ef_sub = ef[keep]
            used_v, inv_idx = np.unique(ef_sub, return_inverse=True)
            ev_sub = ev[used_v]
            ef_remapped = inv_idx.reshape(-1, 3)

            cm = bpy.data.meshes.new('col_mesh')
            made_meshes.append(cm)
            cm.from_pydata(ev_sub.tolist(), [], ef_remapped.tolist())
            cm.update()
            co = bpy.data.objects.new('col_obj', cm)
            made_objs.append(co)
            col_collection.objects.link(co)
            co.modifiers.new('Collision', 'COLLISION')
            co.collision.thickness_outer = 0.002
            co.collision.thickness_inner = 0.002
            co.collision.damping_factor = 0.75
            co.collision.cloth_friction = 18.0

        pm = bpy.data.meshes.new('pillow_relax_mesh')
        made_meshes.append(pm)
        pm.from_pydata(v_w.tolist(), [], polys)
        pm.update()
        po = bpy.data.objects.new('pillow_relax_obj', pm)
        made_objs.append(po)
        sim.collection.objects.link(po)

        if seam_weights is not None and len(seam_weights) == len(v_w):
            vg_seam = po.vertex_groups.new(name='SeamStiff')
            for idx, w_val in enumerate(seam_weights):
                if w_val > 1e-3:
                    vg_seam.add([idx], float(w_val), 'REPLACE')

        # Uniform gentle full-body spring (zero boundary step between seam and panel center!) prevents deflation dents & seam buckling
        vg_pin = po.vertex_groups.new(name='SoftAnchor')
        vg_pin.add(list(range(len(v_w))), 0.14, 'REPLACE')

        cmod = po.modifiers.new('Cloth', 'CLOTH')
        cs = cmod.settings
        cs.quality = 6
        cs.mass = 0.085
        if hasattr(cs, 'bending_model'):
            cs.bending_model = 'ANGULAR'
        cs.tension_stiffness = 28.0
        cs.compression_stiffness = 14.0
        if hasattr(cs, 'tension_stiffness_max'):
            cs.tension_stiffness_max = 76.0
            cs.compression_stiffness_max = 32.0
        cs.shear_stiffness = 10.0
        cs.bending_stiffness = 0.28
        if seam_weights is not None and hasattr(cs, 'vertex_group_structural_stiffness'):
            cs.vertex_group_structural_stiffness = 'SeamStiff'
        cs.vertex_group_mass = 'SoftAnchor'
        cs.pin_stiffness = 0.18
        cs.use_pressure = True
        if hasattr(cs, 'use_pressure_volume'):
            cs.use_pressure_volume = True
        if hasattr(cs, 'target_volume'):
            cs.target_volume = init_vol * 1.04
        if hasattr(cs, 'pressure_factor'):
            cs.pressure_factor = 1.8
        cs.uniform_pressure_force = 3.8
        cs.air_damping = 3.0
        ccs = cmod.collision_settings
        ccs.collection = col_collection
        ccs.use_collision = True
        ccs.distance_min = 0.002
        ccs.collision_quality = 3

        for f in range(1, steps + 1):
            cs.uniform_pressure_force = 2.0 + 2.0 * min(1.0, f / 5.0)
            sim.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        eval_mesh = po.evaluated_get(dg).to_mesh()
        try:
            relaxed = np.array([v.co[:] for v in eval_mesh.vertices], dtype=float)
        finally:
            po.evaluated_get(dg).to_mesh_clear()
        if relaxed.shape != v_w.shape or not np.isfinite(relaxed).all():
            return None
        if float(np.linalg.norm(relaxed - v_w, axis=1).max()) > 0.055:
            return None
        # Two gentle Laplacian upholstery-fairing passes remove any single-triangle collider crease
        adj = [set() for _ in range(len(v_w))]
        for poly in polys:
            m_p = len(poly)
            for k_p in range(m_p):
                u_i, v_i = poly[k_p], poly[(k_p + 1) % m_p]
                adj[u_i].add(v_i)
                adj[v_i].add(u_i)
        adj_lists = [list(s_adj) for s_adj in adj]
        for _ in range(2):
            nxt = relaxed.copy()
            for idx, nbrs in enumerate(adj_lists):
                if nbrs:
                    lam = 0.12 if (seam_weights is not None and seam_weights[idx] >= 0.8) else 0.22
                    nxt[idx] = (1.0 - lam) * relaxed[idx] + lam * relaxed[nbrs].mean(0)
            relaxed = nxt
        # Fiberfill core loft restorer: prevent hollow cloth membrane from ever sagging inward on the free front panel
        if panel_sides is not None and front_dir is not None and len(panel_sides) == len(v_w):
            f_dir = np.asarray(front_dir, dtype=float)
            fn_len = float(np.linalg.norm(f_dir))
            if fn_len > 1e-6:
                f_dir = f_dir / fn_len
                seam_mask = np.abs(panel_sides) <= 0.28
                front_mask = panel_sides > 0.50
                if np.any(seam_mask) and np.any(front_mask):
                    seam_c0 = v_w[seam_mask].mean(0)
                    seam_c1 = relaxed[seam_mask].mean(0)
                    h0 = (v_w[front_mask] - seam_c0[None, :]) @ f_dir
                    h1 = (relaxed[front_mask] - seam_c1[None, :]) @ f_dir
                    sag_deficit = np.maximum(0.0, 0.98 * h0 - h1)
                    relaxed[front_mask] += sag_deficit[:, None] * f_dir[None, :]
        cur_vol = float(_mesh_topology_metrics(relaxed, tris)['volume_m3'])
        if math.isfinite(cur_vol) and cur_vol > 1e-6 and cur_vol < 0.99 * init_vol:
            c_rel = relaxed.mean(0)
            scale_v = min(1.03, (init_vol / cur_vol) ** (1.0 / 3.0))
            relaxed = c_rel[None, :] + scale_v * (relaxed - c_rel[None, :])
        if not np.isfinite(relaxed).all():
            return None
        return relaxed
    finally:
        bpy.context.window.scene = original
        bpy.data.scenes.remove(sim)
        for o in made_objs:
            if o.name in bpy.data.objects:
                bpy.data.objects.remove(o, do_unlink=True)
        if col_collection.name in bpy.data.collections:
            bpy.data.collections.remove(col_collection)
        for m in made_meshes:
            if m.users == 0 and m.name in bpy.data.meshes:
                bpy.data.meshes.remove(m)


def _collect_instanced_objects(objs):
    extra = []
    seen_objs = {id(o) for o in objs}
    seen_cols = set()
    queue = list(objs)
    while queue:
        cur = queue.pop()
        col = getattr(cur, 'instance_collection', None) if getattr(cur, 'instance_type', 'NONE') == 'COLLECTION' else None
        if col is not None and id(col) not in seen_cols:
            seen_cols.add(id(col))
            for member in col.all_objects:
                if id(member) not in seen_objs:
                    seen_objs.add(id(member))
                    extra.append(member)
                    queue.append(member)
    return extra


def _has_animation_or_joints(objs):
    all_objs = [*objs, *_collect_instanced_objects(objs)]
    for c in all_objs:
        if c.animation_data or c.constraints or c.get('joint_id') or c.type == 'ARMATURE':
            return True
        if any(m.type == 'ARMATURE' for m in getattr(c, 'modifiers', ())):
            return True
        d = getattr(c, 'data', None)
        if d is not None:
            if getattr(d, 'animation_data', None):
                return True
            sk = getattr(d, 'shape_keys', None)
            if sk is not None and (getattr(sk, 'animation_data', None) or len(getattr(sk, 'key_blocks', ())) > 1):
                return True
    return False


def _untangle_and_measure_blender_mesh(scene, body, max_passes=64, *, mat_world=None):
    """Untangle and measure self-intersections directly on Blender's evaluated loop_triangles."""
    s = _scale(scene)
    base_mesh = body.data
    adj = None
    in_active_vl = (
        scene == bpy.context.scene
        and body.name in bpy.context.view_layer.objects
        and not body.hide_viewport
        and body.visible_get(view_layer=bpy.context.view_layer)
    )
    for pass_idx in range(max_passes + 1):
        if in_active_vl:
            dg = bpy.context.evaluated_depsgraph_get()
            src_obj = body.evaluated_get(dg)
            m_world = np.asarray(src_obj.matrix_world, dtype=float)
        else:
            src_obj = body
            m_world = np.asarray(mat_world if mat_world is not None else body.matrix_world, dtype=float)
        eval_mesh = src_obj.to_mesh()
        try:
            eval_mesh.calc_loop_triangles()
            v_local_eval = np.array([v.co[:] for v in eval_mesh.vertices], dtype=float)
            v_world = (v_local_eval @ m_world[:3, :3].T + m_world[:3, 3]) * s
            f_eval = np.array([lt.vertices[:] for lt in eval_mesh.loop_triangles], dtype=int)
        finally:
            src_obj.to_mesh_clear()
        pairs = _nonadjacent_self_intersection_pairs(v_world, f_eval)
        if not pairs or pass_idx == max_passes or len(v_world) != len(base_mesh.vertices):
            return _mesh_topology_metrics(v_world, f_eval), v_world
        if adj is None:
            adj_sets = [set() for _ in range(len(base_mesh.vertices))]
            for poly in base_mesh.polygons:
                pv = poly.vertices
                m_p = len(pv)
                for k_p in range(m_p):
                    u_i, v_i = int(pv[k_p]), int(pv[(k_p + 1) % m_p])
                    adj_sets[u_i].add(v_i)
                    adj_sets[v_i].add(u_i)
            adj = [list(sa) for sa in adj_sets]
        bad_v = set()
        for fi, fj in pairs:
            bad_v.update(int(x) for x in f_eval[fi])
            bad_v.update(int(x) for x in f_eval[fj])
        ring = set(bad_v)
        for vi in list(bad_v):
            ring.update(adj[vi])
        for vi in list(ring):
            ring.update(adj[vi])
        cur_local = np.array([v.co[:] for v in base_mesh.vertices], dtype=float)
        nxt_local = cur_local.copy()
        for vi in ring:
            nbrs = adj[vi]
            if nbrs:
                lam = 0.44 if vi in bad_v else 0.25
                nxt_local[vi] = (1.0 - lam) * cur_local[vi] + lam * cur_local[nbrs].mean(0)
        base_mesh.vertices.foreach_set('co', nxt_local.astype(np.float32).ravel())
        base_mesh.update()
        bpy.context.view_layer.update()
    return _mesh_topology_metrics(v_world, f_eval), v_world


def _create_or_replace_mesh_under_root(scene, item_id, mode, semantic_class, support_id,
                                       v_world_m, polys, poly_uvs, center_world_m, rot_matrix,
                                       material_spec, surface_role, fixed=False,
                                       trim_material_spec=None, trim_slots=None):
    s = _scale(scene)
    existing_root = _find_root(scene, item_id)
    existing_mats = []
    if mode == 'create':
        if existing_root is not None:
            raise ValueError(f'Root {item_id!r} already exists; use mode="replace" to update it')
        materials = _resolve_materials(material_spec, trim_material_spec, f'{item_id}_fabric', ())
        create_cols = []
        sup_ro = _find_root(scene, support_id)
        if sup_ro is not None:
            sup_geom = [
                c for c in descendants(sup_ro)
                if c.type in {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'}
                or getattr(c, 'instance_type', 'NONE') == 'COLLECTION'
            ]
            src_objs = sup_geom if sup_geom else [sup_ro]
            if not any(scene.collection in o.users_collection for o in src_objs):
                for o in src_objs:
                    for col in o.users_collection:
                        if col not in create_cols and not col.hide_render:
                            create_cols.append(col)
        if not create_cols:
            create_cols = [scene.collection]
        root_obj = bpy.data.objects.new(item_id, None)
        for col in create_cols:
            col.objects.link(root_obj)
        mat4_root = np.eye(4)
        mat4_root[:3, :3] = rot_matrix
        mat4_root[:3, 3] = center_world_m / s
        root_obj.matrix_world = Matrix(mat4_root.tolist())
        root_obj = tag_root(root_obj, semantic_class, item_id, support_id=support_id)
        body_collections = list(create_cols)
    elif mode == 'replace':
        if existing_root is None:
            raise ValueError(f'Root {item_id!r} not found for mode="replace"')
        children = descendants(existing_root)
        instanced_objs = _collect_instanced_objects([existing_root, *children])
        if any(c.get('instance_id') for c in (*children, *instanced_objs)):
            raise ValueError(f'Root {item_id!r} contains nested semantic roots; split or target exact root')
        if _has_animation_or_joints([existing_root, *children, *instanced_objs]):
            raise ValueError(f'Root {item_id!r} has animation/shape_keys/joints; refusing destructive replacement')
        for c in (existing_root, *children, *instanced_objs):
            if c.type == 'MESH' and c.data and c.data.materials:
                for m in c.data.materials:
                    if m is not None and m not in existing_mats:
                        existing_mats.append(m)
        materials = _resolve_materials(material_spec, trim_material_spec, f'{item_id}_fabric', existing_mats)
        geom_children = [
            c for c in children
            if c.type in {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'}
            or getattr(c, 'instance_type', 'NONE') == 'COLLECTION'
        ]
        body_collections = []
        for src_o in (geom_children if geom_children else [existing_root]):
            for col in src_o.users_collection:
                if col not in body_collections:
                    body_collections.append(col)
        if not body_collections:
            body_collections = list(existing_root.users_collection) or [scene.collection]
        root_obj = tag_root(existing_root, semantic_class, item_id, support_id=support_id)
        for c in list(descendants(root_obj)):
            md = c.data if c.type == 'MESH' else None
            bpy.data.objects.remove(c, do_unlink=True)
            if md is not None and md.users == 0:
                bpy.data.meshes.remove(md)
        if getattr(root_obj, 'instance_type', 'NONE') == 'COLLECTION':
            root_obj.instance_type = 'NONE'
            root_obj.instance_collection = None
        mat4_root = np.eye(4)
        mat4_root[:3, :3] = rot_matrix
        mat4_root[:3, 3] = center_world_m / s
        root_obj.matrix_world = Matrix(mat4_root.tolist())
    else:
        raise ValueError('mode must be "create" or "replace"')

    if fixed:
        root_obj['placement_fixed'] = True
    elif 'placement_fixed' in root_obj:
        del root_obj['placement_fixed']

    v_local_units = ((v_world_m - center_world_m[None, :]) @ rot_matrix) / s
    mesh = bpy.data.meshes.new(f'{item_id}_mesh')
    mesh.from_pydata(v_local_units.tolist(), [], polys)
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True

    for mat in materials:
        mesh.materials.append(mat)
    if len(materials) >= 2 and trim_slots and len(trim_slots) == len(mesh.polygons):
        for p_idx, slot_val in enumerate(trim_slots):
            mesh.polygons[p_idx].material_index = 1 if slot_val else 0

    uv_layer = mesh.uv_layers.new(name='TextileUV')
    mesh.uv_layers.active = uv_layer
    uv_layer.active_render = True
    flat_uvs = [uv for p_uv in poly_uvs for uv in p_uv]
    if len(flat_uvs) == len(mesh.loops):
        for loop_idx, uv in enumerate(flat_uvs):
            uv_layer.data[loop_idx].uv = uv

    body = bpy.data.objects.new(f'{item_id}_body', mesh)
    for col in body_collections:
        col.objects.link(body)
    body.parent = root_obj
    body.matrix_parent_inverse = Matrix.Identity(4)
    body.matrix_basis = Matrix.Identity(4)
    tag_surface(body, surface_role)
    bpy.context.view_layer.update()
    return root_obj, body, mat4_root


def _nearby_subset(objects, target_ids, pad_m=0.14):
    targets = [o for o in objects if o['id'] in target_ids]
    if not targets:
        return []
    keep_ids = set(target_ids) | {t.get('support_id') for t in targets if t.get('support_id')}
    out = []
    for o in objects:
        if o['id'] in keep_ids:
            out.append(o)
            continue
        if any(not (np.any(o['hi'] < t['lo'] - pad_m) or np.any(o['lo'] > t['hi'] + pad_m)) for t in targets):
            out.append(o)
    return out


def _rotate_discovered_objects(objects, r_up, is_z_up, *, target_ids=()):
    target_set = set(target_ids)
    need_rot = not (is_z_up or r_up is None)
    rot_objs = []
    for o in objects:
        oc = dict(o)
        ro_live = oc.get('root')
        ov = oc.get('override') or {}
        if ro_live is not None:
            if 'fixed' not in ov:
                oc['fixed'] = bool(ro_live.get('placement_fixed', False))
            if 'support' not in ov:
                oc['support_id'] = ro_live.get('support_id')
        fix_static_winding = o['id'] not in target_set
        new_parts = []
        for p in o.get('parts', ()):
            vg = (p['v'] @ r_up) if need_rot else p['v']
            fg = p['f']
            rebuild = need_rot
            if fix_static_winding and p['closed'] and len(fg):
                q = vg - vg.mean(0)
                sv = float(np.einsum('ij,ij->i', q[fg[:, 0]], np.cross(q[fg[:, 1]], q[fg[:, 2]])).sum())
                if sv < 0.0:
                    fg = fg[:, [0, 2, 1]]
                    rebuild = True
            if rebuild:
                new_parts.append(dict(
                    v=vg, f=fg, closed=p['closed'], lo=vg.min(0), hi=vg.max(0),
                    tree=BVHTree.FromPolygons(vg.tolist(), fg.tolist(), all_triangles=True),
                ))
            else:
                new_parts.append(p)
        oc['parts'] = new_parts
        if new_parts and need_rot:
            v_cat = np.concatenate([np_p['v'] for np_p in new_parts], axis=0)
            oc['lo'], oc['hi'] = v_cat.min(0), v_cat.max(0)
        rot_objs.append(oc)
    return rot_objs


def _focused_repository_check(scene, target_ids, *, r_up=None, is_z_up=True):
    from aha3d.blender import placement_check as placement
    from aha3d.placement.config import normalize

    if isinstance(target_ids, str):
        single = target_ids
        target_set = {single}
    else:
        single = None
        target_set = set(target_ids)
    cfg = normalize(dict(physics='off', penetration_m=0.002))
    disc_issues = []
    raw_objects, _ = placement.discover(scene, cfg, disc_issues)
    objects = _rotate_discovered_objects(raw_objects, r_up, is_z_up, target_ids=target_set)
    subset = _nearby_subset(objects, target_set, pad_m=0.10)
    lookup = {o['id']: o for o in subset}
    sup_issues = []
    placement.support_checks(subset, cfg, sup_issues, target_set & lookup.keys())
    per_id = {}
    for tid in target_set:
        if tid not in lookup:
            per_id[tid] = dict(status='missing', issues=disc_issues)
            continue
        col_issues = []
        subject = lookup[tid]
        for other in subset:
            if other['id'] != tid:
                placement.collision_checks([subject, other], cfg, col_issues)
        if not is_z_up and r_up is not None:
            for ci in col_issues:
                ev = ci.get('evidence')
                if isinstance(ev, dict) and ev.get('witness_m') is not None:
                    ev['witness_m'] = (np.asarray(ev['witness_m'], dtype=float) @ r_up.T).tolist()
        rel_disc = [i for i in disc_issues if tid in i.get('objects', [])]
        rel_sup = [i for i in sup_issues if tid in i.get('objects', [])]
        per_id[tid] = dict(
            support=subject.get('support'),
            issues=rel_disc + col_issues + rel_sup,
            penetration_check_tolerance_m=0.002,
        )
    return per_id[single] if single is not None else per_id


def _make_convex_hull_part(pts, *, planar_deg=0.0):
    if len(pts) < 4:
        return None
    hull_src = pts
    if planar_deg > 0.0:
        bm0 = bmesh.new()
        try:
            for pt in pts:
                bm0.verts.new(pt)
            res0 = bmesh.ops.convex_hull(bm0, input=list(bm0.verts), use_existing_faces=False)
            keep0 = {g for g in res0['geom'] if isinstance(g, bmesh.types.BMFace)}
            for f in list(bm0.faces):
                if f not in keep0:
                    bm0.faces.remove(f)
            for v in list(bm0.verts):
                if not v.link_faces:
                    bm0.verts.remove(v)
            # Dissolve sub-degree nearly-coplanar micro-facets on flat horizontal cushions so Bullet's 4-point manifold never churns
            bmesh.ops.dissolve_limit(bm0, angle_limit=math.radians(planar_deg), verts=list(bm0.verts), edges=list(bm0.edges))
            kept_pts = [v.co[:] for v in bm0.verts if v.link_faces]
        finally:
            bm0.free()
        if len(kept_pts) >= 4:
            hull_src = kept_pts
    bm = bmesh.new()
    try:
        for pt in hull_src:
            bm.verts.new(pt)
        res = bmesh.ops.convex_hull(bm, input=list(bm.verts), use_existing_faces=False)
        keep_faces = {g for g in res['geom'] if isinstance(g, bmesh.types.BMFace)}
        for f in list(bm.faces):
            if f not in keep_faces:
                bm.faces.remove(f)
        for v in list(bm.verts):
            if not v.link_faces:
                bm.verts.remove(v)
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        vol = abs(float(bm.calc_volume(signed=True)))
        if vol < 1e-8 or len(bm.faces) < 4:
            return None
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        hv = np.array([v.co[:] for v in bm.verts], dtype=float)
        hf = np.array([[v.index for v in f.verts] for f in bm.faces], dtype=int)
    finally:
        bm.free()
    q = hv - hv.mean(0)
    signed_v = float(np.einsum('ij,ij->i', q[hf[:, 0]], np.cross(q[hf[:, 1]], q[hf[:, 2]])).sum())
    if signed_v < 0:
        hf = hf[:, [0, 2, 1]]
    return dict(
        v=hv, f=hf, closed=True, lo=hv.min(0), hi=hv.max(0),
        tree=BVHTree.FromPolygons(hv.tolist(), hf.tolist(), all_triangles=True),
    )


def _pillow_convex_compound_parts(parts, static_parts=()):
    """Decompose an artist pillow into 8 rotation-invariant radial convex wedges, splitting any upper-half wedge whose 0.8 mm envelope bridges into a curved backrest collider."""
    if not parts:
        return parts

    v_list, f_list = [], []
    v_off = 0
    for p in parts:
        v_list.append(p['v'])
        f_list.append(p['f'] + v_off)
        v_off += len(p['v'])
    v_all = np.concatenate(v_list, axis=0)
    f_all = np.concatenate(f_list, axis=0)
    if len(v_all) < 12 or len(f_all) < 12:
        return parts

    c = v_all.mean(0)
    rel = v_all - c[None, :]
    _, _, vt = np.linalg.svd(rel, full_matrices=False)
    # Thin thickness axis vt[2] is always non-degenerate (unlike vt[0]/vt[1] on square pillows!)
    e_thin = vt[2]
    ref = np.array([1.0, 0.0, 0.0]) if abs(float(e_thin[0])) < 0.85 else np.array([0.0, 1.0, 0.0])
    a1 = ref - float(np.dot(ref, e_thin)) * e_thin
    a1 /= np.linalg.norm(a1)
    a2 = np.cross(e_thin, a1)
    a2 /= np.linalg.norm(a2)

    tri_c = v_all[f_all].mean(axis=1) - c[None, :]
    u1 = tri_c @ a1
    u2 = tri_c @ a2
    ang = np.arctan2(u2, u1)
    rad = np.hypot(u1, u2)
    n_wedges = 8
    wedge_idx = np.clip(((ang + math.pi) / (2.0 * math.pi) * n_wedges).astype(int), 0, n_wedges - 1)

    span_z_all = float(v_all[:, 2].max() - v_all[:, 2].min())
    z_back_cut = float(v_all[:, 2].min()) + 0.48 * span_z_all
    pad_m = 0.0008
    planar_deg = 0.8 if abs(float(e_thin[2])) >= 0.85 else 0.0
    sub_parts = []
    for k in range(n_wedges):
        mask_k = (wedge_idx == k)
        f_sub = f_all[mask_k]
        if not len(f_sub):
            continue
        hull_p = _make_convex_hull_part(v_all[np.unique(f_sub)], planar_deg=planar_deg)
        if hull_p is None:
            continue
        bridges_static = False
        # Subdivide upper-half backrest wedges (above pillow mid-height equator) whose padded hull bridges into a backrest/bolster
        if static_parts and float(hull_p['hi'][2]) > z_back_cut + 0.01:
            hc = hull_p['v'].mean(0)
            h_dirs = hull_p['v'] - hc[None, :]
            h_lens = np.maximum(np.linalg.norm(h_dirs, axis=1, keepdims=True), 1e-8)
            hv_pad = hull_p['v'] + pad_m * (h_dirs / h_lens)
            pad_tree = BVHTree.FromPolygons(hv_pad.tolist(), hull_p['f'].tolist(), all_triangles=True)
            p_lo, p_hi = hv_pad.min(0), hv_pad.max(0)
            for sp in static_parts:
                if float(sp['hi'][2]) <= z_back_cut or np.any(p_hi < sp['lo']) or np.any(p_lo > sp['hi']):
                    continue
                ov_pairs = pad_tree.overlap(sp['tree'])
                if ov_pairs and any(
                    float(hv_pad[hull_p['f'][fi]][:, 2].mean()) > z_back_cut
                    for fi, _ in ov_pairs
                ):
                    bridges_static = True
                    break
        if bridges_static:
            rad_k = rad[mask_k]
            q1, q2, q3 = np.quantile(rad_k, (0.25, 0.50, 0.75))
            split_ok = []
            for r_sel in (rad_k <= q1, (rad_k > q1) & (rad_k <= q2), (rad_k > q2) & (rad_k <= q3), rad_k > q3):
                f_ring = f_sub[r_sel]
                if len(f_ring):
                    hp_r = _make_convex_hull_part(v_all[np.unique(f_ring)])
                    if hp_r is not None:
                        split_ok.append(hp_r)
            if len(split_ok) >= 2:
                sub_parts.extend(split_ok)
                continue
        sub_parts.append(hull_p)
    return sub_parts if sub_parts else parts


def _run_bullet_verification(scene, target_ids, *, r_up=None, is_z_up=True):
    from aha3d.blender import placement_check as placement
    from aha3d.placement.config import normalize
    from aha3d.placement.physics import simulate

    target_set = set(target_ids)
    cfg = normalize(dict(physics='auto', simulation_seconds=6.5, max_simulated_objects=max(40, len(target_set) + 4)))
    issues = []
    raw_objects, _ = placement.discover(scene, cfg, issues)
    objects = _rotate_discovered_objects(raw_objects, r_up, is_z_up, target_ids=target_set)
    subset = [dict(o) for o in _nearby_subset(objects, target_set, pad_m=0.14)]
    for o in subset:
        if o['id'] not in target_set:
            o['fixed'] = True
    placement.support_checks(subset, cfg, issues, target_set)
    # Equip artist pillows with an 8-wedge radial convex compound proxy (adaptively refined against curved static supports) ONLY inside Bullet verification
    static_parts = [
        p for o in subset
        if o['id'] not in target_set and o.get('role') != 'person'
        for p in o.get('parts', ())
    ]
    for o in subset:
        if o['id'] in target_set and not o.get('fixed') and o.get('parts'):
            o['parts'] = _pillow_convex_compound_parts(o['parts'], static_parts=static_parts)
    phys = simulate(subset, cfg, issues, placement.issue)
    rows = {r['object']: r for r in phys.get('objects', [])}
    skipped = {s['object']: s['reason'] for s in phys.get('skipped', [])}
    unstable_ids = {oid for i in issues if i['code'] == 'unstable' for oid in i['objects']}
    unsettled_ids = {oid for i in issues if i['code'] == 'not_settled' for oid in i['objects']}

    per_item = {}
    for tid in target_ids:
        if tid in rows:
            row = rows[tid]
            is_unstable = tid in unstable_ids
            is_unsettled = tid in unsettled_ids
            status_str = 'unstable' if is_unstable else ('not_settled' if is_unsettled else 'passed')
            per_item[tid] = dict(
                status=status_str,
                passed=(not is_unstable and not is_unsettled),
                max_displacement_m=round(float(row['maximum_displacement_m']), 5),
                final_displacement_m=round(float(row['final_displacement_m']), 5),
                rotation_degrees=round(float(row['rotation_degrees']), 3),
                final_speed_m_s=round(float(row['final_speed_m_s']), 5),
            )
        elif tid in skipped:
            per_item[tid] = dict(status='skipped', passed=False, reason=skipped[tid])
        else:
            per_item[tid] = dict(status='not_tested', passed=False, reason=phys.get('status', 'omitted'))
    return per_item


def _pose_basis_gravity(pose, frame_name, ctx, r_up, is_z_up, **kwargs):
    origin_w, x_w, y_w, z_w = _pose_basis(pose, frame_name, ctx, **kwargs)
    if is_z_up:
        return origin_w, x_w, y_w, z_w
    return origin_w @ r_up, r_up.T @ x_w, r_up.T @ y_w, r_up.T @ z_w


def _to_gravity_point(pt_m, frame_name, ctx, r_up, is_z_up):
    p_w = _to_world_point(pt_m, frame_name, ctx)
    return p_w if is_z_up else (p_w @ r_up)


def _finalize_record_world_frame(rec):
    if rec.get('is_z_up', True):
        return rec['v_w'], rec['center_w'], rec['rot_w'], rec['metrics']
    r_up = rec['r_up']
    v_world = rec['v_w'] @ r_up.T
    center_world = rec['center_w'] @ r_up.T
    rot_world = r_up @ rec['rot_w']
    metrics_world = dict(rec['metrics'])
    com_g = np.asarray(metrics_world['com_world_m'], dtype=float)
    metrics_world['com_world_m'] = [round(float(c), 5) for c in (com_g @ r_up.T)]
    return v_world, center_world, rot_world, metrics_world


def _geometry_has_defect(metrics):
    return (
        not metrics.get('watertight', False)
        or not metrics.get('consistent_winding', False)
        or not metrics.get('outward_oriented', False)
        or int(metrics.get('self_intersections', 0)) > 0
    )


def _repo_has_error(repo):
    return bool(repo and any(i.get('severity') == 'error' for i in repo.get('issues', ())))


def _pillow_has_support_defect(contacts, repo):
    if not contacts or int(contacts[0].get('contact_vertices', 0)) <= 0:
        return True
    if repo is not None:
        sup_st = (repo.get('support') or {}).get('status')
        if sup_st in _PILLOW_SUPPORT_DEFECT_STATUSES:
            return True
    return False


def _measure_cloth_support_proximity(v_g, support_entries):
    """Measure downward gravitational support clearance onto upward-facing support surfaces in the gravity frame."""
    z_up = np.array([0.0, 0.0, 1.0])
    min_gap = 1e6
    close_cnt = 0
    for pt in v_g:
        hit = _raycast_entries(
            support_entries,
            (float(pt[0]), float(pt[1]), float(pt[2]) + 0.0005),
            (0.0, 0.0, -1.0),
            max_dist=0.065,
            min_normal_dot=0.25,
            align_vec=z_up,
        )
        if hit is None:
            continue
        gap = float(pt[2] - hit['point'][2])
        if gap < -0.0005:
            continue
        gap_pos = max(0.0, gap)
        if gap_pos < min_gap:
            min_gap = gap_pos
        if gap_pos <= 0.0045:
            close_cnt += 1
    return min_gap, close_cnt


_CURTAIN_RAIL_WORDS = frozenset({'rod', 'rail', 'track', 'pole', 'bracket', 'finial'})
_CURTAIN_ARCH_WORDS = frozenset({
    'architecture', 'structure', 'wall', 'walls', 'window', 'windows', 'glazing', 'glass',
    'sash', 'frame', 'jamb', 'sill', 'lintel', 'mullion', 'casing', 'ceiling', 'door', 'doors', 'partition',
})
_CURTAIN_NON_MOUNT_WORDS = frozenset({
    'floor', 'flooring', 'ground', 'rug', 'carpet', 'mat', 'art', 'artwork', 'painting', 'picture',
    'poster', 'canvas', 'print', 'photo', 'mirror', 'furniture', 'sofa', 'couch', 'chair', 'bench',
    'bed', 'headboard', 'mattress', 'table', 'desk', 'cabinet', 'wardrobe', 'shelf', 'lamp', 'light',
    'plant', 'vase', 'person', 'human', 'duvet', 'bedspread', 'quilt', 'throw', 'blanket',
    'tablecloth', 'runner', 'pillow', 'cushion', 'bolster', 'upholstery',
})


def _words(text):
    s = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', str(text or ''))
    return {t for t in re.split(r'[^a-z0-9]+', s.lower()) if t}


_DEDICATED_ROD_WORDS = frozenset({'rod', 'pole', 'track', 'bracket', 'finial'})


def _select_curtain_mount_entries(support_entries, *, explicit_mesh=False):
    """Select eligible curtain-mount collider entries (hardware rails/rods or architectural wall/window)."""
    rails, arch = [], []
    for e in support_entries:
        rw = _words(e.get('role', ''))
        sw = _words(e.get('surface_role', ''))
        mw = _words(e.get('mesh', ''))
        iw = _words(e.get('root_id', ''))
        if (rw | sw) & _CURTAIN_NON_MOUNT_WORDS:
            continue
        if not (rw & (_CURTAIN_ARCH_WORDS | _CURTAIN_RAIL_WORDS)) and (iw & _CURTAIN_NON_MOUNT_WORDS):
            continue
        if (('curtain' in rw or 'curtains' in rw or 'sheer' in rw or 'drape' in rw)
                and not ((rw | sw | mw) & _CURTAIN_RAIL_WORDS)):
            continue
        all_w = sw | mw | rw
        is_rail = (
            bool(all_w & _DEDICATED_ROD_WORDS)
            or ('rail' in all_w and bool(all_w & {'curtain', 'curtains', 'drape', 'drapery', 'hardware'}))
            or (explicit_mesh and bool(mw & {'bar', 'mount', 'ring'}))
        )
        if is_rail:
            rails.append(e)
        elif all_w & _CURTAIN_ARCH_WORDS:
            arch.append(e)
    if rails:
        return rails, False
    if arch:
        return arch, True
    return [], False


def _measure_curtain_mount_proximity(v_g, hdr_cols, support_entries, *, explicit_mesh=False, header_verts=None):
    """Validate curtain header attachment against eligible rail/rod or architectural wall/window geometry."""
    active_entries, is_arch_mount = _select_curtain_mount_entries(support_entries, explicit_mesh=explicit_mesh)
    if not active_entries:
        return 'unattached', None, None, 0, False
    if header_verts is not None:
        hdr_v = header_verts
    else:
        n_skin = len(v_g) // 2
        hc = min(max(int(hdr_cols), 1), max(n_skin, 1))
        hdr_v = np.concatenate((v_g[:hc], v_g[n_skin:n_skin + hc]), axis=0) if n_skin >= hc else v_g
    max_hdr_gap = 0.36 if is_arch_mount else 0.055
    max_body_gap = 0.16

    min_hdr_d = 1e6
    hdr_close = 0
    for pt in hdr_v:
        best_d = 1e6
        for e in active_entries:
            loc_n, _, _, d_n = e['tree'].find_nearest(Vector(pt))
            if loc_n is not None and d_n is not None and float(d_n) < best_d:
                best_d = float(d_n)
        if best_d < min_hdr_d:
            min_hdr_d = best_d
        if best_d <= max_hdr_gap:
            hdr_close += 1

    min_body_d = 1e6
    for pt in v_g:
        for e in active_entries:
            loc_n, _, _, d_n = e['tree'].find_nearest(Vector(pt))
            if loc_n is not None and d_n is not None and float(d_n) < min_body_d:
                min_body_d = float(d_n)

    if is_arch_mount:
        attached = bool(hdr_close > 0 and min_hdr_d <= max_hdr_gap and min_body_d <= max_body_gap)
    else:
        attached = bool(hdr_close > 0 and min_hdr_d <= max_hdr_gap)
    if attached:
        return ('wall_mount' if is_arch_mount else 'rail'), min_hdr_d, min_body_d, hdr_close, True
    return 'unattached', min_hdr_d, min_body_d, 0, False


def _cloth_has_support_defect(kind, contacts):
    if not contacts:
        return True
    c0 = contacts[0]
    if kind == 'curtain':
        return c0.get('role') == 'unattached' or int(c0.get('contact_samples', 0)) <= 0
    gap = c0.get('support_gap_m')
    gap = float(gap) if gap is not None else None
    return (int(c0.get('contact_samples', 0)) <= 0
            or gap is None or not math.isfinite(gap) or gap > _CLOTH_MAX_SUPPORT_GAP_M)


def _fit_failure_reasons(metrics, repo, *, item_id, kind, contacts, bullet=None, verify_bullet=False):
    """Describe failed checks using the measured fit evidence."""
    metrics = metrics or {}
    reasons = [reason for flag, reason in (
        ('watertight', 'not watertight'),
        ('consistent_winding', 'inconsistent_winding'),
        ('outward_oriented', 'not outward_oriented'),
    ) if not metrics.get(flag, False)]
    intersections = int(metrics.get('self_intersections') or 0)
    if intersections > 0:
        reasons.append(f'self_intersections={intersections}')

    repo = repo or {}
    support = repo.get('support') or {}
    repo_reasons = []
    for issue in repo.get('issues') or ():
        if issue.get('severity') != 'error':
            continue
        code = issue.get('code', 'unknown') or 'unknown'
        partners = sorted(set(issue.get('objects') or ()) - {item_id})
        details = []
        if partners:
            partner = partners[0] if len(partners) == 1 else partners
            details.append(f'with={partner!r}')
        if code == 'penetration':
            evidence = issue.get('evidence')
            evidence = evidence if isinstance(evidence, dict) else {}
            depth = evidence.get('sampled_interior_depth_m')
            if depth is not None:
                details.append(f'depth_m={depth}')
        elif code == 'support_gap' and support.get('gap_m') is not None:
            # Placement records the numeric gap on the support result, outside the issue evidence.
            details.append(f"gap_m={support['gap_m']}")
        repo_reasons.append(f"{code}({', '.join(details)})" if details else code)
    reasons.extend(sorted(repo_reasons)[:6])
    if len(repo_reasons) > 6:
        reasons.append(f'{len(repo_reasons) - 6} more repository errors')

    contact = (contacts[0] or {}) if contacts else {}
    if kind in PILLOW_KINDS:
        seat_contacts = int(contact.get('contact_vertices') or 0)
        if seat_contacts <= 0:
            reasons.append(f'seat_contacts={seat_contacts}')
        status = support.get('status')
        if status in _PILLOW_SUPPORT_DEFECT_STATUSES:
            details = []
            target = support.get('target')
            if target is None and isinstance(support.get('declared'), str):
                target = support['declared']
            if target is not None:
                details.append(f'target={target!r}')
            if support.get('gap_m') is not None:
                details.append(f"gap_m={support['gap_m']}")
            reason = f'repo_support_status={status}'
            reasons.append(f"{reason} ({', '.join(details)})" if details else reason)
    else:
        contact_samples = int(contact.get('contact_samples') or 0)
        if kind == 'curtain' and contact.get('role') == 'unattached':
            reasons.append('curtain_unattached')
        if contact_samples <= 0:
            reasons.append(f'contact_samples={contact_samples}')
        if contacts and kind != 'curtain':
            gap = contact.get('support_gap_m')
            gap = float(gap) if gap is not None else None
            if gap is None or not math.isfinite(gap):
                if gap is not None or contact_samples > 0:
                    reasons.append(f'support_gap_m={gap}')
            elif gap > _CLOTH_MAX_SUPPORT_GAP_M:
                reasons.append(f'support_gap_m={gap}>{_CLOTH_MAX_SUPPORT_GAP_M}')

    bullet = bullet or {}
    if verify_bullet and not bullet.get('passed'):
        details = [f'{key}={bullet[key]!r}' for key in (
            'max_displacement_m', 'final_displacement_m', 'rotation_degrees', 'final_speed_m_s', 'reason',
        ) if key in bullet]
        reason = f"bullet_status={bullet.get('status')}"
        reasons.append(f"{reason} ({', '.join(details)})" if details else reason)
    return reasons


def _prepare_pillow_record(ctx, item, entries_g, *, furniture_only_entries_g=None, r_up=None, is_z_up=True):
    kind = item.get('kind', 'throw_pillow')
    if kind not in PILLOW_KINDS:
        raise ValueError(f'Unknown pillow kind {kind!r}; choose from {PILLOW_KINDS}')
    item_id = item['id']
    mode = item.get('mode', 'create')
    frame_name = item.get('frame', 'world')
    size_m = [float(v) for v in item['size_m']]
    if len(size_m) != 3 or any(not math.isfinite(v) or v <= 0.02 for v in size_m):
        raise ValueError('pillow size_m must be [width_m, height_m, thickness_m] > 0.02 m')
    seed = int(item.get('seed', 0))
    sem_class = item.get('semantic_class') or DEFAULT_PILLOW_CLASS[kind]
    if r_up is None:
        _, r_up, is_z_up = _gravity_frame(ctx)

    support_sel = _normalize_selector(item['support'])
    back_sel = _normalize_selector(item.get('back'))
    obs_sels = [_normalize_selector(s) for s in item.get('obstacles', []) if s]

    seat_entries = _select_entries(entries_g, support_sel)
    back_entries = _select_entries(entries_g, back_sel) if back_sel else []
    obs_entries = [e for sel in obs_sels for e in _select_entries(entries_g, sel)]
    primary_ids = {id(e) for e in (*seat_entries, *back_entries)}
    other_entries = obs_entries + [e for e in entries_g if id(e) not in primary_ids and e['role'] != 'person']

    upright_default = (kind in ('throw_pillow', 'lumbar') and bool(back_sel))
    origin_g, x_ax, y_ax, z_ax = _pose_basis_gravity(
        item['pose'], frame_name, ctx, r_up, is_z_up, upright_default=upright_default)
    is_upright = abs(float(z_ax[2])) < 0.80 and kind != 'seat_pad'

    if kind == 'bolster':
        v_local, polys, poly_uvs, trim_slots = _build_bolster_local(size_m, seed=seed)
        uv_coords, seam_weights, panel_sides = None, None, None
    else:
        v_local, polys, poly_uvs, trim_slots, uv_coords, seam_weights, panel_sides = _build_sewn_pillow_local(
            kind, size_m, seed=seed, upright=is_upright)

    default_relax = kind in ('throw_pillow', 'bed_pillow', 'lumbar')
    use_relax = bool(item.get('relax', default_relax))

    v_w, center_w, rot_w, metrics, contacts, z_seat_fn, seat_id_set, all_colliders, relax_info, contact_state = _settle_pillow_world(
        v_local, uv_coords, seam_weights, panel_sides, polys, origin_g, x_ax, y_ax, z_ax, size_m, kind,
        seat_entries, back_entries, other_entries, use_relax=use_relax,
    )
    if not is_z_up:
        contacts = _measure_pillow_contacts(v_w, metrics, center_w, z_seat_fn, contact_state, r_up=r_up)
    tris = _polygons_to_triangles(polys)
    furn_src = furniture_only_entries_g if furniture_only_entries_g is not None else all_colliders
    furn_ids = {id(x) for x in furn_src}
    furn_colliders = [e for e in all_colliders if id(e) in furn_ids]
    seat_top_z = max(float(e['hi'][2]) for e in seat_entries)
    seat_bot_z = min(float(e['lo'][2]) for e in seat_entries)
    support_footprint_entries = [
        e for e in furn_src
        if id(e) in seat_id_set or (
            e['root_id'] == support_sel['root_id']
            and abs(float(e['hi'][2]) - seat_top_z) <= 0.055
            and abs(float(e['lo'][2]) - seat_bot_z) <= 0.085
        )
    ]

    return dict(
        item=item, id=item_id, mode=mode, kind=kind, semantic_class=sem_class,
        support_id=support_sel['root_id'], v_w=v_w, polys=polys, tris=tris,
        poly_uvs=poly_uvs, trim_slots=trim_slots, center_w=center_w, rot_w=rot_w,
        metrics=metrics, contacts=contacts, contact_state=contact_state, relax=relax_info,
        uv_coords=uv_coords, seam_weights=seam_weights, panel_sides=panel_sides,
        z_seat_fn=z_seat_fn, seat_id_set=seat_id_set,
        furniture_colliders=furn_colliders, support_footprint_entries=support_footprint_entries,
        upright=is_upright, r_up=r_up, is_z_up=is_z_up,
    )


def _remove_created_root(root_obj):
    if root_obj is None:
        return
    for ch in list(descendants(root_obj)):
        if ch == root_obj:
            continue
        m_data = ch.data if ch.type == 'MESH' else None
        bpy.data.objects.remove(ch, do_unlink=True)
        if m_data is not None and m_data.users == 0:
            bpy.data.meshes.remove(m_data)
    m_root = root_obj.data if root_obj.type == 'MESH' else None
    bpy.data.objects.remove(root_obj, do_unlink=True)
    if m_root is not None and m_root.users == 0:
        bpy.data.meshes.remove(m_root)


def _record_inline_failure(raw_ctx, label):
    if isinstance(raw_ctx, dict):
        lst = raw_ctx.setdefault('_soft_furnishing_failures', [])
        if label not in lst:
            lst.append(label)
    elif hasattr(raw_ctx, '__dict__') and not isinstance(raw_ctx, bpy.types.ID):
        lst = getattr(raw_ctx, '_soft_furnishing_failures', None)
        if lst is None:
            lst = []
            setattr(raw_ctx, '_soft_furnishing_failures', lst)
        if label not in lst:
            lst.append(label)


def pillow_craft(ctx, item, *, verify_bullet=False):
    """Author or replace one artist-manner pillow/cushion/bolster settled stably onto its support."""
    raw_ctx = ctx
    label = str(item.get('id', 'pillow')) if isinstance(item, dict) else 'pillow'
    try:
        ctx = _context(ctx, item.get('layout_path') if isinstance(item, dict) else None)
        scene = ctx.scene
        mode = item.get('mode', 'create')
        _, r_up, is_z_up = _gravity_frame(ctx)
        entries = _scene_colliders(scene, exclude_roots=(item['id'],) if mode == 'replace' else ())
        entries_g = _rotate_collider_entries(entries, r_up, is_z_up)
        rec = _prepare_pillow_record(
            ctx, item, entries_g, furniture_only_entries_g=entries_g, r_up=r_up, is_z_up=is_z_up)
        v_world, center_world, rot_world, _ = _finalize_record_world_frame(rec)
        root_obj, body, mat4_root = _create_or_replace_mesh_under_root(
            scene, rec['id'], rec['mode'], rec['semantic_class'], rec['support_id'],
            v_world, rec['polys'], rec['poly_uvs'], center_world, rot_world,
            item.get('material'), 'upholstery/cushion', fixed=False,
            trim_material_spec=item.get('trim_material'), trim_slots=rec['trim_slots'],
        )
        metrics_world, v_world_final = _untangle_and_measure_blender_mesh(scene, body, mat_world=mat4_root)
        v_g_final = v_world_final if is_z_up else (v_world_final @ r_up)
        metrics_g_final = dict(metrics_world)
        if not is_z_up:
            metrics_g_final['com_world_m'] = [round(float(c), 5) for c in (np.asarray(metrics_world['com_world_m']) @ r_up)]
        rec['contacts'] = _measure_pillow_contacts(
            v_g_final, metrics_g_final, rec['center_w'], rec['z_seat_fn'], rec['contact_state'], r_up=(None if is_z_up else r_up),
        )
        repo = _focused_repository_check(scene, rec['id'], r_up=r_up, is_z_up=is_z_up)
        bullet = (
            _run_bullet_verification(scene, [rec['id']], r_up=r_up, is_z_up=is_z_up)[rec['id']]
            if verify_bullet else dict(status='not_run')
        ) or {}
        bad = (
            _geometry_has_defect(metrics_world)
            or _repo_has_error(repo)
            or _pillow_has_support_defect(rec['contacts'], repo)
            or (verify_bullet and not bullet.get('passed'))
        )
        status = 'failed' if bad else ('bullet_verified' if verify_bullet else 'geometry_fit')
        if status == 'failed':
            if rec['mode'] == 'create':
                _remove_created_root(root_obj)
            c0 = rec['contacts'][0] if rec['contacts'] else {}
            reasons = _fit_failure_reasons(
                metrics_world, repo, item_id=rec['id'], kind=rec['kind'], contacts=rec['contacts'],
                bullet=bullet, verify_bullet=verify_bullet,
            )
            raise ValueError(
                f"{rec['kind']} {rec['id']!r} failed fit validation "
                f"(seat_contacts={c0.get('contact_vertices', 0)}, bullet={bullet.get('status')}) "
                f"reasons=[{'; '.join(reasons)}]"
            )
        return dict(
            id=rec['id'], kind=rec['kind'], semantic_class=rec['semantic_class'], status=status,
            geometry=metrics_world, contacts=rec['contacts'], repository=repo,
            bullet=bullet, relax=rec['relax'],
        )
    except Exception:
        _record_inline_failure(raw_ctx, label)
        raise


def _smooth_grid_normals(grid):
    du = np.empty_like(grid)
    dv = np.empty_like(grid)
    du[1:-1] = grid[2:] - grid[:-2]
    du[0] = grid[1] - grid[0]
    du[-1] = grid[-1] - grid[-2]
    dv[:, 1:-1] = grid[:, 2:] - grid[:, :-2]
    dv[:, 0] = grid[:, 1] - grid[:, 0]
    dv[:, -1] = grid[:, -1] - grid[:, -2]
    n = np.cross(du, dv)
    lens = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(lens > 1e-10, n / np.maximum(lens, 1e-10), np.array([0.0, 0.0, 1.0]))
    for _ in range(2):
        acc = n.copy() * 2.0
        acc[1:] += n[:-1]
        acc[:-1] += n[1:]
        acc[:, 1:] += n[:, :-1]
        acc[:, :-1] += n[:, 1:]
        al = np.linalg.norm(acc, axis=-1, keepdims=True)
        n = np.where(al > 1e-10, acc / np.maximum(al, 1e-10), n)
    return n


def _solidify_grid_watertight(bot_grid, top_grid, border_rings=1, top_stripe_j=None):
    """Join matching (Nu+1, Nv+1, 3) bottom and top skins into one closed 2-manifold quad mesh."""
    nu = bot_grid.shape[0] - 1
    nv = bot_grid.shape[1] - 1
    verts = []
    top_idx = np.zeros((nu + 1, nv + 1), dtype=int)
    bot_idx = np.zeros((nu + 1, nv + 1), dtype=int)
    for j in range(nv + 1):
        for i in range(nu + 1):
            top_idx[i, j] = len(verts)
            verts.append(tuple(map(float, top_grid[i, j])))
    for j in range(nv + 1):
        for i in range(nu + 1):
            bot_idx[i, j] = len(verts)
            verts.append(tuple(map(float, bot_grid[i, j])))

    quads, quad_uvs, trim_slots = [], [], []
    for j in range(nv):
        for i in range(nu):
            is_border = 1 if (
                i < border_rings or i >= nu - border_rings
                or j < border_rings or j >= nv - border_rings
                or (top_stripe_j is not None and j == top_stripe_j)
            ) else 0
            quads.append((int(top_idx[i, j]), int(top_idx[i + 1, j]),
                          int(top_idx[i + 1, j + 1]), int(top_idx[i, j + 1])))
            quad_uvs.append([
                (0.01 + 0.98 * (ii / nu), 0.01 + 0.90 * (jj / nv))
                for ii, jj in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
            ])
            trim_slots.append(is_border)

    for j in range(nv):
        for i in range(nu):
            is_border = 1 if (i < border_rings or i >= nu - border_rings or j < border_rings or j >= nv - border_rings) else 0
            quads.append((int(bot_idx[i, j]), int(bot_idx[i, j + 1]),
                          int(bot_idx[i + 1, j + 1]), int(bot_idx[i + 1, j])))
            quad_uvs.append([
                (0.01 + 0.98 * (ii / nu), 0.01 + 0.90 * (jj / nv))
                for ii, jj in ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))
            ])
            trim_slots.append(is_border)

    perim = (
        [(i, 0) for i in range(nu)]
        + [(nu, j) for j in range(nv)]
        + [(i, nv) for i in range(nu, 0, -1)]
        + [(0, j) for j in range(nv, 0, -1)]
    )
    np_len = len(perim)
    for p in range(np_len):
        i0, j0 = perim[p]
        i1, j1 = perim[(p + 1) % np_len]
        quads.append((int(top_idx[i0, j0]), int(bot_idx[i0, j0]),
                      int(bot_idx[i1, j1]), int(top_idx[i1, j1])))
        u0, u1 = 0.01 + 0.98 * (p / np_len), 0.01 + 0.98 * ((p + 1) / np_len)
        quad_uvs.append([(u0, 0.93), (u0, 0.99), (u1, 0.99), (u1, 0.93)])
        trim_slots.append(1)

    v_arr = np.asarray(verts, dtype=float)
    tris = _polygons_to_triangles(quads)
    q = v_arr - v_arr.mean(0)
    vol = float(np.einsum('ij,ij->i', q[tris[:, 0]], np.cross(q[tris[:, 1]], q[tris[:, 2]])).sum())
    if vol < 0:
        quads = [(a, d, c, b) for a, b, c, d in quads]
        quad_uvs = [[u0, u3, u2, u1] for u0, u1, u2, u3 in quad_uvs]
    return v_arr, quads, quad_uvs, trim_slots


def _diffuse_grid_shift(delta_grid, passes=3):
    """Smooth a per-vertex 3D displacement field across (u, v) grid indices while guaranteeing >=105% outward clearance at hit cells."""
    sm = delta_grid.copy()
    for _ in range(passes):
        nxt = sm * 0.50
        nxt[1:, :] += 0.125 * sm[:-1, :]
        nxt[:-1, :] += 0.125 * sm[1:, :]
        nxt[0, :] += 0.125 * sm[0, :]
        nxt[-1, :] += 0.125 * sm[-1, :]
        nxt[:, 1:] += 0.125 * sm[:, :-1]
        nxt[:, :-1] += 0.125 * sm[:, 1:]
        nxt[:, 0] += 0.125 * sm[:, 0]
        nxt[:, -1] += 0.125 * sm[:, -1]
        sm = nxt
    raw_n = np.linalg.norm(delta_grid, axis=-1, keepdims=True)
    u_raw = np.where(raw_n > 1e-7, delta_grid / np.maximum(raw_n, 1e-7), 0.0)
    proj = np.sum(sm * u_raw, axis=-1, keepdims=True)
    deficit = np.where(raw_n > 1e-7, np.maximum(0.0, 1.05 * raw_n - proj), 0.0)
    return sm + deficit * u_raw


def _push_coupled_sheet_clear(bot_grid, top_grid, entries, clearance=CLEARANCE_M, primary_support_ids=(), *, diffuse=False):
    """Push (bot_grid, top_grid) together as a smooth coupled shell clear of colliders without folding pleats or lifting off primary supports."""
    from aha3d.blender.placement_check import inside
    lo_g = np.minimum(bot_grid.min((0, 1)), top_grid.min((0, 1))) - 0.05
    hi_g = np.maximum(bot_grid.max((0, 1)), top_grid.max((0, 1))) + 0.05
    sup_id_set = set(primary_support_ids)
    parts = []
    for e in entries:
        if any(k in e['role'] for k in ('rug', 'carpet', 'floor')):
            continue
        if np.any(e['hi'] < lo_g) or np.any(e['lo'] > hi_g):
            continue
        is_sup = id(e) in sup_id_set
        for p in _collider_parts(e):
            if not (np.any(p['hi'] < lo_g) or np.any(p['lo'] > hi_g)):
                parts.append((p, is_sup))
    if not parts:
        return bot_grid, top_grid

    nu_p1, nv_p1, _ = bot_grid.shape
    nw = nv_p1 - 1
    sub_weights = ((0.5, 0.5), (0.25, 0.25), (0.25, 0.75), (0.75, 0.25), (0.75, 0.75))

    def _apply_node_delta(d_grid, i_idx, j_idx, vec):
        if diffuse:
            cur = d_grid[i_idx, j_idx]
            if float(np.dot(vec, vec)) > float(np.dot(cur, cur)):
                d_grid[i_idx, j_idx] = vec
        else:
            bot_grid[i_idx, j_idx] += vec
            top_grid[i_idx, j_idx] += vec
            mid_grid[i_idx, j_idx] += vec

    for _ in range(8 if diffuse else 6):
        delta_grid = np.zeros_like(bot_grid) if diffuse else None
        moved = False
        mid_grid = 0.5 * (bot_grid + top_grid)
        bot_flat = bot_grid.reshape(-1, 3)
        mid_flat = mid_grid.reshape(-1, 3)
        top_flat = top_grid.reshape(-1, 3)

        for part, is_sup in parts:
            # Keep primary-support clearance at 1.4 mm (strictly < 3.0 mm hard_contact_m so runners/duvets never get support_gap!)
            eff_clear = min(float(clearance), 0.0010) if is_sup else float(clearance)
            target_off = 0.0014 if is_sup else (float(clearance) + (0.0012 if diffuse else 0.0025))
            part_c = 0.5 * (part['lo'] + part['hi'])
            probes = (bot_flat, top_flat) if is_sup else (bot_flat, mid_flat, top_flat)
            for probe_flat in probes:
                cand = np.flatnonzero(
                    np.all((probe_flat >= part['lo'] - eff_clear) & (probe_flat <= part['hi'] + eff_clear), axis=1)
                )
                for idx in cand:
                    pt = probe_flat[idx]
                    loc, normal, _, dist = part['tree'].find_nearest(Vector(pt))
                    if loc is None:
                        continue
                    n = np.array([normal.x, normal.y, normal.z], dtype=float)
                    nl = float(np.linalg.norm(n))
                    n = n / nl if nl > 1e-8 else np.array([0.0, 0.0, 1.0])
                    near_pt = np.array([loc.x, loc.y, loc.z], dtype=float)
                    signed_out = float(np.dot(pt - near_pt, n))
                    is_in = part['closed'] and signed_out <= 1e-4 and inside(part, pt)
                    if not part['closed'] and dist < eff_clear and float(np.dot(n, pt - part_c)) < 0:
                        n = -n
                        signed_out = -signed_out
                    if is_in or (dist < eff_clear and signed_out >= (-1e-4 if is_sup else -0.008)):
                        delta = near_pt + target_off * n - pt
                        gi, gj = divmod(int(idx), nv_p1)
                        _apply_node_delta(delta_grid, gi, gj, delta)
                        moved = True

            if is_sup:
                qc = 0.25 * (bot_grid[:-1, :-1] + bot_grid[1:, :-1] + bot_grid[:-1, 1:] + bot_grid[1:, 1:]).reshape(-1, 3)
                qc_cand = np.flatnonzero(
                    np.all((qc >= part['lo'] - eff_clear) & (qc <= part['hi'] + eff_clear), axis=1)
                )
                for q_idx in qc_cand:
                    pt = qc[q_idx]
                    loc, normal, _, dist = part['tree'].find_nearest(Vector(pt))
                    if loc is None:
                        continue
                    n = np.array([normal.x, normal.y, normal.z], dtype=float)
                    nl = float(np.linalg.norm(n))
                    n = n / nl if nl > 1e-8 else np.array([0.0, 0.0, 1.0])
                    near_pt = np.array([loc.x, loc.y, loc.z], dtype=float)
                    signed_out = float(np.dot(pt - near_pt, n))
                    is_in = part['closed'] and signed_out <= 1e-4 and inside(part, pt)
                    if is_in or (dist < eff_clear and signed_out >= -1e-4):
                        delta = near_pt + target_off * n - pt
                        qi, qj = divmod(int(q_idx), nw)
                        for di in (0, 1):
                            for dj in (0, 1):
                                _apply_node_delta(delta_grid, qi + di, qj + dj, delta)
                        moved = True
                continue

            q_lo = np.minimum(
                np.minimum(np.minimum(bot_grid[:-1, :-1], bot_grid[1:, :-1]), np.minimum(bot_grid[:-1, 1:], bot_grid[1:, 1:])),
                np.minimum(np.minimum(top_grid[:-1, :-1], top_grid[1:, :-1]), np.minimum(top_grid[:-1, 1:], top_grid[1:, 1:])),
            )
            q_hi = np.maximum(
                np.maximum(np.maximum(bot_grid[:-1, :-1], bot_grid[1:, :-1]), np.maximum(bot_grid[:-1, 1:], bot_grid[1:, 1:])),
                np.maximum(np.maximum(top_grid[:-1, :-1], top_grid[1:, :-1]), np.maximum(top_grid[:-1, 1:], top_grid[1:, 1:])),
            )
            overlap_q = np.argwhere(np.all((q_hi >= part['lo'] - eff_clear) & (q_lo <= part['hi'] + eff_clear), axis=-1))
            if not len(overlap_q):
                continue

            pv_near_mask = np.all((part['v'] >= lo_g) & (part['v'] <= hi_g), axis=1)
            pv_near = part['v'][pv_near_mask]

            for qi, qj in overlap_q:
                qi, qj = int(qi), int(qj)
                pushed_quad = False
                for skin in (bot_grid, mid_grid, top_grid):
                    p00, p10 = skin[qi, qj], skin[qi + 1, qj]
                    p01, p11 = skin[qi, qj + 1], skin[qi + 1, qj + 1]
                    for wa, wb in sub_weights:
                        pt = (1.0 - wa) * ((1.0 - wb) * p00 + wb * p01) + wa * ((1.0 - wb) * p10 + wb * p11)
                        if np.any(pt < part['lo'] - eff_clear) or np.any(pt > part['hi'] + eff_clear):
                            continue
                        loc, normal, _, dist = part['tree'].find_nearest(Vector(pt))
                        if loc is None:
                            continue
                        n = np.array([normal.x, normal.y, normal.z], dtype=float)
                        nl = float(np.linalg.norm(n))
                        n = n / nl if nl > 1e-8 else np.array([0.0, 0.0, 1.0])
                        near_pt = np.array([loc.x, loc.y, loc.z], dtype=float)
                        signed_out = float(np.dot(pt - near_pt, n))
                        is_in = part['closed'] and signed_out <= 1e-4 and inside(part, pt)
                        if not part['closed'] and dist < eff_clear and float(np.dot(n, pt - part_c)) < 0:
                            n = -n
                            signed_out = -signed_out
                        if is_in or (dist < eff_clear and signed_out >= -0.008):
                            delta = near_pt + target_off * n - pt
                            for di in (0, 1):
                                for dj in (0, 1):
                                    _apply_node_delta(delta_grid, qi + di, qj + dj, delta)
                            moved = True
                            pushed_quad = True
                            break
                    if pushed_quad:
                        break

                if not pushed_quad and len(pv_near):
                    ql = np.minimum(bot_grid[qi:qi + 2, qj:qj + 2].min((0, 1)), top_grid[qi:qi + 2, qj:qj + 2].min((0, 1))) - eff_clear
                    qh = np.maximum(bot_grid[qi:qi + 2, qj:qj + 2].max((0, 1)), top_grid[qi:qi + 2, qj:qj + 2].max((0, 1))) + eff_clear
                    in_box = pv_near[np.all((pv_near >= ql) & (pv_near <= qh), axis=1)]
                    if len(in_box):
                        b_c = bot_grid[qi:qi + 2, qj:qj + 2].mean((0, 1))
                        t_c = top_grid[qi:qi + 2, qj:qj + 2].mean((0, 1))
                        m_c = 0.5 * (b_c + t_c)
                        slab_vec = t_c - b_c
                        thick_loc = float(np.linalg.norm(slab_vec))
                        slab_n = slab_vec / max(thick_loc, 1e-8)
                        half_u = 0.55 * float(np.linalg.norm(bot_grid[qi + 1, qj] - bot_grid[qi, qj])) + eff_clear
                        half_v = 0.55 * float(np.linalg.norm(bot_grid[qi, qj + 1] - bot_grid[qi, qj])) + eff_clear
                        du = bot_grid[qi + 1, qj] - bot_grid[qi, qj]
                        du /= max(float(np.linalg.norm(du)), 1e-8)
                        dv = bot_grid[qi, qj + 1] - bot_grid[qi, qj]
                        dv /= max(float(np.linalg.norm(dv)), 1e-8)
                        rel = in_box - m_c[None, :]
                        in_prism = (
                            (np.abs(rel @ du) <= half_u)
                            & (np.abs(rel @ dv) <= half_v)
                            & (np.abs(rel @ slab_n) <= 0.5 * thick_loc + eff_clear)
                        )
                        if np.any(in_prism):
                            out_dir = slab_n if float(np.dot(slab_n, m_c - part_c)) >= 0 else -slab_n
                            depth = float((in_box[in_prism] @ out_dir).max() - (min(float(b_c @ out_dir), float(t_c @ out_dir)) - eff_clear))
                            if 0.0 < depth < 0.09:
                                delta = (depth + (0.0015 if diffuse else 0.0025)) * out_dir
                                for di in (0, 1):
                                    for dj in (0, 1):
                                        _apply_node_delta(delta_grid, qi + di, qj + dj, delta)
                                moved = True
        if not moved:
            break
        if diffuse:
            step_shift = _diffuse_grid_shift(delta_grid, passes=3)
            bot_grid = bot_grid + step_shift
            top_grid = top_grid + step_shift
    return bot_grid, top_grid


def _floor_z_below(entries, xy_center, z_from):
    floors = [e for e in entries if any(k in e['role'] for k in ('floor', 'rug', 'carpet', 'structure'))] or entries
    hits = []
    for dx in (-0.15, 0.0, 0.15):
        for dy in (-0.15, 0.0, 0.15):
            h = _raycast_entries(floors, (xy_center[0] + dx, xy_center[1] + dy, z_from), (0.0, 0.0, -1.0),
                                 max_dist=5.0, min_normal_dot=0.7, align_vec=np.array([0.0, 0.0, 1.0]))
            if h is not None:
                hits.append(h['point'][2])
    return float(min(hits)) if hits else None


def _build_curtain_world(item, ctx, support_entries, other_entries, *, r_up=None, is_z_up=True):
    frame_name = item.get('frame', 'world')
    cut_w, drop_len = map(float, item['size_m'])
    thick = float(item.get('thickness_m', DEFAULT_CLOTH_THICKNESS['curtain']))
    seed = int(item.get('seed', 0))
    rng = random.Random(seed)
    if r_up is None:
        _, r_up, is_z_up = _gravity_frame(ctx)
    up = np.array([0.0, 0.0, 1.0])

    if item.get('guide_m'):
        pts = [_to_gravity_point(p, frame_name, ctx, r_up, is_z_up) for p in item['guide_m']]
        if len(pts) != 2:
            raise ValueError('curtain guide_m must supply [header_start_m, header_end_m]')
        p0, p1 = pts
        span = float(np.linalg.norm(p1 - p0))
        if span < 0.05:
            raise ValueError('curtain header guide_m endpoints are too close')
        x_ax = (p1 - p0) / span
        header_mid = 0.5 * (p0 + p1)
        y_ax = -up.copy()
        y_ax -= np.dot(y_ax, x_ax) * x_ax
        y_ax /= np.linalg.norm(y_ax)
        z_ax = np.cross(x_ax, y_ax)
        z_ax /= np.linalg.norm(z_ax)
    else:
        header_mid, x_ax, y_ax, z_ax = _pose_basis_gravity(item['pose'], frame_name, ctx, r_up, is_z_up)
        if np.dot(y_ax, up) > -0.25:
            y_ax = -up + np.dot(up, x_ax) * x_ax
            y_ax /= np.linalg.norm(y_ax)
            z_ax = np.cross(x_ax, y_ax)
            z_ax /= np.linalg.norm(z_ax)
        span = float(item.get('header_span_m') or (cut_w / float(item.get('fullness', 1.65))))

    if span <= 0.02 or cut_w < 0.95 * span:
        raise ValueError(f'curtain cut width ({cut_w:.3f} m) must be >= header_span_m ({span:.3f} m)')

    # Finer artist pleat frequency (default ~9.5 cm pitch, min 4.5 pleats even on narrow side panels)
    n_waves = float(item.get('pleats') or max(4.5, round(span / 0.095)))
    omega = 2.0 * math.pi * n_waves
    nu = max(56, int(round(n_waves * 12)))
    nv = 34
    jitter = np.array([rng.uniform(-0.14, 0.14) for _ in range(int(math.ceil(n_waves)) + 3)])
    u_vals = np.linspace(0.0, 1.0, nu + 1)
    s_x = (u_vals - 0.5) * span

    def row_wave(amp, v):
        pinch = (1.0 - 0.72 * v) * 0.22 * np.sin(3.0 * omega * u_vals)
        drift = 0.12 * v * np.sin(math.pi * u_vals)
        w_idx = np.minimum(len(jitter) - 1, (u_vals * n_waves).astype(int))
        mod = 1.0 + jitter[w_idx]
        # Suppress depth oscillation right at v=0 if mounted on a rod so header clips cleanly just in front of or below rod
        header_taper = 0.45 + 0.55 * min(1.0, v / 0.10)
        return amp * header_taper * mod * (np.sin(omega * u_vals + drift) + pinch)

    # Solve exact wave amplitude by bisection so mid-drop polyline arc length matches cut_w (capped at max_depth_m=0.14)
    max_amp = float(item.get('max_depth_m', 0.13)) * 0.5
    lo_a, hi_a = 0.002, max_amp
    for _ in range(18):
        mid_a = 0.5 * (lo_a + hi_a)
        wz = row_wave(mid_a, 0.5)
        arc = float(np.sum(np.hypot(np.diff(s_x), np.diff(wz))))
        if arc < cut_w:
            lo_a = mid_a
        else:
            hi_a = mid_a
    amp_solved = 0.5 * (lo_a + hi_a)

    pool_m = float(item.get('pool_m', 0.0))
    floor_z = _floor_z_below(other_entries, header_mid[:2], header_mid[2] - 0.05)

    mid = np.zeros((nu + 1, nv + 1, 3), dtype=float)
    for j in range(nv + 1):
        v = j / nv
        wz = row_wave(amp_solved, v)
        sag_y = 0.003 * (1.0 - v) * (1.0 - np.cos(omega * u_vals))
        pts_row = (header_mid[None, :]
                   + s_x[:, None] * x_ax[None, :]
                   + (v * drop_len + sag_y)[:, None] * y_ax[None, :]
                   + wz[:, None] * z_ax[None, :])
        if floor_z is not None and pool_m <= 0:
            pts_row[:, 2] = np.maximum(pts_row[:, 2], floor_z + 0.003)
        mid[:, j, :] = pts_row

    normals = _smooth_grid_normals(mid)
    bot_grid = mid - 0.5 * thick * normals
    top_grid = mid + 0.5 * thick * normals
    # Coupled clearance against ALL nearby scene colliders (including rods, sills, trims, window panes across all rows 0..nv!)
    bot_grid, top_grid = _push_coupled_sheet_clear(
        bot_grid, top_grid, (*support_entries, *other_entries), CLEARANCE_M,
        primary_support_ids=[id(e) for e in support_entries], diffuse=True,
    )

    mid_final = 0.5 * (bot_grid[:, nv // 2, :] + top_grid[:, nv // 2, :])
    achieved_arc = float(np.sum(np.linalg.norm(np.diff(mid_final, axis=0), axis=1)))
    v_arr, quads, quad_uvs, trim_slots = _solidify_grid_watertight(bot_grid, top_grid, border_rings=1)
    rot = np.column_stack((x_ax, y_ax, z_ax))
    center = 0.5 * (v_arr.min(0) + v_arr.max(0))
    contact = dict(
        role='rail', root_id=support_entries[0]['root_id'],
        header_span_m=round(span, 4), cut_width_m=round(cut_w, 4),
        achieved_mid_arc_m=round(achieved_arc, 4), pleats=round(n_waves, 2),
        _header_cols=int(nu + 1),
    )
    return v_arr, quads, quad_uvs, trim_slots, center, rot, [contact], True


def _build_top_drape_world(item, ctx, support_entries, other_entries, *, r_up=None, is_z_up=True):
    """Build artist bedspread, duvet, tablecloth or runner preserving free foot/side skirts and clearing nightstands."""
    kind = item['kind']
    frame_name = item.get('frame', 'world')
    cut_w, cut_l = map(float, item['size_m'])
    thick = float(item.get('thickness_m', DEFAULT_CLOTH_THICKNESS[kind]))
    cut_shape = item.get('cut', 'rectangle')
    seed = int(item.get('seed', 0))
    rng = random.Random(seed)
    if r_up is None:
        _, r_up, is_z_up = _gravity_frame(ctx)

    origin, x_ax, y_ax, z_ax = _pose_basis_gravity(item['pose'], frame_name, ctx, r_up, is_z_up, upright_default=False)
    if z_ax[2] < 0:
        y_ax, z_ax = -y_ax, -z_ax
    z_up = np.array([0.0, 0.0, 1.0])
    x_h = np.array([x_ax[0], x_ax[1], 0.0])
    x_h = x_h / np.linalg.norm(x_h) if np.linalg.norm(x_h) > 1e-6 else np.array([1.0, 0.0, 0.0])
    y_h = np.cross(z_up, x_h)

    sup_lo = np.min([e['lo'] for e in support_entries], axis=0)
    sup_hi = np.max([e['hi'] for e in support_entries], axis=0)
    cast_z = float(sup_hi[2]) + 0.25
    top_hits = []
    search_u = 0.55 * max(cut_w, float(np.linalg.norm(sup_hi[:2] - sup_lo[:2])))
    search_v = 0.55 * max(cut_l, float(np.linalg.norm(sup_hi[:2] - sup_lo[:2])))
    for su in np.linspace(-search_u, search_u, 29):
        for sv in np.linspace(-search_v, search_v, 29):
            p_xy = origin[:2] + su * x_h[:2] + sv * y_h[:2]
            hit = _raycast_entries(support_entries, (p_xy[0], p_xy[1], cast_z), (0.0, 0.0, -1.0),
                                   max_dist=cast_z - float(sup_lo[2]) + 0.2,
                                   min_normal_dot=0.60, align_vec=z_up)
            if hit is not None:
                top_hits.append((su, sv, hit['point'][2]))
    if len(top_hits) < 6:
        raise ValueError(f'Insufficient upward-facing support top surface on {support_entries[0]["root_id"]!r}')

    hits_arr = np.asarray(top_hits)
    top_z_p80 = float(np.percentile(hits_arr[:, 2], 80))
    band_top = hits_arr[hits_arr[:, 2] >= top_z_p80 - 0.14]
    z_top_med = float(np.median(band_top[:, 2]))

    top_verts_uv = []
    for e in support_entries:
        up_tris = e['normals'][:, 2] >= 0.55
        if np.any(up_tris):
            tv = e['v'][np.unique(e['f'][up_tris])]
            tv = tv[np.abs(tv[:, 2] - z_top_med) <= 0.12]
            if len(tv):
                rel = tv[:, :2] - origin[:2]
                top_verts_uv.append(np.column_stack((rel @ x_h[:2], rel @ y_h[:2])))
    if top_verts_uv:
        all_uv = np.vstack(top_verts_uv)
        u_min, u_max = float(all_uv[:, 0].min()), float(all_uv[:, 0].max())
        v_min, v_max = float(all_uv[:, 1].min()), float(all_uv[:, 1].max())
    else:
        u_min, u_max = float(band_top[:, 0].min()), float(band_top[:, 0].max())
        v_min, v_max = float(band_top[:, 1].min()), float(band_top[:, 1].max())
    floor_z = _floor_z_below(other_entries, origin[:2], z_top_med - 0.05)

    # Detect headboard ONLY on the actual headboard end across all scene colliders; NEVER clamp the free foot end!
    head_clamp_min, head_clamp_max = -1e6, +1e6
    if kind in ('duvet', 'bedspread'):
        span_u = max(0.2, u_max - u_min)
        head_probe_entries = [
            e for e in (*support_entries, *other_entries)
            if not any(k in str(e.get('role', '')).lower() for k in ('pillow', 'cushion', 'bolster'))
        ]
        for side_sign, edge_v in ((+1.0, v_max), (-1.0, v_min)):
            tall_hits = 0
            for tu in np.linspace(u_min + 0.2 * span_u, u_max - 0.2 * span_u, 7):
                p_start = np.array([origin[0], origin[1], z_top_med + 0.24]) + tu * x_h + (edge_v - 0.10 * side_sign) * y_h
                h_hit = _raycast_entries(head_probe_entries, p_start, side_sign * y_h, max_dist=0.28)
                if h_hit is not None:
                    tall_hits += 1
            if tall_hits >= 4:
                if side_sign > 0:
                    head_clamp_max = v_max - 0.008
                else:
                    head_clamp_min = v_min + 0.008
                break  # Clamp at most one headboard end; the opposite foot end drapes freely!

    is_elliptical_support = False
    if kind in ('tablecloth', 'runner'):
        span_u, span_v = max(u_max - u_min, 1e-4), max(v_max - v_min, 1e-4)
        cu, cv = 0.5 * (u_min + u_max), 0.5 * (v_min + v_max)
        norm_r = np.sqrt(((band_top[:, 0] - cu) / (0.5 * span_u)) ** 2 + ((band_top[:, 1] - cv) / (0.5 * span_v)) ** 2)
        if float(np.percentile(norm_r, 98)) <= 1.08:
            is_elliptical_support = True

    nu, nv = (52, 52) if cut_shape == 'rectangle' else (48, 48)
    r_bend = 0.048 if kind == 'duvet' else 0.030 if kind == 'bedspread' else 0.022
    phase = rng.uniform(0.0, 2.0 * math.pi)

    bot_grid = np.zeros((nu + 1, nv + 1, 3), dtype=float)
    top_grid = np.zeros((nu + 1, nv + 1, 3), dtype=float)
    supported_count = 0
    actual_hit_count = 0

    cu, cv = 0.5 * (u_min + u_max), 0.5 * (v_min + v_max)
    ru, rv = max(0.05, 0.5 * (u_max - u_min)), max(0.05, 0.5 * (v_max - v_min))

    # Shift cut panel range along V when headboard is clamped so full cut length isn't wasted in collapsed rows
    eff_vmin = max(-0.5 * cut_l, head_clamp_min)
    eff_vmax = min(+0.5 * cut_l, head_clamp_max)

    for i in range(nu + 1):
        fu = -1.0 + 2.0 * (i / nu)
        for j in range(nv + 1):
            fv = -1.0 + 2.0 * (j / nv)
            if cut_shape == 'ellipse':
                u_disk = fu * math.sqrt(max(0.0, 1.0 - 0.5 * fv * fv))
                v_disk = fv * math.sqrt(max(0.0, 1.0 - 0.5 * fu * fu))
                u0 = 0.5 * cut_w * u_disk
                v0 = 0.5 * cut_l * v_disk
            else:
                u0 = 0.5 * cut_w * fu
                v0 = eff_vmin + (eff_vmax - eff_vmin) * (j / nv)

            if is_elliptical_support:
                du_e, dv_e = (u0 - cu) / ru, (v0 - cv) / rv
                rho = math.hypot(du_e, dv_e)
                if rho <= 1.0:
                    s_over, u_edge, v_edge, out_uv = 0.0, u0, v0, np.array([0.0, 0.0])
                else:
                    u_edge, v_edge = cu + ru * (du_e / rho), cv + rv * (dv_e / rho)
                    diff = np.array([u0 - u_edge, v0 - v_edge])
                    s_over = float(np.linalg.norm(diff))
                    out_uv = diff / max(s_over, 1e-8)
            else:
                u_edge = min(max(u0, u_min), u_max)
                v_edge = min(max(v0, v_min), v_max)
                diff = np.array([u0 - u_edge, v0 - v_edge])
                s_over = float(np.linalg.norm(diff))
                out_uv = diff / max(s_over, 1e-8) if s_over > 1e-8 else np.array([0.0, 0.0])

            p_top_xy = origin[:2] + u_edge * x_h[:2] + v_edge * y_h[:2]
            hit = _raycast_entries(support_entries, (p_top_xy[0], p_top_xy[1], cast_z), (0.0, 0.0, -1.0),
                                   max_dist=cast_z - float(sup_lo[2]) + 0.2, min_normal_dot=0.50, align_vec=z_up)
            valid_hit = (hit is not None and abs(hit['point'][2] - z_top_med) <= 0.14)
            z_base = hit['point'][2] if valid_hit else z_top_med

            if kind == 'duvet':
                if head_clamp_max < 1e5:
                    cuff_w = 1.0 - float(_smoothstep01(0.38, 0.56, j / nv))
                elif head_clamp_min > -1e5:
                    cuff_w = float(_smoothstep01(0.44, 0.62, j / nv))
                else:
                    cuff_w = 1.0
                sheet_t = min(thick, 0.0042)
            else:
                cuff_w = 1.0
                sheet_t = thick

            if s_over <= 1e-6:
                supported_count += 1
                if valid_hit:
                    actual_hit_count += 1
                u_pos, v_pos = u_edge, v_edge
                z_under = z_base + 0.0013
                out_n = z_up.copy()
                if kind == 'duvet':
                    edge_fade = min(1.0, min(u_edge - u_min, u_max - u_edge, v_edge - v_min, v_max - v_edge) / 0.18)
                    baffle = 0.0035 * math.sin(3.0 * math.pi * fu) * math.sin(3.0 * math.pi * fv)
                    body_t = thick * (0.48 + 0.52 * max(0.0, edge_fade) ** 0.6) + max(0.0, edge_fade) * baffle
                    local_t = sheet_t + cuff_w * max(0.0, body_t - sheet_t)
                else:
                    local_t = thick
            else:
                arc_quarter = 0.5 * math.pi * r_bend
                ang = math.atan2(out_uv[1], out_uv[0])
                if s_over <= arc_quarter:
                    theta = s_over / r_bend
                    horiz_ext = r_bend * math.sin(theta)
                    drop_z = r_bend * (1.0 - math.cos(theta))
                    n_h, n_z = math.sin(theta), math.cos(theta)
                else:
                    horiz_ext = r_bend + 0.038 * (s_over - arc_quarter)
                    drop_z = r_bend + (s_over - arc_quarter)
                    n_h, n_z = 1.0, 0.08

                drop_frac = min(1.0, s_over / max(0.22, r_bend * 3.0))
                cornerness = 4.0 * (out_uv[0] ** 2) * (out_uv[1] ** 2)
                fold_amp = (0.015 + 0.015 * cornerness) * (drop_frac ** 1.12)
                raw_wave = 0.65 * math.sin(9.0 * ang + phase) + 0.35 * math.cos(17.0 * ang - 0.7 * phase)
                fold_wave = fold_amp * (0.55 + 0.45 * raw_wave)
                horiz_ext = max(CLEARANCE_M + 0.0015, horiz_ext + 0.0015 + fold_wave)

                u_pos = u_edge + horiz_ext * out_uv[0]
                v_pos = v_edge + horiz_ext * out_uv[1]
                z_under = z_base + 0.0013 - drop_z
                if floor_z is not None and z_under < floor_z + 0.003:
                    z_under = floor_z + 0.003

                out_3d = out_uv[0] * x_h + out_uv[1] * y_h
                out_n = n_h * out_3d + n_z * z_up
                out_n /= max(np.linalg.norm(out_n), 1e-8)
                if kind == 'duvet':
                    over_t = thick * (0.38 + 0.62 * max(0.0, 1.0 - drop_frac))
                    local_t = sheet_t + cuff_w * max(0.0, over_t - sheet_t)
                else:
                    local_t = thick

            p_under = np.array([origin[0], origin[1], z_under]) + u_pos * x_h + v_pos * y_h
            p_under[2] = z_under
            bot_grid[i, j] = p_under
            top_grid[i, j] = p_under + local_t * out_n

    if supported_count == 0 or actual_hit_count == 0:
        raise ValueError(f'{kind} cut footprint does not hit any upward surface of declared support {support_entries[0]["root_id"]!r}')

    smooth_n = _smooth_grid_normals(0.5 * (bot_grid + top_grid))
    spans_t = np.linalg.norm(top_grid - bot_grid, axis=-1, keepdims=True)
    flip = np.sum(smooth_n * (top_grid - bot_grid), axis=-1, keepdims=True) < 0
    smooth_n = np.where(flip, -smooth_n, smooth_n)
    top_grid = bot_grid + np.maximum(spans_t, min(thick, 0.0018)) * smooth_n

    # Coupled shell clearance against bed-frame, table aprons, AND adjacent nightstands (excluding pillows not yet placed)
    non_pillow_others = [e for e in other_entries if not any(k in e['role'] for k in ('pillow', 'cushion', 'bolster'))]
    bot_grid, top_grid = _push_coupled_sheet_clear(
        bot_grid, top_grid, (*support_entries, *non_pillow_others), CLEARANCE_M + 0.0005,
        primary_support_ids=[id(e) for e in support_entries],
    )

    border_rings = 1
    top_stripe_j = None
    if kind == 'duvet' and item.get('turnback_stripe', True):
        if head_clamp_max < 1e5:
            top_stripe_j = int(round(0.73 * nv))
        elif head_clamp_min > -1e5:
            top_stripe_j = int(round(0.27 * nv))
    v_arr, quads, quad_uvs, trim_slots = _solidify_grid_watertight(
        bot_grid, top_grid, border_rings=border_rings, top_stripe_j=top_stripe_j)
    rot = np.column_stack((x_h, y_h, z_up))
    center = 0.5 * (v_arr.min(0) + v_arr.max(0))
    top_area = float((u_max - u_min) * (v_max - v_min) * (math.pi / 4.0 if is_elliptical_support else 1.0))
    contact = dict(
        role='top', root_id=support_entries[0]['root_id'],
        supported_grid_fraction=round(actual_hit_count / ((nu + 1) * (nv + 1)), 4),
        support_top_area_m2=round(top_area, 4),
        support_top_z_m=round(z_top_med, 4),
        headboard_clamped=bool(head_clamp_min > -1e5 or head_clamp_max < 1e5),
    )
    return v_arr, quads, quad_uvs, trim_slots, center, rot, [contact], False


def _resample_polyline_arclength(points, n_samples, target_length=None):
    """Smooth Catmull-Rom spline resampled to uniform arc length, optionally trimmed/extended to target_length."""
    pts = np.asarray(points, dtype=float)
    dense_n = max(240, n_samples * 6)
    if len(pts) == 2:
        t = np.linspace(0.0, 1.0, dense_n)[:, None]
        dense = (1.0 - t) * pts[0] + t * pts[1]
    else:
        padded = np.vstack([2.0 * pts[0] - pts[1], pts, 2.0 * pts[-1] - pts[-2]])
        segs = len(pts) - 1
        rows = []
        for k in range(dense_n):
            s = min(segs - 1e-9, (k / (dense_n - 1)) * segs)
            idx = int(math.floor(s))
            t = s - idx
            p0, p1, p2, p3 = padded[idx], padded[idx + 1], padded[idx + 2], padded[idx + 3]
            rows.append(0.5 * ((2.0 * p1) + (-p0 + p2) * t
                               + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * (t * t)
                               + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * (t * t * t)))
        dense = np.asarray(rows, dtype=float)

    seg_lens = np.linalg.norm(np.diff(dense, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(seg_lens)]
    total = float(cum[-1])
    if total < 1e-6:
        raise ValueError('throw guide_m has zero arc length')

    if target_length is not None and target_length > 0.05:
        if target_length < total:
            trim = 0.5 * (total - target_length)
            s_targets = np.linspace(trim, total - trim, n_samples)
        else:
            ext = 0.5 * (target_length - total)
            t0 = (dense[1] - dense[0]) / max(float(np.linalg.norm(dense[1] - dense[0])), 1e-8)
            t1 = (dense[-1] - dense[-2]) / max(float(np.linalg.norm(dense[-1] - dense[-2])), 1e-8)
            dense = np.vstack([dense[0] - ext * t0, dense, dense[-1] + ext * t1])
            seg_lens = np.linalg.norm(np.diff(dense, axis=0), axis=1)
            cum = np.r_[0.0, np.cumsum(seg_lens)]
            s_targets = np.linspace(0.0, float(cum[-1]), n_samples)
    else:
        s_targets = np.linspace(0.0, total, n_samples)

    out = np.column_stack([np.interp(s_targets, cum, dense[:, axis]) for axis in range(3)])
    return out


def _build_throw_world(item, ctx, support_entries, other_entries, *, r_up=None, is_z_up=True):
    """Build an artist sofa/bed throw or chair-back wrap with continuous non-pinching normals."""
    frame_name = item.get('frame', 'world')
    width_m, length_m = map(float, item['size_m'])
    thick = float(item.get('thickness_m', DEFAULT_CLOTH_THICKNESS['throw']))
    seed = int(item.get('seed', 0))
    rng = random.Random(seed)
    if r_up is None:
        _, r_up, is_z_up = _gravity_frame(ctx)
    z_up = np.array([0.0, 0.0, 1.0])

    pose = item['pose']
    explicit_width_axis = ('x_axis' in pose or 'yaw_deg' in pose)
    origin, x_ax, y_ax, _ = _pose_basis_gravity(pose, frame_name, ctx, r_up, is_z_up, upright_default=False)
    x_h = np.array([x_ax[0], x_ax[1], 0.0])
    x_h = x_h / np.linalg.norm(x_h) if np.linalg.norm(x_h) > 1e-6 else np.array([1.0, 0.0, 0.0])

    if item.get('guide_m'):
        guide_pts = [_to_gravity_point(p, frame_name, ctx, r_up, is_z_up) for p in item['guide_m']]
        if len(guide_pts) < 2:
            raise ValueError('throw guide_m requires at least 2 points')
        if not explicit_width_axis:
            segs_h = [np.array([b[0] - a[0], b[1] - a[1], 0.0]) for a, b in zip(guide_pts[:-1], guide_pts[1:])]
            best_seg = max(segs_h, key=lambda v: float(np.linalg.norm(v)))
            if np.linalg.norm(best_seg) > 1e-4:
                best_seg /= np.linalg.norm(best_seg)
                x_cand = np.cross(best_seg, z_up)
                if np.linalg.norm(x_cand) > 1e-4:
                    x_h = x_cand / np.linalg.norm(x_cand)
    else:
        dir_h = np.array([y_ax[0], y_ax[1], 0.0])
        dir_h = dir_h / np.linalg.norm(dir_h) if np.linalg.norm(dir_h) > 1e-6 else np.array([0.0, -1.0, 0.0])
        sup_hi_z = max(e['hi'][2] for e in support_entries) + 0.25
        sup_lo_z = min(e['lo'][2] for e in support_entries)
        s_vals = np.linspace(-0.48 * length_m, 0.48 * length_m, 9)
        hit_z = []
        for s_d in s_vals:
            p_xy = origin[:2] + s_d * dir_h[:2]
            h_hit = _raycast_entries(support_entries, (p_xy[0], p_xy[1], sup_hi_z), (0.0, 0.0, -1.0),
                                     max_dist=sup_hi_z - sup_lo_z + 0.3, min_normal_dot=0.25, align_vec=z_up)
            hit_z.append(float(h_hit['point'][2]) if h_hit is not None else None)
        valid_idx = [k for k, zv in enumerate(hit_z) if zv is not None]
        if not valid_idx:
            raise ValueError(f'Throw pose does not intersect declared support {support_entries[0]["root_id"]!r}')
        first_k, last_k = valid_idx[0], valid_idx[-1]
        guide_pts = []
        for k, s_d in enumerate(s_vals):
            p_xy = origin[:2] + s_d * dir_h[:2]
            if hit_z[k] is not None:
                z_val = hit_z[k] + 0.0014
            elif k < first_k:
                drop_d = abs(float(s_vals[first_k] - s_d))
                z_val = max(sup_lo_z + 0.02, hit_z[first_k] - 0.85 * drop_d)
            elif k > last_k:
                drop_d = abs(float(s_d - s_vals[last_k]))
                z_val = max(sup_lo_z + 0.02, hit_z[last_k] - 0.85 * drop_d)
            else:
                # Bridge interior gap linearly between nearest valid support hits
                prev_k = max(vk for vk in valid_idx if vk < k)
                next_k = min(vk for vk in valid_idx if vk > k)
                t_b = (k - prev_k) / max(next_k - prev_k, 1)
                z_val = (1.0 - t_b) * hit_z[prev_k] + t_b * hit_z[next_k] + 0.0014
            guide_pts.append(np.array([p_xy[0], p_xy[1], z_val]))

    nu, nv = 28, 56
    spine = _resample_polyline_arclength(guide_pts, nv + 1, target_length=length_m)
    near_dists = []
    for pt in spine[::2]:
        for e in support_entries:
            loc_n, _, _, d_n = e['tree'].find_nearest(Vector(pt))
            if loc_n is not None and d_n is not None:
                near_dists.append(float(d_n))
    min_sup_dist = min(near_dists) if near_dists else 1e6
    if min_sup_dist > max(0.12, 0.45 * width_m):
        raise ValueError(f'Throw guide is {min_sup_dist:.3f} m away from declared support {support_entries[0]["root_id"]!r}')
    floor_z = _floor_z_below(other_entries, spine.mean(0)[:2], float(spine[:, 2].min()) + 0.25)
    phase = rng.uniform(0.0, 2.0 * math.pi)

    # Compute continuous parallel-transported outward normals WITHOUT flipping sign on 180-deg chair-back wraps!
    tangents = np.zeros_like(spine)
    tangents[1:-1] = spine[2:] - spine[:-2]
    tangents[0] = spine[1] - spine[0]
    tangents[-1] = spine[-1] - spine[-2]
    t_lens = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = tangents / np.maximum(t_lens, 1e-8)

    raw_normals = np.cross(x_h[None, :], tangents)
    rn_lens = np.linalg.norm(raw_normals, axis=1, keepdims=True)
    raw_normals = np.where(rn_lens > 1e-6, raw_normals / np.maximum(rn_lens, 1e-6), z_up[None, :])
    # Choose ONE global orientation sign so at the crest (highest Z station) the normal points upward (+Z)
    crest_j = int(np.argmax(spine[:, 2]))
    if raw_normals[crest_j, 2] < 0:
        raw_normals = -raw_normals

    bot_grid = np.zeros((nu + 1, nv + 1, 3), dtype=float)
    top_grid = np.zeros((nu + 1, nv + 1, 3), dtype=float)

    for j in range(nv + 1):
        v_frac = j / nv
        n_sheet = raw_normals[j]
        steep = 1.0 - abs(float(n_sheet[2]))
        end_flare = 0.25 + 0.75 * (abs(2.0 * v_frac - 1.0) ** 1.6)
        fold_amp = min(0.008, 1.4 * thick) * (0.25 + 0.75 * steep) * end_flare

        for i in range(nu + 1):
            u_frac = -0.5 + (i / nu)
            gather = 1.0 - 0.05 * steep * end_flare
            p = spine[j] + (u_frac * width_m * gather) * x_h
            # Outward-only soft ripple (0..fold_amp) so folds never curl inward into chair backs!
            raw_w = 0.7 * math.sin(3.0 * math.pi * (i / nu) + phase + 0.9 * v_frac) + 0.3 * math.cos(6.0 * math.pi * (i / nu) - 0.6 * phase)
            wave = fold_amp * (0.5 + 0.5 * raw_w)
            p_under = p + (0.0013 + wave) * n_sheet
            if floor_z is not None and p_under[2] < floor_z + 0.003:
                p_under[2] = floor_z + 0.003
            bot_grid[i, j] = p_under
            top_grid[i, j] = p_under + thick * n_sheet

    # Coupled rigid-thickness clearance against support & neighbors preserves exact thickness everywhere (zero pinching!)
    bot_grid, top_grid = _push_coupled_sheet_clear(
        bot_grid, top_grid, (*support_entries, *other_entries), CLEARANCE_M,
        primary_support_ids=[id(e) for e in support_entries], diffuse=True,
    )

    achieved_len = float(np.sum(np.linalg.norm(np.diff(0.5 * (bot_grid[nu // 2] + top_grid[nu // 2]), axis=0), axis=1)))
    min_thick = float(np.linalg.norm(top_grid - bot_grid, axis=-1).min())
    v_arr, quads, quad_uvs, trim_slots = _solidify_grid_watertight(bot_grid, top_grid, border_rings=1)
    y_h = np.cross(z_up, x_h)
    rot = np.column_stack((x_h, y_h, z_up))
    center = 0.5 * (v_arr.min(0) + v_arr.max(0))
    contact = dict(
        role='guide', root_id=support_entries[0]['root_id'],
        guide_points=len(guide_pts), requested_length_m=round(length_m, 4),
        achieved_length_m=round(achieved_len, 4), min_thickness_m=round(min_thick, 5),
    )
    return v_arr, quads, quad_uvs, trim_slots, center, rot, [contact], False


def cloth_drape(ctx, item, *, _skip_repo_check=False):
    """Author or replace one artist-manner closed-manifold fabric (curtain, duvet, bedspread, throw, tablecloth, runner)."""
    raw_ctx = ctx
    label = str(item.get('id', 'cloth')) if isinstance(item, dict) else 'cloth'
    try:
        ctx = _context(ctx, item.get('layout_path') if isinstance(item, dict) else None)
        scene = ctx.scene
        kind = item['kind']
        if kind not in CLOTH_KINDS:
            raise ValueError(f'Unknown cloth kind {kind!r}; choose from {CLOTH_KINDS}')
        item_id = item['id']
        mode = item.get('mode', 'create')
        size_m = [float(v) for v in item['size_m']]
        if len(size_m) != 2 or any(not math.isfinite(v) or v <= 0.05 for v in size_m):
            raise ValueError('cloth size_m must be [cut_width_m, cut_length_m] > 0.05 m')
        sem_class = item.get('semantic_class') or kind

        _, r_up, is_z_up = _gravity_frame(ctx)
        support_sel = _normalize_selector(item['support'])
        obs_sels = [_normalize_selector(s) for s in item.get('obstacles', []) if s]
        entries = _scene_colliders(scene, exclude_roots=(item_id,) if mode == 'replace' else ())
        entries_g = _rotate_collider_entries(entries, r_up, is_z_up)
        support_entries = _select_entries(entries_g, support_sel)
        obs_entries = [e for sel in obs_sels for e in _select_entries(entries_g, sel)]
        sup_ids = {id(e) for e in support_entries}
        other_entries = obs_entries + [e for e in entries_g if id(e) not in sup_ids and e['role'] != 'person']

        if kind == 'curtain':
            v_g, quads, quad_uvs, trim_slots, center_g, rot_g, contacts, fixed = _build_curtain_world(
                item, ctx, support_entries, other_entries, r_up=r_up, is_z_up=is_z_up)
            surface_role = 'textile/curtain'
        elif kind == 'throw':
            v_g, quads, quad_uvs, trim_slots, center_g, rot_g, contacts, fixed = _build_throw_world(
                item, ctx, support_entries, other_entries, r_up=r_up, is_z_up=is_z_up)
            surface_role = 'textile/throw'
        else:
            v_g, quads, quad_uvs, trim_slots, center_g, rot_g, contacts, fixed = _build_top_drape_world(
                item, ctx, support_entries, other_entries, r_up=r_up, is_z_up=is_z_up)
            surface_role = f'textile/{kind}'

        tris = _polygons_to_triangles(quads)
        v_g = _untangle_self_intersections(v_g, quads, tris, max_passes=28)
        v_w = v_g if is_z_up else (v_g @ r_up.T)
        center_w = 0.5 * (v_w.min(0) + v_w.max(0))
        rot_w = rot_g if is_z_up else (r_up @ rot_g)
        root_obj, body, mat4_root = _create_or_replace_mesh_under_root(
            scene, item_id, mode, sem_class, support_sel['root_id'],
            v_w, quads, quad_uvs, center_w, rot_w,
            item.get('material'), surface_role, fixed=fixed,
            trim_material_spec=item.get('trim_material'), trim_slots=trim_slots,
        )
        metrics, v_w_final = _untangle_and_measure_blender_mesh(scene, body, mat_world=mat4_root)
        if contacts:
            v_g_final = v_w_final if is_z_up else (v_w_final @ r_up)
            if kind == 'curtain':
                hdr_cols = int(contacts[0].pop('_header_cols', 57))
                c_role, min_hdr_m, min_body_m, hdr_cnt, is_att = _measure_curtain_mount_proximity(
                    v_g_final, hdr_cols, support_entries, explicit_mesh=bool(support_sel.get('mesh')))
                contacts[0]['role'] = c_role
                contacts[0]['support_gap_m'] = round(float(min_hdr_m), 5) if min_hdr_m is not None else None
                contacts[0]['body_gap_m'] = round(float(min_body_m), 5) if min_body_m is not None else None
                contacts[0]['contact_samples'] = int(hdr_cnt)
                root_obj['placement_fixed'] = bool(is_att)
            else:
                min_gap_m, close_cnt = _measure_cloth_support_proximity(v_g_final, support_entries)
                contacts[0]['support_gap_m'] = round(float(min_gap_m), 5) if min_gap_m is not None else None
                contacts[0]['contact_samples'] = int(close_cnt)
        repo = None
        bad = _geometry_has_defect(metrics) or _cloth_has_support_defect(kind, contacts)
        if not _skip_repo_check:
            repo = _focused_repository_check(scene, item_id, r_up=r_up, is_z_up=is_z_up)
            if _repo_has_error(repo):
                bad = True
            if bad:
                if mode == 'create':
                    _remove_created_root(root_obj)
                c0 = contacts[0] if contacts else {}
                reasons = _fit_failure_reasons(metrics, repo, item_id=item_id, kind=kind, contacts=contacts)
                raise ValueError(
                    f"{kind} {item_id!r} failed fit validation "
                    f"(support_gap_m={c0.get('support_gap_m')}, contact_samples={c0.get('contact_samples')}) "
                    f"reasons=[{'; '.join(reasons)}]"
                )
        return dict(
            id=item_id, kind=kind, semantic_class=sem_class,
            status=('failed' if bad else 'geometry_fit'),
            geometry=metrics, contacts=contacts, repository=repo,
        )
    except Exception:
        if not _skip_repo_check:
            _record_inline_failure(raw_ctx, label)
        raise


def _resolve_spec_source_path(spec):
    if spec.get('candidate') and spec.get('blend'):
        raise ValueError('Supply at most one of candidate or blend (or pass --scene to Blender)')
    if spec.get('candidate'):
        from aha3d.io import read
        return Path(read(spec['candidate'])['scene']).resolve()
    if spec.get('blend'):
        return Path(spec['blend']).resolve()
    if not bpy.data.filepath:
        raise ValueError('Open a saved .blend via --scene or supply blend/candidate in spec')
    return Path(bpy.data.filepath).resolve()


def _validate_batch_output_dir(spec, out):
    source_path = _resolve_spec_source_path(spec)
    out_dir = Path(out).resolve()
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f'Output path {out_dir} must be a directory')
    if out_dir == source_path.parent or (out_dir.exists() and source_path.parent.exists() and os.path.samefile(out_dir, source_path.parent)):
        raise ValueError(f'Output directory {out_dir} must be distinct from input scene parent {source_path.parent}')
    if spec.get('candidate'):
        cand_dir = Path(spec['candidate']).resolve().parent
        if out_dir == cand_dir or (out_dir.exists() and cand_dir.exists() and os.path.samefile(out_dir, cand_dir)):
            raise ValueError(f'Output directory {out_dir} must be distinct from candidate directory {cand_dir}')
    for fname in ('room.blend', 'diagnostic_room.blend'):
        target = out_dir / fname
        if target.exists() or target.is_symlink():
            raise ValueError(f'Output scene {target} already exists; choose a fresh output directory')
    return out_dir


def _open_spec_scene(spec):
    scene_path = _resolve_spec_source_path(spec)
    if spec.get('candidate') or spec.get('blend'):
        bpy.ops.wm.open_mainfile(filepath=str(scene_path), load_ui=False)
    return scene_path


def _normalize_pillow_batch(ctx, items, base_entries_g, *, r_up=None, is_z_up=True):
    """Scene-agnostic batch preprocessor: topologically orders multi-hop `back` dependency chains so
    every rear pillow settles before any pillow referencing it."""
    if r_up is None:
        _, r_up, is_z_up = _gravity_frame(ctx)
    work = []
    for idx, raw in enumerate(items):
        it = dict(raw)
        it['size_m'] = [float(v) for v in raw['size_m']]
        it['pose'] = dict(raw['pose'])
        kind = it.get('kind', 'throw_pillow')
        w, h, _ = it['size_m']
        frame_name = it.get('frame', 'world')
        back_sel = _normalize_selector(it.get('back'))
        upright_def = (kind in ('throw_pillow', 'lumbar') and bool(back_sel))
        origin, _, y_ax, z_ax = _pose_basis_gravity(
            it['pose'], frame_name, ctx, r_up, is_z_up, upright_default=upright_def)
        fwd_h = np.array([z_ax[0], z_ax[1], 0.0])
        if np.linalg.norm(fwd_h) < 0.2:
            fwd_h = np.array([-y_ax[0], -y_ax[1], 0.0])
        fwd_h = fwd_h / np.linalg.norm(fwd_h) if np.linalg.norm(fwd_h) > 1e-6 else np.array([0.0, -1.0, 0.0])
        if back_sel and any(e['root_id'] == back_sel['root_id'] for e in base_entries_g):
            b_ents = [e for e in base_entries_g if e['root_id'] == back_sel['root_id']
                      and (back_sel.get('mesh') is None or e['mesh'] == back_sel.get('mesh'))]
            if b_ents:
                b_c = np.mean([0.5 * (e['lo'] + e['hi']) for e in b_ents], axis=0)
                to_pil = np.array([origin[0] - b_c[0], origin[1] - b_c[1], 0.0])
                if np.linalg.norm(to_pil) > 0.02 and float(np.dot(fwd_h, to_pil)) < 0:
                    fwd_h = -fwd_h
        work.append(dict(
            orig_idx=idx, item=it, id=it['id'],
            back_rid=(back_sel['root_id'] if back_sel else None),
            origin=origin.copy(), fwd_h=fwd_h, area=w * h,
        ))

    by_id = {w['id']: w for w in work}
    if len(by_id) != len(work):
        raise ValueError('Duplicate pillow id in batch spec.items')
    memo_depth = {}
    visiting = set()

    def _dep_depth(pid):
        if pid in memo_depth:
            return memo_depth[pid]
        if pid in visiting:
            raise ValueError(f'Cyclic pillow back dependency involving {pid!r}')
        visiting.add(pid)
        parent = by_id[pid]['back_rid']
        d_val = (1 + _dep_depth(parent)) if (parent in by_id) else 0
        visiting.remove(pid)
        memo_depth[pid] = d_val
        return d_val

    for pid in by_id:
        _dep_depth(pid)

    def sort_key(wrec):
        depth_proj = float(np.dot(wrec['origin'], wrec['fwd_h']))
        return (memo_depth[wrec['id']], round(depth_proj, 3), -round(wrec['area'], 3), wrec['orig_idx'])

    return [w['item'] for w in sorted(work, key=sort_key)]


def run_pillows(spec, out):
    """CLI / reconstruction_scripts entrypoint for pillow_craft with general batch shingling & separation."""
    items = spec.get('items')
    if not isinstance(items, list) or not items:
        raise ValueError('spec.items must be a nonempty list of pillow specs')
    out_dir = _validate_batch_output_dir(spec, out)
    source_path = _open_spec_scene(spec)
    scene = bpy.context.scene
    if spec.get('frame') is not None:
        scene.frame_set(int(spec['frame']))
    ctx = _context(None, spec.get('layout_path'))
    verify_bullet = bool(spec.get('verify_bullet', False))
    _, r_up, is_z_up = _gravity_frame(ctx)

    replace_ids = {it['id'] for it in items if it.get('mode', 'create') == 'replace'}
    base_entries = _scene_colliders(scene, exclude_roots=replace_ids)
    base_entries_g = _rotate_collider_entries(base_entries, r_up, is_z_up)
    norm_items = _normalize_pillow_batch(ctx, items, base_entries_g, r_up=r_up, is_z_up=is_z_up)
    order_index = {it['id']: idx for idx, it in enumerate(items)}

    records = []
    settled_by_id = {}
    for item in norm_items:
        back_sel = _normalize_selector(item.get('back'))
        explicit_back_rid = back_sel['root_id'] if back_sel else None
        item_entries_g = list(base_entries_g)
        if explicit_back_rid and explicit_back_rid in settled_by_id:
            item_entries_g.append(settled_by_id[explicit_back_rid])
        rec = _prepare_pillow_record(
            ctx, item, item_entries_g, furniture_only_entries_g=base_entries_g, r_up=r_up, is_z_up=is_z_up)
        records.append(rec)
        live_entry = _make_collider_entry(rec['id'], f"{rec['id']}_body", rec['semantic_class'].lower(), rec['v_w'], rec['tris'])
        if live_entry is not None:
            settled_by_id[rec['id']] = live_entry

    _separate_pillow_batch(records)
    records.sort(key=lambda r: order_index.get(r['id'], 0))

    world_metrics_by_id = {}
    final_vg_by_id = {}
    for rec in records:
        v_world, center_world, rot_world, _ = _finalize_record_world_frame(rec)
        _, body, mat4_root = _create_or_replace_mesh_under_root(
            scene, rec['id'], rec['mode'], rec['semantic_class'], rec['support_id'],
            v_world, rec['polys'], rec['poly_uvs'], center_world, rot_world,
            rec['item'].get('material'), 'upholstery/cushion', fixed=False,
            trim_material_spec=rec['item'].get('trim_material'), trim_slots=rec['trim_slots'],
        )
        m_actual, vw_actual = _untangle_and_measure_blender_mesh(scene, body, mat_world=mat4_root)
        world_metrics_by_id[rec['id']] = m_actual
        final_vg_by_id[rec['id']] = vw_actual if is_z_up else (vw_actual @ r_up)

    saved_entries_g = {
        rec['id']: _make_collider_entry(rec['id'], f"{rec['id']}_body", rec['semantic_class'].lower(), final_vg_by_id[rec['id']], rec['tris'])
        for rec in records
    }
    for rec in records:
        cstate = dict(rec['contact_state'])
        brid = cstate.get('back_root_id')
        if brid in saved_entries_g and saved_entries_g[brid] is not None:
            cstate['back_targets'] = [saved_entries_g[brid]] + [
                e for e in (cstate.get('back_targets') or ()) if e['root_id'] != brid
            ]
        m_g = dict(world_metrics_by_id[rec['id']])
        if not is_z_up:
            m_g['com_world_m'] = [round(float(c), 5) for c in (np.asarray(m_g['com_world_m']) @ r_up)]
        rec['contacts'] = _measure_pillow_contacts(
            final_vg_by_id[rec['id']], m_g, rec['center_w'], rec['z_seat_fn'], cstate, r_up=(None if is_z_up else r_up),
        )

    target_ids = [rec['id'] for rec in records]
    repos = _focused_repository_check(scene, target_ids, r_up=r_up, is_z_up=is_z_up)
    bullets = (
        _run_bullet_verification(scene, target_ids, r_up=r_up, is_z_up=is_z_up)
        if verify_bullet else {tid: dict(status='not_run') for tid in target_ids}
    )

    status = 'ok'
    results = []
    for rec in records:
        tid = rec['id']
        m_world = world_metrics_by_id[tid]
        repo_item = repos[tid]
        b_item = bullets[tid]
        bad = (
            _geometry_has_defect(m_world)
            or _repo_has_error(repo_item)
            or _pillow_has_support_defect(rec['contacts'], repo_item)
            or (verify_bullet and not b_item.get('passed'))
        )
        item_status = 'failed' if bad else ('bullet_verified' if verify_bullet else 'geometry_fit')
        if bad:
            status = 'failed'
        results.append(dict(
            id=tid, kind=rec['kind'], semantic_class=rec['semantic_class'],
            status=item_status, geometry=m_world, contacts=rec['contacts'],
            repository=repo_item, bullet=b_item, relax=rec['relax'],
        ))

    out_dir.mkdir(parents=True, exist_ok=True)
    if status == 'ok':
        out_blend = out_dir / 'room.blend'
        bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), copy=False, relative_remap=True)
        saved, diag_saved = str(out_blend), None
    else:
        diag_blend = out_dir / 'diagnostic_room.blend'
        bpy.ops.wm.save_as_mainfile(filepath=str(diag_blend), copy=False, relative_remap=True)
        saved, diag_saved = None, str(diag_blend)

    return dict(
        status=status, source_scene=str(source_path), scene=saved, diagnostic_scene=diag_saved,
        frame=scene.frame_current, meters_per_scene_unit=_scale(scene),
        items=results,
    )


def run_cloths(spec, out):
    """CLI / reconstruction_scripts entrypoint for cloth_drape."""
    items = spec.get('items')
    if not isinstance(items, list) or not items:
        raise ValueError('spec.items must be a nonempty list of cloth specs')
    out_dir = _validate_batch_output_dir(spec, out)
    source_path = _open_spec_scene(spec)
    scene = bpy.context.scene
    if spec.get('frame') is not None:
        scene.frame_set(int(spec['frame']))
    ctx = _context(None, spec.get('layout_path'))
    _, r_up, is_z_up = _gravity_frame(ctx)
    results = [cloth_drape(ctx, item, _skip_repo_check=True) for item in items]
    target_c_ids = list(dict.fromkeys(r['id'] for r in results))
    repos = _focused_repository_check(scene, target_c_ids, r_up=r_up, is_z_up=is_z_up)

    status = 'ok'
    for r in results:
        cid = r['id']
        r['repository'] = repos[cid]
        if (
            _geometry_has_defect(r['geometry'])
            or _repo_has_error(r['repository'])
            or _cloth_has_support_defect(r['kind'], r['contacts'])
        ):
            r['status'] = 'failed'
            status = 'failed'
        else:
            r['status'] = 'geometry_fit'

    out_dir.mkdir(parents=True, exist_ok=True)
    if status == 'ok':
        out_blend = out_dir / 'room.blend'
        bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), copy=False, relative_remap=True)
        saved, diag_saved = str(out_blend), None
    else:
        diag_blend = out_dir / 'diagnostic_room.blend'
        bpy.ops.wm.save_as_mainfile(filepath=str(diag_blend), copy=False, relative_remap=True)
        saved, diag_saved = None, str(diag_blend)
    return dict(
        status=status, source_scene=str(source_path), scene=saved, diagnostic_scene=diag_saved,
        frame=scene.frame_current, meters_per_scene_unit=_scale(scene),
        items=results,
    )

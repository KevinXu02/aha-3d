"""Sample evaluated contacts and move one complete root in world space."""
import json

import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import intersect_line_line

from .placement_check import evaluated_parts, geometry_parts, tree


def _parts(selection, depsgraph):
    if selection is None:
        raise ValueError('Selection must not be None')
    if isinstance(selection, (str, bpy.types.Object)):
        selection = [selection]
    return list(evaluated_parts(bpy.context.scene, selection, depsgraph=depsgraph))


def support_height(support, xy, depsgraph=None):
    """Highest evaluated surface at world XY, in metres."""
    if depsgraph is None:
        depsgraph = bpy.context.evaluated_depsgraph_get()
    heights = []
    for part in _parts(support, depsgraph):
        start = Vector((*xy, part['v'][:, 2].max() + .001))
        hit = tree(part).ray_cast(start, Vector((0, 0, -1)))[0]
        if hit is not None:
            heights.append(hit.z)
    return max(heights, default=None)


def _edges(part):
    """Unique undirected segments and their world bounds."""
    if 'edges' not in part:
        f = part['f']
        indices = np.stack((f, np.roll(f, -1, axis=1)), axis=-1).reshape(-1, 2)
        segments = part['v'][np.unique(np.sort(indices, axis=1), axis=0)]
        part['edges'] = segments, segments.min(1), segments.max(1)
    return part['edges']


def _box_distance_sq(lo, hi, other_lo, other_hi):
    gap = np.maximum(0, np.maximum(lo - other_hi, other_lo - hi))
    return np.einsum('...i,...i->...', gap, gap)


def _closest(a, b, overlaps):
    """Unsigned surface separation from crossings, vertex/face and edge/edge minima."""
    best = float('inf'), None, None
    for src, dst, reverse in ((a, b, False), (b, a, True)):
        bvh = tree(dst)
        for pair in overlaps:
            face = src['f'][pair[int(reverse)]]
            x, y, z = map(Vector, src['v'][face])
            for p, q in ((x, y), (y, z), (z, x)):
                hit = bvh.ray_cast(p, q-p, (q-p).length)[0]
                if hit is not None:
                    return 0., hit, hit
        for p in map(Vector, src['surface']):
            q, _, _, distance = bvh.find_nearest(p)
            if distance == 0:
                return 0., p, p
            if distance is not None and distance < best[0]:
                best = (distance, q, p) if reverse else (distance, p, q)
    # Only interior edge pairs can improve on the vertex/face minimum.
    edges, lo, hi = _edges(a)
    candidates = np.flatnonzero(_box_distance_sq(lo, hi, b['lo'], b['hi']) < best[0]**2)
    if not len(candidates):
        return best
    other, other_lo, other_hi = _edges(b)
    for i in candidates:
        p, q = map(Vector, edges[i])
        lower = _box_distance_sq(lo[i], hi[i], other_lo, other_hi)
        for j in np.flatnonzero(lower < best[0]**2):
            r, s = map(Vector, other[j])
            points = intersect_line_line(p, q, r, s)
            if points:
                x, y = points
                if (x-p).dot(x-q) <= 0 and (y-r).dot(y-s) <= 0 and (x-y).length < best[0]:
                    best = (x-y).length, x, y
    return best


def part_clearance(subject, target, depsgraph=None):
    """Unsigned surface separation in world metres and triangle crossings.

    Enclosed surfaces can have positive separation. Selecting a shared original
    includes all its visible instances.
    """
    if depsgraph is None:
        depsgraph = bpy.context.evaluated_depsgraph_get()
    subjects, targets = _parts(subject, depsgraph), _parts(target, depsgraph)
    for part in subjects + targets:
        v = part['surface'] = part['v'][np.unique(part['f'])]
        part['lo'], part['hi'] = v.min(0), v.max(0)
    result = dict(min_distance_m=None, subject_mesh=None, target_mesh=None,
                  subject_point=None, target_point=None, triangle_crossings=0)
    for a in subjects:
        for b in targets:
            lower = _box_distance_sq(a['lo'], a['hi'], b['lo'], b['hi'])
            current = result['min_distance_m']
            if current is not None and lower > current**2:
                continue
            overlaps = tree(a).overlap(tree(b)) if lower == 0 else []
            result['triangle_crossings'] += len(overlaps)
            if current == 0:
                continue
            distance, p, q = _closest(a, b, overlaps)
            if p is not None and (current is None or distance < current):
                result.update(min_distance_m=distance, subject_mesh=a['name'], target_mesh=b['name'],
                              subject_point=list(p), target_point=list(q))
    return result


def samples(part):
    v = part['v']
    tri = v[part['f']]
    edges = (tri + np.roll(tri, 1, axis=1)) * .5
    return np.vstack((v, tri.mean(1), edges.reshape(-1, 3)))


def support_parts(support, parts, scale, surfaces=None):
    if surfaces is not None:
        names = {getattr(o, 'name', o) for o in surfaces}
        return [p for p in parts if p['name'] in names]
    if not support.get('support_plane'):
        return parts
    plane = json.loads(support['support_plane'])
    local = np.array([[plane[x], plane[y], plane['z']] for x, y in
                      [('xmin', 'ymin'), ('xmax', 'ymin'), ('xmax', 'ymax'), ('xmin', 'ymax')]])
    m = np.asarray(support.matrix_world)
    v = local @ m[:3, :3].T + m[:3, 3]*scale
    return [dict(v=v, f=np.array([[0, 1, 2], [0, 2, 3]]), name=support.name, tree=None)]


def contact(parts, targets, n):
    """Minimum signed gap per sampled part. Distinct overlapping levels need an explicit shelf."""
    down = Vector(-n)
    # The two axes perpendicular to the ray give a cheap footprint rejection.
    tangent = np.cross(n, np.eye(3)[np.argmin(np.abs(n))])
    basis = np.column_stack((tangent, np.cross(n, tangent)))
    planes = []
    for target in targets:
        uv = target['v'] @ basis
        planes.append((target, float((target['v'] @ n).max())+.001, uv.min(0)-1e-6, uv.max(0)+1e-6))
    hits = []
    unresolved = 0
    ambiguous = False
    for part in parts:
        points = samples(part)
        uv = points @ basis
        heights = points @ n
        gaps = np.full(len(points), np.inf)
        best = None
        for target, start, lo, hi in planes:
            indices = np.flatnonzero(((uv >= lo) & (uv <= hi)).all(1))
            if not len(indices):
                continue
            bvh = tree(target)
            origins = points[indices] + (start-heights[indices, None])*n
            for i, origin in zip(indices, origins):
                point, normal, _, distance = bvh.ray_cast(Vector(origin), down)
                if point is None or normal.dot(down) >= -1e-5:
                    continue
                gap = float(heights[i]-start+distance)
                if np.isfinite(gaps[i]) and abs(gaps[i]-gap) > .003:
                    ambiguous = True
                gaps[i] = min(gaps[i], gap)
                if best is None or gap < best['gap_m']:
                    best = dict(part=part['name'], surface=target['name'], gap_m=gap,
                                sample_m=points[i].tolist(), point_m=list(point))
        unresolved += int(np.isinf(gaps).sum())
        if best:
            hits.append(best)
    return dict(hits=hits, unresolved_samples=unresolved, ambiguous=ambiguous,
                gap_m=min((h['gap_m'] for h in hits), default=None))


def _place(root, support, normal, surfaces, feet, clearance_m, max_move_m):
    scene = bpy.context.scene
    scale = scene.unit_settings.scale_length
    n = np.asarray(normal, float)
    if n.shape != (3,) or not np.isfinite(n).all() or not np.linalg.norm(n):
        raise ValueError('Expected a nonzero finite contact normal')
    n = n / np.linalg.norm(n)
    parts, targets = [], []
    for mesh in evaluated_parts(scene, [root, support]):
        if mesh['root'] == root:
            parts.append(mesh)
        else:
            for part in geometry_parts(mesh['v'], mesh['f'], strict=True):
                targets.append(dict(part, name=mesh['name']))
    targets = support_parts(support, targets, scale, surfaces)
    result = contact(parts, targets, n)
    gaps = {}
    for foot in feet:
        name = getattr(foot, 'name', foot)
        names = {p['name'] for p in parts if name == p['name'] or name in [o.name for o in p['chain']]}
        gaps[name] = min((h['gap_m'] for h in result['hits'] if h['part'] in names), default=None)
    result.update(delta_m=[0., 0., 0.], feet=gaps)
    if result['gap_m'] is None or None in gaps.values():
        return dict(result, status='missing_hit')
    if result['ambiguous']:
        return dict(result, status='ambiguous_levels')
    move = clearance_m - result['gap_m']
    if abs(move) > max_move_m:
        return dict(result, status='excessive_travel')
    delta = n * move
    world = root.matrix_world.copy()
    world.translation += Vector(delta / scale)
    root.matrix_world = world
    root['support_id'] = support.get('instance_id') or 'object:'+support.name
    if surfaces is not None:
        root['support_surfaces'] = json.dumps(sorted({p['name'] for p in targets}))
    elif 'support_surfaces' in root:
        del root['support_surfaces']
    bpy.context.view_layer.update()
    return dict(result, status='placed', delta_m=delta.tolist(), feet={k: v+move for k, v in gaps.items()})


def place_on_support(root, support, *, surfaces=None, feet=(), clearance_m=.0001, max_move_m=.15):
    return _place(root, support, (0, 0, 1), surfaces, feet, clearance_m, max_move_m)


def flush_to_wall(root, wall, normal, *, surfaces=None, clearance_m=.0001, max_move_m=.15):
    return _place(root, wall, normal, surfaces, (), clearance_m, max_move_m)

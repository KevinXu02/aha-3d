"""Check assembled, world-space joint travel before lightmap baking."""

import argparse
import json
import math
import sys
from functools import cached_property
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import box_fit_2d

sys.path.insert(0, str(Path(__file__).parent))
from common import transform, xyz

FRACTIONS = tuple(i / 20 for i in range(21))
STORAGE = {'drawer', 'cabinet', 'pullout'}
UP = np.array(xyz([0, 1, 0]))


def intersects(lo, hi, other_lo, other_hi):
    return ((lo <= other_hi) & (hi >= other_lo)).all(axis=-1)


class Mesh:
    def __init__(self, vertices, faces):
        self.v, self.f = vertices, faces
        self.lo, self.hi = vertices.min(0), vertices.max(0)

    def components(self):
        # Propagate vertex labels along triangle edges until each shell has one root.
        roots = np.arange(len(self.v), dtype=np.int32)
        while True:
            a, b, c = roots[self.f].T
            low, high = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
            mask = low != high
            if not mask.any():
                break
            np.minimum.at(roots, high[mask], low[mask])
            roots = roots[roots]
        order = np.argsort(a, kind='stable')
        for faces in np.split(self.f[order], np.flatnonzero(np.diff(a[order])) + 1):
            ids, indices = np.unique(faces, return_inverse=True)
            yield Mesh(self.v[ids], indices.reshape(-1, 3))

    @cached_property
    def tree(self):
        return BVHTree.FromPolygons(self.v.tolist(), self.f.tolist(), all_triangles=True)


class Obstacles:
    def __init__(self, parts):
        self.parts = parts
        self.lo = np.asfortranarray([m.lo for _, m in parts]).reshape(-1, 3)
        self.hi = np.asfortranarray([m.hi for _, m in parts]).reshape(-1, 3)

    def ray(self, origin, direction):
        # Intersect the ray with each box's three slabs before querying BVHs.
        parallel = direction == 0
        divisor = np.where(parallel, 1, direction)
        a, b = (self.lo - origin) / divisor, (self.hi - origin) / divisor
        near = np.where(parallel, -np.inf, np.minimum(a, b)).max(1)
        far = np.where(parallel, np.inf, np.maximum(a, b)).min(1)
        outside = (parallel & ((a > 0) | (b < 0))).any(1)
        candidates = np.flatnonzero(~outside & (far >= np.maximum(near, 0)))
        hits = (self.parts[i][1].tree.ray_cast(origin, direction)[3] for i in candidates)
        return min((d for d in hits if d is not None), default=math.inf)


def meshes(cfg, mode):
    batches = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    if mode == 'packed' or (mode == 'auto' and batches and all(
        'part' in o and ('LightUV' in o.data.uv_layers or ('room' in o and 'atlas' in o)) for o in batches
    )):
        for o in batches:
            yield o, o.get('part', ''), Matrix.Identity(4), 'enclosure' in o
        return

    owners = {name: p['id'] for p in cfg['props'] for name in p.get('objects', [])}
    for room in cfg['rooms']:
        interior = {n for e in room.get('enclosures', []) for n in e['interior']}
        for o in bpy.data.collections[room['collection']].all_objects:
            if not o.hide_render and o.type in {'MESH', 'CURVE', 'SURFACE', 'FONT'}:
                yield o, owners.get(o.name, ''), transform(room), o.name in interior


def geometry(cfg, joints, mode):
    moving, fixed = {key: [] for key in joints}, []
    graph = bpy.context.evaluated_depsgraph_get()
    for obj, key, alignment, interior in meshes(cfg, mode):
        ev = obj.evaluated_get(graph)
        data = ev.to_mesh()
        try:
            if not data.loop_triangles:
                continue
            v = np.empty((len(data.vertices), 3), 'f')
            f = np.empty((len(data.loop_triangles), 3), 'i')
            data.vertices.foreach_get('co', v.ravel())
            data.loop_triangles.foreach_get('vertices', f.ravel())
            m = np.array(alignment @ ev.matrix_world)
            v = v @ m[:3, :3].T + m[:3, 3]
            if key in moving:
                front = obj.get('cabinet_part') == 'drawer_front' or obj.name == joints[key].get('front')
                moving[key].append((v, f, 2 if front else int(not interior)))
            else:  # Includes disabled parts, seats, switches and neighboring rooms.
                fixed.extend((obj.name, part) for part in Mesh(v, f).components())
        finally:
            ev.to_mesh_clear()
    return moving, Obstacles(fixed)


def motion(p, t):
    if 'displacement' in p:
        return Matrix.Translation(t * Vector(xyz(p['displacement'])))
    pivot = Vector(xyz(p['pivot']))
    rotation = Matrix.Rotation(t * p['angle'], 4, xyz(p.get('axis', [0, 1, 0])))
    return Matrix.Translation(pivot) @ rotation @ Matrix.Translation(-pivot)


class Sweep:
    def __init__(self, p, parts):
        vertices, faces, priority = zip(*parts)
        self.p, self.v = p, np.concatenate(vertices)
        offsets = np.cumsum([0] + [len(v) for v in vertices[:-1]])
        faces = [f + offset for f, offset in zip(faces, offsets)]
        # Explicit front metadata takes precedence over exterior faces, then all faces.
        best = max(priority)
        self.front = np.concatenate([f for f, rank in zip(faces, priority) if rank == best])
        triangles = np.concatenate(faces)
        self.poses = []
        for t in FRACTIONS:
            m = np.array(motion(p, t))
            self.poses.append(Mesh(self.v @ m[:3, :3].T + m[:3, 3], triangles))
        self.bounds = np.array([(m.lo, m.hi) for m in self.poses])
        self.lo, self.hi = self.bounds[:, 0].min(0), self.bounds[:, 1].max(0)

    def projections(self, axes):
        points = (m.v @ axes for m in self.poses)
        return np.array([(v.min(0), v.max(0)) for v in points])


def crossing_depth(x, y):
    """Smallest distance to the plane of x on either side of a crossing."""
    n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    d = ((y - x[:, :1]) * n[:, None]).sum(2)
    return np.minimum(d.max(1), -d.min(1)) / np.maximum(np.linalg.norm(n, axis=1), 1e-15)


def penetration(a, b, hits):
    i, j = np.array(hits).T
    x, y = a.v[a.f[i]], b.v[b.f[j]]
    return np.minimum(crossing_depth(x, y), crossing_depth(y, x)).max()


def check_static(s, fixed, warnings):
    first = len(FRACTIONS)
    for k in np.flatnonzero(intersects(s.lo, s.hi, fixed.lo, fixed.hi)):
        name, obstacle = fixed.parts[k]
        mask = intersects(s.bounds[:, 0], s.bounds[:, 1], obstacle.lo, obstacle.hi)
        # Ignore the closed patch and adjacent triangles until this component separates.
        rest = s.poses[0].tree.overlap(obstacle.tree) if mask[0] else []
        patch = {v for _, j in rest for v in obstacle.f[j]}
        previous = False
        for i in range(1, first):
            a = s.poses[i]
            hits = a.tree.overlap(obstacle.tree) if mask[i] else []
            if not hits:
                patch.clear()
            new = [h for h in hits if patch.isdisjoint(obstacle.f[h[1]])] if patch else hits
            sliding = 'displacement' in s.p and FRACTIONS[i] >= .1
            if (new and (previous or penetration(a, obstacle, new) > 1e-5)
                    or sliding and patch and penetration(a, obstacle, hits) > .0015):
                first, other = i, name
                break
            previous = bool(new)
        if first == 1:
            break
    if first < len(FRACTIONS):
        warnings.append(dict(id=s.p['id'], code='STATIC_COLLISION', other=other, fraction=FRACTIONS[first]))


def check_pair(a, b, warnings):
    mask = intersects(a.bounds[:, None, 0], a.bounds[:, None, 1], b.bounds[:, 0], b.bounds[:, 1])
    if not mask.any():
        return
    # Yawed neighbors may share world AABBs at every fraction.
    delta = a.p.get('displacement') or b.p.get('displacement')
    axis = np.array(xyz(delta)) if delta else a.v.mean(0) - xyz(a.p['pivot'])
    axes = np.column_stack((axis, np.cross(UP, axis)))
    x, y = a.projections(axes), b.projections(axes)
    mask &= intersects(x[:, None, 0], x[:, None, 1], y[:, 0], y[:, 1])
    rest = set(a.poses[0].tree.overlap(b.poses[0].tree)) if mask[0, 0] else set()
    mask[0, 0] = False
    for i, j in zip(*np.nonzero(mask)):
        u, v = a.poses[i], b.poses[j]
        hits = u.tree.overlap(v.tree)
        new = [h for h in hits if h not in rest] if rest else hits
        if new and penetration(u, v, new) > 1e-5:
            warnings.append(dict(id=a.p['id'], code='PAIR_COLLISION', other=b.p['id'],
                                 fractions=[FRACTIONS[i], FRACTIONS[j]]))
            return


def front_planes(s):
    # Look for near-vertical panels spanning the opening, with a pull on the outside.
    triangles = s.v[s.front]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = np.linalg.norm(normals, axis=1) / 2
    normals /= np.maximum(2 * area[:, None], 1e-15)
    candidates, seen = [], set()
    valid = np.flatnonzero((area >= .0001) & (abs(normals[:, 2]) <= .02))
    for i in valid[np.argsort(-area[valid])]:
        n = normals[i]
        h = triangles[i, 0] @ n
        key = tuple(np.round([*n, h], 3))
        if key in seen:
            continue
        seen.add(key)
        coplanar = (abs(triangles @ n - h) < .0005).all(1)
        group = triangles[coplanar].reshape(-1, 3)
        side = np.cross(UP, n)
        width, height = np.ptp(s.v @ side), np.ptp(s.v[:, 2])
        # Reject sparse strips such as aligned end caps.
        w, z = np.ptp(group @ side), np.ptp(group[:, 2])
        if w < width * .65 or z < height * .65 or area[coplanar].sum() < .2 * w * z:
            continue
        center = group.mean(0)
        fitted = np.linalg.svd(group - center, full_matrices=False)[2][-1]
        for outward in (fitted, -fitted):
            offsets = (s.v - center) @ outward
            if offsets.max() > -offsets.min():
                continue
            # A full panel projecting past its inner face is not a pull.
            pull = s.v[offsets > max(.005, .5 * offsets.max())]
            handle = False
            if len(pull):
                spans = np.ptp(pull @ side) / width, np.ptp(pull[:, 2]) / height
                handle = max(spans) < .95 and min(spans) < .5
            candidates.append((handle, offsets.max(), w * z, outward, center @ outward))
    # Both faces can see the same pull. Prefer the outer one.
    planes = []
    for handle, _, span, n, h in sorted(candidates, key=lambda c: (not c[0], c[1])):
        if not any(n @ other > .999 for _, _, other, _ in planes):
            planes.append((handle, span, n, h))
    return planes


def tray_and_cavity(s, fixed, n, h, compare_fronts):
    x = np.cross(UP, n)
    depth = h - (s.v @ n).min()
    side, z = s.v @ x, s.v[:, 2]
    width, height = np.ptp(side), np.ptp(z)
    center = h * n + (side.min() + width / 2) * x + (z.min() + height / 2) * UP

    def clearance(direction):
        return sorted(fixed.ray(center + a * width * x, direction) for a in (-.25, 0, .25))[1]

    outside = clearance(n) if compare_fronts else 0.
    if depth < .06:
        return False, False, outside

    # Sample inside the rim so narrow side rails cannot count as a tray.
    tray, grid = s.poses[0].tree, np.linspace(-.35, .35, 7)
    covered = 0
    for u in grid:
        for v in grid + .5:
            origin = center + u * width * x - v * depth * n - .51 * height * UP
            normal = tray.ray_cast(origin, UP, .41 * height)[1]
            if normal is not None and abs(normal.z) > .95:
                covered += 1
    if covered < .6 * grid.size ** 2:
        return False, False, outside

    # Verify side and floor coverage as far as the measured back.
    back = clearance(-n)
    if not math.isfinite(back) or back < depth - .005:
        return False, True, outside
    for direction, span in ((-x, width), (x, width), (-UP, height)):
        hits = [fixed.ray(center - a * back * n, direction) for a in (.25, .5, .75)]
        if sum(d <= span / 2 + 1.5 * depth for d in hits) < 2:
            return False, True, outside
    return True, True, outside


def slide(s, fixed, warnings):
    key, delta = s.p['id'], np.array(xyz(s.p['displacement']))
    travel = np.linalg.norm(delta)
    if travel < .01:
        warnings.append(dict(id=key, code='TRIVIAL_SLIDE', travel_m=travel))
    # Thin panels sliding in their own plane (sashes, sliding doors) need no tray.
    xy = s.v[:, :2]
    axes = np.array(Matrix.Rotation(-box_fit_2d(xy.tolist()), 2))
    spans = np.ptp(xy @ axes, axis=0)
    if (spans.min() < .2 * min(spans.max(), np.ptp(s.v[:, 2]))
            and abs(delta[:2] @ axes[:, spans.argmin()]) <= .1 * travel):
        return
    planes = front_planes(s)
    # Choose the front independently of the displacement being audited.
    options = []
    for handle, face_span, n, h in planes:
        cavity, tray, outside = tray_and_cavity(s, fixed, n, h, len(planes) > 1)
        rank = (cavity, outside > .08, handle, outside, face_span)
        options.append((rank, cavity, tray, n))
    options.sort(key=lambda item: item[0], reverse=True)
    if not options or (len(options) > 1 and options[0][0] == options[1][0]):
        warnings.append(dict(id=key, code='FRONT_UNRESOLVED'))
        return
    _, cavity, tray, n = options[0]
    if not tray:
        warnings.append(dict(id=key, code='MISSING_TRAY'))
        return
    if not cavity:
        warnings.append(dict(id=key, code='NO_CAVITY'))
    angle = round(math.degrees(math.atan2(np.linalg.norm(np.cross(delta, n)), delta @ n)), 9)
    if angle >= 3:
        d = travel * n
        finding = dict(id=key, code='SLIDE_INWARD' if angle > 90 else 'SLIDE_OFF_NORMAL',
                       error_deg=angle, suggested_displacement=[d[0], d[2], -d[1]])
        if angle > 10:
            return finding
        warnings.append(finding)


def hinge(s, floor, warnings):
    p = s.p
    degrees = abs(math.degrees(p['angle']))
    axis = np.array(xyz(p.get('axis', [0, 1, 0])))
    if abs(axis[2]) > .95 and degrees < 10:
        warnings.append(dict(id=p['id'], code='TRIVIAL_HINGE', degrees=degrees))
    if abs(axis[2]) > .05 or np.ptp(s.v @ axis) < .25 or p.get('mechanism') in {
        'appliance', 'oven', 'dishwasher', 'lid', 'tilt', 'drop_front'
    }:
        return
    height, bottom = np.ptp(s.v[:, 2]), s.v[:, 2].min()
    if (height >= .4 and abs(xyz(p['pivot'])[2] - bottom) <= .1 * height and bottom - floor <= .35
            and (p.get('label') or '').casefold() not in {'oven', 'dishwasher'}):
        warnings.append(dict(id=p['id'], code='BASE_DROP_FRONT'))


def audit(cfg, mode='auto'):
    joints = {p['id']: p for p in cfg.get('props', [])
              if p['kind'] not in {'switch', 'player', 'motor'} and not p.get('fixture')
              and ('angle' in p or 'displacement' in p)
              and (p.get('objects') or p.get('angle') or any(p.get('displacement', [])))}
    errors, warnings = [], []
    result = dict(joints=len(joints), samples=len(FRACTIONS), errors=errors, warnings=warnings, pairs=0)
    if not joints:
        return result
    floors = {room['id']: room.get('floor') or 0. for room in cfg['rooms']}
    moving, fixed = geometry(cfg, joints, mode)
    sweeps = []
    for key, p in joints.items():
        if not moving[key]:
            errors.append(dict(id=key, code='MISSING_GEOMETRY'))
            continue
        if 'coupled' in p or 'parentJoint' in p:
            warnings.append(dict(id=key, code='UNSUPPORTED_DEPENDENCY', motion='independent'))
        if 'displacement' in p and not any(p['displacement']):
            errors.append(dict(id=key, code='TRIVIAL_SLIDE', travel_m=0))
            continue
        if 'displacement' not in p and p['angle'] == 0:
            errors.append(dict(id=key, code='TRIVIAL_HINGE', degrees=0))
            continue
        sweep = Sweep(p, moving[key])
        if 'displacement' in p and p['kind'] in STORAGE:
            if error := slide(sweep, fixed, warnings):
                errors.append(error)
                continue  # Recheck collisions after correcting the trajectory.
        elif 'angle' in p and p['kind'] in {'cabinet', 'door'}:
            hinge(sweep, floors.get(p.get('room'), 0.), warnings)
        if p['kind'] in STORAGE or p['kind'] == 'door':
            check_static(sweep, fixed, warnings)
        sweeps.append(sweep)

    for index, a in enumerate(sweeps):
        for b in sweeps[index + 1:]:
            if intersects(a.lo, a.hi, b.lo, b.hi):
                result['pairs'] += 1
                check_pair(a, b, warnings)
        a.poses.clear()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mode', choices=('auto', 'source', 'packed'), default='auto')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    args.out.mkdir(parents=True, exist_ok=True)
    report = audit(json.loads(args.manifest.read_text()), args.mode)
    report['passed'] = not report['errors']
    (args.out / 'joint_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    summary = {k: report[k] for k in ('passed', 'joints', 'samples', 'pairs')}
    print(json.dumps(dict(summary, errors=len(report['errors']), warnings=len(report['warnings']))))
    if not report['passed']:
        raise ValueError('Inspect joint_audit.json for failed articulations')

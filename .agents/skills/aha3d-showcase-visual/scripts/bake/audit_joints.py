"""Check assembled, world-space joint travel before lightmap baking."""

import json
import math
import sys
from functools import cached_property
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).parent))
from common import arguments, transform, xyz

STEPS = 60
UP = np.array(xyz([0, 1, 0]))


def intersects(lo, hi, other_lo, other_hi):
    return ((lo <= other_hi) & (hi >= other_lo)).all(axis=-1)


class Mesh:
    def __init__(self, vertices, faces):
        self.v, self.f = vertices, faces
        self.lo, self.hi = vertices.min(0), vertices.max(0)

    @cached_property
    def face_bounds(self):
        triangles = self.v[self.f]
        return triangles.min(1).T.copy(), triangles.max(1).T.copy()

    def within(self, sweep):
        # A packed room can have millions of faces in a single static batch.
        if len(self.f) < 10000:
            return self
        lo, hi = self.face_bounds
        mask = np.ones(len(self.f), dtype=bool)
        for k in range(3):
            mask &= (lo[k] <= sweep.hi[k]) & (hi[k] >= sweep.lo[k])
        if mask.any():
            ids, indices = np.unique(self.f[mask], return_inverse=True)
            return Mesh(self.v[ids], indices.reshape(-1, 3))

    @cached_property
    def tree(self):
        return BVHTree.FromPolygons(self.v.tolist(), self.f.tolist(), all_triangles=True)


def meshes(cfg):
    scene = bpy.context.scene
    if any(o.type == 'MESH' and 'part' in o for o in scene.objects):
        for o in scene.objects:
            if o.type == 'MESH':
                yield o, o.get('part', ''), Matrix.Identity(4), 'enclosure' in o
        return

    owners = {name: p['id'] for p in cfg['props'] for name in p['objects']}
    for room in cfg['rooms']:
        interior = {n for e in room.get('enclosures', []) for n in e['interior']}
        for o in bpy.data.collections[room['collection']].all_objects:
            if not o.hide_render and o.type in {'MESH', 'CURVE', 'SURFACE', 'FONT'}:
                yield o, owners.get(o.name, ''), transform(room), o.name in interior


def geometry(cfg, joints):
    moving = {key: [] for key in joints}
    fixed = {}
    graph = bpy.context.evaluated_depsgraph_get()
    for obj, key, alignment, interior in meshes(cfg):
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
                moving[key].append((v, f, front, interior))
            else:  # Includes disabled parts, seats, switches and neighboring rooms.
                fixed[obj.name] = Mesh(v, f)
        finally:
            ev.to_mesh_clear()
    return moving, fixed


def motion(p, t):
    if 'displacement' in p:
        return Matrix.Translation(t * Vector(xyz(p['displacement'])))
    pivot = Vector(xyz(p['pivot']))
    rotation = Matrix.Rotation(t * p['angle'], 4, xyz(p.get('axis', [0, 1, 0])))
    return Matrix.Translation(pivot) @ rotation @ Matrix.Translation(-pivot)


class Sweep:
    def __init__(self, p, parts, parent):
        self.p = p
        vertices, faces, front, exterior = [], [], [], []
        offset = 0
        for v, f, bound, interior in parts:
            vertices.append(v)
            faces.append(f + offset)
            if bound:
                front.append(faces[-1])
            if not interior:
                exterior.append(faces[-1])
            offset += len(v)
        self.v = np.concatenate(vertices)
        self.f = np.concatenate(faces)
        self.front = np.concatenate(front or exterior or faces)
        self.poses = {}
        self.matrices = []
        for i in range(STEPS + 1):
            t = i / STEPS
            m = motion(p, t)
            self.matrices.append(np.array(motion(parent, t) @ m if parent else m))
        self.bounds = np.array([(v.min(0), v.max(0)) for v in map(self.points, self.matrices)])
        self.lo = self.bounds[:, 0].min(0)
        self.hi = self.bounds[:, 1].max(0)

    def points(self, m):
        return self.v @ m[:3, :3].T + m[:3, 3]

    def projections(self, axes):
        points = (self.points(m) @ axes for m in self.matrices)
        return np.array([(v.min(0), v.max(0)) for v in points])

    def pose(self, i):
        if i not in self.poses:
            self.poses[i] = Mesh(self.points(self.matrices[i]), self.f)
        return self.poses[i]


def crosses(x, y):
    """Do the vertices of y lie on both sides of the plane of x?"""
    n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    epsilon = 1e-5 * np.linalg.norm(n, axis=1)
    d = ((y - x[:, :1]) * n[:, None]).sum(2)
    return (d.max(1) > epsilon) & (d.min(1) < -epsilon)


def check_contacts(s, other, indices, warnings, name):
    # BVH overlap includes contact along a shared edge. A crossing must pass
    # through both triangle planes and beyond the moving part's support plane.
    seated = set()
    grazing = set()
    support = {}
    contact = None
    hinge = 'angle' in s.p and isinstance(other, Mesh)
    if hinge:
        axis = np.array(xyz(s.p.get('axis', [0, 1, 0])))
        pivot = np.array(xyz(s.p['pivot']))
    for i, j in indices:
        a = s.pose(i)
        b = other.pose(j) if j is not None else other
        hits = a.tree.overlap(b.tree)
        if not hits:
            if j is None:
                seated.clear()
            continue
        contact = contact or 'SEATING_CONTACT'
        moving, fixed = np.array(hits).T
        faces = b.f[fixed]
        x, y = a.v[a.f[moving]], b.v[faces]
        margin = np.minimum(y.max(1) - a.lo, a.hi - y.min(1)).min(1)
        if not (i or j):
            seated.update(faces.ravel())
            for face, depth in zip(faces, margin):
                if depth <= .01:
                    for v in face:
                        support[v] = max(depth, support.get(v, 0.))
            continue
        through = (margin > 1e-5) & crosses(x, y) & crosses(y, x)
        # An isolated tangency is inconclusive. Repeated new contact on
        # adjacent samples means zero clearance, even for coplanar faces.
        if not through.any():
            if not seated or not all(any(v in seated for v in face) for face in faces):
                for prev in ((i - 1, j), (i, j - 1 if j is not None else -1)):
                    if prev in grazing:
                        return int(prev[0]), int(prev[1] or 0)
                grazing.add((i, j))
            if contact != 'MOUNT_CONTACT':
                contact = 'GRAZING_CONTACT'
            continue
        if hinge and seated:
            # Allow the same pin or shallow supporting rail, including its
            # adjacent triangles, within 1.5 mm of the original seating depth.
            radius = np.linalg.norm(np.cross(y[through] - pivot, axis), axis=2).max(1)
            if all(sum(v in seated and (r <= .02 or depth <= support.get(v, -1) + .0015)
                       for v in face) >= 2
                   for face, depth, r in zip(faces[through], margin[through], radius)):
                contact = 'MOUNT_CONTACT'
                continue
        return int(i), int(j or 0)
    if contact:
        warnings.append(dict(id=s.p['id'], code=contact, other=name))


def check_static(s, fixed, errors, warnings, independent=False):
    for name, obstacle in fixed.items():
        if not intersects(s.lo, s.hi, obstacle.lo, obstacle.hi):
            continue
        obstacle = obstacle.within(s)
        if obstacle is None:
            continue
        mask = intersects(s.bounds[:, 0], s.bounds[:, 1], obstacle.lo, obstacle.hi)
        indices = ((i, None) for i in np.flatnonzero(mask))
        hit = check_contacts(s, obstacle, indices, warnings, name)
        if hit:
            error = dict(id=s.p['id'], code='STATIC_COLLISION', other=name, fraction=hit[0] / STEPS)
            if independent:
                error['motion'] = 'independent'
            errors.append(error)


def front_plane(s):
    # Cluster near-vertical triangles. A front spans the opening, with a pull
    # projecting beyond it and the moving body on the opposite side.
    triangles = s.v[s.front]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = np.linalg.norm(normals, axis=1) / 2
    normals /= np.maximum(2 * area[:, None], 1e-15)
    candidates = []
    seen = set()
    for i in np.argsort(-area):
        if area[i] < .0001:
            break
        n = normals[i]
        if abs(n[2]) > .02:
            continue
        h = triangles[i, 0] @ n
        key = tuple(np.round([*n, h], 3))
        if key in seen:
            continue
        seen.add(key)
        group = triangles[(abs(triangles @ n - h) < .0005).all(1)].reshape(-1, 3)
        side = np.cross(UP, n)
        width, height = np.ptp(s.v @ side), np.ptp(s.v[:, 2])
        if np.ptp(group @ side) < width * .65 or np.ptp(group[:, 2]) < height * .65:
            continue
        center = group.mean(0)
        fitted = np.linalg.svd(group - center, full_matrices=False)[2][-1]
        for outward in (fitted, -fitted):
            offsets = (s.v - center) @ outward
            if offsets.max() > .10 or offsets.max() > -offsets.min():
                continue
            pull = s.v[offsets > .005]
            handle = (len(pull) and np.ptp(pull @ side) < .95 * width
                      and np.ptp(pull[:, 2]) < .95 * height)
            coverage = np.ptp(group @ side) * np.ptp(group[:, 2]) / (width * height)
            candidates.append((int(handle) + coverage, outward, center @ outward))
    if candidates:
        score, n, h = max(candidates, key=lambda c: c[0])
        if all(n @ other > .999 or score - value > .05 for value, other, _ in candidates):
            return n, h


def storage(s, fixed, errors):
    key = s.p['id']
    delta = np.array(xyz(s.p['displacement']))
    travel = np.linalg.norm(delta)
    xy = s.v[:, :2]
    axes = np.linalg.eigh(np.cov(xy.T))[1]
    thickness = np.ptp(xy @ axes, axis=0).min()
    if travel and abs(delta[2]) > .99 * travel and thickness < .2 * np.ptp(s.v[:, 2]):
        return  # Upright sash moving vertically in its frame.
    plane = front_plane(s)
    if travel <= .05:
        errors.append(dict(id=key, code='TRIVIAL_SLIDE', travel_m=travel))
    if plane is None:
        # A thin facade without a body has no signed outward direction.
        errors.append(dict(id=key, code='MISSING_TRAY' if thickness < .06 else 'FRONT_UNRESOLVED'))
        return
    n, h = plane
    x = np.cross(UP, n)
    depth = h - min(s.v @ n)
    width, height = np.ptp(s.v @ x), np.ptp(s.v[:, 2])
    if .05 < travel < .2 * depth:
        errors.append(dict(id=key, code='TRIVIAL_SLIDE', travel_m=travel))
    triangles = s.v[s.f]
    base = triangles[(np.ptp(triangles[:, :, 2], axis=1) < .001)
                     & (triangles[:, :, 2].max(1) < s.lo[2] + .4 * height)]
    if depth < .06 or not len(base) or np.ptp(base @ n) < .6 * depth or np.ptp(base @ x) < .5 * width:
        errors.append(dict(id=key, code='MISSING_TRAY'))
        return

    if travel:
        angle = math.degrees(math.acos(np.clip(delta @ n / travel, -1, 1)))
        if angle > 3:
            d = travel * n
            errors.append(dict(id=key, code='SLIDE_INWARD' if angle > 90 else 'SLIDE_OFF_NORMAL',
                               error_deg=angle, suggested_displacement=[d[0], d[2], -d[1]]))

    def mid(v):
        return (v.min() + v.max()) / 2

    center = h * n + mid(s.v @ x) * x + mid(s.v[:, 2]) * UP
    inside = center - .5 * depth * n
    nearby = [o for o in fixed.values() if intersects(s.lo - 2 * depth, s.hi + 2 * depth, o.lo, o.hi)]

    def ray(origin, direction):
        return min((d for o in nearby if (d := o.tree.ray_cast(origin, direction)[3]) is not None),
                   default=math.inf)

    back = [ray(center + a * width * x, -n) for a in (-.25, 0, .25)]
    sides = [ray(inside, direction) for direction in (-x, x)]
    bottom = ray(inside, -UP)
    # Adjacent drawers can share the same undivided cabinet shell.
    if (sum(depth - .005 <= d <= 1.6 * depth for d in back) < 2
            or max(sides) > width / 2 + 1.5 * depth or bottom > height / 2 + 1.5 * depth):
        errors.append(dict(id=key, code='NO_CAVITY'))


def semantics(s, fixed, errors, floor):
    p = s.p
    if 'displacement' in p:
        if p['kind'] in {'drawer', 'cabinet', 'pullout'}:
            storage(s, fixed, errors)
        return
    if p['kind'] not in {'cabinet', 'door'} or p.get('mechanism') in {
        'appliance', 'oven', 'dishwasher', 'lid', 'tilt', 'drop_front'
    }:
        return
    axis = np.array(xyz(p.get('axis', [0, 1, 0])))
    pivot = np.array(xyz(p['pivot']))
    if abs(axis[2]) > .95 and abs(math.degrees(p['angle'])) < 15:
        errors.append(dict(id=p['id'], code='TRIVIAL_HINGE', degrees=abs(math.degrees(p['angle']))))
    height = np.ptp(s.v[:, 2])
    bottom = s.v[:, 2].min()
    if abs(axis[2]) > .05 or height < .4 or abs(pivot[2] - bottom) > .1 * height:
        return
    if floor is not None and bottom - floor > .35:
        return
    normal = np.cross(axis, UP) * np.sign(p['angle'])
    # Measure the pull relative to the panel, independent of hinge inset.
    projection = s.v @ normal
    panel = projection[s.v[:, 2] < bottom + .65 * height]
    pull = s.v[projection > panel.max() + .005]
    if (len(pull) and min(pull[:, 2]) > bottom + .7 * height
            and np.ptp(pull @ axis) > .25 * np.ptp(s.v @ axis)
            and np.ptp(pull[:, 2]) < .15 * height):
        errors.append(dict(id=p['id'], code='BASE_DROP_FRONT', action='build_pullout_or_disable'))


def audit(cfg):
    joints = {p['id']: p for p in cfg.get('props', [])
              if p['kind'] not in {'switch', 'player', 'motor'} and not p.get('fixture')
              and ('angle' in p or 'displacement' in p)}
    errors, warnings = [], []
    result = dict(joints=len(joints), samples=STEPS + 1, errors=errors, warnings=warnings, pairs=0)
    if not joints:
        return result
    floors = {room['id']: room.get('floor') for room in cfg['rooms']}
    moving, fixed = geometry(cfg, joints)
    sweeps = []
    for key, p in joints.items():
        if not moving[key]:
            errors.append(dict(id=key, code='MISSING_GEOMETRY'))
            continue
        parent = joints.get(p['parentJoint']) if isinstance(p.get('parentJoint'), str) else None
        mate = joints.get(p['coupled']) if isinstance(p.get('coupled'), str) else None
        if ('parentJoint' in p and (not parent or parent is not mate or 'parentJoint' in parent)
                or 'coupled' in p and (not mate or mate.get('coupled') != key or mate is p)):
            errors.append(dict(id=key, code='UNSUPPORTED_DEPENDENCY'))
            continue
        sweeps.append(Sweep(p, moving[key], parent))

    for index, s in enumerate(sweeps):
        key = s.p['id']
        semantics(s, fixed, errors, floors.get(s.p.get('room')))
        check_static(s, fixed, errors, warnings)
        if 'parentJoint' in s.p:
            # The current bake and runtime also apply the child's own motion
            # without its parent. Check this path separately from the linkage.
            independent = Sweep(s.p, moving[key], None)
            check_static(independent, fixed, errors, warnings, independent=True)
        for b in sweeps[index + 1:]:
            if not intersects(s.lo, s.hi, b.lo, b.hi):
                continue
            result['pairs'] += 1
            mask = intersects(s.bounds[:, None, 0], s.bounds[:, None, 1], b.bounds[:, 0], b.bounds[:, 1])
            # Adjacent yawed parts can overlap in world AABB at every fraction.
            # Also project along and across the slider or closed hinge leaf.
            delta = s.p.get('displacement') or b.p.get('displacement')
            if mask.any():
                axis = np.array(xyz(delta)) if delta else s.v.mean(0) - np.array(xyz(s.p['pivot']))
                axes = np.column_stack((axis, np.cross(UP, axis)))
                x, y = s.projections(axes), b.projections(axes)
                mask &= intersects(x[:, None, 0], x[:, None, 1], y[:, 0], y[:, 1])
            if s.p.get('coupled') == b.p['id']:
                mask &= np.eye(STEPS + 1, dtype=bool)
            hit = check_contacts(s, b, zip(*np.nonzero(mask)), warnings, b.p['id'])
            if hit:
                errors.append(dict(id=key, code='PAIR_COLLISION', other=b.p['id'],
                                   fractions=[i / STEPS for i in hit]))
        s.poses.clear()  # No further pair can reference this sweep.
    return result


if __name__ == '__main__':
    args = arguments()
    report = audit(args.cfg)
    report['passed'] = not report['errors']
    (args.out / 'joint_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('passed', 'joints', 'samples', 'pairs')}))
    if not report['passed']:
        raise ValueError('Inspect joint_audit.json for failed articulations')

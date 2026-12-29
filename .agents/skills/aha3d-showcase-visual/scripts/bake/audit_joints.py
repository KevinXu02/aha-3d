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

sys.path.insert(0, str(Path(__file__).parent))
from common import transform, xyz

MIN_STEPS = 60
SEATING = .0015  # metres
UP = np.array(xyz([0, 1, 0]))


def intersects(lo, hi, other_lo, other_hi):
    return ((lo <= other_hi) & (hi >= other_lo)).all(axis=-1)


class Mesh:
    def __init__(self, vertices, faces):
        self.v, self.f = vertices, faces
        self.lo, self.hi = vertices.min(0), vertices.max(0)

    @cached_property
    def components(self):
        # Keep complete connected shells. Clipping a packed batch to the
        # sweep's triangles can remove every face of a containing solid.
        roots = np.arange(len(self.v), dtype=np.int32)
        while True:
            labels = roots[self.f]
            low, high = labels.min(1), labels.max(1)
            mask = low != high
            if not mask.any():
                break
            np.minimum.at(roots, high[mask], low[mask])
            roots = roots[roots]
        labels = labels[:, 0]
        order = np.argsort(labels, kind='stable')
        cuts = np.flatnonzero(np.diff(labels[order])) + 1
        if not len(cuts):
            return [self]
        parts = []
        for faces in np.split(self.f[order], cuts):
            ids, indices = np.unique(faces, return_inverse=True)
            parts.append(Mesh(self.v[ids], indices.reshape(-1, 3)))
        return parts

    @cached_property
    def closed(self):
        edges = np.sort(np.concatenate([self.f[:, [i, (i + 1) % 3]] for i in range(3)]), axis=1)
        return (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()

    def contains(self, point):
        # Odd ray parity is independent of winding. Step past each hit so
        # two triangles sharing an edge count as one crossing.
        direction = Vector((1, .371, .593)).normalized()
        inside = False
        while True:
            hit = self.tree.ray_cast(point, direction)[0]
            if hit is None:
                return inside
            inside = not inside
            point = hit + max(1e-5, hit.length * 1e-6) * direction

    @cached_property
    def tree(self):
        return BVHTree.FromPolygons(self.v.tolist(), self.f.tolist(), all_triangles=True)

    @cached_property
    def slab(self):
        # Sum area over coplanar face clusters (vectorized) so thin-panel
        # thickness is invariant to mesh subdivision and stays fast on large rooms.
        t = self.v[self.f]
        normals = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        area = np.linalg.norm(normals, axis=1)
        valid = area > 1e-12
        if not valid.any():
            return 0.0, np.array([0., 0., 1.]), math.inf
        unit = normals[valid] / area[valid, None]
        flip = (unit[:, 0] < -1e-6) | ((abs(unit[:, 0]) <= 1e-6) & (unit[:, 1] < -1e-6)) | (
            (abs(unit[:, 0]) <= 1e-6) & (abs(unit[:, 1]) <= 1e-6) & (unit[:, 2] < 0)
        )
        canon = np.where(flip[:, None], -unit, unit)
        offsets = (t[valid].mean(1) * canon).sum(1)
        a_val = area[valid]
        # Quantize canonical normal (0.01), signed orientation (0/1), and offset (1 mm)
        # into a single 1D int64 key so np.unique runs at C speed on large meshes.
        n_keys = np.round(canon * 100).astype(np.int64) + 100
        dir_key = (n_keys[:, 0] << 16) | (n_keys[:, 1] << 8) | n_keys[:, 2]
        sign_bit = flip.astype(np.int64)
        o_keys = np.round(offsets * 1000).astype(np.int64)
        keys = (o_keys << 25) | (sign_bit << 24) | dir_key
        uniq, inv = np.unique(keys, return_inverse=True)
        plane_area = np.bincount(inv, weights=a_val)
        plane_off = np.bincount(inv, weights=a_val * offsets) / plane_area
        # Pick the coplanar cluster with the largest total area; measure thickness
        # only to opposite-facing parallel clusters so stepped trim/molding cannot
        # masquerade as a sub-millimetre slab.
        top = int(plane_area.argmax())
        top_area = float(plane_area[top])
        n_mask = inv == top
        n_vec = (a_val[n_mask, None] * canon[n_mask]).sum(0)
        n = n_vec / max(float(np.linalg.norm(n_vec)), 1e-15)
        u_dir = uniq & 0xFFFFFF
        u_sign = (uniq >> 24) & 1
        opposite = (u_dir == u_dir[top]) & (u_sign != u_sign[top]) & (plane_area >= .1 * top_area)
        gaps = abs(plane_off[opposite] - plane_off[top])
        thickness = float(gaps[gaps > .0001].min(initial=math.inf))
        return top_area, n, thickness


class Obstacles:
    """Broad phase shared by sweep tests and cabinet rays."""

    def __init__(self, fixed):
        self.parts = [(name, part) for name, mesh in fixed.items() for part in mesh.components]
        self.lo = np.array([m.lo for _, m in self.parts]).reshape(-1, 3)
        self.hi = np.array([m.hi for _, m in self.parts]).reshape(-1, 3)

    def ray(self, origin, direction):
        # Intersect the ray with each box's three slabs before querying BVHs.
        parallel = direction == 0
        divisor = np.where(parallel, 1, direction)
        a, b = (self.lo - origin) / divisor, (self.hi - origin) / divisor
        near = np.where(parallel, -np.inf, np.minimum(a, b)).max(1)
        far = np.where(parallel, np.inf, np.maximum(a, b)).min(1)
        outside = (parallel & ((a > 0) | (b < 0))).any(1)
        candidates = np.flatnonzero(~outside & (far >= np.maximum(near, 0)))
        distance = math.inf
        for i in candidates:
            if near[i] <= distance:
                hit = self.parts[i][1].tree.ray_cast(origin, direction)[3]
                if hit is not None:
                    distance = min(distance, hit)
        return distance


def meshes(cfg, mode):
    scene = bpy.context.scene
    batches = [o for o in scene.objects if o.type == 'MESH']
    if mode == 'auto':
        packed = batches and all(
            'part' in o and ('LightUV' in o.data.uv_layers or ('room' in o and 'atlas' in o))
            for o in batches
        )
        mode = 'packed' if packed else 'source'
    if mode == 'packed':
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
    moving = {key: [] for key in joints}
    fixed = {}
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
                moving[key].append((v, f, front, interior))
            else:  # Includes disabled parts, seats, switches and neighboring rooms.
                fixed[obj.name] = Mesh(v, f)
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
    def __init__(self, p, parts, fixed):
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
        # Explicit front metadata takes precedence over inferred exterior faces.
        self.front = np.concatenate(front or exterior or faces)
        # Bound point travel by the translation or the outermost hinge arc.
        rest = Mesh(self.v, self.f)
        axes = np.linalg.eigh(np.cov(self.v.T))[1]
        thickness = np.ptp(self.v @ axes, axis=0).min()
        slabs = [part.slab for part in rest.components]
        dominant = .1 * max(area for area, _, _ in slabs)
        if 'displacement' in p:
            delta = np.array(xyz(p['displacement']))
            travel = np.linalg.norm(delta)
            direction = delta / max(travel, 1e-15)
            lo = rest.lo + np.minimum(delta, 0)
            hi = rest.hi + np.maximum(delta, 0)
            for k in np.flatnonzero(intersects(lo, hi, fixed.lo, fixed.hi)):
                slabs.append(fixed.parts[k][1].slab)
        else:
            direction = None
            axis = xyz(p.get('axis', [0, 1, 0]))
            radius = np.linalg.norm(np.cross(self.v - xyz(p['pivot']), axis), axis=1).max()
            travel = radius * abs(p['angle'])
        # Only normal motion crosses a slab. Use the full arc bound for
        # hinges and ignore small fittings relative to the moving panels.
        for area, n, width in slabs:
            speed = 1 if direction is None else abs(n @ direction)
            if area >= dominant and speed > 0:
                thickness = min(thickness, width / speed)
        self.travel = travel
        self.steps = max(MIN_STEPS, math.ceil(travel / max(.5 * thickness, .001)))
        self.poses = {0: rest}
        count = self.steps + 1 if travel else 1
        self.matrices = np.array([motion(p, i / self.steps) for i in range(count)])
        if 'displacement' in p:
            self.bounds = np.array([rest.lo, rest.hi]) + self.matrices[:, None, :3, 3]
        else:
            self.bounds = np.array([(v.min(0), v.max(0)) for v in map(self.points, self.matrices)])
        self.lo = self.bounds[:, 0].min(0)
        self.hi = self.bounds[:, 1].max(0)

    def points(self, m):
        return self.v @ m[:3, :3].T + m[:3, 3]

    def projections(self, axes):
        if 'displacement' in self.p:
            v = self.v @ axes
            return np.array([v.min(0), v.max(0)]) + (self.matrices[:, :3, 3] @ axes)[:, None]
        points = (self.points(m) @ axes for m in self.matrices)
        return np.array([(v.min(0), v.max(0)) for v in points])

    def pose(self, i):
        if i not in self.poses:
            self.poses[i] = Mesh(self.points(self.matrices[i]), self.f)
        return self.poses[i]

    def separates(self, other):
        # A shallow seat must clear within 3 mm, independent of step size.
        t = min(1., 2 * SEATING / self.travel)
        probe = Mesh(self.points(np.array(motion(self.p, t))), self.f)
        return not probe.tree.overlap(other.tree)


def crossing_depth(x, y):
    """Smallest distance to the plane of x on either side of a crossing."""
    n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    d = ((y - x[:, :1]) * n[:, None]).sum(2)
    return np.minimum(d.max(1), -d.min(1)) / np.maximum(np.linalg.norm(n, axis=1), 1e-15)


def contained(a, b):
    # Without a surface crossing, one point suffices for a connected
    # component. Only closed obstacles have a meaningful interior.
    for inner in a.components:
        for outer in b.components:
            if ((inner.lo > outer.lo).all() and (inner.hi < outer.hi).all()
                    and outer.closed and outer.contains(inner.v[0])
                    and not inner.tree.overlap(outer.tree)):
                return True
    return False


def aligned_overlap(a, b):
    # Coplanar sides (e.g. two aligned boxes) need not cross any face
    # planes. Look for a shared interior point beyond the seating allowance.
    lo, hi = np.maximum(a.lo, b.lo), np.minimum(a.hi, b.hi)
    if (hi - lo).min() <= SEATING:
        return False
    point = (lo + hi) / 2
    return all(m.closed and m.tree.find_nearest(point)[3] > SEATING / 2
               and m.contains(point) for m in (a, b))


def check_contacts(s, other, indices, warnings, name):
    # BVH overlap includes contact along a shared edge. A crossing must pass
    # through both triangle planes and beyond the moving part's support plane.
    seated = set()
    grazing = set()
    support = {}
    contact = None
    deep_mount = False
    separating = False
    hinge = 'angle' in s.p and isinstance(other, Mesh)
    if hinge:
        axis = np.array(xyz(s.p.get('axis', [0, 1, 0])))
        pivot = np.array(xyz(s.p['pivot']))
    for i, j in indices:
        a = s.pose(i)
        b = other.pose(j) if j is not None else other
        # A solid already enclosed at rest need never cross a triangle.
        # Entry later in the sweep crosses the enclosing surface.
        if not (i or j) and (contained(a, b) or contained(b, a)):
            return 0, 0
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
        depth = np.minimum(crossing_depth(x, y), crossing_depth(y, x))
        through = (margin > 1e-5) & (depth > 1e-5)
        if not (i or j):
            deep = ((margin > SEATING) & (depth > SEATING)).any()
            # Shallow edge crossings can coexist with deep solid overlap.
            if deep or any(aligned_overlap(u, v) for u in a.components for v in b.components):
                if not hinge:
                    return 0, 0
                # A hinge pin or supporting rail must stay mounted throughout.
                deep_mount = True
            elif through.any():
                separating = ((not s.travel or s.separates(b))
                              and (j is None or not other.travel or other.separates(a)))
                if not separating and not hinge:
                    return 0, 0
            seated.update(faces.ravel())
            for face, distance in zip(faces, margin):
                if distance <= .01:
                    for v in face:
                        support[v] = max(distance, support.get(v, 0.))
            continue
        if separating and through.any():
            distance = i * s.travel / s.steps
            if j:
                distance += j * other.travel / other.steps
            if (distance < 2 * SEATING and np.minimum(depth, margin).max() <= SEATING
                    and all(v in seated for v in faces[through].ravel())):
                continue
        # An isolated tangency is inconclusive. Repeated new contact on
        # adjacent samples means zero clearance, even for coplanar faces.
        if not through.any():
            if deep_mount:
                return 0, 0
            if seated and aligned_overlap(a, b):
                return int(i), int(j or 0)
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
            if all(sum(v in seated and (r <= .02 or depth <= support.get(v, -1) + SEATING)
                       for v in face) >= 2
                   for face, depth, r in zip(faces[through], margin[through], radius)):
                contact = 'MOUNT_CONTACT'
                continue
        return int(i), int(j or 0)
    if deep_mount and (contact != 'MOUNT_CONTACT' or not seated or i != s.steps):
        return 0, 0
    if contact:
        warning = dict(id=s.p['id'], code=contact, other=name)
        if warning not in warnings:
            warnings.append(warning)


def check_static(s, fixed, errors, warnings):
    collisions = {}
    for k in np.flatnonzero(intersects(s.lo, s.hi, fixed.lo, fixed.hi)):
        name, obstacle = fixed.parts[k]
        mask = intersects(s.bounds[:, 0], s.bounds[:, 1], obstacle.lo, obstacle.hi)
        if collisions.get(name) == 0:
            continue
        indices = ((i, None) for i in np.flatnonzero(mask))
        hit = check_contacts(s, obstacle, indices, warnings, name)
        if hit:
            collisions[name] = min(hit[0], collisions.get(name, math.inf))
    for name, step in collisions.items():
        errors.append(dict(id=s.p['id'], code='STATIC_COLLISION', other=name, fraction=step / s.steps))


def front_planes(s):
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
        coplanar = (abs(triangles @ n - h) < .0005).all(1)
        group = triangles[coplanar].reshape(-1, 3)
        side = np.cross(UP, n)
        width, height = np.ptp(s.v @ side), np.ptp(s.v[:, 2])
        # Rank by span so a raised frame still identifies the front. Reject
        # sparse strips such as the aligned end caps of front and rear panels.
        w, z = np.ptp(group @ side), np.ptp(group[:, 2])
        if w < width * .65 or z < height * .65 or area[coplanar].sum() < .2 * w * z:
            continue
        center = group.mean(0)
        fitted = np.linalg.svd(group - center, full_matrices=False)[2][-1]
        for outward in (fitted, -fitted):
            offsets = (s.v - center) @ outward
            if offsets.max() > -offsets.min():
                continue
            # Look at the tip of the projection beyond any raised trim.
            # A full panel projecting past its inner face is not a pull.
            pull = s.v[offsets > max(.005, .5 * offsets.max())]
            handle = False
            if len(pull):
                spans = np.ptp(pull @ side) / width, np.ptp(pull[:, 2]) / height
                handle = max(spans) < .95 and min(spans) < .5
            candidates.append((handle, offsets.max(), w * z, outward, center @ outward))
    # Both faces of a panel can see the same pull. Keep the outer face
    # in each direction, including full-height sides for the enclosure test.
    planes = []
    for handle, _, span, n, h in sorted(candidates, key=lambda c: (not c[0], c[1])):
        if not any(n @ other > .999 for _, _, other, _ in planes):
            planes.append((handle, span, n, h))
    return planes


def tray_and_cavity(s, fixed, n, h, compare_fronts):
    x = np.cross(UP, n)
    depth = h - min(s.v @ n)
    width, height = np.ptp(s.v @ x), np.ptp(s.v[:, 2])

    def mid(v):
        return (v.min() + v.max()) / 2

    center = h * n + mid(s.v @ x) * x + mid(s.v[:, 2]) * UP

    def clearance(direction):
        return sorted(fixed.ray(center + a * width * x, direction) for a in (-.25, 0, .25))[1]

    # The rear and sides face nearby walls, the front faces open space.
    outside = clearance(n) if compare_fronts else 0.
    if depth < .06:
        return False, False, depth, outside

    # Sample the interior footprint, excluding the front and rim. Horizontal
    # strips under the side walls alone must not count as a floor.
    tray = s.pose(0).tree
    grid = np.linspace(-.35, .35, 7)
    covered = 0
    for u in grid:
        for v in grid + .5:
            origin = center + u * width * x - v * depth * n - .51 * height * UP
            normal = tray.ray_cast(origin, UP, .41 * height)[1]
            if normal is not None and abs(normal.z) > .95:
                covered += 1
    if covered < .6 * grid.size ** 2:
        return False, False, depth, outside

    # Measure the actual back, then check side and floor coverage along
    # that depth. A distant room wall alone cannot establish a cavity.
    back = clearance(-n)
    if not math.isfinite(back) or back < depth - .005:
        return False, True, depth, outside
    for direction, span in ((-x, width), (x, width), (-UP, height)):
        hits = [fixed.ray(center - a * back * n, direction) for a in (.25, .5, .75)]
        if sum(d <= span / 2 + 1.5 * depth for d in hits) < 2:
            return False, True, depth, outside
    return True, True, depth, outside


def slide(s, fixed, errors):
    key = s.p['id']
    delta = np.array(xyz(s.p['displacement']))
    travel = np.linalg.norm(delta)
    xy = s.v[:, :2]
    axes = np.linalg.eigh(np.cov(xy.T))[1]
    thickness, span = np.ptp(xy @ axes, axis=0)
    in_plane = (thickness < .2 * min(span, np.ptp(s.v[:, 2]))
                and abs(delta[:2] @ axes[:, 0]) <= .1 * travel)
    if not in_plane and s.p['kind'] not in {'drawer', 'cabinet', 'pullout'}:
        return
    if travel <= .05:
        errors.append(dict(id=key, code='TRIVIAL_SLIDE', travel_m=travel))
    if in_plane:
        return  # Sashes and sliding doors need travel and clearance, but no tray.
    planes = front_planes(s)
    if not planes:
        errors.append(dict(id=key, code='MISSING_TRAY' if thickness < .06 else 'FRONT_UNRESOLVED'))
        return
    options = []
    for handle, face_span, n, h in planes:
        cavity, tray, depth, outside = tray_and_cavity(s, fixed, n, h, len(planes) > 1)
        # Orient independently of the displacement being audited: require
        # valid cavity and open exterior clearance before handle tie-breakers
        # so a small rear bumper inside the carcass cannot invert the front.
        rank = (cavity, outside > .08, handle, outside, face_span)
        options.append((rank, cavity, tray, depth, n))
    _, cavity, tray, depth, n = max(options, key=lambda item: item[0])
    if .05 < travel < .2 * depth:
        errors.append(dict(id=key, code='TRIVIAL_SLIDE', travel_m=travel))
    if not tray:
        errors.append(dict(id=key, code='MISSING_TRAY'))
        return
    if not cavity:
        errors.append(dict(id=key, code='NO_CAVITY'))

    if travel:
        angle = math.degrees(math.acos(np.clip(delta @ n / travel, -1, 1)))
        if angle > 3:
            d = travel * n
            errors.append(dict(id=key, code='SLIDE_INWARD' if angle > 90 else 'SLIDE_OFF_NORMAL',
                               error_deg=angle, suggested_displacement=[d[0], d[2], -d[1]]))


def semantics(s, fixed, errors, floor):
    p = s.p
    if 'displacement' in p:
        slide(s, fixed, errors)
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
    # Some manifests identify appliances only by their label.
    if bottom - floor <= .35 and (p.get('label') or '').casefold() not in {'oven', 'dishwasher'}:
        errors.append(dict(id=p['id'], code='BASE_DROP_FRONT', action='build_pullout_or_disable'))


def audit(cfg, mode='auto'):
    joints = {p['id']: p for p in cfg.get('props', [])
              if p['kind'] not in {'switch', 'player', 'motor'} and not p.get('fixture')
              and ('angle' in p or 'displacement' in p)
              and (p.get('objects') or p.get('angle') or any(p.get('displacement', [])))}
    errors, warnings = [], []
    result = dict(joints=len(joints), samples=MIN_STEPS + 1, errors=errors, warnings=warnings, pairs=0)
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
            # Neither the runtime nor the baker applies linked transforms.
            mate = joints.get(p['coupled']) if isinstance(p.get('coupled'), str) else None
            valid = mate and mate is not p and mate.get('coupled') == key
            if valid and 'parentJoint' in p:
                valid = p['parentJoint'] == mate['id'] and 'parentJoint' not in mate
            diagnostics = warnings if valid else errors
            diagnostics.append(dict(id=key, code='UNSUPPORTED_DEPENDENCY', motion='independent'))
        sweep = Sweep(p, moving[key], fixed)
        sweeps.append(sweep)
        result['samples'] = max(result['samples'], sweep.steps + 1)

    for index, s in enumerate(sweeps):
        key = s.p['id']
        semantics(s, fixed, errors, floors.get(s.p.get('room'), 0.))
        check_static(s, fixed, errors, warnings)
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
            hit = check_contacts(s, b, zip(*np.nonzero(mask)), warnings, b.p['id'])
            if hit:
                errors.append(dict(id=key, code='PAIR_COLLISION', other=b.p['id'],
                                   fractions=[hit[0] / s.steps, hit[1] / b.steps]))
        s.poses.clear()  # No further pair can reference this sweep.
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
    print(json.dumps({k: report[k] for k in ('passed', 'joints', 'samples', 'pairs')}))
    if not report['passed']:
        raise ValueError('Inspect joint_audit.json for failed articulations')

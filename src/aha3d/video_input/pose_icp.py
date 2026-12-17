"""Bounded source-based floor-supported pose proposals before geometry review."""
from itertools import combinations
from pathlib import Path
import os
import re
import tempfile

import numpy as np

from aha3d.io import file_record, file_snapshot, read, write
from aha3d.video_input import depth_review


BATCH_OBJECTS = 4
MAX_VIEWS = 6
GRID_WIDTH = 240
MIN_POINTS = 80
MAX_SHIFT = .22
ROBUST_SCALE = .025


def jobs(data, index, authored, blocked=(), *, max_views=MAX_VIEWS):
    """Use source views with an accepted mask, matching calibration and stable ID."""
    declarations = {o['id']: o for o in authored if o.get('furniture')}
    output = []
    for obj in index.get('objects', []):
        identity = obj['id']
        if (identity not in declarations or identity in blocked or not re.fullmatch(r'[a-z0-9_]+', identity)
                or (not obj.get('explicit_target_mapping') and obj.get('semantic_class') != declarations[identity]['semantic_class'])):
            continue
        views = []
        for v in obj['views']:
            slot = v['slot']
            if (v.get('mask_status') != 'accepted' or not v.get('points') or not v.get('mask_npz')
                    or not v.get('mask_key') or (v.get('visible_geometry') or {}).get('point_count', 0) < MIN_POINTS
                    or not 0 <= slot < len(data.frames) or v['source_frame'] != data.frames[slot]['source_frame']
                    or not np.allclose(v['K'], data.K(slot), atol=.03)
                    or not np.allclose(v['c2w'], data.pose(slot), atol=2e-4)):
                continue
            views.append(dict(slot=slot, frame=v['source_frame'], K=v['K'], c2w=v['c2w'],
                              photo=data.frames[slot]['path'], timeline=data.frames[slot]['timeline_frame'],
                              points=v['points'], mask=v['mask_npz'], key=v['mask_key']))
        if len(views) >= 2:
            # Keep views distributed through the sequence when the source inventory is large.
            views.sort(key=lambda v: v['slot'])
            if max_views is not None and len(views) > max_views:
                views = [views[i] for i in np.linspace(0, len(views)-1, max_views).round().astype(int)]
            output.append(dict(id=identity, views=views))
    return sorted(output, key=lambda o: (-len(o['views']), o['id']))


def project(points, view, size, grid):
    pose, K = np.asarray(view['c2w']), np.asarray(view['K'])
    xyz = (points - pose[:3, 3]) @ pose[:3, :3]
    z = xyz[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = ((xyz @ K.T)[:, :2] / z[:, None]) * (np.asarray(grid) / size)
    inside = (z > 0) & np.isfinite(uv).all(1) & (uv >= 0).all(1) & (uv < grid).all(1)
    return inside, np.floor(uv[inside]).astype(int), z


def sample_mask(view, grid):
    with np.load(view['mask'], allow_pickle=False) as archive:
        mask = archive[view['key']].astype(bool)
    w, h = grid
    y = ((np.arange(h) + .5) * mask.shape[0] / h).astype(int)
    x = ((np.arange(w) + .5) * mask.shape[1] / w).astype(int)
    return mask[np.ix_(y, x)]


def observed_view(view, size, grid, dense_depth):
    from scipy.ndimage import binary_dilation, binary_erosion

    with np.load(view['points'], allow_pickle=False) as record:
        points = record['xyz']
        confidence = record.get('confidence', np.ones(len(points))).reshape(-1)
        valid = (np.isfinite(points).all(1) & np.isfinite(confidence) & (confidence > .5)
                 & record.get('non_edge', np.ones(len(points), bool)).reshape(-1).astype(bool))
    points, confidence = points[valid], confidence[valid]
    mask = sample_mask(view, grid)
    inside, xy, z = project(points, view, size, grid)
    own = binary_dilation(mask, iterations=2)
    x, y = xy.T
    keep = np.flatnonzero(inside)[own[y, x]]
    points, confidence = points[keep], confidence[keep]
    if dense_depth is None:
        inside, xy, z = project(points, view, size, grid)
        depth = np.full(grid[::-1], np.inf)
        x, y = xy.T
        np.minimum.at(depth, (y, x), z[inside])
    else:
        depth = np.where(dense_depth[1], dense_depth[0], np.inf)
    return dict(view, xyz=points, confidence=confidence, dilated=own,
                interior=binary_erosion(mask), depth=depth)


def consistency(points, target, size, grid):
    """Return mutual evidence and definite conflicts. Behind surfaces are unknown."""
    inside, xy, z = project(points, target, size, grid)
    x, y = xy.T
    ref = target['depth'][y, x]
    z = z[inside]
    tolerance = np.maximum(.035, .03 * z)
    valid = np.isfinite(ref)
    support = np.zeros(len(points), bool)
    conflict = support.copy()
    support[inside] = valid & target['dilated'][y, x] & (np.abs(z - ref) <= tolerance)
    conflict[inside] = valid & (
        (~target['dilated'][y, x] & (z <= ref + tolerance))
        | (target['interior'][y, x] & (z < ref - tolerance)))
    return support, conflict


def consistent_views(views, size, grid):
    """A unique maximal group of reciprocally supported physical observations."""
    pairs = {(i, j): consistency(views[i]['xyz'], views[j], size, grid)
             for i in range(len(views)) for j in range(len(views)) if i != j}
    for count in range(len(views), 1, -1):
        groups = [group for group in combinations(range(len(views)), count)
                  if all(pairs[i, j][0].sum() >= max(20, .04 * len(views[i]['xyz']))
                         for i in group for j in group if i != j)]
        if groups:
            break
    else:
        return []
    if len(groups) != 1:
        return []
    return [views[i] for i in groups[0]]


def filter_points(views, size, grid):
    """Use only fitting views to filter points used by the optimizer."""
    result = []
    for i, view in enumerate(views):
        evidence = [consistency(view['xyz'], other, size, grid)
                    for j, other in enumerate(views) if j != i]
        supported = np.logical_or.reduce([e[0] for e in evidence])
        conflicted = np.logical_or.reduce([e[1] for e in evidence])
        keep = supported | ~conflicted
        if keep.sum() < MIN_POINTS:
            return []
        result.append(dict(view, xyz=view['xyz'][keep], confidence=view['confidence'][keep],
                           supported=int(supported.sum()), removed=int((~keep).sum())))
    return result


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


PLANE_POLICY = 'explicit_contact_plane_v1'


def constraint_spec(value):
    """Agent-selected world support plane and root-local outward contact face."""
    required = {'plane', 'contact', 'support', 'rationale', 'mode'}
    if isinstance(value, dict): value = dict(value, allow_rotation=value.get('allow_rotation', True))
    if not isinstance(value, dict) or required - value.keys() or set(value) - required - {'max_translation', 'max_rotation_deg', 'allow_rotation'}:
        raise ValueError('Each constraint requires plane{origin,normal}, contact{surface_id,object_name,point_local,normal_local}, support{root_id,reference}, rationale and mode; optional allow_rotation (default true), max_translation/max_rotation_deg')
    for key, keys in [('plane', {'origin','normal'}), ('contact', {'surface_id','object_name','point_local','normal_local'}),
                      ('support', {'root_id','reference'})]:
        if not isinstance(value[key], dict) or set(value[key]) != keys:
            raise ValueError('Invalid constraint ' + key + '; expected exact fields ' + ', '.join(sorted(keys)))
    if value['mode'] not in ('lock_current_offset', 'align_contact') or type(value['allow_rotation']) is not bool:
        raise ValueError('Constraint mode must be lock_current_offset or align_contact; allow_rotation must be boolean')
    for text in [value['rationale'], value['contact']['surface_id'],value['contact']['object_name'], *value['support'].values()]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Constraint contact object, support root/reference and rationale must be nonempty strings')
    def vector(v, normal=False):
        if not isinstance(v, list) or len(v) != 3 or any(type(x) not in (int,float) or not np.isfinite(x) for x in v):
            raise ValueError('Constraint points/normals require three finite numbers')
        a = np.asarray(v, float)
        if normal:
            if np.linalg.norm(a) < 1e-9: raise ValueError('Constraint normal cannot be zero')
            a /= np.linalg.norm(a)
        return a.tolist()
    shift = value.get('max_translation', MAX_SHIFT)
    yaw = value.get('max_rotation_deg', 30. if value['allow_rotation'] else 0.)
    if type(shift) not in (int,float) or not np.isfinite(shift) or shift <= 0:
        raise ValueError('max_translation must be finite and positive, in scene units')
    if type(yaw) not in (int,float) or not np.isfinite(yaw) or not 0 <= yaw <= 180 or (not value['allow_rotation'] and yaw != 0):
        raise ValueError('max_rotation_deg must be finite 0..180, and exactly0 when rotation is locked')
    return dict(plane=dict(origin=vector(value['plane']['origin']),normal=vector(value['plane']['normal'],True)),
        contact=dict(surface_id=value['contact']['surface_id'],object_name=value['contact']['object_name'],point_local=vector(value['contact']['point_local']),
                     normal_local=vector(value['contact']['normal_local'],True)), support=dict(value['support']),
        rationale=value['rationale'],mode=value['mode'],allow_rotation=value['allow_rotation'],
        max_translation=float(shift),max_rotation_deg=float(yaw))


def plane_frame(normal):
    n = np.asarray(normal, float); n /= np.linalg.norm(n)
    seed = np.eye(3)[np.argmin(np.abs(n))]
    u = seed - n * np.dot(seed,n); u /= np.linalg.norm(u)
    return np.column_stack([u,np.cross(n,u),n])


def align_vectors(source, target):
    a,b = map(lambda x: np.asarray(x,float)/np.linalg.norm(x), (source,target))
    cross = np.cross(a,b); cosine = float(np.clip(a@b,-1,1))
    if cosine < -1+1e-10:
        axis = plane_frame(a)[:,0]
        return 2*np.outer(axis,axis)-np.eye(3)
    skew = np.array([[0,-cross[2],cross[1]],[cross[2],0,-cross[0]],[-cross[1],cross[0],0]])
    return np.eye(3)+skew+skew@skew/max(1e-12,1+cosine)


def plane_context(spec, root, triangles):
    spec = constraint_spec(spec); root = np.asarray(root,float)
    n,o = np.asarray(spec['plane']['normal']),np.asarray(spec['plane']['origin'])
    anchor = root[:3,:3]@spec['contact']['point_local']+root[:3,3]
    normal = np.linalg.solve(root[:3,:3].T,spec['contact']['normal_local']); normal /= np.linalg.norm(normal)
    baseline = np.eye(4)
    offset = float((anchor-o)@n)
    if spec['mode'] == 'align_contact':
        baseline[:3,:3] = align_vectors(normal,-n)
        baseline[:3,3] = anchor-offset*n-baseline[:3,:3]@anchor
    moved = np.asarray(triangles).reshape(-1,3)@baseline[:3,:3].T+baseline[:3,3]
    Q=plane_frame(n); local=(moved-o)@Q
    pivot=Q@((local.min(0)+local.max(0))/2)+o
    return dict(policy=PLANE_POLICY,spec=spec,baseline_transform=baseline.tolist(),
        contact_anchor_world=anchor.tolist(),contact_normal_world=normal.tolist(),
        normal_offset_before=offset,normal_offset_expected=0. if spec['mode']=='align_contact' else offset,
        baseline_pivot_world=pivot.tolist())


def rigid_transform(value):
    try:
        a=np.asarray(value,float)
        return bool(a.shape==(4,4) and np.isfinite(a).all() and np.allclose(a[3],[0,0,0,1],atol=1e-8,rtol=0)
            and np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),atol=1e-7,rtol=0)
            and np.isclose(np.linalg.det(a[:3,:3]),1.,atol=1e-7,rtol=0))
    except (ValueError,TypeError): return False


def plane_transform_valid(value, context):
    if not rigid_transform(value) or context.get('policy') != PLANE_POLICY: return False
    try:
        spec=constraint_spec(context['spec']); move=np.asarray(value,float)
        delta=move@np.linalg.inv(context['baseline_transform']); n=np.asarray(spec['plane']['normal'])
        Q=plane_frame(n); pivot=np.asarray(context['baseline_pivot_world']); d=delta[:3,:3]@pivot+delta[:3,3]-pivot
        R=Q.T@delta[:3,:3]@Q; angle=float(np.rad2deg(np.arctan2(R[1,0],R[0,0])))
        return bool(np.allclose(delta[:3,:3]@n,n,atol=1e-7,rtol=0) and abs(d@n)<1e-7
            and np.max(np.abs(d@Q[:,:2])) <= spec['max_translation']+1e-7
            and abs(angle) <= spec['max_rotation_deg']+1e-7
            and (spec['allow_rotation'] or np.allclose(delta[:3,:3],np.eye(3),atol=1e-7,rtol=0)))
    except (ValueError,TypeError,KeyError,np.linalg.LinAlgError): return False


def solve_plane(triangles, context, views):
    """Solve only in agent-selected plane coordinates; no implicit world-floor snap."""
    spec=context['spec']; Q=plane_frame(spec['plane']['normal']); origin=np.asarray(spec['plane']['origin'])
    baseline=np.asarray(context['baseline_transform']); mesh=np.asarray(triangles)@baseline[:3,:3].T+baseline[:3,3]
    local=(mesh-origin)@Q
    observed=[]
    for view in views:
        pose=np.asarray(view['c2w']); camera=np.eye(4); camera[:3,:3]=Q.T@pose[:3,:3];camera[:3,3]=(pose[:3,3]-origin)@Q
        observed.append(dict(view,xyz=(view['xyz']-origin)@Q,c2w=camera.tolist()))
    fit=solve(local,float(local[...,2].min()),observed,max_shift=spec['max_translation'],max_yaw_deg=spec['max_rotation_deg'])
    if fit is None:
        if spec['mode']!='align_contact' or np.allclose(baseline,np.eye(4),atol=1e-8,rtol=0): return None
        before=visible_surface_cost(triangles,views,require_support=False)
        after=visible_surface_cost(mesh,views)
        if not np.isfinite(after): return None
        return dict(transform=baseline.tolist(),constraint=context,translation_xy=[0.,0.],yaw_deg=0.,
            rotation_about_normal_deg=0.,in_plane_translation=[0.,0.],before=before,after=after,
            yaw_ambiguous=False,baseline_only=True,objective_improved=bool(after < before and not np.isclose(after,before)),
            objective_baseline='Original geometry versus explicitly requested contact alignment; visibility-weighted pseudo objective, not GT')
    frame=np.eye(4);frame[:3,:3]=Q;frame[:3,3]=origin
    fit['transform']=(frame@np.asarray(fit['transform'])@np.linalg.inv(frame)@baseline).tolist()
    fit.update(constraint=context,rotation_about_normal_deg=fit['yaw_deg'],in_plane_translation=fit['translation_xy'],
               objective_baseline='Explicit contact baseline, then visibility-weighted pseudo ICP; not GT')
    if not plane_transform_valid(fit['transform'],context):
        raise ValueError('Plane ICP produced a transform outside declared degrees of freedom')
    return fit


def visible_surface_cost(triangles, views, *, require_support=True):
    """Same robust/front-facing correspondence definition used by solve, in world frame.

    Used only to admit an alignment-only correction when it improves the original
    evidence; every fit view must retain actual supported correspondences.
    """
    from scipy.spatial import cKDTree
    surface,normals=surface_samples(np.asarray(triangles))
    tree=cKDTree(surface);values=[]
    for view in views:
        points=view['xyz']
        _,indices=np.unique(np.floor(points/.012).astype(int),axis=0,return_index=True)
        indices=indices[np.linspace(0,len(indices)-1,min(len(indices),1600)).round().astype(int)]
        points=points[indices];weight=view['confidence'][indices]
        distance,found=tree.query(points,k=8)
        rays=np.asarray(view['c2w'])[:3,3]-surface[found]
        front=np.einsum('nki,nki->nk',rays,normals[found])>.025*np.linalg.norm(rays,axis=2)
        distance=np.where(front.any(1),distance[np.arange(len(points)),np.argmax(front,axis=1)],.16)
        if require_support and np.count_nonzero(distance<.14)<20: return np.inf
        values.append(np.average(np.sqrt(1+(np.minimum(distance,.16)/ROBUST_SCALE)**2)-1,weights=weight))
    return float(np.mean(values)) if values else np.inf


def surface_samples(triangles):
    return _surface_samples(triangles)[:2]


def _surface_samples(triangles, groups=None):
    rng = np.random.default_rng(11)
    ab, ac = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    normals = np.cross(ab, ac)
    area = np.linalg.norm(normals, axis=1)
    weight = area.copy()
    if groups is not None:
        for group in np.unique(groups):
            member = groups == group
            if area[member].sum() > 0:
                weight[member] /= area[member].sum()
    index = rng.choice(len(area), 24000, p=weight / weight.sum())
    uv = rng.random((len(index), 2))
    reverse = uv.sum(1) > 1
    uv[reverse] = 1 - uv[reverse]
    points = triangles[index, 0] + ab[index] * uv[:, :1] + ac[index] * uv[:, 1:]
    return points, normals[index] / area[index, None], None if groups is None else groups[index]


def solve(triangles, floor, views, *, max_shift=MAX_SHIFT, max_yaw_deg=180., groups=None):
    from scipy.optimize import least_squares
    from scipy.spatial import cKDTree

    vertices = triangles.reshape(-1, 3)
    pivot = (vertices.min(0) + vertices.max(0)) / 2
    dz = floor - vertices[:, 2].min()
    surface, normals, sample_groups = _surface_samples(triangles - pivot, groups)
    tree = cKDTree(surface)
    samples = []
    for v in views:
        points = v['xyz']
        _, indices = np.unique(np.floor(points / .012).astype(int), axis=0, return_index=True)
        indices = indices[np.linspace(0, len(indices)-1, min(len(indices), 1600)).round().astype(int)]
        confidence = v['confidence'][indices]
        samples.append((points[indices] - pivot, confidence / confidence.sum(),
                        np.asarray(v['c2w'])[:3, 3] - pivot))

    def shift(params, z=dz):
        return np.array([params[0], params[1], z])

    def correspond(params, sample, z=dz, visible=True):
        points, _, eye = sample
        R = rotation(params[2])
        d, indices = tree.query((points - shift(params, z)) @ R, k=8 if visible else 1)
        if not visible:
            return d
        rays = (eye - shift(params, z)) @ R - surface[indices]
        front = np.einsum('nki,nki->nk', rays, normals[indices]) > .025 * np.linalg.norm(rays, axis=2)
        match = np.argmax(front, axis=1)
        rows = np.arange(len(points))
        return np.where(front.any(1), d[rows, match], .16), indices[rows, match]

    def balanced(weight, indices, distance):
        if sample_groups is None:
            return weight
        weight = weight.copy()
        total = weight.sum()
        matched = sample_groups[indices]
        for group in np.unique(matched):
            member = (matched == group) & (distance < .14)
            # Cap upweighting for a thin part with few reliable correspondences.
            if member.sum() >= 20:
                weight[member] /= max(.1, weight[member].sum() / total)
        return weight

    def cost(params, z=dz, visible=True, require_support=False):
        total = []
        for sample in samples:
            found = correspond(params, sample, z, visible)
            d = np.minimum(found[0] if visible else found, .16)
            if require_support and np.count_nonzero(d < .14) < 20:
                return np.inf
            weight = balanced(sample[1], found[1], d) if visible else sample[1]
            total.append(np.average(np.sqrt(1 + (d / ROBUST_SCALE)**2) - 1, weights=weight))
        return float(np.mean(total))

    starts = []
    step = min(max_yaw_deg, 30.)
    seed_angles = [0.] if max_yaw_deg == 0 else np.arange(-max_yaw_deg, max_yaw_deg, step)
    seed_shift = min(max_shift * .8, .12)
    for deg in seed_angles:
        yaw = np.deg2rad(deg)
        starts.append(min((cost((x, y, yaw), visible=False), (x, y, yaw))
                          for x in (-seed_shift, 0., seed_shift) for y in (-seed_shift, 0., seed_shift)))
    zero = np.zeros(3)
    floor_before = cost(zero)
    solutions = []
    for seed in [zero, *(params for _, params in sorted(starts)[:5])]:
        p = np.array(seed, dtype=float)
        best = None
        low_yaw, high_yaw = p[2] - .52, p[2] + .52
        if max_yaw_deg < 180.:
            limit = np.deg2rad(max_yaw_deg)
            low_yaw, high_yaw = max(-limit, low_yaw), min(limit, high_yaw)
        if max_yaw_deg == 0:
            low_yaw, high_yaw = -1e-12, 1e-12
        bounds = ([-max_shift, -max_shift, low_yaw], [max_shift, max_shift, high_yaw])
        for _ in range(14):
            pairs = []
            for sample in samples:
                distance, index = correspond(p, sample)
                good = distance < .14
                if good.sum() < 20:
                    break
                points, weight, _ = sample
                weight = balanced(weight, index, distance)[good]
                w = np.sqrt(weight * 1000 / weight.sum())
                pairs.append((surface[index[good]], normals[index[good]], points[good], w))
            if len(pairs) != len(samples):
                break

            def residual(params):
                R = rotation(params[2])
                rows = []
                for source, normal, target, weight in pairs:
                    delta = source @ R.T + shift(params) - target
                    rows.extend((weight * np.einsum('ij,ij->i', delta, normal @ R.T),
                                 (.25 * weight[:, None] * delta).ravel()))
                return np.concatenate(rows)

            update = least_squares(residual, p, bounds=bounds, loss='soft_l1',
                                   f_scale=ROBUST_SCALE, max_nfev=12).x
            value = cost(update, require_support=True)
            if not np.isfinite(value):
                break
            if best is None or value < best[0]:
                best = value, update
            if np.linalg.norm(update - p) < 5e-5:
                break
            p = update
        if best is not None:
            solutions.append(best)
    if not solutions:
        return None
    before = cost(zero, z=0.)
    after, p = min(solutions, key=lambda result: result[0])
    if max_yaw_deg == 0:
        p[2] = 0.
        after = cost(p, require_support=True)
    yaw = float(np.rad2deg(np.arctan2(np.sin(p[2]), np.cos(p[2]))))
    M = np.eye(4)
    M[:3, :3] = rotation(p[2])
    M[:3, 3] = pivot + shift(p) - M[:3, :3] @ pivot
    ambiguous = any(value <= after + max(.02, .08 * after)
                    and abs(np.arctan2(np.sin(alt[2]-p[2]), np.cos(alt[2]-p[2]))) >= np.deg2rad(30)
                    for value, alt in solutions)
    return dict(transform=M.tolist(), translation_xy=p[:2].tolist(), yaw_deg=yaw, before=before,
                after=after, yaw_ambiguous=bool(ambiguous),
                objective_improved=bool(after < floor_before and not np.isclose(after,floor_before)),
                translation_bound_reached=bool(np.max(np.abs(p[:2])) >= max_shift-.001))


def propose(job, mesh, floor, size, grid, depth, constraint=None):
    from scipy.spatial import cKDTree

    vertices = mesh.reshape(-1, 3)
    extent = vertices.max(0) - vertices.min(0)
    center = (vertices.max(0) + vertices.min(0)) / 2
    tree = cKDTree(surface_samples(mesh)[0])
    admission_tree=tree
    if constraint:
        B=np.asarray(constraint['baseline_transform'])
        aligned=mesh@B[:3,:3].T+B[:3,3]
        admission_tree=cKDTree(surface_samples(aligned)[0])
        tangent=(aligned.reshape(-1,3)-constraint['spec']['plane']['origin'])@plane_frame(constraint['spec']['plane']['normal'])
        extent=np.ptp(tangent,axis=0)
        center=np.asarray(constraint['baseline_pivot_world'])
    views = []
    for v in job['views']:
        observed = observed_view(v, size, grid, depth.get(v['slot']))
        if len(observed['xyz']) >= MIN_POINTS:
            views.append(observed)
    views = consistent_views(views, size, grid)
    if len(views) < 2:
        return None
    for view in views:
        points = view['xyz']
        if np.median(admission_tree.query(points[::max(1,len(points)//800)])[0]) >= min(.18,.4*max(extent[:2])):
            return None

    def angle(a, b):
        a, b = np.asarray(a['c2w'])[:3, 3]-center, np.asarray(b['c2w'])[:3, 3]-center
        return float(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b)))

    pair = max(combinations(range(len(views)), 2), key=lambda ij: angle(views[ij[0]], views[ij[1]]))
    held = next((i for i in range(len(views)) if i not in pair), None)
    training = filter_points([v for i,v in enumerate(views) if i != held], size, grid)
    fit = ((solve_plane(mesh, constraint, training) if constraint else solve(mesh, floor, training))
           if training else None)
    if fit:
        move = np.asarray(fit['transform'])
        baseline = np.asarray(constraint['baseline_transform']) if constraint else np.eye(4)
        if constraint is None:
            baseline[:3,3] = [0., 0., floor - vertices[:,2].min()]

        def point_p90(view):
            points = view['xyz']
            before = np.percentile(tree.query(points)[0], 90)
            floor_only = np.percentile(tree.query((points-baseline[:3,3])@baseline[:3,:3])[0], 90)
            after = np.percentile(tree.query((points-move[:3,3]) @ move[:3,:3])[0], 90)
            return [float(before), float(floor_only), float(after)]

        fit['pose_checks'] = [dict(frame=v['frame'], p90=point_p90(v)) for v in training]
        improved = {v['frame'] for v in fit['pose_checks'] if v['p90'][2] < v['p90'][1]}
        pair = max(combinations(training, 2),
                   key=lambda ab: (sum(v['frame'] in improved for v in ab), angle(*ab)))
        fit['review_baseline_deg'] = float(np.rad2deg(angle(*pair)))
        if held is not None:
            fit['held_out_p90'] = point_p90(views[held])
        checks = {v['frame'] for v in pair}
        if held is not None:
            checks.add(views[held]['frame'])
        fit.update(id=job['id'], fit_frames=[v['frame'] for i, v in enumerate(views) if i != held],
                   held_out=views[held]['frame'] if held is not None else None,
                   reprojection=[dict(frame=v['frame'], supported=v['supported'], removed=v['removed']) for v in training],
                   excluded_frames=sorted({v['frame'] for v in job['views']} - {v['frame'] for v in views}),
                   views=[dict({k:v[k] for k in ('slot','frame','photo','timeline','mask','key','K','c2w')},
                               show=v['frame'] in checks) for v in views])
    return fit


def pose_selectable(fit):
    """Only transform integrity controls applicability; scores stay advisory."""
    transform=fit.get('transform')
    return (plane_transform_valid(transform, fit['constraint']) if fit.get('constraint')
            else rigid_floor_transform(transform))


def review_cards(out, proposals, filename='comparison.jpg'):
    from PIL import Image, ImageDraw, ImageOps
    from scipy.ndimage import binary_dilation, binary_erosion

    rows = []
    for fit in proposals:
        fit['checks'] = []
        distances = {view['frame']:view['p90'] for view in fit['pose_checks']}
        if 'held_out_p90' in fit:
            distances[fit['held_out']] = fit['held_out_p90']
        with np.load(out / ('preview_' + fit['id'] + '.npz'), allow_pickle=False) as images:
            for v in fit['views']:
                key = str(v['slot'])
                before, after = images['before_' + key], images['after_' + key]
                mask = sample_mask(v, before.shape[::-1])
                coverage = [float(np.count_nonzero(mask & visible) / max(1, mask.sum()))
                            for visible in (before, after)]
                fit['checks'].append(dict(frame=v['frame'], source_coverage=coverage))
                if not v['show']:
                    continue
                y, x = np.nonzero(mask | before | after)
                if not len(x):
                    continue
                h, w = mask.shape
                box = (max(0,x.min()-8), max(0,y.min()-8), min(w,x.max()+9), min(h,y.max()+9))
                with Image.open(v['photo']) as src:
                    photo = np.asarray(src.convert('RGB').resize((w,h)))
                panels = []
                for candidate in (before, after):
                    pixels = photo.copy()
                    # Keep both one-pixel boundaries legible in a cropped contact sheet.
                    edge = candidate & ~binary_erosion(candidate)
                    pixels[binary_dilation(edge)] = (255, 155, 35)
                    pixels[mask & ~binary_erosion(mask)] = (25, 220, 240)
                    panels.append(Image.fromarray(pixels).crop(box))
                p, floor, q = distances[v['frame']]
                label = '{} #{}{}  P90 {:.1f} / {:.1f} / {:.1f}'.format(
                    fit['id'], v['frame'], ' held-out' if v['frame']==fit['held_out'] else '', 100*p, 100*floor, 100*q)
                rows.append((label, panels))
        fit['selectable'] = pose_selectable(fit)
    if not rows:
        return None
    width, height = 238, 176
    columns = 2
    sheet = Image.new('RGB', (columns * (2*width+10), ((len(rows)+1)//2)*(height+28)+38), '#f2f4f6')
    draw = ImageDraw.Draw(sheet)
    draw.text((6,4), 'Pose candidates   Left: original   Right: fitted   Cyan: source mask   Orange: visible model', fill='#16242a')
    draw.text((6,19), 'P90: original / constraint baseline / fitted (scene units x100)' if any(p.get('constraint') for p in proposals)
              else 'P90 shows original / floor-only / fitted (scene units x100)', fill='#16242a')
    for i, (label, panels) in enumerate(rows):
        x, y = (i%columns)*(2*width+10)+4, (i//columns)*(height+28)+38
        draw.text((x,y+4), label, fill='#16242a')
        for j, panel in enumerate(panels):
            panel = ImageOps.contain(panel, (width-4, height), Image.Resampling.LANCZOS)
            sheet.paste(panel, (x+j*width+(width-panel.width)//2,y+22))
    sheet.save(out/filename, quality=93)
    return filename


def rigid_floor_transform(value):
    """Admit finite translation plus world-Z yaw only; never scale or tilt."""
    try:
        move = np.asarray(value, dtype=float)
    except (ValueError, TypeError):
        return False
    return bool(move.shape == (4, 4) and np.isfinite(move).all()
                and np.allclose(move[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
                and np.allclose(move[:3, :3].T @ move[:3, :3], np.eye(3), atol=1e-7, rtol=0)
                and np.isclose(np.linalg.det(move[:3, :3]), 1., atol=1e-7, rtol=0)
                and np.allclose(move[2, :3], [0, 0, 1], atol=1e-7, rtol=0)
                and np.allclose(move[:3, 2], [0, 0, 1], atol=1e-7, rtol=0))


def application_state(triangles, root, saved_triangles, saved_root, transform, *, constraint=None):
    """Bind to actual evaluated geometry and detect replay without stacking moves.

    File metadata is checked separately. Numeric triangle/root comparisons are
    the existing mesh-and-pose compatibility check, not a source-fidelity claim.
    """
    if not (plane_transform_valid(transform, constraint) if constraint else rigid_floor_transform(transform)):
        return 'invalid_transform'
    triangles, saved_triangles = np.asarray(triangles), np.asarray(saved_triangles)
    root, saved_root = map(np.asarray, (root, saved_root))
    transform = np.asarray(transform, dtype=float)
    if triangles.shape != saved_triangles.shape or root.shape != (4, 4) or saved_root.shape != (4, 4):
        return 'stale'

    def same(mesh, matrix):
        return (np.allclose(triangles, mesh, atol=1e-5, rtol=0)
                and np.allclose(root, matrix, atol=1e-5, rtol=0))

    # Identity transforms also count as applied and require no scene mutation.
    moved = saved_triangles @ transform[:3, :3].T + transform[:3, 3]
    if same(moved, transform @ saved_root):
        return 'already_applied'
    return 'ready' if same(saved_triangles, saved_root) else 'stale'


def support_surface_order(surfaces, assembly, up):
    """Rank useful numeric contact candidates without choosing or renaming a face."""
    up = np.asarray(up, dtype=float)
    if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) < 1e-8:
        raise ValueError('Support candidate ranking needs a finite working up direction')
    up = up / np.linalg.norm(up)
    heights = np.asarray(assembly, dtype=float).reshape(-1, 3) @ up
    bottom, top = float(heights.min()), float(heights.max())
    span = max(top-bottom, .001)
    ranked = []
    for face in surfaces:
        alignment = float(np.asarray(face['normal_world']) @ up)
        relative_height = float((np.asarray(face['point_world']) @ up-bottom)/span)
        outer = face['outer_supporting_plane']
        downward = outer and alignment < -.7
        upward = outer and alignment > .7
        priority = 0 if downward else 1 if upward else 2 if outer else 3
        reason = ('downward outer surface near the assembly bottom' if downward else
                  'upward outer support surface' if upward else
                  'other outer surface; inspect for wall/side support' if outer else
                  'interior/non-supporting plane; fallback only')
        ranked.append(dict(face, support_priority=priority, relative_height=relative_height,
            up_alignment=alignment, selection_reason=reason))
    return sorted(ranked, key=lambda f: (f['support_priority'],
        f['relative_height'] if f['support_priority'] == 0 else -f['relative_height'],
        -f['area_scene_units_squared'], f['surface_id']))


def inspect_contacts(config, scene, object_ids, out, *, offset=0, limit=12, selection='all', working_up=None, components=None):
    """Read-only numeric face catalog for an explicit subsequent agent choice."""
    from aha3d.video_input.geometry_review import process
    if (not isinstance(object_ids,list) or not object_ids
            or any(not isinstance(v,str) or not v.strip() for v in object_ids)
            or len(set(object_ids))!=len(object_ids)):
        raise ValueError('inspect_pose_contacts needs distinct object_ids for target and support roots')
    if type(offset) is not int or offset<0 or type(limit) is not int or limit<1:
        raise ValueError('Contact face pagination requires offset>=0 and positive limit; use next_offset for more')
    if components is not None and (not isinstance(components, dict) or set(components)-set(object_ids)
            or any(not isinstance(v,list) or not v or any(not isinstance(n,str) or not n for n in v) or len(set(v))!=len(v) for v in components.values())):
        raise ValueError('components must map requested root IDs to distinct existing descendant names')
    if selection not in ('all', 'support_candidates'):
        raise ValueError('Contact selection must be all or support_candidates')
    if selection == 'support_candidates':
        if working_up is None:
            raise ValueError('Support candidates require an accepted working up direction')
        up = np.asarray(working_up, dtype=float)
        if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) < 1e-8:
            raise ValueError('Support candidate ranking needs a finite working up direction')
        working_up = (up / np.linalg.norm(up)).tolist()
    scene=Path(scene).resolve();out=Path(out).resolve();before=file_snapshot(scene);out.mkdir()
    write(out/'input.json',dict(object_ids=object_ids,offset=offset,limit=limit,policy=PLANE_POLICY,
        selection=selection, working_up=working_up, components=components))
    command=[config['runtime']['blender'],'-b',str(scene),'-t','4','--disable-autoexec','--python-exit-code','1',
             '-P',str(Path(__file__).with_name('pose_icp_blender.py')),'--','contacts',str(out)]
    process(command,out/'contacts.log',env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(Path(__file__).resolve().parents[2])),
            timeout=config.get('blender_timeout',2400))
    if file_snapshot(scene)!=before:raise ValueError('Contact inspection source scene changed')
    return dict(read(out/'contacts.json'),source_scene_unchanged=True,scene_saved=False)


def prepare(config, data, index, authored, scene, out, supported=(), *, constraints=None):
    """Refit this saved scene, processing the entire qualified source cohort.

    Every rebuilt scene needs a distinct output directory. Reuse of an intact
    receipt is allowed only with the same scene/source/code metadata binding.
    Batches bound Blender/preview work; they never limit total object admission.
    """
    from aha3d.video_input.geometry_review import process

    declarations = authored
    if constraints is not None:
        if not isinstance(constraints,dict) or set(constraints) != {o['id'] for o in authored}:
            raise ValueError('constraints must declare exactly every target root; no guessed support plane')
        constraints = {key:constraint_spec(value) for key,value in constraints.items()}
        declarations = [dict(row,furniture=True) for row in authored]  # Observation selection only; geometric admission below.
    cohort = jobs(data, index, declarations, supported, max_views=config.get("pose_icp_max_views", MAX_VIEWS))
    scene, out = Path(scene).resolve(), Path(out).resolve()
    batch_size = config.get('pose_icp_batch_size', BATCH_OBJECTS)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 8:
        raise ValueError('pose_icp_batch_size must be an integer from 1 to 8')
    source = depth_review.source_spec(config)
    code = [Path(__file__).with_name(name) for name in
            ('pose_icp.py','pose_icp_blender.py','review_runner.py','depth_review.py')]
    before = file_snapshot(scene)
    binding = dict(schema_version=2, scene=str(scene), file=dict(size=before[0]), data=data.binding,
                   cohort=cohort, source=source, batch_size=batch_size,
                   code={path.name:file_record(path) for path in code},
                   observations={v[k]:file_record(v[k]) for o in cohort for v in o['views'] for k in ('mask','points')})
    if constraints is not None:
        binding.update(constraint_policy=PLANE_POLICY,constraints=constraints)
    receipt = out/'review.json'
    if receipt.is_file():
        saved = read(receipt)
        if saved['binding'] != binding or any(not Path(path).is_file() or file_record(path)!=record
                                             for path,record in saved['files'].items()):
            raise ValueError('Saved ICP evidence changed; use a fresh geometry output')
        return saved
    if out.exists():
        raise ValueError('ICP output exists without a complete receipt; use a distinct output: ' + str(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    w, h = data.size
    grid = min(w,GRID_WIDTH), min(h,max(1,round(h*GRID_WIDTH/w)))
    blender = [config['runtime']['blender'], '-b', str(scene), '-t', '4', '--disable-autoexec',
               '--python-exit-code', '1', '-P', str(Path(__file__).with_name('pose_icp_blender.py')), '--']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    with tempfile.TemporaryDirectory(prefix='.pose-',dir=out.parent) as tmp:
        tmp = Path(tmp)
        candidates, images, admissions, batches = [], [], [], []
        if constraints is not None:
            admitted={job['id'] for job in cohort}
            admissions.extend(dict(id=key,status='excluded',reason='insufficient_accepted_calibrated_source_views')
                              for key in constraints if key not in admitted)
        for offset in range(0, len(cohort), batch_size):
            cohort_batch = cohort[offset:offset + batch_size]
            name = 'batch_%03d' % (offset // batch_size + 1)
            batch = tmp/name
            batch.mkdir()
            write(batch/'input.json', dict(ids=[job['id'] for job in cohort_batch], size=data.size,
                                          constraints=constraints))
            process([*blender, 'export', batch], batch/'export.log', env=env,
                    timeout=config.get('blender_timeout',2400))
            available = read(batch/'meshes.json')
            export_rows = read(batch/'export.json')
            admissions.extend(dict(row, batch=name) for row in export_rows)
            eligible = [job for job in cohort_batch if job['id'] in available]
            samples = {v['slot']:dict(K=np.asarray(v['K']), c2w=np.asarray(v['c2w']), depth=np.empty(grid[::-1]))
                       for o in eligible for v in o['views']}
            depths, depth_status = {}, 'source unavailable'
            if samples and source['status']=='ready':
                try:
                    depths = depth_review.source_depths(data, source, samples)
                    depth_status = 'ready'
                except (OSError, KeyError, ValueError) as error:
                    # Object-context depth remains usable without a registered scene-depth raster.
                    depth_status = 'object-context fallback: ' + str(error)
            batch_candidates = []
            for job in eligible:
                path = batch/(job['id'] + '.npz')
                with np.load(path, allow_pickle=False) as mesh:
                    context = next(row['constraint'] for row in export_rows if row['id']==job['id']) if constraints is not None else None
                    fit = propose(job, mesh['triangles'], float(mesh['floor']) if context is None else None,
                                  data.size, grid, depths, context)
                row = next(row for row in admissions if row['id'] == job['id'])
                row['status'] = 'proposed' if fit else 'fit_unavailable'
                if fit:
                    if constraints is not None:
                        fit.update(mesh=str(path),mesh_file=file_record(path))
                    batch_candidates.append(fit)
            if batch_candidates:
                write(batch/'candidates.json', batch_candidates)
                process([*blender, 'preview', batch], batch/'preview.log', env=env,
                        timeout=config.get('blender_timeout',2400))
                batch_candidates = read(batch/'candidates.json')
            for fit in batch_candidates:
                image = review_cards(batch, [fit], filename='comparison_' + fit['id'] + '.jpg')
                fit['image'] = str(out/name/image) if image else None
                if image:
                    images.append(fit['image'])
                fit['mesh'] = str(out/name/(fit['id']+'.npz'))
                fit['mesh_file'] = file_record(batch/(fit['id']+'.npz'))
                fit['scene_binding'] = dict(scene=str(scene), file=binding['file'])
                fit['source_files'] = dict(binding['observations'])
                if source.get('path'):
                    fit['source_files'].update({str(Path(source['path'])/name):record for name,record in source.get('files',{}).items()})
                if constraints is not None:
                    fit['constraint_policy'] = PLANE_POLICY
            write(batch/'candidates.json', batch_candidates)
            batches.append(dict(path=str(out/name), ids=[job['id'] for job in cohort_batch], depth_status=depth_status))
            candidates.extend(batch_candidates)
        # Keep all exported meshes, preview arrays, logs and admission receipts,
        # including objects with no accepted proposal, for explicit coverage.
        files = [p for p in tmp.rglob('*') if p.is_file()]
        result = dict(binding=binding, proposals=candidates, images=images, image=images[0] if images else None,
                      admissions=admissions, batches=batches, qualified_count=len(cohort),
                      files={str(out/p.relative_to(tmp)):file_record(p) for p in files})
        if file_snapshot(scene) != before:
            raise ValueError('Saved ICP source scene changed during preparation; prepare a fresh output')
        write(tmp/'review.json', result)
        # The generated evidence becomes visible together after both Blender passes finish.
        tmp.rename(out)
    return result


def apply_saved(config, scene, selections, out):
    """Apply reviewed proposals to their saved scene in a distinct directory.

    Saves room.blend, camera.json (all keyed camera frames), and application.json.
    Bound plane proposals are applied in selection order; support/clearance
    diagnostics remain advisory. Stale target geometry fails before publication.
    Reusing the output verifies the request and recorded outputs; passing an
    already transformed scene through apply_selected is also idempotent.
    """
    from aha3d.video_input.geometry_review import process

    scene, out = Path(scene).resolve(), Path(out).resolve()
    selections = list(selections)
    ids = [fit['id'] for fit in selections]
    if len(set(ids)) != len(ids):
        raise ValueError('ICP selections contain duplicate object IDs')
    before = file_snapshot(scene)
    binding = dict(schema_version=1, scene=str(scene), file=dict(size=before[0]), selections=selections,
                   code={name:file_record(Path(__file__).with_name(name))
                         for name in ('pose_icp.py', 'pose_icp_blender.py')})
    for fit in selections:
        if fit.get('scene_binding') != dict(scene=str(scene), file=binding['file']):
            raise ValueError('ICP selection is not bound to this saved scene; prepare fresh proposals')
        valid = plane_transform_valid(fit['transform'], fit['constraint']) if fit.get('constraint') else rigid_floor_transform(fit['transform'])
        if not valid:
            raise ValueError('ICP selection has an invalid bound transform: ' + fit['id'])
        if not Path(fit['mesh']).is_file() or file_record(fit['mesh']) != fit.get('mesh_file'):
            raise ValueError('ICP selected mesh evidence changed: ' + fit['id'])
        if fit.get('constraint') and not fit.get('source_files'):
            raise ValueError('Plane ICP selection lacks bound source observations')
        for path,metadata in fit.get('source_files',{}).items():
            if not Path(path).is_file() or file_record(path)!=metadata:
                raise ValueError('ICP source observation changed; prepare a fresh proposal: '+path)
    receipt = out/'application.json'
    if receipt.is_file():
        saved = read(receipt)
        if saved.get('binding') != binding or any(not Path(p).is_file() or file_record(p) != record
                                                 for p, record in saved['files'].items()):
            raise ValueError('Saved ICP application changed; use a distinct output')
        return saved
    if out.exists():
        raise ValueError('ICP application output already exists; use a distinct output: ' + str(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.pose-apply-', dir=out.parent) as temporary:
        tmp = Path(temporary)
        write(tmp/'input.json', dict(selections=selections))
        command = [config['runtime']['blender'], '-b', str(scene), '-t', '4', '--disable-autoexec',
                   '--python-exit-code', '1', '-P', str(Path(__file__).with_name('pose_icp_blender.py')),
                   '--', 'apply', str(tmp)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(Path(__file__).resolve().parents[2]))
        process(command, tmp/'apply.log', env=env, timeout=config.get('blender_timeout', 2400))
        if file_snapshot(scene) != before:
            raise ValueError('Saved ICP source scene changed during application; prepare fresh proposals')
        rows = read(tmp/'results.json')
        skipped = [row for row in rows if row['status'].startswith('skipped:')]
        result = dict(binding=binding, scene=str(out/'room.blend'), camera=str(out/'camera.json'),
                      results=rows, status='partial' if skipped else 'applied', requested_ids=ids,
                      applied_ids=[row['id'] for row in rows if row['status'] in ('applied', 'already_applied')],
                      skipped=skipped,
                      files={str(out/p.name):file_record(p) for p in tmp.iterdir() if p.is_file()})
        write(tmp/'application.json', result)
        tmp.rename(out)
    return result

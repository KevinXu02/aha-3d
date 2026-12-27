"""Source-mask plane fitting and a serializable fixed architectural shell."""
import json
from itertools import combinations
from pathlib import Path
import re

import numpy as np

from aha3d import plugins
from aha3d.engine.decision import INTEGER, STRING, array, strict_object
from aha3d.io import file_record, read, write
from aha3d.json_query import command as json_command
from aha3d.video_input import shell_review_context as review_context, wall_geometry


NUMBER = dict(type='number')
SCHEMA = strict_object(dict(parts=array(strict_object(dict(
    id=STRING, kind=STRING, xy=array(array(NUMBER)), z=array(NUMBER),
    thickness=NUMBER, color=array(NUMBER),
    plane_mode=dict(type='string', enum=['fitted', 'agent'])))), limitations=array(STRING)))
REVIEW_SCHEMA = strict_object(dict(
    decision=dict(type='string', enum=['accept', 'revise', 'blocked']),
    reviewed_slots=array(INTEGER), findings=array(STRING),
    limitations=array(STRING),
    part_changes=dict(anyOf=[dict(type='null'), strict_object(dict(
        base_id=STRING, upsert=SCHEMA['properties']['parts'], remove=array(STRING)))])))
KINDS = {'wall': 'wall', 'walls': 'wall', 'partition': 'wall', 'interior_wall': 'wall',
         'floor': 'floor', 'flooring': 'floor', 'ceiling': 'ceiling',
         'column': 'column', 'pillar': 'column'}


def kind(semantic_class):
    return KINDS.get(semantic_class.strip('/').split('/')[-1].lower().replace(' ', '_'))


def observations(obj):
    """Use accepted foreground points, with a cap per camera for balanced fitting."""
    rng = np.random.default_rng(0)
    views = []
    for row in obj['views']:
        if row['mask_status'] != 'accepted' or not row.get('points'):
            continue
        with np.load(row['points'], allow_pickle=False) as data:
            xyz = data['xyz']
            valid = np.isfinite(xyz).all(axis=1)
            if 'non_edge' in data:
                valid &= data['non_edge'].astype(bool)
            xyz = xyz[valid]
        if len(xyz) >= 32:
            sample = rng.choice(len(xyz), min(768, len(xyz)), replace=False)
            views.append((row['slot'], np.asarray(row['c2w'])[:3, 3], xyz[sample]))
    return views


def _refine_plane(xyz, weights, surface, tolerance, normal, offset):
    for _ in range(2):
        inliers = np.abs(xyz @ normal - offset) < tolerance
        pts, support = xyz[inliers], weights[inliers]
        if len(pts) < 32:
            return None
        center = np.average(pts, weights=support, axis=0)
        if surface == 'wall':
            delta = pts[:, :2] - center[:2]
            _, axes = np.linalg.eigh((delta * support[:, None]).T @ delta)
            normal = np.r_[axes[:, 0], 0.]
        elif surface == 'ceiling' and normal[2] < 1:
            delta = pts - center
            _, axes = np.linalg.eigh((delta * support[:, None]).T @ delta)
            n = axes[:, 0]
            # Ignore small departures from vertical and near-wall hypotheses.
            normal = n * np.sign(n[2]) if .5 <= abs(n[2]) < np.cos(np.deg2rad(4)) else np.array([0., 0., 1.])
        offset = float(center @ normal)
    return normal, offset, pts


def _supported_pitch(normal, offset, pts, tolerance, level):
    if normal[2] == 1:
        return False
    # Measure across the slope. A long, narrow strip along a contour cannot establish pitch.
    along = pts[:, :2] @ (normal[:2] / np.linalg.norm(normal[:2]))
    span = np.ptp(np.quantile(along, [.05, .95]))
    height = level[1] if level else np.median(pts[:, 2])
    flat = np.abs(pts[:, 2] - height)
    tilted = np.median(np.abs(pts @ normal - offset))
    # A flat fit that meets the patch filter's 80% inlier criterion is sufficient.
    return span >= 6 * tolerance and np.quantile(flat, .80) > tolerance and tilted < .7 * np.median(flat)


def fit_plane(views, surface, tolerance=.055):
    """Fit a vertical wall, level floor or flat/pitched ceiling, requiring support from two camera poses."""
    if not views:
        return None
    rng = np.random.default_rng(0)
    xyz = np.concatenate([v[2] for v in views])
    weights = np.concatenate([np.full(len(v[2]), 1 / len(v[2])) for v in views])
    if surface == 'wall':
        sample = rng.choice(len(xyz), (256, 2), p=weights / weights.sum())
        a, b = xyz[sample[:, 0], :2], xyz[sample[:, 1], :2]
        tangents = b - a
        length = np.linalg.norm(tangents, axis=1)
        enough = length > 5 * tolerance
        if not enough.any():
            return None
        normal_xy = tangents[enough, ::-1] * [-1, 1] / length[enough, None]
        normals = np.column_stack((normal_xy, np.zeros(len(normal_xy))))
        offsets = np.sum(a[enough] * normal_xy, axis=1)
    else:
        offsets = np.quantile(xyz[:, 2], np.linspace(0, 1, 128))
        normals = np.tile([0., 0., 1.], (len(offsets), 1))
        if surface == 'ceiling':
            # Keep the level hypotheses first so tied support favors a flat slab.
            flat_count = len(offsets)
            sample = rng.choice(len(xyz), (256, 3), p=weights / weights.sum())
            a, b, c = xyz[sample].transpose(1, 0, 2)
            cross = np.cross(b - a, c - a)
            area = np.linalg.norm(cross, axis=1)
            cross *= np.sign(cross[:, 2:3])
            keep = (area > tolerance**2) & (cross[:, 2] >= .5 * area)
            tilted = cross[keep] / area[keep, None]
            normals = np.vstack((normals, tilted))
            offsets = np.r_[offsets, np.sum(a[keep] * tilted, axis=1)]
    # Score small blocks to keep memory bounded even when many source views overlap.
    scores = []
    for start in range(0, len(offsets), 32):
        block = slice(start, start + 32)
        residual = np.abs(xyz @ normals[block].T - offsets[block])
        scores.extend(weights @ (residual < tolerance))
    index = int(np.argmax(scores))
    fit = _refine_plane(xyz, weights, surface, tolerance, normals[index], offsets[index])
    if surface == 'ceiling' and index >= flat_count:
        flat = int(np.argmax(scores[:flat_count]))
        level = _refine_plane(xyz, weights, surface, tolerance, normals[flat], offsets[flat])
        if not fit or not _supported_pitch(*fit, tolerance, level):
            fit = level
    if not fit:
        return None
    normal, offset, pts = fit
    if surface == 'wall' and np.median([camera @ normal for _, camera, _ in views]) < offset:
        normal, offset = -normal, -offset
    per_view, agreeing = [], []
    for slot, camera, points in views:
        residual = np.abs(points @ normal - offset)
        fraction = float(np.mean(residual < tolerance))
        per_view.append(dict(slot=slot, inlier_fraction=round(fraction, 3),
                             median_residual=round(float(np.median(residual)), 4)))
        if fraction >= .55:
            agreeing.append(camera)
    distinct = any(np.linalg.norm(a - b) > 2 * tolerance for a, b in combinations(agreeing, 2))
    lo, hi = np.quantile(pts, [.02, .98], axis=0)
    return dict(normal=normal.tolist(), offset=offset, confirmed=bool(distinct),
                observed_xyz=[lo.tolist(), hi.tolist()], views=per_view)


def _fold_rms(points):
    """Best two-line orthogonal least squares split in angular order."""
    x, y = (points - points.mean(axis=0)).T

    # Cumulative moments score every split without refitting O(N) samples per split.
    def errors(x, y):
        n = np.arange(1, len(x)+1)
        sx, sy = x.cumsum(), y.cumsum()
        xx = (x*x).cumsum() - sx*sx/n
        yy = (y*y).cumsum() - sy*sy/n
        xy = (x*y).cumsum() - sx*sy/n
        return (xx + yy - np.hypot(xx-yy, 2*xy)) / 2
    scores = errors(x, y)[:-1] + errors(x[::-1], y[::-1])[-2::-1]
    # At least two points define each line. Clamp roundoff on exact folds.
    return float(np.sqrt(max(0., scores[1:-1].min()) / len(points)))


def fit_curve(views, tolerance=.055, *, plane=None, local=False):
    """Test one vertical circular arc against a plane and a discrete fold."""
    if not views:
        return None
    xyz = np.concatenate([v[2] for v in views])
    if len(xyz) < 32:
        return None
    xy = np.asarray(xyz[:, :2], dtype=float)
    weights = np.concatenate([np.full(len(p), 1 / (len(p)*len(views))) for _, _, p in views])
    rng = np.random.default_rng(0)
    a, b, c = xy[rng.choice(len(xy), (3, 256), p=weights)]
    u, v = b-a, c-a
    det = 2 * wall_geometry.cross(u, v)
    valid = np.abs(det) > 1e-10
    u, v = u[valid], v[valid]
    delta = (v * (u*u).sum(1)[:,None] - u * (v*v).sum(1)[:,None])[:,::-1] * [1,-1]
    delta /= det[valid,None]
    best, keep = 0., None
    for center, radius in zip(a[valid]+delta, np.linalg.norm(delta, axis=1)):
        if .25 <= radius <= 50:
            mask = np.abs(np.linalg.norm(xy-center, axis=1)-radius) < tolerance
            score = weights @ mask
            if score > best:
                best, keep = score, mask
    if keep is None:
        return None
    for _ in range(2):
        if keep.sum() < 32:
            return None
        points = xy[keep]
        w = np.sqrt(weights[keep])
        matrix = np.column_stack((2*points, np.ones(len(points))))
        solution = np.linalg.lstsq(matrix*w[:,None], (points*points).sum(1)*w, rcond=None)[0]
        center = solution[:2]
        radius = float(np.sqrt(max(0., solution[2] + center @ center)))
        residual = np.abs(np.linalg.norm(xy-center, axis=1) - radius)
        keep = residual < tolerance
    fraction = float(weights @ keep)
    if not .25 <= radius <= 50 or fraction < (.80 if local else .75) or keep.sum() < 32:
        return None
    if not local:
        if plane is None:
            plane = fit_plane(views, 'wall', tolerance)
        if plane and plane['confirmed']:
            planar = weights @ (np.abs(xyz @ plane['normal'] - plane['offset']) < tolerance)
            if planar >= .70 and fraction < planar + .10:
                return None
    supported = xyz[keep]
    if np.ptp(supported[:,2]) < .35:
        return None
    angles = np.arctan2(*(supported[:,:2] - center).T[::-1])
    ordered = np.sort(angles)
    gaps = np.diff(np.r_[ordered, ordered[0]+2*np.pi])
    start = ordered[(gaps.argmax()+1) % len(ordered)]
    sweep = 2*np.pi - gaps.max()
    sagitta = radius * (1 - np.cos(sweep / 2))
    if (not np.deg2rad(18) <= sweep < np.deg2rad(350) or sagitta <= 2*tolerance
            or np.partition(gaps, -2)[-2] > .35*sweep):
        return None
    order = np.argsort((angles - start) % (2*np.pi))
    fold_rms = _fold_rms(xy[keep][order])
    circle_rms = float(np.sqrt(np.mean(residual[keep]**2)))
    sharp_fold = bool(fold_rms <= .35*tolerance or circle_rms >= .75*fold_rms)
    rows, cameras, sides = [], [], []
    for slot, camera, points in views:
        error = np.abs(np.linalg.norm(points[:,:2]-center, axis=1) - radius)
        score = float(np.mean(error < tolerance))
        rows.append(dict(slot=slot, inlier_fraction=score, median_residual=float(np.median(error))))
        if score >= .55:
            cameras.append(camera)
            inliers = points[error < tolerance, :2]
            sides.append(np.median(np.sum((inliers-center)*(camera[:2]-inliers), axis=1)))
    confirmed = any(np.linalg.norm(a-b) > 2*tolerance for a,b in combinations(cameras, 2))
    count = int(np.clip(1 + np.ceil(sweep / max(.20/radius, np.deg2rad(10))), 5, 24))
    theta = np.linspace(start, start+sweep, count)
    profile = center + radius*np.column_stack((np.cos(theta), np.sin(theta)))
    # The room lies to the left when cameras see the inside of a CCW arc.
    if sides and np.median(sides) > 0:
        profile = profile[::-1]
    return dict(center=center.tolist(), radius=radius, sagitta=float(sagitta),
                sweep_degrees=float(np.rad2deg(sweep)), confirmed=confirmed and not sharp_fold, xy=profile.tolist(),
                circle_rms=circle_rms, fold_rms=fold_rms, sharp_fold_warning=sharp_fold,
                observed_xyz=np.quantile(supported, [.02,.98], axis=0).tolist(), views=rows,
                inlier_fraction=fraction)


def source_evidence(index, clouds=None):
    result = []
    for obj in index['objects']:
        surface = kind(obj['semantic_class'])
        if surface and not obj.get('furniture'):
            views = clouds[obj['id']] if clouds is not None else observations(obj)
            plane = fit_plane(views, surface) if surface != 'column' else None
            curve = None
            if surface == 'wall' and views and (not plane or not plane['confirmed']
                    or np.mean([v['inlier_fraction'] for v in plane['views']]) < .90
                    or any(v['median_residual'] > .025 for v in plane['views'])):
                curve = fit_curve(views, plane=plane)
            bounds = None
            if views:
                bounds = np.quantile(np.concatenate([v[2] for v in views]), [.02, .98], axis=0).tolist()
            result.append(dict(id=obj['id'], name=obj['name'], kind=surface, plane=plane, curve=curve,
                               bounds=bounds, observation=obj.get('observation', ''),
                               source_slots=[v['slot'] for v in obj['views']]))
            rejected = {str(v['slot']): v['mask_status'] for v in obj['views']
                        if v.get('mask_status', '').startswith('rejected:')}
            if rejected:
                result[-1]['rejected_patches'] = rejected
    return result


def checked_polygon(xy):
    if len(xy) < 3 or len(set(map(tuple, xy))) != len(xy):
        raise ValueError('Slab and column profiles need distinct vertices in boundary order')
    edges = list(zip(xy, np.roll(xy, -1, axis=0)))
    for (a, b), (c, d) in combinations(edges, 2):
        if any(np.array_equal(p, q) for p in (a, b) for q in (c, d)):
            continue
        if np.any(np.maximum(a, b) < np.minimum(c, d)) or np.any(np.maximum(c, d) < np.minimum(a, b)):
            continue
        det = lambda u, v: u[0] * v[1] - u[1] * v[0]
        if det(b-a, c-a) * det(b-a, d-a) <= 0 and det(d-c, a-c) * det(d-c, b-c) <= 0:
            raise ValueError('Shell profile crosses itself')
    area = sum(a[0] * b[1] - a[1] * b[0] for a, b in edges)
    if abs(area) < 1e-6:
        raise ValueError('Shell profile has no area')
    return xy if area > 0 else xy[::-1]


def _slab_z(plane):
    """Interior elevation z = intercept + sx*x + sy*y. Flat slabs store just z."""
    nx, ny, nz = plane['normal']
    return [plane['offset'] / nz, -nx / nz, -ny / nz] if nx or ny else [plane['offset']]


def proposal_part(part):
    """Project a resolved part back to the proposal fields."""
    return {key: part.get(key, 'fitted' if key == 'plane_mode' else None)
            for key in SCHEMA['properties']['parts']['items']['properties']}


def resolve(proposal, evidence, clouds=None):
    """Commit topology, replacing supported plane coordinates with the measured fit."""
    by_id = {row['id']: row for row in evidence}
    parts, straight_walls, straight_junctions, endpoint_junctions = {}, {}, {}, {}
    for row in proposal['parts']:
        identity, surface = row['id'], row['kind']
        if (not re.fullmatch('[a-z][a-z0-9_]{0,63}', identity) or identity in parts
                or surface not in set(KINDS.values())):
            raise ValueError('Use distinct shell IDs and wall/floor/ceiling/column kinds')
        xy, z, color = (np.asarray(row[key], dtype=float) for key in ('xy', 'z', 'color'))
        thickness = float(row['thickness'])
        lengths = (2,) if surface in ('wall', 'column') else (1, 3) if surface == 'ceiling' else (1,)
        if (xy.ndim != 2 or xy.shape[1] != 2 or z.ndim != 1 or len(z) not in lengths
                or color.shape != (3,) or not all(np.isfinite(a).all() for a in (xy, z, color))
                or not np.isfinite(thickness) or not 0 < thickness or np.any((color < 0) | (color > 1))
                or len(z) == 2 and z[0] >= z[1]):
            raise ValueError('Invalid shell dimensions or color for ' + identity)
        mode = row.get('plane_mode', 'fitted')
        if mode not in ('fitted', 'agent'): raise ValueError('Unknown shell plane_mode')
        plane = by_id.get(identity, {}).get('plane')
        confirmed = plane and plane['confirmed'] and mode != 'agent' and surface == by_id[identity]['kind']
        part = dict(proposal_part(row), xy=xy.tolist(), z=z.tolist(), color=color.tolist(),
                    plane_source='agent_override' if mode == 'agent' else ('multiview_depth' if confirmed else 'source_layout'))
        if mode == 'agent': part['replaced_depth_plane'] = plane
        if surface == 'wall':
            wall_geometry.validate_profile(xy, identity)
            for position in (0, len(xy)-1):
                endpoint_junctions.setdefault(tuple(xy[position]), []).append((identity, position))
            if wall_geometry.is_polyline(part):
                if mode != 'agent':
                    curve = by_id.get(identity, {}).get('curve')
                    part['plane_source'] = 'multiview_curve' if curve and curve['confirmed'] else 'source_layout'
            else:
                proposal_normal = wall_geometry.inward_normals(xy)[0]
                normal = np.asarray(plane['normal'][:2]) if confirmed else proposal_normal
                offset = plane['offset'] if confirmed else float(xy[0] @ normal)
                straight_walls[identity] = dict(normal=normal, offset=offset, proposal_normal=proposal_normal,
                    length=wall_geometry.total_length(xy), plane_source=part['plane_source'])
                for position, point in enumerate(xy):
                    straight_junctions.setdefault(tuple(point), []).append((identity, position))
        elif confirmed and surface in ('floor', 'ceiling'):
            part['z'] = _slab_z(plane)
        parts[identity] = part
    if not parts:
        raise ValueError('Layout needs at least one structural part')
    from aha3d.video_input.shell_corners import fit_returns, room_frame

    fit_evidence = {k:v for k,v in by_id.items() if k in straight_walls and v['kind'] == 'wall' and parts[k].get('plane_mode') != 'agent'}
    fit_clouds = {k:v for k,v in (clouds or {}).items() if k in fit_evidence}
    corner_fits = fit_returns(straight_walls, straight_junctions, fit_evidence, fit_clouds) if clouds else []
    for identity, wall in straight_walls.items():
        parts[identity].update(normal=wall['normal'].tolist(), plane_source=wall['plane_source'])
    warnings = [f"{e['id']}: sharp fold may explain circular evidence. Review the profile in RGB."
                for e in evidence if (e.get('curve') or {}).get('sharp_fold_warning')]
    if any(p['kind'] == 'ceiling' and len(p['z']) == 3 for p in parts.values()):
        warnings.insert(0, 'Pitched ceiling fitted. Wall tops remain flat unless edited. Check for gaps and overlaps.')
    anchors = {}
    for point, incident in endpoint_junctions.items():
        fixed = [i for i, _ in incident if parts[i]['plane_mode'] == 'agent']
        lines = [i for i, _ in incident if i in straight_walls and i not in fixed]
        if not lines:
            continue
        p = np.asarray(point)
        normals = np.asarray([straight_walls[i]['normal'] for i in lines])
        offsets = np.asarray([straight_walls[i]['offset'] for i in lines])
        residual = offsets - normals @ p
        candidate = p
        if not fixed:
            shift = np.linalg.lstsq(normals, residual, rcond=1e-4)[0]
            if np.linalg.norm(shift) <= .5 and np.max(np.abs(normals @ shift - residual)) < 1e-5:
                candidate = p + shift
        anchors[point] = candidate.tolist()
        # If no joint solution exists, only the unjoined straight walls
        # project to their own planes. Curves and slab corners stay pinned.
        for i, position in incident:
            if i in fixed:
                continue
            endpoint = candidate
            if i in straight_walls:
                n = straight_walls[i]['normal']
                error = straight_walls[i]['offset'] - n @ candidate
                if abs(error) >= 1e-5:
                    endpoint = candidate + error * n
                    if fixed:
                        warnings.append(f'{i}: measured plane misses fixed agent corner {fixed} at {point}. '
                                        'The fitted wall remains on its plane.')
            parts[i]['xy'][position] = endpoint.tolist()
    floors = {p['z'][0] for p in parts.values() if p['kind'] == 'floor'}
    ceilings = {p['z'][0] for p in parts.values() if p['kind'] == 'ceiling' and len(p['z']) == 1}
    for part in parts.values():
        surface = part['kind']
        if surface != 'wall':
            xy = np.asarray(part['xy'])
            if surface in ('floor', 'ceiling') and part.get('plane_mode') != 'agent':
                xy = np.asarray([anchors.get(tuple(p), p) for p in xy])
            polygon = checked_polygon(xy)
            if part['plane_mode'] != 'agent':
                part['xy'] = polygon.tolist()
        if surface in ('wall', 'column') and part.get('plane_mode') != 'agent':
            for i, levels in enumerate((floors, ceilings)):
                if not levels:
                    continue
                closest = min(levels, key=lambda z: abs(z - part['z'][i]))
                if abs(closest - part['z'][i]) <= .15:
                    part['z'][i] = closest
            if part['z'][0] >= part['z'][1]:
                raise ValueError('Shell height collapsed after joining the slabs')
        if surface == 'wall':
            warnings.extend(wall_geometry.validate_strip(part))
    frame = room_frame([parts[i] for i in straight_walls if parts[i]['plane_source'] == 'multiview_depth'])
    limitations = list(dict.fromkeys([*proposal['limitations'], *warnings]))
    return dict(parts=list(parts.values()), limitations=limitations, warnings=warnings, corner_fits=corner_fits,
                room_frame=frame)


def _draft_connections(walls):
    """Intersect observed end tangents. Only an unambiguous single cycle can define a slab."""
    ends = []
    for wall in walls:
        xy = np.asarray(wall['xy'])
        directions = wall_geometry.tangents(xy)
        for k in (0, -1):
            ends.append(((wall['id'], k), xy[k], directions[k]))
    candidates, links = [], {}
    for (a, p, u), (b, q, v) in combinations(ends, 2):
        if a[0] == b[0] or abs(u @ v) > np.cos(np.deg2rad(20)):
            continue
        shifts = np.linalg.solve(np.column_stack((u, -v)), q-p)
        if np.max(np.abs(shifts)) > .6:
            continue
        corner = (p + shifts[0]*u).tolist()
        candidates.append(dict(endpoints=[list(a), list(b)], xy=corner))
        links.setdefault(a, []).append((b, corner))
        links.setdefault(b, []).append((a, corner))
    if not ends or any(len(links.get(key, [])) != 1 for key, _, _ in ends):
        return candidates, None
    profiles = {w['id']: w['xy'] for w in walls}
    start = current = ends[0][0]
    polygon = []
    while current[0] in profiles:
        identity, k = current
        xy = profiles.pop(identity)
        polygon.append(links[current][0][1])
        polygon.extend((xy if k == 0 else xy[::-1])[1:-1])
        current, _ = links[identity, -1 if k == 0 else 0][0]
    if profiles or current != start:
        return candidates, None
    try:
        return candidates, checked_polygon(np.asarray(polygon)).tolist()
    except ValueError:
        return candidates, None


def draft_layout(evidence, clouds):
    """Editable extent and corner hypotheses, never an implicit proposal."""
    levels, walls = [], []
    for item in evidence:
        identity, surface = item['id'], item['kind']
        plane, curve = item.get('plane'), item.get('curve')
        measured = plane and plane['confirmed']
        if surface in ('floor', 'ceiling') and measured:
            z = _slab_z(plane)
            levels.append(dict(id=identity, kind=surface, z=z[0] if len(z) == 1 else z, z_source='multiview_depth'))
        if surface != 'wall':
            continue
        if curve and curve['confirmed']:
            walls.append(dict(id=identity, xy=curve['xy'], xy_source='multiview_curve'))
        elif measured and clouds.get(identity):
            n, d = np.asarray(plane['normal'][:2]), plane['offset']
            tangent = np.array([n[1], -n[0]])
            xy = np.concatenate([points[:, :2] for _, _, points in clouds[identity]])
            inliers = xy[np.abs(xy @ n - d) < .055]
            if not len(inliers):
                continue
            span = np.quantile(inliers @ tangent, [.02, .98])
            if span[1] - span[0] >= 1e-4:
                profile = d*n + span[:, None]*tangent
                walls.append(dict(id=identity, xy=profile.tolist(), xy_source='observed_plane_extent'))
    heights = [points[:, 2] for views in clouds.values() for _, _, points in views if len(points)]
    for surface, quantile in (('floor', .02), ('ceiling', .98)):
        if heights and not any(row['kind'] == surface for row in levels):
            levels.append(dict(kind=surface, z=float(np.quantile(np.concatenate(heights), quantile)),
                               z_source='quantile_estimate'))
    candidates, polygon = _draft_connections(walls)
    draft = dict(levels=levels, walls=walls, corner_candidates=candidates,
                 editable_priors=dict(thickness=.15, color=[.75, .75, .75]))
    if polygon and len(walls) == sum(e['kind'] == 'wall' for e in evidence):
        draft['slab_polygon'] = polygon
    return draft


def _source_cameras(data, slots):
    return [dict(slot=s, source_frame=data.frames[s]['source_frame'], K=data.K(s).tolist(),
                 c2w=data.pose(s).tolist()) for s in slots]


def shell_inputs(config, data):
    reference = config['reference']
    binding = dict(source=data.binding, reference=dict(path=reference, file=file_record(reference)))
    if priors := plugins.artifact_paths(config, 'structural_priors'):
        binding['structural_priors'] = [dict(path=str(p), file=file_record(p)) for p in priors]
    return binding


def check_shell_inputs(config, data, binding):
    current = shell_inputs(config, data)
    if (binding.get('structural_priors') or []) != current.get('structural_priors', []):
        raise ValueError('Shell structural_priors binding differs')
    for key in ('source', 'reference'):
        if binding.get(key) != current[key]:
            raise ValueError(f'Shell {key} binding differs')


def prior_context(stage, **fields):
    """Make priors queryable from inventory through review, including standalone repair."""
    context = stage.out / 'source_context.json'
    priors, previews = [], []
    for rows in stage.config.get('plugin_artifacts', {}).values():
        published = {a['path'] for a in rows}
        for row in rows:
            if row['kind'] != 'structural_priors':
                continue
            path = Path(row['path'])
            prior = read(path)
            priors.append(prior)
            if prior.get('preview_image'):
                image = (path.parent / prior['preview_image']).resolve()
                if image.is_relative_to(path.parent) and str(image) in published and image.is_file():
                    previews.append(str(image))
                else:
                    prior.pop('preview_image')
    if fields or (priors and not context.exists()):
        if priors:
            fields['structural_priors'] = priors
        write(context, fields)
    if not priors:
        return '', []
    query = json_command(context, '/structural_priors', python=stage.config['runtime']['python'], values=True)
    return ('\nExternal structural priors (e.g. floor plans / RoomPlan) are advisory references. '
            'They may be unaligned (`world_from_plan: null`), omit ceiling height, or differ in global scale '
            '(e.g. 5–10%) from calibrated cameras/Pi3X. Use them for room topology, wall counts, proportions, '
            'returns, and opening cues—never move walls off calibrated camera/photo alignment to match an '
            'uncalibrated drawing scale. Keep all coordinates in the fixed camera world and report any observed '
            'scale ratio or discrepancy in limitations.\nSTRUCTURAL PRIORS QUERY: ' + query), previews


def prepare(stage, plan, measurements, clouds, evidence):
    from aha3d.video_input import geometry_review_pages
    from aha3d.video_input.shell_overview import render as render_overview

    path = stage.out / 'shell_layout.json'
    if path.is_file():
        validation = stage.out / 'shell_validation/result.json'
        layout = read(path)
        allowed=('accepted','partial') if stage.config.get('geometry_review_mode','advisory')=='advisory' and layout.get('quality_policy')=='advisory' else ('accepted',)
        if layout.get('validation') != str(validation) or read(validation)['status'] not in allowed:
            raise ValueError('Saved shell layout has no accepted validation')
        plan['selected'] = list(dict.fromkeys([*plan['selected'], *layout.get('source_layout_slots', [])]))
        write(stage.out / 'selection/selection.json', plan)
        return dict(path=str(path), file=file_record(path))
    slots = plan.get('initial', plan['selected'])[:6]
    context_path = stage.out / 'source_context.json'
    draft = draft_layout(evidence, clouds)
    guidance, previews = prior_context(stage, source_structure=evidence, draft_layout=draft, measurements=measurements,
        input_binding=stage.data.binding, anchor_cameras=[
            dict(slot=s, K=stage.data.K(s).tolist(), c2w=stage.data.pose(s).tolist()) for s in slots])
    python = stage.config['runtime']['python']
    prompt = (
        'Complete the structural shell before furnishing the room, using the source photos and depth below. '
        'Correct mistaken source inventory identities or kinds and add missing parts supported by the photos. '
        'Inspect objects whenever useful for occlusion, scale or layout; the shell parts table represents walls, floors, ceilings and columns. Use scene XYZ coordinates. '
        'For walls, give xy as two interior-face endpoints for a straight wall or 3+ ordered vertices '
        'for a curved/polyline wall. Keep the room on the left. You may author any supported profile from RGB '
        'and depth in either mode. Only the endpoints of fitted polylines can snap to adjoining planes. Give '
        'z as [bottom, top], and thickness outward. For floors/ceilings use a boundary-ordered XY polygon, '
        'z as [interior surface elevation], and thickness outward. For pitched ceilings use a single polygon '
        'per plane with z=[intercept, sx, sy] for elevation intercept + sx*x + sy*y. Keep flat ceilings '
        'at one z. Columns use an XY profile and [bottom, top]. '
        'Reuse identical XY vertices at shared corners and slab joins. Agent endpoints initialize every wall. Set plane_mode=fitted to propose a depth fit, or plane_mode=agent to retain your proposed coordinates; document evidence and uncertainty in limitations when depth is weak or multi-view RGB convinces you the fit is wrong. Pi3X is predicted evidence, never an immutable truth. Default to perpendicular short returns '
        'where the photos support a right-angle junction. Preserve real protruding corner pilasters, '
        'boxed wall jogs and stepped returns (~8+ cm deep) as short walls, a column, or polyline wall '
        'vertices instead of squaring them off. Consider predicted plane fits as evidence alongside RGB and '
        'observed spans. Place boundaries and unsupported planes from the best available photo evidence; '
        'record uncertain surfaces and corners in limitations. Give approximate linear RGB in [0,1]. '
        'Door/window openings are added later with shell_opening using inner arc lengths from xy[0]. '
        'The editable partial draft gives observed spans, possible joins and neutral color/thickness priors. '
        'Choose straight, folded or curved profiles from the source. Check sharp_fold_warning. '
        'Supply the complete parts table including missing topology and levels. Query the evidence by path or ID. '
        'Use --offset/--limit to page, or --all for every matching value; complete files and native tools remain available.\nSOURCE SUMMARY:\n'
        + json.dumps(review_context.source_summary(evidence, context_path, python=python), separators=(',', ':'))
        + '\nDRAFT SUMMARY: ' + json.dumps(dict(walls=len(draft['walls']), levels=draft['levels'],
            candidate_corners=len(draft['corner_candidates']), slab_polygon='slab_polygon' in draft))
        + '\nDRAFT QUERY: ' + json_command(context_path, '/draft_layout', python=python, values=True)
        + '\nREFERENCE QUERY: ' + json_command(context_path, '/measurements', python=python, values=True)
        + '\nEXACT CAMERA QUERY: ' + json_command(context_path, '/anchor_cameras', ['slot', 'K', 'c2w'], python=python))

    def validate(value):
        resolve(value, evidence, clouds)
        return value

    def deliver(requested):
        plan['selected'] = list(dict.fromkeys([*plan['selected'], *requested]))
        write(stage.out / 'selection/selection.json', plan)
        return ([(s, stage.data.frames[s]['path']) for s in requested],
                lambda page: 'Source cameras: ' + json.dumps(_source_cameras(stage.data, page), separators=(',', ':')))

    preloaded = plan.get('displayed_slots', [])
    unseen = [s for s in slots if s not in preloaded]
    answer = geometry_review_pages.with_view_requests(
        stage.ask, 'd0_shell_layout', prompt + guidance, SCHEMA,
        [str(render_overview(stage.config, stage.data, stage.out / 'reference_overview')), *previews] +
        [stage.data.frames[s]['path'] for s in unseen],
        out=stage.out / 'selection/shell_requests', count=len(stage.data.frames),
        shown=preloaded, initial_slots=[None] * (1 + len(previews)) + unseen, deliver=deliver, validate=validate)
    layout = validate_layout(stage, answer, evidence, clouds)
    write(path, dict(layout, source_evidence=evidence, source_layout_slots=plan['selected']))
    return dict(path=str(path), file=file_record(path))


def validation_conflicts(layout, checks):
    overridden = {p['id'] for p in layout['parts'] if p.get('plane_mode') == 'agent'}
    conflicts = [r['id'] for r in checks['walls']
                 if r['status'] in ('missing', 'contradicted') and r['id'] not in overridden]
    conflicts.extend(r['root_id'] for r in checks['capture_camera_clearance']['collisions'])
    return conflicts


def validate_layout(stage, proposal, evidence, clouds):
    """Review the resolved planes and finite spans before emitting a lock record."""
    from aha3d.video_input import geometry_review_pages, shell_validation, shell_camera_checks

    advisory=stage.config.get('geometry_review_mode','advisory')=='advisory'
    guidance, _ = prior_context(stage)
    out = stage.out / 'shell_validation'
    status_path = out / 'result.json'
    slots = []
    previous_proposal = None
    from itertools import count
    for revision in count():
        layout = resolve(proposal, evidence, clouds)
        checks = shell_validation.diagnostics(layout, evidence, clouds)
        checks['capture_camera_clearance'] = shell_camera_checks.clearance(stage.data, layout)
        if not slots:
            slots = shell_validation.review_slots(stage.data, checks)
        collision_frames = {r['source_frame'] for r in checks['capture_camera_clearance']['collisions']}
        implicated = [i for i, f in enumerate(stage.data.frames) if f['source_frame'] in collision_frames]
        slots = list(dict.fromkeys(slots + implicated))
        folder = out / f'v{revision:02d}'
        images = shell_validation.review_images(stage.data, layout, slots, folder)
        from aha3d.video_input.shell_overview import render as render_overview
        images.append(str(render_overview(stage.config, stage.data, folder / 'top_down', layout)))
        report_path = folder / 'report.json'
        base = review_context.bind_proposal(folder / 'base_proposal.json', proposal, stage.data.binding)
        changed = review_context.changes(previous_proposal, proposal) if previous_proposal is not None else dict(added=[], removed=[], updated=[])
        def save_pending():
            write(report_path, dict(slots=slots, images=images, layout=layout, changes=changed, **checks))
            write(status_path, dict(revision=revision, report=str(report_path), slots=slots, status='pending'))
        save_pending()
        conflicts = validation_conflicts(layout, checks)
        summary = review_context.review_summary(layout, checks, conflicts, base, report_path, changed,
                                               python=stage.config['runtime']['python'])
        prompt = (
            'Validate the proposed shell before locking it. Inspect every attached source/shell pair. '
            'Look for omitted or extra walls, short spans, wrong corners, displaced planes and wrong slab extent. '
            'Known recorded source camera origins must not lie inside solid walls. Inspect capture_camera_clearance; '
            'revise unsupported thickness/endpoints or request refitting when the plane is wrong. Do not move '
            'cameras, change the frozen transform, or cut an unsupported camera hole just to pass. '
            'Inspect furniture/objects when useful to distinguish occlusion from structure; local door/window cuts may be deferred. Open floor boundaries are hypotheses '
            'to check against photos. They can be genuine openings or adjacent spaces. A lack of evidence is a limitation. '
            'If source evidence supports a repair, return decision=revise and part_changes={base_id: the supplied exact base_id, upsert: complete rows for only added/changed IDs, remove: explicitly removed IDs}. '
            'Unmentioned parts retain their current proposal values; query /proposal/parts before changing them. '
            'For a revert, upsert the desired earlier row against the CURRENT base_id. Full parts arrays are not accepted in review answers. '
            'The first top-down reference panels are predicted point evidence; the overlay is this candidate, not GT. '
            'Depth fits are proposals. When depth is sparse or RGB convinces you the fit is wrong, revise that '
            'part with plane_mode=agent and your coordinates. Document uncertain parts in limitations. These parts keep '
            'your direction and position and skip depth/right-angle overwrites. Depth conflicts remain visible '
            'as diagnostics rather than vetoing an explicit source-based override. Check the corrected native '
            'source views before acceptance. Use blocked only if you cannot propose a supported repair. '
            'Use accept when visible shell geometry is supported, with part_changes=null and any '
            'uncertainties in limitations. For blocked use part_changes=null. In findings cite implicated wall IDs and source slots. '
            'When request_slots is nonempty, other review/edit fields are ignored; no finished review or valid delta is needed to inspect or revisit views. '
            'Report the slots actually inspected in reviewed_slots.\nINITIAL SLOTS: ' + json.dumps(slots) +
            '\nREVIEW SUMMARY: ' + json.dumps(summary, separators=(',', ':')) +
            '\nQuery exact paths/IDs/keys before revising; page or use --all for complete results. Full files and repeated source-image requests remain available.')

        if advisory:
            prompt += ('\nADVISORY REVIEW: source-based uncertainty or unresolved predicted support does not block modeling. '
                       'Return blocked if no further supported repair is appropriate; the host will retain this valid '
                       'layout as explicitly partial, not accepted. Camera/source coordinates remain fixed.')

        def check_format(value):
            if 'parts' in value or 'part_changes' not in value:
                raise ValueError('Incompatible shell review format: use the current part_changes protocol')

        def validate(value):
            check_format(value)
            cited = value['reviewed_slots']
            if any(type(s) is not int or not 0 <= s < len(stage.data.frames) for s in cited):
                raise ValueError('Shell review cites a source slot outside this input')
            if value['decision'] == 'revise':
                resolve(review_context.revised_proposal(value, base), evidence, clouds)
            elif value['part_changes'] is not None:
                raise ValueError('Supply part_changes only for a shell revision')
            return value

        def deliver(requested):
            paths = shell_validation.review_images(stage.data, layout, requested, folder / ('requested_%06d' % len(slots)))
            slots.extend(requested)
            images.extend(paths)
            save_pending()
            return [(requested[4*i:4*i+4], path) for i,path in enumerate(paths)], 'Matched source/shell views; the source slots are printed on each row.'

        review = geometry_review_pages.with_view_requests(
            stage.ask, f'd0_shell_review_{revision:02d}', prompt + guidance, REVIEW_SCHEMA, images.copy(),
            out=folder / 'pages', count=len(stage.data.frames), shown=[],
            initial_slots=[slots[i:i+4] for i in range(0,len(slots),4)]+[None],
            deliver=deliver, validate=validate)
        receipt = dict(revision=revision, report=str(report_path), slots=slots)
        write(folder / 'decision.json', review)
        if review['decision'] == 'accept' or (advisory and review['decision']=='blocked'):
            status='partial' if advisory and (review['decision']=='blocked' or conflicts) else 'accepted'
            write(status_path, dict(receipt, status=status, decision=str(folder / 'decision.json')))
            diagnostic_limits = ['Unresolved predicted-plane or camera-clearance conflicts: ' + ', '.join(conflicts)] if conflicts else []
            layout['limitations'] = list(dict.fromkeys([*layout['limitations'], *review['limitations'], *diagnostic_limits]))
            return dict(layout, validation=str(status_path), quality_policy='advisory' if advisory else 'strict',
                        formally_accepted=False, unresolved_conflicts=conflicts)
        if review['decision'] == 'blocked':
            break
        next_proposal = review_context.revised_proposal(review, base)
        write(folder / 'applied_revision.json', dict(base={k: base[k] for k in ('path', 'base_id')}, proposal=next_proposal,
            changes=review_context.changes(proposal, next_proposal), mode='delta'))
        previous_proposal, proposal = proposal, next_proposal
    write(status_path, dict(receipt, status='blocked', decision=str(folder / 'decision.json')))
    raise ValueError('Shell validation requires a corrected layout or new source evidence: ' + str(status_path))


def load(record):
    path = Path(record['path'])
    if file_record(path) != record['file']:
        raise ValueError('Fixed shell layout metadata changed: ' + str(path))
    return read(path)


def prompt_text(record):
    if not record:
        return ''
    layout = load(record)
    parts = layout['parts']
    basis = layout.get('room_frame')
    prompt = ('\nLOCKED SHELL: these semantic roots and their geometry are installed before build(ctx). '
            'Declare exactly these structural IDs and kinds in objects; do not add other floor, wall, ceiling '
            'or column roots after locking, including structures beyond a doorway. Report unsupported extensions '
            'as limitations. Use root(id, kind) to reference an existing root. '
            'Keep its geometry and transform fixed. Attach fixtures to their own semantic roots. '
            'For a door or window hole call shell_opening(wall_id, start, end, bottom, top) in build(ctx), '
            'using inner arc lengths from xy[0] along the two-point straight or 3+ point curved wall and absolute part z. Keep this call in '
            'subsequent scripts and adjust only the local bounds if evidence changes. '
            'Native wall UVMap follows arc length. box_repeat and planar_complete still use planar projections. '
            'Use shell_material(id, material) for a custom wall/slab finish.\n'
            + json.dumps([{k: v for k, v in p.items() if k != 'color'} for p in parts], separators=(',', ':')))
    if basis:
        prompt += ('\nROOM COORDINATES: ctx.world_from_room and ctx.room_from_world are Blender matrices. '
                   'Use the room frame to reason about aligned dimensions and furniture yaw. Convert room '
                   'points and transforms to source world before authoring. Shell XY and camera matrices '
                   'use source world. Room axis anchors: ' + json.dumps(basis['anchor_walls']))
    return prompt

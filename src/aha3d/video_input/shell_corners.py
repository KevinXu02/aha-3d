"""Source-backed right-angle fits for short wall returns."""
from itertools import combinations

import numpy as np


def _line(normal, offset):
    return dict(normal=np.asarray(normal).tolist(), offset=float(offset))


def _corroborated(cameras, tolerance):
    return any(np.linalg.norm(a - b) > 2 * tolerance for a, b in combinations(cameras, 2))


def compare(main, free, views, *, tolerance=.055):
    """Compare return planes while holding the measured main wall fixed.

    Fit the perpendicular offset with equal weight per camera. The same source
    rays evaluate both candidates. Plane support excludes grazing-ray magnitude
    from the inlier test, but the per-view choice uses the paired ray residual.
    """
    main_n = np.asarray(main['normal'][:2])
    free_n = np.asarray(free['normal'][:2])
    right_n = np.array([-main_n[1], main_n[0]])
    if right_n @ free_n < 0:
        right_n = -right_n
    free_d = free['offset']
    right_d = np.median([np.median(points[:, :2] @ right_n) for _, _, points in views])
    fits = dict(right_angle=_line(right_n, right_d), free=_line(free_n, free_d))
    rows, right_votes, free_votes, conflicts = [], [], [], []
    for slot, camera, points in views:
        origin = camera[:2]
        rays = points - camera
        length = np.linalg.norm(rays, axis=1)
        right_along = rays[:, :2] @ right_n
        free_along = rays[:, :2] @ free_n
        paired = (np.abs(right_along) > .15 * length) & (np.abs(free_along) > .15 * length)
        paired &= (right_d - origin @ right_n) * right_along > 0
        paired &= (free_d - origin @ free_n) * free_along > 0
        row = dict(slot=int(slot), rays=int(paired.sum()))
        for key, normal, offset, denom in (('right_angle', right_n, right_d, right_along),
                                           ('free', free_n, free_d, free_along)):
            normal_error = np.abs(points[:, :2] @ normal - offset)
            ray_error = normal_error[paired] * length[paired] / np.abs(denom[paired])
            row[key] = dict(plane_p50=float(np.median(normal_error)),
                            plane_inliers=float(np.mean(normal_error < tolerance)),
                            ray_p50=float(np.median(ray_error)) if len(ray_error) >= 32 else None)
        if row['right_angle']['plane_inliers'] >= .55:
            right_votes.append(camera)
        elif (row['free']['plane_inliers'] >= .55 and
              row['right_angle']['plane_p50'] - row['free']['plane_p50'] > tolerance):
            conflicts.append(int(slot))
        if (row['rays'] >= 32 and row['free']['plane_inliers'] >= .55 and
                row['right_angle']['ray_p50'] - row['free']['ray_p50'] > .01):
            free_votes.append(camera)
        rows.append(row)
    if free['confirmed'] and _corroborated(free_votes, tolerance):
        selection = 'free'
    elif not conflicts and _corroborated(right_votes, tolerance):
        selection = 'right_angle'
    else:
        selection = 'insufficient_agreement'
    for line in fits.values():
        matrix = np.asarray([main_n, line['normal']])
        if abs(np.linalg.det(matrix)) > 1e-3:
            line['corner'] = np.linalg.solve(matrix, [main['offset'], line['offset']]).tolist()
    return dict(selection=selection, candidates=fits, views=rows, right_angle_conflicts=conflicts)


def fit_returns(walls, junctions, evidence, clouds):
    """Apply local right angles to connected short returns with measured support."""
    links = {}
    for joint, members in junctions.items():
        if len(members) != 2:
            continue
        a, b = sorted((identity for identity, _ in members), key=lambda i: walls[i]['length'])
        side, main = walls[a], walls[b]
        if side['length'] > .5 * main['length']:
            continue
        if abs(side['proposal_normal'] @ main['proposal_normal']) > .42:
            continue
        links.setdefault(a, []).append((b, joint))

    records = []
    for short in sorted(links, key=lambda i: -walls[i]['length']):
        neighbors = links[short]
        measured = evidence.get(short, {}).get('plane')
        views = clouds.get(short, ())
        anchors = [(main, joint) for main, joint in neighbors
                   if (evidence.get(main, {}).get('plane') or {}).get('confirmed')]
        if not anchors or not views:
            continue
        main, joint = max(anchors, key=lambda pair: walls[pair[0]]['length'])
        # Very narrow returns can locate a perpendicular plane without enough
        # lateral span to estimate a free direction.
        free = measured or dict(walls[short], confirmed=False)
        result = compare(walls[main], free, views)
        result['free_plane_source'] = 'source_depth' if measured else 'source_layout'
        line = result['candidates'].get(result['selection'], {})
        corner = line.get('corner')
        applied = corner is not None and np.linalg.norm(np.asarray(corner) - joint) <= .5
        if applied:
            walls[short].update(normal=np.asarray(line['normal']), offset=line['offset'],
                                plane_source='perpendicular_depth' if result['selection'] == 'right_angle'
                                else 'multiview_depth')
        records.append(dict(main=main, return_wall=short, applied=bool(applied), **result))
    return records


def room_frame(parts):
    """Choose XY from a supported near-perpendicular pair of long wall spans."""
    walls = []
    for part in parts:
        xy = np.asarray(part['xy'])
        delta = xy[1] - xy[0]
        length = np.linalg.norm(delta)
        if length >= 1.:
            tangent = delta / length
            walls.append((part['id'], xy, length, tangent))
    pairs = []
    for a, b in combinations(walls, 2):
        error = abs(np.dot(a[3], b[3]))
        if error > np.sin(np.deg2rad(12)):
            continue
        normals = np.asarray([[-w[3][1], w[3][0]] for w in (a, b)])
        origin = np.linalg.solve(normals, [n @ w[1][0] for n, w in zip(normals, (a, b))])
        gap = max(np.linalg.norm(w[1] - origin, axis=1).min() for w in (a, b))
        if gap <= .35:
            pairs.append(((min(a[2], b[2]), -gap, -error), a, b, origin, error))
    if not pairs:
        return None
    _, a, b, origin, error = max(pairs, key=lambda row: row[0])
    # Fourfold averaging accounts for an interchangeable X/Y assignment and
    # for opposite tangents. Pick the equivalent yaw closest to the old X axis.
    angles = [4 * np.arctan2(w[3][1], w[3][0]) for w in (a, b)]
    weight = np.asarray([a[2], b[2]])
    yaw = np.arctan2(weight @ np.sin(angles), weight @ np.cos(angles)) / 4
    c, s = np.cos(yaw), np.sin(yaw)
    world = np.array([[c, -s, 0, origin[0]], [s, c, 0, origin[1]], [0, 0, 1, 0], [0, 0, 0, 1]])
    local = np.eye(4)
    local[:3, :3] = world[:3, :3].T
    local[:3, 3] = -local[:3, :3] @ world[:3, 3]
    return dict(anchor_walls=[a[0], b[0]], yaw_degrees=float(np.rad2deg(yaw)),
                perpendicular_deviation_degrees=float(np.rad2deg(np.arcsin(error))),
                world_from_room=world.tolist(), room_from_world=local.tolist())

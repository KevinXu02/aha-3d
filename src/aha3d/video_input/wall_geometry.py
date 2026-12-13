"""Ordered interior wall profiles, parameterized by inner-face arc length."""
import numpy as np


def is_polyline(part):
    return len(part['xy']) > 2


def segment_lengths(xy):
    return np.linalg.norm(np.diff(xy, axis=0), axis=1)


def arc_lengths(xy):
    return np.r_[0., np.cumsum(segment_lengths(xy))]


def total_length(xy):
    return float(arc_lengths(xy)[-1])


def tangents(xy):
    return np.diff(xy, axis=0) / segment_lengths(xy)[:, None]


def inward_normals(xy, normal=None):
    if len(xy) == 2 and normal is not None:
        return np.asarray([normal], float)
    return tangents(xy)[:, ::-1] * [-1, 1]


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _strip_intersection(points, identity):
    ends = np.roll(points, -1, axis=0)
    for i, (a, b) in enumerate(zip(points, ends)):
        for j in range(i + 1, len(ends)):
            c, d = points[j], ends[j]
            if j == i + 1 or (i == 0 and j == len(ends) - 1):
                # Adjacent segments can only intersect beyond the join by backtracking.
                if cross(b-a, d-c) != 0 or (b-a) @ (d-c) >= 0:
                    continue
            elif (np.any(np.maximum(a, b) < np.minimum(c, d)) or
                  np.any(np.maximum(c, d) < np.minimum(a, b)) or
                  cross(b-a, c-a) * cross(b-a, d-a) > 0 or
                  cross(d-c, a-c) * cross(d-c, b-c) > 0):
                continue
            return f'{identity}: intersecting segments {i} and {j}'


def validate_profile(xy, identity):
    p = np.asarray(xy, float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError(f'{identity}: expected at least two finite XY vertices')
    for i, length in enumerate(segment_lengths(p)):
        if length < 1e-4:
            raise ValueError(f'{identity}: collapsed inner segment {i}')


def exterior(xy, thickness, *, normal=None, identity='wall', warnings=None):
    normals = inward_normals(xy, normal)
    offsets = np.empty_like(xy, dtype=float)
    offsets[0], offsets[-1] = normals[0], normals[-1]
    for i, (a, b) in enumerate(zip(normals, normals[1:]), 1):
        denominator = 1 + a @ b
        if denominator < .15:
            if warnings is not None:
                warnings.append(f'{identity}: unstable miter at vertex {i}, using incoming normal')
            offsets[i] = a
            continue
        offsets[i] = (a + b) / denominator
    return np.asarray(xy) - thickness * offsets


def validate_strip(part):
    """Return advisory diagnostics for a resolved wall, including inner crossings."""
    identity = part['id']
    p = np.asarray(part['xy'], float)
    validate_profile(p, identity)
    normal = part.get('normal')
    warnings = []
    directions = tangents(p)
    for i, (a, b) in enumerate(zip(directions, directions[1:]), 1):
        if a @ b <= -.999:
            warnings.append(f'{identity}: reversal at vertex {i}')
    q = exterior(p, part['thickness'], normal=normal, identity=identity, warnings=warnings)
    for i, (t, n) in enumerate(zip(directions, inward_normals(p, normal))):
        delta = q[i+1] - q[i]
        if np.linalg.norm(delta) < 1e-4 or delta @ t <= 0:
            warnings.append(f'{identity}: collapsed or inverted exterior segment {i}')
        quad = np.array([p[i], q[i], q[i+1], p[i+1]])
        edges = np.roll(quad, -1, axis=0) - quad
        # Strictly positive turns imply positive area. Measured straight
        # normals may reverse the winding of the entire strip.
        turns = cross(edges, np.roll(edges, -1, axis=0))
        if (np.any((p[i:i+2] - q[i:i+2]) @ n <= 0) or np.any(turns * cross(t, n) <= 0)):
            warnings.append(f'{identity}: invalid strip quad at segment {i}')
    crossing = _strip_intersection(np.vstack((p, q[::-1])), identity)
    if crossing:
        warnings.append(crossing)
    return warnings


def interpolate(xy, thickness, s, *, normal=None):
    """Return corresponding inner and outer XY for scalar or vector s."""
    arc = arc_lengths(xy)
    s = np.asarray(s, float)
    if np.any((s < 0) | (s > arc[-1])):
        raise ValueError('Position outside wall arc')
    i = np.clip(np.searchsorted(arc, s) - 1, 0, len(arc)-2)
    f = ((s - arc[i]) / (arc[i+1] - arc[i]))[..., None]
    def at(points):
        return (1-f) * points[i] + f * points[i+1]
    return at(np.asarray(xy)), at(exterior(xy, thickness, normal=normal))


def project_points(xy, points_2d):
    """Nearest finite distance, clamped arc coordinate and terminal overrun."""
    points = np.asarray(points_2d)
    arc = arc_lengths(xy)
    best = np.full(len(points), np.inf)
    s, overhang = np.zeros(len(points)), np.zeros(len(points))
    for i, t in enumerate(tangents(xy)):
        delta = points - xy[i]
        along = delta @ t
        length = arc[i+1] - arc[i]
        local = np.clip(along, 0, length)
        distance = np.linalg.norm(delta - local[:, None] * t, axis=1)
        closer = distance < best
        best[closer] = distance[closer]
        s[closer] = arc[i] + local[closer]
        excess = np.maximum(-along if i == 0 else 0., along-length if i == len(xy)-2 else 0.)
        overhang[closer] = np.broadcast_to(excess, best.shape)[closer]
    return best, s, overhang

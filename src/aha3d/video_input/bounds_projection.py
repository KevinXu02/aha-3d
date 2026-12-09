"""Project an axis-aligned box into a calibrated OpenCV source raster."""
from itertools import product
from typing import NamedTuple

import numpy as np

from aha3d.placement.report import hull


class Projection(NamedTuple):
    bbox_xyxy: list
    area: float
    near_clipped: bool
    in_view_share: float = 1.0


def _clip_polygon(polygon, axis, boundary, sign):
    """Clip an ordered convex polygon to one raster half-plane."""
    clipped = []
    for a, b in zip(polygon[-1:] + polygon[:-1], polygon):
        da, db = sign * (a[axis] - boundary), sign * (b[axis] - boundary)
        if (da < 0) != (db < 0):
            intersection = a + (da / (da - db)) * (b - a)
            intersection[axis] = boundary
            clipped.append(intersection)
        if db >= 0:
            clipped.append(b)
    return clipped


def project_box(bounds, camera_from_bounds, k, size, margin=0., *, near=0.02):
    """Return the raster ROI, footprint area and whether the near plane cuts the box."""
    if bounds is None:
        return None
    corners = np.array(list(product(*zip(*bounds))))
    camera = corners @ camera_from_bounds[:3, :3].T + camera_from_bounds[:3, 3]
    if not np.isfinite(camera).all():
        raise ValueError('Nonfinite source projection')
    front = camera[:, 2] >= near
    if not front.any():
        return None
    near_clipped = not front.all()
    vertices = list(camera[front])
    if near_clipped:
        # A single bit flip connects adjacent corners in product order.
        for i in np.flatnonzero(front):
            for bit in (1, 2, 4):
                j = i ^ bit
                if not front[j]:
                    a, b = camera[i], camera[j]
                    point = a + (near - a[2]) / (b[2] - a[2]) * (b - a)
                    point[2] = near
                    vertices.append(point)
    pixels = vertices @ np.asarray(k).T
    xy = pixels[:, :2] / pixels[:, 2:]
    polygon = [np.asarray(p) for p in hull(xy)]
    for axis, limit in enumerate(size):
        polygon = _clip_polygon(polygon, axis, 0, 1)
        polygon = _clip_polygon(polygon, axis, limit, -1)
    if not polygon:
        return None
    if len(polygon) >= 3:
        x, y = (np.asarray(polygon) - polygon[0]).T
        area = float(abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) / 2)
    else:
        area = 0.0
    if area == 0.0 and margin <= 0.:
        return None
    low = np.maximum(np.min(polygon, axis=0) - margin, 0)
    high = np.minimum(np.max(polygon, axis=0) + margin, size)
    if not (high > low).all():
        return None
    if near_clipped:
        share = 0.25
    else:
        lo_raw, hi_raw = xy.min(axis=0), xy.max(axis=0)
        clipped_box = np.maximum(np.minimum(hi_raw, size) - np.maximum(lo_raw, 0), 0).prod()
        raw_box = max(1., float(np.maximum(hi_raw - lo_raw, 0).prod()))
        share = float(clipped_box / raw_box)
    return Projection([*low.tolist(), *high.tolist()], area, near_clipped, share)


def project(data, bounds, world_from_frame=None, margin=0.):
    """Project static root bounds into every calibrated source view."""
    result = {identity: [] for identity in bounds}
    if not bounds:
        return result
    frame_area = float(np.prod(data.size))
    for slot in range(len(data.frames)):
        camera = np.linalg.inv(data.pose(slot))
        if world_from_frame is not None:
            camera = camera @ world_from_frame
        k = data.K(slot)
        for identity, box in bounds.items():
            p = project_box((box['min'], box['max']), camera, k, data.size, margin)
            if p:
                result[identity].append(dict(slot=slot, bbox_xyxy=p.bbox_xyxy,
                    projected_fraction=p.area / frame_area, near_clipped=p.near_clipped))
    return result

"""NumPy-only search shared by the host and Blender's BVHTree worker."""
import numpy as np


def fit_targets(mesh, jobs, build):
    with np.load(mesh) as data:
        vertices, faces, parts = data['vertices'], data['faces'], data['parts']
    results = []
    for job in jobs:
        # Compact the target before building its tree, especially for Blender lists.
        sample = dict(job)
        triangles = faces[sample.pop('selected')[parts]]
        indices, local = np.unique(triangles.ravel(), return_inverse=True)
        cast = build(vertices[indices], local.reshape(-1, 3).astype('i'))
        results.append(_solve(cast, **sample))
    return results


def _rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _solve(cast, *, origins, directions, z, t, target, pivot, yaw, limit):
    # Rays reach the measured point at t=1. Keep known occluders fixed. Where
    # the target was first, the surface behind it is unknown if it moves away.
    bg = np.where(target | ~np.isfinite(t), np.inf, t)
    residual = (t-1)*z
    miss = np.where(target, np.minimum(limit, np.abs(residual)+.065), limit)
    miss[target & (residual < -limit)] = .04
    hits = int(target.sum())
    centered = origins-pivot
    axes = _rotation(-yaw)
    regularizer = np.array([40, 40, 6, 6, 6, 5])

    def cost(delta):
        # Inverse of local scale then world yaw, with row-vector rays.
        scale = 1 + delta[3:]*.01
        inverse = (_rotation(yaw+np.radians(delta[2])) / scale) @ axes
        shift = [delta[0]*.001, delta[1]*.001, 0]
        o = ((centered-shift) @ inverse + pivot).astype('f')
        d = (directions @ inverse).astype('f')
        first = np.fmin(cast(o, d), bg)
        error = np.where(np.isfinite(first), np.minimum(abs(first-1)*z, limit), miss)
        return 1000*error.sum()/hits + .8*np.sum((delta/regularizer)**2)

    delta = np.zeros(6)
    before = best = cost(delta)
    steps = np.diag([30, 30, 4, 6, 6, 4])
    for step in (1, .65, .4, .23, .11, .05):
        for axis in (0, 1, 5, 2, 3, 4, 0, 1):
            move = steps[axis]*step
            for _ in range(3):
                plus, minus = cost(delta+move), cost(delta-move)
                if min(plus, minus) >= best:
                    break
                delta += move if plus <= minus else -move
                best = min(plus, minus)

    dx, dy, angle, *scale = delta.round(2).tolist()
    return dict(rays=hits, before_cost=round(float(before), 4), after_cost=round(float(best), 4),
                improvement=round(float(before-best), 4), dx_mm=dx, dy_mm=dy, dyaw_deg=angle,
                scale_pct=scale, pivot_world_m=pivot.tolist())

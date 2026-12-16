"""Geometry-only source retrieval. All boxes use native half-open raster coordinates."""
from itertools import product

import numpy as np

from .bounds_projection import project_box


def _evidence(s, slot, box, bounds, point):
    if s.grid is None:
        return dict(matches=0, blocked=0, background=0, missing=0, valid_fraction=0.)
    grid = s.grid.data[slot]
    scale = np.array(grid.shape[::-1]) / s.size
    low, high = np.minimum(np.array(box).reshape(2, 2) * scale, grid.shape[::-1])
    x, y = np.floor(low).astype(int)
    w, h = np.ceil(high).astype(int) - [x, y]
    # Sample original pixels, including sub-grid targets. Cap large crops per camera.
    yy, xx = np.mgrid[y:y+h:max(1, (h+23)//24), x:x+w:max(1, (w+23)//24)]
    sample = grid[yy, xx].ravel()
    pose = s.poses[slot]
    z = (sample['xyz'] - pose[:3, 3]) @ pose[:3, 2]
    if point is None:
        uv = np.c_[xx.ravel(), yy.ravel()]
        if s.grid_k[slot] is None:
            camera_rays = np.c_[(uv+.5)/scale, np.ones(len(uv))] @ s.inv_k[slot].T
        else:
            camera_rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(s.grid_k[slot]).T
        rays = camera_rays @ pose[:3, :3].T
        # Ray parameter is camera Z, not range.
        t = (bounds[:, None] - pose[:3, 3]) / np.where(rays == 0, 1e-15, rays)
        entry, exit_z = np.maximum(t.min(0).max(1), .02), t.max(0).min(1)
        hit = exit_z >= entry
        if not hit.any():  # A tiny footprint may miss every grid center.
            corners = np.array(list(product(*bounds.T)))
            depths = (corners - pose[:3, 3]) @ pose[:3, 2]
            entry, exit_z = depths.min(), depths.max()
            hit[:] = True
    else:
        entry = exit_z = (point - pose[:3, 3]) @ pose[:3, 2]
        hit = np.ones(len(z), bool)
    valid = sample['valid'] & hit
    tol = np.maximum(.03, .02 * entry)
    blocked = int((valid & (z < entry - tol)).sum())
    background = int((valid & (z > exit_z + tol)).sum())
    n = int(valid.sum())
    return dict(matches=n-blocked-background, blocked=blocked, background=background,
                missing=int(hit.sum())-n, valid_fraction=float(n / hit.sum()))


class ViewSearch:
    def _ids(self, slot):
        frame = self.frames[slot]
        return dict(slot=slot, source_frame=frame['source_frame'], timeline_frame=frame['timeline_frame'])

    def best_views(self, target, k=5, *, radius_m=.05, pad=.10):
        bounds = np.asarray(target, float)
        point = bounds if bounds.shape == (3,) else None
        if point is not None:
            bounds = np.array([point-radius_m, point+radius_m])
        if bounds.shape != (2, 3) or np.any(bounds[1] < bounds[0]) or pad < 0:
            raise ValueError('Expected a point or ordered XYZ bounds and nonnegative padding')
        corners = np.array(list(product(*bounds.T)))
        camera = corners @ self.inverse[:, :3, :3].transpose(0, 2, 1) + self.inverse[:, None, :3, 3]
        u, v, z = (camera @ self.k.transpose(0, 2, 1)).transpose(2, 0, 1)
        visible = ((z >= .02).any(1) & (u >= 0).any(1) & (u <= self.size[0]*z).any(1)
                   & (v >= 0).any(1) & (v <= self.size[1]*z).any(1))
        rows = []
        for index, slot in enumerate(np.flatnonzero(visible).tolist()):
            if index and index % 32 == 0 and self.grid is not None:
                self.grid.release()
            p = project_box(bounds, self.inverse[slot], self.k[slot], self.size)
            if not p:
                continue
            evidence = _evidence(self, slot, p.bbox_xyxy, bounds, point)
            valid = sum(evidence[key] for key in ('matches', 'blocked', 'background'))
            score = p.area*p.in_view_share*(evidence['matches']+1)/(valid+2)*(1-evidence['blocked']/max(valid, 1))
            lo, hi = np.array(p.bbox_xyxy).reshape(2, 2)
            margin = pad * (hi - lo)
            box = np.r_[np.maximum(0, np.floor(lo-margin)), np.minimum(self.size, np.ceil(hi+margin))]
            rows.append(dict(**self._ids(slot), bbox_xyxy=box.astype(int).tolist(), score=float(score),
                             near_clipped=p.near_clipped, visibility='measured' if valid else 'unknown', **evidence))
        centers = self.poses[:, :3, 3]
        directions = centers - bounds.mean(0)
        distance = np.linalg.norm(directions, axis=1)
        directions /= np.maximum(distance[:, None], 1e-9)
        diversity = np.ones(len(centers))
        picks = []
        while rows and len(picks) < k:
            best = max(rows, key=lambda r: (r['matches'] > 0, r['score']*diversity[r['slot']], -r['slot']))
            rows.remove(best)
            picks.append(best)
            i = best['slot']
            baseline = np.linalg.norm(centers-centers[i], axis=1) / max(distance[i], .01)
            novelty = np.linalg.norm(directions-directions[i], axis=1) + baseline
            diversity = np.minimum(diversity, .25 + np.minimum(.75, novelty))
        return picks

    def representatives(self, count=24):
        """Cover camera poses and keep the cluster membership for drill-down."""
        if type(count) is not int or count < 1:
            raise ValueError('Expected a positive representative count')
        n = len(self.frames)
        if n <= 27 or n <= count:
            return [dict(**self._ids(i), members=[i]) for i in range(n)]
        centers = self.poses[:, :3, 3]
        features = np.c_[centers/max(np.ptp(centers, axis=0).max(), 1e-6), self.poses[:, :3, 2]]
        distances = np.full(n, np.inf)
        labels = np.zeros(n, int)
        seeds = []
        for j in range(count):
            i = int(np.argmax(distances))
            seeds.append(i)
            d = ((features-features[i])**2).sum(1)
            labels[d < distances] = j
            distances = np.minimum(distances, d)
            distances[i] = -1
            labels[i] = j
        seen = set()
        def voxels(i):
            if self.grid is None:
                return set()
            frame = self.grid.data[i, ::32, ::32]
            return set(map(tuple, np.floor(frame['xyz'][frame['valid']] / .5).astype(int)))
        result = []
        for j in range(len(seeds)):
            members = np.flatnonzero(labels == j)
            group = features[members]
            d = ((group-group.mean(0))**2).sum(1)
            tied = members[np.isclose(d, d.min())].tolist()
            i = max(tied, key=lambda i: len(voxels(i)-seen))
            seen.update(voxels(i))
            result.append(dict(**self._ids(i), members=members.tolist()))
        return result

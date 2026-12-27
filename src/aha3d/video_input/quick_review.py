"""Static, calibrated first-hit review in predicted world metres."""
from functools import lru_cache
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import cv2 as cv
except (ImportError, OSError):
    cv = None

from aha3d.io import file_key, read, signature, write
from .adaptive_tools import blender, selected_slots
from .bounds_projection import project_box
from .reference_grid import grid_sources
from .review_fit import fit_targets
from .survey import Survey

SIGN = '+ farther / − nearer'
BG = (21, 26, 34)


def _ms(start):
    return round((monotonic()-start)*1000, 2)


class _Side:
    def __init__(self, context, scene, cache, times):
        self.context, self.scene, self.times = context, scene, times
        # Mesh exports and ray hits depend on the authoring frame, unlike the source grid.
        self.path = cache / signature([file_key(scene), context.get('_review_frame')])[:24]
        start = monotonic()
        if not self.path.exists():
            with TemporaryDirectory(dir=cache) as tmp:
                stage = Path(tmp) / 'export'
                blender(context, scene, stage, 'room_probe', world_from_frame=context.get('_review_frame'))
                try:
                    stage.rename(self.path)
                except OSError:
                    # A parallel worker can win the rename (EEXIST or ENOTEMPTY).
                    if not self.path.is_dir():
                        raise
            times['export'] += _ms(start)
        self.meta = read(self.path / 'worker.json')
        self.mesh = self.path / 'mesh.npz'
        with np.load(self.mesh) as data:
            self.parts, self.bounds, self.roots = data['parts'], data['bounds'], data['roots']
        self.tree = None
        self.edges = None
        self.hits = {}
        self.samples = self.path/'measured.npz'
        try:
            from embreex.rtcore_scene import EmbreeScene
            from embreex.mesh_construction import TriangleMesh
        except (ImportError, OSError):
            self.backend = 'BVHTree'
        else:
            self.backend = 'embreex'
            self.scene_type, self.mesh_type = EmbreeScene, TriangleMesh

    def structure(self):
        if self.edges is None:
            path = self.path / 'edges.npz'
            if path.is_file():
                with np.load(path) as data:
                    self.edges = dict(data)
            else:
                self.edges = _structure(self)
                with TemporaryDirectory(dir=self.path) as tmp:
                    staged = Path(tmp) / path.name
                    np.savez(staged, **self.edges)
                    staged.replace(path)
        return self.edges

    def cast(self, origins, directions, *, max_m=30.):
        if not len(self.parts) or not len(directions):
            return np.full(len(directions), -1, 'i'), np.full(len(directions), np.nan, 'f')
        if self.backend == 'BVHTree':
            return next(self.batch([(origins, directions, max_m)]))
        start = monotonic()
        if self.tree is None:
            self.tree = self.scene_type()
            with np.load(self.mesh) as data:
                self.geometry = self.mesh_type(self.tree, data['vertices'], data['faces'])
            self.tree.run(np.zeros((1, 3), 'f'), np.ones((1, 3), 'f'))
            self.times['build'] += _ms(start)
            start = monotonic()
        d = np.ascontiguousarray(directions, 'f')
        o = np.ascontiguousarray(np.broadcast_to(origins, d.shape), 'f')
        result = self.tree.run(o, d, output=1)
        ids, t = result['primID'], result['tfar']
        miss = (ids < 0) | (t*np.sqrt(np.einsum('ij,ij->i', d, d)) > max_m)
        ids[miss], t[miss] = -1, np.nan
        self.times['cast'] += _ms(start)
        return ids, t

    def batch(self, jobs):
        if self.backend == 'embreex':
            for o, d, limit in jobs:
                yield self.cast(o, d, max_m=limit)
            return
        with TemporaryDirectory(dir=self.path.parent) as tmp:
            paths = []
            for i, (o, d, limit) in enumerate(jobs):
                paths.append(str(Path(tmp) / f'{i}.npz'))
                np.savez(paths[-1], origins=o, directions=d, max_m=limit)
            if paths:
                out = Path(tmp) / 'bvh'
                result = blender(self.context, self.scene, out, 'room_probe', mesh=str(self.mesh), jobs=paths)
                for key in ('build', 'cast'):
                    self.times[key] += result[key]
                for i in range(len(paths)):
                    with np.load(out / f'{i}.npz') as data:
                        hit = data['ids'], data['t']
                    yield hit

    def _target_cast(self, vertices, faces):
        tree = self.scene_type()
        self.mesh_type(tree, vertices, faces)

        def cast(o, d):
            result = tree.run(o, d, output=1)
            return np.where(result['primID'] >= 0, result['tfar'], np.nan)

        return cast

    def fit(self, jobs):
        if self.backend == 'embreex':
            return fit_targets(self.mesh, jobs, self._target_cast)
        # Run the entire search in one worker, without exporting again.
        with TemporaryDirectory(dir=self.path.parent) as tmp:
            paths = []
            for i, job in enumerate(jobs):
                paths.append(str(Path(tmp) / f'{i}.npz'))
                np.savez(paths[-1], **job)
            result = blender(self.context, self.scene, Path(tmp)/'bvh', 'room_probe',
                             mesh=str(self.mesh), fits=paths)
            return result['rows']


def _groups(ids):
    idx = np.flatnonzero(ids >= 0)
    if len(idx):
        idx = idx[np.argsort(ids[idx], kind='stable')]
        for part in np.split(idx, np.flatnonzero(np.diff(ids[idx]))+1):
            yield int(ids[part[0]]), part


def stats(e):
    if not len(e):
        return dict(rays=0, p50_signed_mm=None, mae_mm=None, p90_mm=None)
    a = np.abs(e)
    return dict(rays=len(e), p50_signed_mm=round(float(np.median(e)), 3),
                mae_mm=round(float(a.mean()), 3), p90_mm=round(float(np.percentile(a, 90)), 3))


def _summary(ids, errors, slots, paired):
    """Reduce common rays once per distinct owner on either side."""
    ok = ids >= 0
    common = ok.all(0)
    idx = np.flatnonzero(common)
    owners = ids[-1, idx]
    if paired:
        changed = idx[owners != ids[0, idx]]
        idx = np.r_[idx, changed]
        owners = np.r_[owners, ids[0, changed]]
    rows = {}
    for root, indices in _groups(owners):
        keep = idx[indices]
        row = stats(errors[-1, keep])
        row['impact'] = float(np.minimum(np.abs(errors[-1, keep]), 1000).sum())
        if paired:
            row['before'] = stats(errors[0, keep])
            row['delta_mae_mm'] = round(row['mae_mm']-row['before']['mae_mm'], 2)
            delta = np.abs(errors[-1, keep])-np.abs(errors[0, keep])
            count = np.bincount(slots[keep])
            worst = np.bincount(slots[keep], delta)/np.maximum(1, count)
            row['worst_regressed_slot'] = int(worst.argmax()) if worst.max() > 0 else None
        rows[root] = row
    pooled = dict(valid=len(common), misses=(~ok).sum(1).tolist(), **stats(errors[-1, common]))
    if paired:
        pooled.update(before=stats(errors[0, common]), lost=int((ok[0] & ~ok[1]).sum()),
                      gained=int((ok[1] & ~ok[0]).sum()))
        counts = [np.bincount(i[i >= 0]) for i in ids]
        same = np.bincount(ids[0, common & (ids[0] == ids[1])])
        for r in set().union(*(np.flatnonzero(c) for c in counts)):
            old, new, both = (int(c[r]) if r < len(c) else 0 for c in [*counts, same])
            rows.setdefault(int(r), dict(impact=0, **stats([]))).update(
                before_hits=old, after_hits=new, retained=both, lost=old-both, gained=new-both,
                union=old+new-both)
    return rows, pooled


def _dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def _ridges(vertices, faces):
    """Undirected triangle adjacency, including single-sided mesh boundaries."""
    a, b, c = vertices[faces].transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1, keepdims=True))
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges.sort(axis=1)
    keys = edges[:, 0].astype('i8') * len(vertices) + edges[:, 1]
    order = keys.argsort(kind='stable')
    first = np.flatnonzero(np.r_[True, np.diff(keys[order]) != 0])
    last = np.r_[first[1:], len(order)]-1
    n = normals[np.stack([order[first], order[last]], axis=1)//3]
    n[first == last, 1] *= -1
    cosine = _dot(n[:, 0], n[:, 1])
    keep = cosine < 1-1e-6
    ab, n, cosine = vertices[edges[order[first[keep]]]], n[keep], cosine[keep]
    sharp = cosine <= np.cos(np.deg2rad(42))
    # Aggregate the turn across parallel bevel strips. Keep the strongest
    # central ridge, even if each individual step is below the threshold.
    delta = ab[:, 1]-ab[:, 0]
    length = np.linalg.norm(delta, axis=1)
    ids = np.flatnonzero((length > .018) & (cosine < .995) & ~sharp)
    if len(ids):
        from scipy.spatial import cKDTree
        centers = ab[ids].mean(1)
        pairs = cKDTree(centers).query_pairs(.022, output_type='ndarray')
        i, j = ids[pairs.T]
        parallel = np.abs(_dot(delta[i], delta[j])) > .999*length[i]*length[j]
        i, j = i[parallel], j[parallel]
        turn = (n[i] @ n[j].transpose(0, 2, 1)).min((1, 2))
        # Opposite sides of a thin board are separate corners. On a
        # rounded corner, choose the ridge nearest the middle of the turn.
        same = _dot(n[i].sum(1), n[j].sum(1)) > 0
        i, j, turn = i[same], j[same], turn[same]
        mid = ab.mean(1)
        total = mid.copy()
        np.add.at(total, i, mid[j])
        np.add.at(total, j, mid[i])
        count = 1+np.bincount(np.r_[i, j], minlength=len(ab))
        distance = np.linalg.norm(mid-total/count[:, None], axis=1)
        rank = cosine.round(3)+distance
        strong = turn <= np.cos(np.deg2rad(42))
        sharp[i[strong]] = sharp[j[strong]] = True
        sharp[np.where(rank[i] <= rank[j], j, i)] = False
    return ab, n, sharp


def _structure(side):
    """Cache part indices, independent of the names in a before/after comparison."""
    with np.load(side.mesh) as mesh:
        vertices, faces = mesh['vertices'], mesh['faces']
    offsets = np.searchsorted(side.parts, np.arange(len(side.roots)+1))
    parts, segments, normals, creases, rings, ring_parts = [], [], [], [], [], []
    panels = {}
    for k, (start, end) in enumerate(zip(offsets, offsets[1:])):
        if start == end:
            continue
        tri = faces[start:end]
        sample = vertices[tri[::max(1, len(tri)//384)]].reshape(-1, 3)
        thickness, width, span = np.linalg.eigvalsh(np.cov(sample.T))
        if width < .008**2 or span < .026**2:
            continue  # Keep broad surfaces even when they have zero thickness.
        pts = vertices[np.unique(tri)]
        axes = np.linalg.eigh(np.cov(pts.T))[1]
        xyz = pts @ axes
        extent = np.ptp(xyz, axis=0)
        center = ((xyz.min(0)+xyz.max(0))/2) @ axes.T
        planar = thickness < .001**2
        if not planar and extent[0] < .018 and extent[1] < .8*extent[2]:
            a, b, c = (vertices[tri]-center).transpose(1, 0, 2)
            if abs(_dot(a, np.cross(b, c)).sum()) < 1.5*extent.prod():
                continue  # Wire handles
        if extent[0] < .18*extent[1]:
            radius = np.linalg.norm((pts-center) @ axes[:, 1:], axis=1)
            if not planar and extent[1] > .15 and extent[1] > .95*extent[2] and radius.min() > .85*radius.max():
                rings.append(pts)
                ring_parts.append(np.full(len(pts), k, 'i'))
                continue
            panels.setdefault(side.roots[k], []).append((extent[2], k, center, axes, extent, pts))
        ab, n, sharp = _ridges(vertices, tri)
        parts.append(np.full(len(ab), k, 'i'))
        segments.append(ab)
        normals.append(n)
        creases.append(sharp)

    # Remove concentric inset molding, irrespective of mesh export order.
    nested = []
    for group in panels.values():
        kept = []
        for _, k, center, axes, extent, pts in sorted(group, reverse=True):
            margins = [np.ptp(other @ axes, axis=0)[1:]-extent[1:]
                       for c, other in kept if np.linalg.norm(c-center) < .012]
            if any(d.min() > .004 and d.max() < .058 and np.ptp(d) < .009 for d in margins):
                nested.append(k)
            else:
                kept.append((center, pts))
    part = np.concatenate(parts, dtype='i') if parts else np.empty(0, 'i')
    keep = ~np.isin(part, nested)
    return dict(part=part[keep], ab=np.concatenate(segments)[keep] if parts else np.empty((0, 2, 3), 'f'),
                normals=np.concatenate(normals)[keep] if parts else np.empty((0, 2, 3), 'f'),
                sharp=np.concatenate(creases)[keep] if parts else np.empty(0, bool),
                rings=np.concatenate(rings) if rings else np.empty((0, 3), 'f'),
                ring_parts=np.concatenate(ring_parts) if rings else np.empty(0, 'i'))


def _hull(points, origin, proj):
    p = (points-origin) @ proj.T
    xy = p[:, :2]/p[:, 2:].clip(.01)
    if cv is not None:
        return cv.convexHull(xy.astype('f'), returnPoints=False).ravel()
    from scipy.spatial import ConvexHull
    return ConvexHull(xy).vertices


def _project(side, targets, origin, proj, size):
    g = side.structure()
    selected = np.isin(side.labels, targets)
    offsets = np.searchsorted(g['part'], np.arange(len(selected)+1))
    starts, ends = offsets[:-1][selected], offsets[1:][selected]
    # Test contiguous part slices before gathering the few surviving ridges.
    indices, contours = [], []
    for a, b in zip(starts, ends):
        if a == b:
            continue
        front = _dot(g['normals'][a:b], (origin-g['ab'][a:b, 0])[:, None]) > 0
        rim = front[:, 0] != front[:, 1]
        pick = np.flatnonzero(rim | (front[:, 0] & g['sharp'][a:b]))
        indices.append(a+pick)
        contours.append(rim[pick])
    idx = np.concatenate(indices) if indices else np.empty(0, int)
    contour = np.concatenate(contours) if contours else np.empty(0, bool)
    ab, roots = g['ab'][idx], side.labels[g['part'][idx]]
    band = np.zeros(len(ab), 'i')
    # A circular band has one outer envelope. Connect the tangencies of
    # stacked bands to show the sides of a wire basket without its wires.
    for root, ids in _groups(np.where(selected[g['ring_parts']], side.labels[g['ring_parts']], -1)):
        points, part = g['rings'][ids], g['ring_parts'][ids]
        loops = [rows[_hull(points[rows], origin, proj)] for _, rows in _groups(part)]
        pairs = [np.stack([loop, np.roll(loop, -1)], axis=1) for loop in loops]
        centers = np.array([points[rows].mean(0) for _, rows in _groups(part)])
        if len(loops) > 1 and np.ptp(centers[:, :2], axis=0).max() < .02:
            hull = _hull(points, origin, proj)
            links = np.stack([hull, np.roll(hull, -1)], axis=1)
            pairs.append(links[part[links[:, 0]] != part[links[:, 1]]])
        pairs = np.concatenate(pairs)
        extra = points[pairs]
        ab = np.concatenate([ab, extra])
        roots = np.r_[roots, np.full(len(extra), root)]
        contour = np.r_[contour, np.ones(len(extra), bool)]
        band = np.r_[band, part[pairs[:, 0]]+1]

    p = (ab-origin) @ proj.T
    valid = p[:, :, 2].max(1) > .01
    p, roots, contour, band = (x[valid] for x in (p, roots, contour, band))
    for i in (0, 1):
        low = p[:, i, 2] < .01
        a, b = p[low, i], p[low, 1-i]
        p[low, i] = a+(b-a)*((.01-a[:, 2:])/(b[:, 2:]-a[:, 2:]))
    p[:, :, :2] /= p[:, :, 2:]
    p[:, :, 2] = 1/p[:, :, 2]  # Inverse depth is affine in screen space.
    delta = p[:, 1]-p[:, 0]
    d = np.where(np.abs(delta[:, :2]) < 1e-9, 1e-9, delta[:, :2])
    lo, hi = (-.5-p[:, 0, :2])/d, (np.array(size)-.5-p[:, 0, :2])/d
    t0 = np.maximum(0, np.minimum(lo, hi).max(1))
    t1 = np.minimum(1, np.maximum(lo, hi).min(1))
    length = (t1-t0)*np.linalg.norm(d, axis=1)
    ok = length > .05
    start = p[ok, 0]+delta[ok]*t0[ok, None]
    end = p[ok, 0]+delta[ok]*t1[ok, None]
    return start, end, roots[ok], contour[ok], band[ok], length[ok]


def _paths(side, targets, origin, proj, size, zone):
    a, b, roots, contour, band, length = _project(side, targets, origin, proj, size)
    if not len(a):
        return {}, {}
    n = np.ceil(length/1.5).astype(int)
    line = np.repeat(np.arange(len(a)), n)
    t = (np.arange(len(line))-np.repeat(n.cumsum()-n, n)+.5)/n[line]
    delta = b-a
    p = a[line]+delta[line]*t[:, None]
    # Sample both sides of silhouettes inside the 8 px border. A coarse
    # first-hit grid covers interiors, including parts omitted from the ink.
    step = max(1, round(np.sqrt(np.prod(size)/2000)))
    y, x = np.mgrid[step//2:size[1]:step, step//2:size[0]:step]
    grid = np.column_stack([x.ravel(), y.ravel()])
    probe = np.flatnonzero(contour[line] & ((np.arange(len(line)) % 4 == 0) | (n[line] < 4)))
    edges = line[probe]
    normal = delta[edges, 1::-1]*[-1, 1]/length[edges, None]
    offset = normal*(1.5+(np.arange(len(probe)) % 7)[:, None])
    xy = np.vstack([p[:, :2], grid, p[probe, :2]+offset, p[probe, :2]-offset])
    inv = np.linalg.inv(proj)
    rays = xy @ inv[:, :2].T+inv[:, 2]
    hit, depth = side.cast(origin, rays)
    z = 1/p[:, 2]
    visible = ~(depth[:len(p)] < z-.0015)
    owner = np.full(len(xy)-len(p), -1, 'i')
    sampled = hit[len(p):]
    ok = sampled >= 0
    owner[ok] = side.labels[side.parts[sampled[ok]]]
    if zone is not None:
        xyz = origin+rays[:len(p)]*z[:, None]
        visible &= ((xyz >= zone[0]) & (xyz <= zone[1])).all(1)
        xyz = origin+rays[len(p):]*depth[len(p):, None]
        owner[~((xyz >= zone[0]) & (xyz <= zone[1])).all(1)] = -1
    pixels = np.rint(xy[len(p):]).astype(int)
    inside = ((pixels >= 0) & (pixels < size)).all(1)
    owner[~inside] = -1
    adjacent = owner[len(grid):].reshape(2, -1)
    outside = (adjacent != roots[edges]).any(0) & visible[probe]
    wide = np.bincount(edges, weights=outside, minlength=len(a)) > .4*np.bincount(
        edges, weights=visible[probe], minlength=len(a))

    # Remove short isolated rim fragments across mesh vertex boundaries.
    for _, rows in _groups(band[line]-1):
        gaps = np.flatnonzero(~visible[rows])
        if len(gaps):
            ends = np.r_[gaps[1:], len(rows)+gaps[0]]
            for i, j in zip(gaps, ends):
                if 1 < j-i < 14:
                    visible[rows[np.arange(i+1, j) % len(rows)]] = False

    # Split at occlusions before simplifying. Short segments are essential
    # on smooth silhouettes and tessellated structural corners.
    cut = np.r_[0, np.flatnonzero((np.diff(line) != 0) | np.diff(visible))+1, len(line)]
    start, end = cut[:-1], cut[1:]
    k = line[start]
    run = (end-start)*length[k]/n[k]
    keep = visible[start] & (wide[k] | (band[k] > 0) | (run >= 8) | (~contour[k] & (run >= .95*length[k])))
    start, end, k = start[keep], end[keep], k[keep]
    first = a[k, :2]+delta[k, :2]*(t[start]-.5/n[k])[:, None]
    last = a[k, :2]+delta[k, :2]*(t[end-1]+.5/n[k])[:, None]
    paths, samples = {}, {}
    # Group probe hits once even for a whole-room overlay.
    inner_ids = dict(_groups(owner))
    border = ((adjacent != roots[edges]) & visible[probe]).ravel() & inside[len(grid):]
    ring_ids = dict(_groups(np.where(border, np.tile(roots[edges], 2), -1)))
    for root in targets:
        use = roots[k] == root
        if not use.any():
            continue
        paths[root] = _simplify(first[use], last[use], wide[k[use]])
        inner = pixels[inner_ids.get(root, [])]
        outer = pixels[len(grid):][ring_ids.get(root, [])]
        if not len(inner):
            inner = np.rint(first[use]).astype(int).clip(0, np.array(size)-1)
        samples[root] = inner, outer
    return paths, samples


def _simplify(p, q, wide):
    """Prefer silhouettes and long continuous edges over parallel shoulders."""
    length = np.linalg.norm(q-p, axis=1)
    u = (q-p)/length[:, None]
    keep = np.ones(len(p), bool)
    mid = (p+q)*.5
    for i in np.lexsort((-length, ~wide)):
        if not keep[i] or length[i] < 8:
            continue
        parallel = np.abs(u @ u[i])
        gap = np.where(wide, 1.8, 4.2)
        matched = (parallel > .9996) & ~wide
        gap[matched & (length[i] < 1.35*length) & (length > 60)] = 5.95
        gap[matched & (length[i] > 2*length) & (length < 35)] = 5.1
        dx, dy = (mid-p[i]).T
        close = np.abs(dx*u[i, 1]-dy*u[i, 0]) < gap
        ids = np.flatnonzero(keep & close & (parallel > .997) &
                             ((wide[i] & ~wide) | ((wide == wide[i]) & (length <= length[i]))))
        lo = _dot(p[i]-p[ids], u[ids])
        hi = _dot(q[i]-p[ids], u[ids])
        overlap = np.abs(lo.clip(0, length[ids])-hi.clip(0, length[ids]))
        keep[ids[overlap > .58*length[ids]]] = False
        keep[i] = True
    xy = np.stack([p, q], axis=1)
    return xy[keep & ~wide], xy[keep & wide]


PALETTE = np.array([
    [255, 15, 45], [255, 98, 0], [76, 227, 0], [0, 222, 162],
    [0, 214, 248], [36, 120, 255], [154, 68, 255], [255, 0, 196]
], 'u1')


def _lab(rgb):
    """sRGB to CIELAB with the D65 reference white."""
    x = rgb.astype('f')/255
    linear = np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4)
    xyz = linear @ np.array([[.43395, .21267, .01776], [.37621, .71515, .10947],
                             [.18984, .07218, .87277]], 'f')
    x, y, z = np.where(xyz > .008856, np.cbrt(xyz), 7.787*xyz+16/116).T
    return np.column_stack([116*y-16, 500*(x-y), 200*(y-z)])


INK = _lab(PALETTE)


@lru_cache(None)
def _assignments(count, separation_min):
    choices = np.array(list(permutations(range(len(INK)), count)))
    i, j = np.triu_indices(count, 1)
    separation = np.linalg.norm(INK[:, None]-INK, axis=2)
    return choices[(separation[choices[:, i], choices[:, j]] >= separation_min).all(1)]


def _colors(canvas, samples):
    if not samples:
        return {}
    palette, ink = PALETTE, INK
    if len(samples) > len(ink):
        from colorsys import hsv_to_rgb
        extra = [hsv_to_rgb((i*.618034+.12)%1, .86, 1) for i in range(len(samples))]
        palette = np.vstack([palette, (np.array(extra)*255).astype('u1')])
        ink = _lab(palette)
    scores = []
    bright = 0
    for regions in samples.values():
        score = np.full(len(ink), np.inf)
        light = False
        for xy in regions:
            if not len(xy):
                continue
            x, y = xy[::max(1, len(xy)//512)].T
            rgb = canvas[y, x]
            delta = _lab(rgb)[None]-ink[:, None]
            d2 = _dot(delta, delta)
            rank = int(.15*(len(x)-1))
            d2.partition(rank, axis=1)
            contrast = np.sqrt(d2[:, rank])
            if np.count_nonzero(rgb @ [.299, .587, .114] > 185) > len(rgb)/2:
                light = True
            score = np.minimum(score, contrast)
        if light:
            bright += 1
            score[ink[:, 0] > 70] *= .35
        scores.append(score)
    scores = np.array(scores)
    if len(scores) <= 6:
        # Only three of the darker inks are mutually 50 Lab units apart.
        choices = _assignments(len(scores), 50 if bright <= 3 else 44 if bright == 4 else 30)
        values = scores[np.arange(len(scores)), choices]
        minima = values.min(1)
        best = np.flatnonzero(minima == minima.max())
        selection = choices[best[values[best].sum(1).argmax()]]
    else:
        from scipy.optimize import linear_sum_assignment
        # Find the highest feasible contrast floor without enumerating permutations.
        thresholds = np.unique(scores)
        lo, hi = 0, len(thresholds)
        while lo+1 < hi:
            mid = (lo+hi)//2
            allowed = scores >= thresholds[mid]
            rows, cols = linear_sum_assignment(allowed, maximize=True)
            if allowed[rows, cols].all():
                lo = mid
            else:
                hi = mid
        _, selection = linear_sum_assignment(np.where(scores >= thresholds[lo], scores, -np.inf), maximize=True)
    return dict(zip(samples, palette[selection]))


def _paint(canvas, paths, palette):
    if cv is None:
        image = Image.fromarray(canvas)
        for root, runs in paths.items():
            mask = Image.new('L', (image.width*3, image.height*3))
            draw = ImageDraw.Draw(mask)
            for lines, width in zip(runs, (4, 6)):
                for segment in lines:
                    draw.line(tuple((segment*3+1).ravel()), fill=255, width=width)
            image.paste(palette[root], (0, 0, *image.size), mask.resize(image.size, Image.Resampling.BOX))
        canvas[:] = image
        return
    for root, runs in paths.items():
        for lines, wide in zip(runs, (False, True)):
            if not len(lines):
                continue
            if wide:
                d = lines[:, 1]-lines[:, 0]
                shift = .48*d[:, ::-1]*[-1, 1]/np.linalg.norm(d, axis=1)[:, None]
                lines = np.concatenate([lines-shift[:, None], lines+shift[:, None]])
            cv.polylines(canvas, np.rint(lines*16).astype('i'), False,
                         palette[root], 1, cv.LINE_AA, shift=4)


def _decode(path, box, size):
    with Image.open(path) as photo:
        # Use JPEG's scaled IDCT when even the crop has spare resolution.
        scale = max(size[0]/(box[2]-box[0]), size[1]/(box[3]-box[1]))
        native = photo.size
        draft = photo.draft('RGB', tuple(max(1, round(v*scale)) for v in native))
        if draft and photo.size != native:
            factor = draft[1][2]/native[0]
            box = tuple(v*factor for v in box)
            return np.array(photo.resize(size, Image.Resampling.BICUBIC, box=box).convert('RGB'))
        image = photo.crop(box).convert('RGB')
        if cv is not None:
            return cv.resize(np.asarray(image), size, interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_CUBIC)
        return np.array(image.resize(size, Image.Resampling.LANCZOS))


def _title(image, title, keys=()):
    font = ImageFont.load_default(size=16)
    width = max(image.width, 320)
    x, y = 10+font.getlength(title)+20, 17
    items = []
    for name, color in keys:
        length = font.getlength(name)+36
        if x+length > width:
            x, y = 10, y+26
        items.append((x, y, name, color))
        x += length
    result = Image.new('RGB', (width, image.height+y+17), BG)
    result.paste(image, (0, y+17))
    draw = ImageDraw.Draw(result)
    draw.text((10, 17), title, 'white', font, anchor='lm')
    for x, y, name, color in items:
        draw.rounded_rectangle((x, y-7, x+14, y+7), 3, color)
        draw.text((x+20, y), name, 'white', font, anchor='lm')
    return result


# Continuous gain near zero, compressed tails. Index by signed millimetres + 400.
_LEVELS = [-400, -150, -60, -25, -10, 10, 25, 60, 150, 400]
_RGB = [(255, 247, 153), (255, 159, 39), (245, 71, 33), (157, 55, 59), (58, 65, 78),
        (58, 65, 78), (38, 102, 166), (0, 180, 225), (67, 246, 219), (202, 255, 241)]
_GAIN = np.column_stack([np.interp(np.arange(-400, 401), _LEVELS, c) for c in zip(*_RGB)]).round().astype('u1')
_CONTEXT = _GAIN.copy()
# Dim context below +25 mm, retaining positive evidence outside the selected roots.
_CONTEXT[:400+25] = (_GAIN[:400+25]*.5 + [29, 33, 39]).round()
_DEPTH_COLORS = np.vstack([_GAIN, _CONTEXT])
_VOID = (16, 19, 28)


def _badges(canvas, xy, owners, errors, colors):
    """One well-supported owner per cell. Anchor on a real ray near its centroid."""
    h, w = canvas.shape[:2]
    nx, ny = max(1, w//132), max(1, h//108)
    cell = (xy*[nx/w, ny/h]).astype(int) @ [1, nx]
    groups = _groups(cell*(int(owners.max(initial=0))+1)+owners)
    centers, taken = [], set()
    for _, block in sorted(groups, key=lambda pair: -len(pair[1])):
        if len(block) < 20:
            break
        i = block[0]
        if cell[i] in taken:
            continue
        region = xy[block]
        delta = region-region.mean(0)
        x, y = np.rint(region[_dot(delta, delta).argmin()]).astype(int)
        if not (27 <= x <= w-28 and 13 <= y <= h-14):
            continue
        if any(abs(x-a) < 57 and abs(y-b) < 26 for a, b in centers):
            continue
        taken.add(cell[i])
        centers.append((x, y))
        value = round(float(np.median(errors[block])))
        text = f'{value:+d}' if abs(value) < 1000 else ('>999' if value > 0 else '<-999')
        cv.rectangle(canvas, (x-25, y-10), (x+25, y+10), BG, -1)
        cv.rectangle(canvas, (x-25, y-10), (x-22, y+10), colors[owners[i]], -1)
        width = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, .5, 1)[0][0]
        cv.putText(canvas, text, (x+2-width//2, y+5), cv.FONT_HERSHEY_SIMPLEX, .5, (255,)*3, 1, cv.LINE_AA)


def _depth_key(canvas, slot):
    h, w = canvas.shape[:2]
    width = max(w, 480)
    image = Image.new('RGB', (width, h+114), BG)
    image.paste(Image.fromarray(canvas), ((width-w)//2, 34))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=15)
    draw.text((12, 17), f'Slot {slot}    /    Model Z - source Z (mm)', 'white', font, anchor='lm')
    draw.text((width-12, 17), 'Charcoal = no pair', '#b5cbdc', font, anchor='rm')
    ticks = [-400, -150, -60, -25, 0, 25, 60, 150, 400]
    x = np.linspace(26, width-26, len(ticks))
    codes = np.interp(np.arange(26, width-25), x, ticks).round().astype(int)
    image.paste(Image.fromarray(_GAIN[codes+400][None]).resize((len(codes), 10)), (26, h+44))
    for p, tick in zip(x, ticks):
        draw.text((p, h+67), f'{tick:+d}' if tick else '±10', 'white', font, anchor='mm')
    draw.text((width//2, h+95), '- near   /   + far   /   X-ray color = local median   /   white rim >= +80 mm',
              '#c8dce9', font, anchor='mm')
    return image


def _splat(shape, xy, depth, rgb, scale):
    """Expand sparse samples by local spacing. A dilated depth rank selects one RGB per pixel."""
    x, y = xy.T
    nearest = np.full(shape, -np.inf, depth.dtype)
    np.maximum.at(nearest, (y, x), depth)
    ids = np.flatnonzero(nearest[y, x] == depth)
    ids = ids[np.argsort(depth[ids])]
    x, y = xy[ids].T
    count = cv.boxFilter(np.isfinite(nearest).astype('f'), -1, (13, 13), normalize=False,
                         borderType=cv.BORDER_CONSTANT)
    radius = np.rint(.64*13/np.sqrt(count[y, x])+.002*scale).clip(2, 4)
    ranks = np.arange(1, len(ids)+1, dtype='f')
    front = np.zeros(shape, 'f')
    for r in (2, 3, 4):
        use = radius == r
        centers = np.zeros(shape, 'f')
        centers[y[use], x[use]] = ranks[use]
        disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*r+1,)*2)
        np.maximum(front, cv.dilate(centers, disk), out=front)
    return np.take(np.vstack([np.array(BG, 'u1'), rgb[ids]]), front.astype('i'), axis=0, mode='clip')


def _section_edges(canvas, side, hit, targets, origins, direction, limit):
    """Draw the near side of part and depth breaks, then dashed hidden silhouettes."""
    shape = canvas.shape[:2]
    ids, depth = hit
    part = np.full(len(ids), -1, 'i')
    valid = ids >= 0
    part[valid] = side.parts[ids[valid]]
    owner = np.full(len(ids), -1, 'i')
    owner[valid] = side.labels[part[valid]]
    owner, part, depth = (a.reshape(shape) for a in (owner, part, depth))
    edge = np.zeros(shape, bool)
    for p, z, e in [(part, depth, edge), (part.T, depth.T, edge.T)]:
        a, b = p[:-1], p[1:]
        x, y = z[:-1], z[1:]
        change = (a != b) | (np.abs(x-y) > .032)
        e[:-1] |= change & (a >= 0) & ((b < 0) | (x <= y))
        e[1:] |= change & (b >= 0) & ((a < 0) | (y < x))
    canvas[edge] = (127, 140, 152)
    for root, (color, cast, bounds) in targets.items():
        mask = (edge & (owner == root)).astype('u1')
        mask[cv.boxFilter(mask, cv.CV_16U, (13, 13), normalize=False) > 49] = 0
        if cast:
            # Trace only the target's projected area. Other parts may hide its entire footprint.
            inside = np.ones(shape, bool)
            for axis in np.flatnonzero(direction == 0):
                v = origins[..., axis]
                inside &= (v >= bounds[0, axis]) & (v <= bounds[1, axis])
            o = origins[inside]
            outline = np.zeros(shape, 'u1')
            if len(o):
                outline[inside] = cast(o, np.broadcast_to(direction, o.shape)) <= limit
            visible = cv.dilate((owner == root).astype('u1'), None)
            contours, _ = cv.findContours(outline, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
            for contour in contours:
                x, y = contour[:, 0].T
                show = (visible[y, x] != 0) | (np.arange(len(x)) % 12 < 7)
                mask[y[show], x[show]] = 1
        canvas[cv.dilate(mask, np.ones((2, 2), 'u1')) != 0] = color


def _section_panel(side, targets, xyz, rgb, bounds, axes, scale):
    a, b, c, sx, sy, sz = axes
    lo, hi = bounds
    center, span = (lo+hi)/2, hi-lo
    w, h = np.ceil(span[[a, b]]*scale).astype(int)
    origins = np.empty((h, w, 3), 'f')
    origins[..., a] = center[a]+(np.arange(w)+.5-w/2)*sx/scale
    origins[..., b] = center[b]-(np.arange(h)+.5-h/2)[:, None]*sy/scale
    origins[..., c] = hi[c] if sz > 0 else lo[c]
    direction = -sz*np.eye(3, dtype='f')[c]
    hit = side.cast(origins.reshape(-1, 3), np.broadcast_to(direction, (w*h, 3)), max_m=span[c])
    xy = (xyz[:, [a, b]]-center[[a, b]])*[sx*scale, -sy*scale]+[w/2, h/2]
    pixels = xy.astype('i').clip((0, 0), (w-1, h-1))
    canvas = _splat((h, w), pixels, sz*xyz[:, c], rgb, scale)

    panel = Image.new('RGB', (max(340, w+70), h+76), BG)
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=15)
    left = (panel.width-w)//2+10
    label = 'Plan' if c == 2 else 'Elevation'
    right, up = ('+' if sx > 0 else '-')+'XYZ'[a], ('+' if sy > 0 else '-')+'XYZ'[b]
    draw.text((12, 18), f'{label}    {right} right    {up} up    {1000/scale:.1f} mm/px', 'white', font, anchor='lm')
    grid = canvas.copy()
    for k, sign, dim in [(a, sx, w), (b, -sy, h)]:
        for j in range(int(np.ceil(lo[k]*10)), int(np.floor(hi[k]*10))+1):
            p = round(dim/2-.5+sign*(j/10-center[k])*scale)
            line = ((p, 0), (p, h-1)) if k == a else ((0, p), (w-1, p))
            cv.line(grid, *line, (163, 203, 232) if j%5 == 0 else (84, 114, 140))
            if j%5 == 0:
                pos = (left+p, 54+h) if k == a else (left-7, 38+p)
                draw.text(pos, f'{j/10:.1f}', '#bad1e5', font, anchor='mm' if k == a else 'rm')
    cv.addWeighted(grid, .32, canvas, .68, 0, dst=canvas)
    _section_edges(canvas, side, hit, targets, origins, direction, span[c])
    panel.paste(Image.fromarray(canvas), (left, 38))
    return panel


def review_cache(context, cache):
    """Share the measured world grid across review frames, with metadata-only input keys."""
    inputs = {k: file_key(context[k]) for k in ('frames', 'cameras', 'reference') if context.get(k)}
    files, layer_keys = grid_sources(context)
    if layer_keys is None:
        inputs.update({path.name: file_key(path) for path in files})
    return Path(cache).resolve() / signature(inputs)[:24]


class Review:
    def __init__(self, context, scene, out, *, before=None, cache=None):
        self.out = Path(out).resolve()
        if cache:
            context = context if isinstance(context, dict) else read(context)
            self.cache = review_cache(context, cache)
        else:
            self.cache = self.out / 'cache'
        self.out.mkdir(parents=True, exist_ok=True)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.s = Survey.open(context, scratch=self.cache / 'survey')
        self.times = dict.fromkeys(('export', 'build', 'cast', 'reduce', 'encode'), 0.)
        self.sides = [_Side(self.s.context, Path(p).resolve(), self.cache, self.times)
                      for p in (before, scene) if p]
        self.current = self.sides[-1]
        self.names = sorted(set().union(*(side.roots.tolist() for side in self.sides)))
        self.photo = lru_cache(maxsize=4)(_decode)
        for side in self.sides:
            side.labels = np.searchsorted(self.names, side.roots).astype('i')
        self.full = [0, 0, *self.s.size]
        self.rank = {}
        self._inks = {}
        self._pixels = lru_cache(maxsize=4)(self._project_rays)
        self._vectors = lru_cache(maxsize=4)(self._visible_vectors)
        self.frame = np.asarray(self.s.context.get('_review_frame', np.eye(4)))

    def _rays(self, slot, stride):
        frame = self.s.measured().data[slot, stride//2::stride, stride//2::stride]
        pose = self.s.poses[slot]
        o = pose[:3, 3].astype('f')
        d = frame['xyz'][frame['valid']] - o
        z = d @ pose[:3, 2]
        return o, d[z > 0], z[z > 0]

    def _measure(self, slots, stride, *, current_only=False):
        if type(stride) is not int or stride < 1:
            raise ValueError('Expected positive integer stride')
        measured = list(slots) if self.s.grid is not None else []
        sides = [self.current] if current_only else self.sides
        for side in sides:
            if measured and stride == 2 and not side.hits and side.samples.exists():
                with np.load(side.samples) as saved:
                    labels = np.searchsorted(self.names, saved['names']).astype('i')
                    for i, (owner, e) in enumerate(zip(np.split(saved['ids'], saved['offsets']),
                                                       np.split(saved['errors'], saved['offsets']))):
                        valid = owner >= 0
                        owner[valid] = labels[owner[valid]]
                        side.hits[2, i] = owner, e
                        if side is self.current:
                            self._count(i, owner)
            missing = [i for i in measured if (stride, i) not in side.hits]
            depths = {}
            def jobs():
                for i in missing:
                    o, d, depths[i] = self._rays(i, stride)
                    yield o, d, 30.
            for i, (ids, t) in zip(missing, side.batch(jobs())):
                z = depths.pop(i)
                owner = np.full(len(t), -1, 'i')
                valid = ids >= 0
                owner[valid] = side.labels[side.parts[ids[valid]]]
                side.hits[stride, i] = owner, ((t-1)*z*1000).astype('f')
                if stride == 2 and side is self.current:
                    self._count(i, owner)
            if missing and stride == 2 and measured == list(range(len(self.s.frames))):
                ids, errors = zip(*(side.hits[2, i] for i in measured))
                with TemporaryDirectory(dir=side.path) as tmp:
                    path = Path(tmp)/'samples.npz'
                    np.savez(path, names=self.names, ids=np.concatenate(ids), errors=np.concatenate(errors),
                             offsets=np.cumsum(list(map(len, ids)))[:-1])
                    path.replace(side.samples)

    def _count(self, slot, owner):
        counts = np.bincount(owner[owner >= 0])
        for r in np.flatnonzero(counts):
            self.rank.setdefault(r, {})[slot] = int(counts[r])

    def _reduce(self, boxes, stride, per_view=False, zone=None):
        start = monotonic()
        rows, views, arrays, pooled = [], {}, [], {}
        def named(group, slot=None):
            for r, row in group.items():
                counts = self.rank.get(r, {})
                row.update(root=self.names[r], best_slots=sorted(counts, key=lambda i: (-counts[i], i))[:3])
                if row['rays'] < 100:
                    row['low_support'] = True
                if not row['best_slots']:
                    bounds = self._bounds([row['root']])
                    if bounds is not None:
                        row['best_slots'] = [v['slot'] for v in self.s.best_views(bounds, k=3)]
                        row['projected_only'] = True
                if slot is not None:
                    row.update(slot=slot)
                if len(self.sides) == 2:
                    if self.names[r] not in self.sides[0].roots:
                        row['change'] = 'new'
                    elif self.names[r] not in self.current.roots:
                        row['change'] = 'removed'
                yield row
        for i, box in boxes.items():
            if self.s.grid is None:
                break
            ids, e = map(np.stack, zip(*(s.hits[stride, i] for s in self.sides)))
            if box != self.full or zone is not None:
                o, d, z, uv = self._pixels(i, stride)
                x, y = uv.T
                keep = (x >= box[0]) & (x < box[2]) & (y >= box[1]) & (y < box[3])
                if zone is not None:
                    within = np.zeros(len(z), bool)
                    for err in e:
                        hit = o+d*(1+err[:, None]/(1000*z[:, None]))
                        within |= ((hit >= zone[0]) & (hit <= zone[1])).all(1)
                    keep &= within
                ids, e = ids[:, keep], e[:, keep]
            index = np.full(ids.shape[1], i, 'i')
            group, pooled = _summary(ids, e, index, len(ids) == 2)
            views[i] = dict(pooled=pooled, rows=list(named(group, i)))
            if per_view:
                rows.extend(views[i]['rows'])
            arrays.append((ids, e, index))
        if len(arrays) > 1:
            ids, e, index = (np.concatenate(a, axis=-1) for a in zip(*arrays))
            group, pooled = _summary(ids, e, index, len(ids) == 2)
        if arrays and not per_view:
            rows = list(named(group))
        self.times['reduce'] += _ms(start)
        return rows, views, pooled

    def _result(self, out, boxes, *, stride=2, targets=(), images=(), per_view=False, zone=None, notes=()):
        rows, views, pooled = self._reduce(boxes, stride, per_view, zone)
        rows.sort(key=lambda r: (r['root'] not in targets, -r['impact'], -(r['mae_mm'] or 0), r['root']))
        if targets and not any(r['root'] in targets for r in rows):
            notes = [*notes, 'No measured target hits in these views.']
        top = rows[:12]
        if not images and not targets:
            reserved = sorted((r for r in rows if r['rays'] >= 400), key=lambda r: -r['mae_mm'])[:2]
            top = [r for r in top if r not in reserved][:12-len(reserved)]+reserved
            top.sort(key=rows.index)
        for r in rows:
            r.pop('impact', None)
        details = out / 'details.json'
        policy = 'Predicted-scale optical Z, first hit including uncertain surfaces and glass, 30 m. '+SIGN
        inputs = [self.s.frames[i]['path'] for i in boxes if images and 'path' in self.s.frames[i]]
        if self.s.grid is not None:
            inputs.extend(read(Path(self.s.grid.data.filename).parent/'binding.json')['files'])
        write(details, dict(inputs=inputs, policy=policy, stride=stride, scenes=[str(s.scene) for s in self.sides],
              measured=self.s.grid is not None, pooled=pooled, views=views, rows=rows,
              boxes=boxes, sources=[self.s.frames[i] for i in boxes], images=images, notes=notes,
              backend=self.current.backend))
        result = dict(status='ok' if images or pooled.get('rays') else 'unavailable',
                      images=list(images), rows=top, omitted=len(rows)-len(top),
                      details=str(details), timings_ms=self.times.copy(), backend=self.current.backend,
                      pooled=pooled, sign=SIGN, notes=list(notes))
        if per_view:
            result['views'] = {i:v['pooled'] for i,v in views.items()}
        self.times.update(dict.fromkeys(self.times, 0.))
        return result

    def depth_table(self, stride=2):
        out = Path(mkdtemp(prefix='depth_', dir=self.out))
        boxes = dict.fromkeys(range(len(self.s.frames)), self.full)
        self._measure(boxes, stride)
        if stride != 2 and not self.rank:
            self._measure(boxes, 2)
        return self._result(out, boxes, stride=stride)

    def _fit_rays(self, stride, part_name, names):
        side = self.current
        slots = range(len(self.s.frames))
        rays = [self._rays(i, stride) for i in slots]
        origins = np.vstack([np.broadcast_to(o, d.shape) for o, d, _ in rays])
        directions = np.vstack([d for _, d, _ in rays])
        z = np.concatenate([depth for _, _, depth in rays])
        if part_name is None:
            self._measure(slots, stride, current_only=True)
            owner, errors = (np.concatenate(a) for a in zip(*(side.hits[stride, i] for i in slots)))
            t = 1 + errors/(1000*z)
        else:
            # The room table caches root ownership only. Sibling parts still occlude.
            ids, t = side.cast(origins, directions)
            labels = np.where(names == part_name, side.labels, -1)
            owner = np.where(ids >= 0, labels[side.parts[ids]], -1)
        return origins, directions, z, owner, t

    def suggest_fit(self, roots, *, part_name=None, ground=None, stride=2, max_rays=14000) -> dict:
        """Suggest independent world XY/yaw and root-local scale deltas. Never edit the scene."""
        if not roots or isinstance(roots, str):
            raise ValueError('Provide a list of roots')
        if any(type(n) is not int or n < 1 for n in (stride, max_rays)):
            raise ValueError('Expected positive integer stride and max_rays')
        side = self.current
        with np.load(side.mesh) as data:
            names = data['names']
            yaw = data.get('yaw')
        rows, jobs, pending = [], [], []
        points = None
        for root in roots:
            row = dict(root=root, rays=0, before_cost=None, after_cost=None, improvement=None,
                       dx_mm=0, dy_mm=0, dyaw_deg=0, scale_pct=[0, 0, 0], pivot_world_m=None)
            rows.append(row)
            selected = side.roots == root
            if part_name is not None:
                selected &= names == part_name
            if not selected.any():
                row['note'] = 'No matching root or part in the current scene.'
                continue
            if self.s.grid is None:
                row['note'] = 'No measured grid.'
                continue
            if points is None:
                o, d, z, owner, t = self._fit_rays(stride, part_name, names)
                points = o+d
            bounds = side.bounds[selected]
            lo, hi = bounds[:, 0].min(0), bounds[:, 1].max(0)
            pivot = (lo+hi)*.5
            pivot[2] = max(0, lo[2]) if ground is None else ground
            radius = np.clip(np.linalg.norm(hi-lo)*.12, .064, .16)
            target = owner == self.names.index(root)
            nearby = ((points > lo-radius) & (points < hi+radius)).all(1)
            idx = np.flatnonzero(target | nearby)
            idx = np.random.default_rng(123).choice(idx, min(len(idx), max_rays), replace=False)
            if not target[idx].any():
                row['note'] = 'No visible target hits in the sample.'
                continue
            angle = yaw[selected][0] if yaw is not None else 0.
            jobs.append(dict(selected=selected, origins=o[idx], directions=d[idx], z=z[idx],
                             t=t[idx], target=target[idx], pivot=pivot, yaw=angle, limit=min(.2, radius*1.55)))
            row['note'] = 'Advisory only. Check contours, sections and contacts before editing.'
            if yaw is None:
                row['note'] += ' Cached mesh lacks root yaw. Scale uses world axes.'
            pending.append(row)
        if jobs:
            for row, fit in zip(pending, side.fit(jobs), strict=True):
                row.update(fit)
        return dict(status='ok' if jobs else 'unavailable', rows=rows, backend=side.backend, images=[])

    def _bounds(self, roots):
        parts = np.vstack([s.bounds[np.isin(s.roots, roots)] for s in self.sides])
        if len(parts):
            return np.array([parts[:, 0].min(0), parts[:, 1].max(0)])

    def _box(self, slot, bounds):
        p = project_box(bounds, self.s.inverse[slot], self.s.k[slot], self.s.size, margin=2)
        if p is None:
            return self.full
        a, b = np.array(p.bbox_xyxy).reshape(2, 2)
        pad = .15*(b-a)
        return np.r_[np.maximum(0, np.floor(a-pad)), np.minimum(self.s.size, np.ceil(b+pad))].astype(int).tolist()

    def _size(self, box):
        size = np.subtract(box[2:], box[:2])
        limit = 1120 if box == self.full else 768
        w, h = np.maximum(1, np.rint(size*limit/size.max()).astype(int))
        if box == self.full:
            w, h = w+w%2, h+h%2
        return int(w), int(h)

    def _visible_vectors(self, slot, box, size, roots, zone):
        """Test projected vectors at subpixel positions, independent of raster hits."""
        frame = self.s.frames[slot]
        scale = np.array(size) / np.subtract(box[2:], box[:2])
        crop = np.diag([*scale, 1.])
        crop[:2, 2] = -scale*box[:2]-.5
        proj = crop @ self.s.k[slot] @ self.s.inverse[slot, :3, :3]
        origin = self.s.poses[slot, :3, 3]
        photo = self.photo(frame['path'], box, size)
        targets = [self.names.index(r) for r in dict.fromkeys(roots or self.names) if r in self.names]
        paths, samples = _paths(self.current, targets, origin, proj, size, zone)
        return paths, {r: tuple(map(int, c)) for r, c in _colors(photo, samples).items()}

    def _overlay(self, slot, box, size, roots, zone):
        frame = self.s.frames[slot]
        clip = tuple(map(tuple, zone)) if zone is not None else None
        paths, palette = self._vectors(slot, tuple(box), tuple(size), tuple(roots), clip)
        canvas = self.photo(frame['path'], tuple(box), tuple(size)).copy()
        _paint(canvas, paths, palette)
        keys = [(self.names[r], color) for r, color in palette.items()]
        title = f"Slot {slot}   /   frame {frame['timeline_frame']}"
        image = _title(Image.fromarray(canvas), title, keys)
        return image, dict(keys)

    def _project_rays(self, slot, stride):
        o, d, z = self._rays(slot, stride)
        p = d @ self.s.inverse[slot, :3, :3].T @ self.s.k[slot].T
        return o, d, z, p[:, :2]/p[:, 2:]

    def _depth_map(self, slot, box, size, palette):
        """Rasterize current first hits, including non-target foreground discrepancies."""
        _, _, z, uv = self._pixels(slot, 2)
        owner, error = self.current.hits[2, slot]
        x, y = uv.T
        ids = np.flatnonzero((owner >= 0) & (x >= box[0]) & (y >= box[1]) & (x < box[2]) & (y < box[3]))
        if not len(ids):
            return None
        # Resolve collisions by nearest measured Z on the processed grid.
        scale = np.array(self.s.grid.valid.shape[1:][::-1])/self.s.size
        start = np.floor(box[:2]*scale)
        w, h = (np.ceil(box[2:]*scale)-start).astype(int)
        x, y = (uv[ids]*scale-start).astype('i').T
        front = np.full((h, w), np.inf, z.dtype)
        np.minimum.at(front, (y, x), z[ids])
        win = front[y, x] == z[ids]
        samples = np.full((h, w), -1, 'i')
        samples[y[win], x[win]] = ids[win]

        # Bridge stride-two gaps without interpolating across depth discontinuities.
        empty = samples < 0
        dist, labels = cv.distanceTransformWithLabels(empty.astype('u1'), cv.DIST_L2, 5,
                                                      labelType=cv.DIST_LABEL_PIXEL)
        support = cv.morphologyEx((dist <= 1.5).astype('u1'), cv.MORPH_CLOSE, None)
        # DIST_LABEL_PIXEL numbers the seed pixels from one in scan order.
        ray = samples[~empty][labels-1]
        mm = error[ray]
        colors = {self.names.index(name): rgb for name, rgb in palette.items()}
        target = np.isin(owner, list(colors))
        codes = np.rint(mm).astype('i').clip(-400, 400)+400
        codes += (~target[ray])*len(_GAIN)
        field = np.take(_DEPTH_COLORS, codes, axis=0, mode='clip')
        valid = (support != 0) & (dist <= 2)
        core = cv.morphologyEx((valid & (mm >= 80)).astype('u1'), cv.MORPH_OPEN, None)
        field[core > cv.erode(core, None)] = (255, 255, 248)
        field[~valid] = _VOID

        extent = np.subtract(box[2:], box[:2])
        step = scale*extent/size
        affine = np.column_stack((np.diag(step), scale*box[:2]-start+.5*step-.5))
        canvas = cv.warpAffine(field, affine, size, flags=cv.WARP_INVERSE_MAP | cv.INTER_NEAREST,
                               borderMode=cv.BORDER_REPLICATE)
        ids = ids[target[ids]]
        _badges(canvas, (uv[ids]-box[:2])*(size/extent), owner[ids], error[ids], colors)
        return _depth_key(canvas, slot)

    def _cloud(self, bounds):
        if self.s.grid is None:
            return np.empty((0, 3)), np.empty((0, 3), 'u1')
        points, colors = [], []
        for i, frame in enumerate(self.s.grid.frames()):
            xyz = frame['xyz']
            inside = frame['valid'].copy()
            for axis, (lo, hi) in enumerate(bounds.T):
                v = xyz[..., axis]
                inside &= (v >= lo) & (v <= hi)
            if not inside.any():
                continue
            p = xyz[inside]
            points.append(p)
            if 'colors' in frame.dtype.names:
                colors.append(frame['colors'][inside])
            else:
                cam = self.s.inverse[i]
                uv = (p @ cam[:3, :3].T+cam[:3, 3]) @ self.s.k[i].T
                xy = np.clip(uv[:, :2]/uv[:, 2:], 0, np.array(self.s.size)-1).astype(int)
                with Image.open(self.s.frames[i]['path']) as photo:
                    colors.append(np.asarray(photo.convert('RGB'))[xy[:, 1], xy[:, 0]])
        if not points:
            return np.empty((0, 3)), np.empty((0, 3), 'u1')
        return np.vstack(points), np.vstack(colors)

    def sections(self, roots_or_bbox, slot=None):
        """World-axis plan and elevation. The camera selects the side of the long elevation."""
        from aha3d.engine.evidence import display
        roots, bounds, zone = self._targets(roots_or_bbox)
        if slot is None:
            views = self.s.best_views(bounds, k=1)
            slot = views[0]['slot'] if views else 0
        selected_slots(self.s, [slot])
        if cv is None:
            raise RuntimeError('Sections require OpenCV')
        side = self.current
        colors = self._inks.get(slot, {})
        if roots and colors.keys().isdisjoint(roots) and 'path' in self.s.frames[slot]:
            # A separate helper invocation has no preceding X-ray. Match the calibrated crop.
            box = self._box(slot, bounds)
            clip = tuple(map(tuple, zone)) if zone is not None else None
            _, palette = self._vectors(slot, tuple(box), self._size(box), tuple(roots), clip)
            colors = {self.names[r]: color for r, color in palette.items()}
        inks = list(map(tuple, PALETTE.tolist()))
        unused = [c for c in inks if c not in colors.values()]
        targets = {}
        with np.load(side.mesh) as mesh:
            if side.backend == 'embreex':
                vertices, faces = mesh['vertices'], mesh['faces']
                labels = side.labels[side.parts]
            for name in dict.fromkeys(roots):
                if name not in side.roots:
                    continue
                root = self.names.index(name)
                color = colors.get(name) or (unused.pop(0) if unused else inks[len(targets) % len(inks)])
                cast = None
                if side.backend == 'embreex':
                    tri = faces[labels == root]
                    if len(tri):
                        start = tri.min()
                        cast = side._target_cast(vertices[start:tri.max()+1], tri-start)
                targets[root] = (color, cast, self._bounds([name]))
        margin = np.maximum(.065, np.ptp(bounds, axis=0)*.06)
        slab = bounds+np.array([-margin, margin])
        xyz, rgb = self._cloud(slab)
        span = slab[1]-slab[0]
        u = int(np.argmax(span[:2]))
        t = 1-u
        sign = 1 if self.s.poses[slot, t, 3] >= slab[:, t].mean() else -1
        flip = sign*(1 if t == 0 else -1)
        elevation = (u, 2, t, flip, 1, sign)
        stack = span[u] > 1.22*span[2]
        if stack:
            plan = (u, t, 2, flip, flip*(1 if u == 0 else -1), 1)
            scales = [min(1030/span[u], 958/(span[t]+span[2]), 650)]*2
        else:
            plan = (t, u, 2, 1, 1 if t == 0 else -1, 1)
            scales = [min(510/span[t], 730/span[u]), min(590/span[u], 730/span[2])]
        top, front = [_section_panel(side, targets, xyz, rgb, slab, axes, scale)
                      for axes, scale in zip((plan, elevation), scales)]
        w = max(top.width, front.width) if stack else top.width+front.width
        h = top.height+front.height if stack else max(top.height, front.height)
        sheet = Image.new('RGB', (max(600, w), h), BG)
        sheet.paste(top, ((sheet.width-top.width)//2 if stack else 0, 0))
        sheet.paste(front, ((sheet.width-front.width)//2, top.height) if stack else (top.width, 0))
        palette = {self.names[r]: item[0] for r, item in targets.items()}
        title = '10 cm grid   /   50 cm ticks in metres   /   gray context'
        if side.backend == 'embreex':
            title += '   /   dashed hidden edges'
        image = _title(sheet, title, palette.items())
        out = Path(mkdtemp(prefix='sections_', dir=self.out))
        path = display(image, out / 'sections.jpg', overlay=True)
        record = dict(role='section', path=path, slot=slot, colors=palette, bounds=slab.tolist(), grid_m=.1)
        result = dict(status='ok', images=[record], timings_ms=self.times.copy(), backend=side.backend)
        self.times.update(dict.fromkeys(self.times, 0.))
        return result

    def _query(self, boxes, roots, *, zone=None, k=None, visual=True, per_view=False):
        from aha3d.engine.evidence import display
        out = Path(mkdtemp(prefix='views_' if per_view else 'objects_', dir=self.out))
        notes, images = [], []
        self._measure(range(len(self.s.frames)), 2)

        def save_view(i, box, size, image, colors):
            start = monotonic()
            path = display(image, out / f'slot_{i}.jpg', overlay=True)
            images.append(dict(slot=i, role='xray', path=path, visible=list(colors), box=box, colors=colors))
            self._inks[i] = colors
            if len(images) == 1 and self.s.grid is not None and cv is not None:
                depth = self._depth_map(i, box, size, colors)
                if depth is None:
                    notes.append(f'Slot {i}: no paired depth samples.')
                else:
                    path = display(depth, out / 'depth_map.jpg', overlay=True)
                    images.append(dict(slot=i, role='depth_map', path=path, box=box))
            self.times['encode'] += _ms(start)

        if visual:
            chosen = 0
            fallback = None
            for i, box in boxes.items():
                if k and chosen == k:
                    break
                start = monotonic()
                size = self._size(box)
                image, colors = self._overlay(i, box, size, roots, zone)
                self.times['encode'] += _ms(start)
                if roots and not colors:
                    notes.append(f'Slot {i}: no visible target contours')
                    if k and zone is None and len(self.sides) == 1:
                        if fallback is None:
                            fallback = i, box, size, image, colors
                        continue
                save_view(i, box, size, image, colors)
                chosen += 1
            if not chosen and fallback:
                save_view(*fallback)
                chosen = 1
            if k and chosen < k:
                notes.append(f'{chosen}/{k} views available')
        if self.s.grid is None:
            notes.append('No measured grid. Model contours only.')
        elif visual and cv is None:
            notes.append('Signed depth maps require OpenCV.')
        # Contours select illustrations only. All queried crops contribute measured hits.
        return self._result(out, boxes, targets=roots, images=images,
                            per_view=per_view, zone=zone, notes=notes)

    def xray_view(self, slot_or_slots, *, roots=None, crop=False):
        slots = [slot_or_slots] if isinstance(slot_or_slots, int) else list(slot_or_slots)
        selected_slots(self.s, slots)
        bounds = self._bounds(roots) if roots and crop else None
        return self._query({i: self._box(i, bounds) for i in slots}, roots or [], per_view=True)

    def _targets(self, roots_or_bbox):
        zone = None
        if isinstance(roots_or_bbox, str) or len(roots_or_bbox) == 0:
            raise ValueError('Provide roots or XYZ bounds')
        if isinstance(roots_or_bbox[0], str):
            roots = roots_or_bbox
            bounds = self._bounds(roots)
            if bounds is None:
                raise ValueError('No matching roots')
        else:
            bounds = zone = np.asarray(roots_or_bbox, float)
            if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or (bounds[0] > bounds[1]).any():
                raise ValueError('Expected ordered XYZ bounds')
            parts = self.current.bounds
            keep = ((parts[:, 0] <= bounds[1]) & (parts[:, 1] >= bounds[0])).all(1)
            roots = sorted(set(self.current.roots[keep].tolist()))
        return roots, bounds, zone

    def inspect_objects(self, roots_or_bbox, *, k=3):
        if k < 1:
            raise ValueError('Provide a positive view count')
        roots, bounds, zone = self._targets(roots_or_bbox)
        views = self.s.best_views(bounds, k=2*k, pad=.15)
        if self.current.backend == 'embreex':
            self._measure(range(len(self.s.frames)), 2)
        counts = [self.rank.get(r, {}) for r in np.flatnonzero(np.isin(self.names, roots))]
        views.sort(key=lambda v: not any(c.get(v['slot']) for c in counts))
        boxes = {v['slot']: v['bbox_xyxy'] for v in views}
        return self._query(boxes, roots, zone=zone, k=k)

"""Static, calibrated first-hit review in predicted world metres."""
from colorsys import hsv_to_rgb
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from aha3d.io import file_key, read, write
from .adaptive_tools import blender, selected_slots
from .bounds_projection import project_box
from .review_fit import fit_targets
from .survey import Survey

SIGN = '+ farther / − nearer'
BG = (21, 26, 34)


def _ms(start):
    return round((monotonic()-start)*1000, 2)


class _Side:
    def __init__(self, context, scene, cache, times):
        self.context, self.scene, self.times = context, scene, times
        self.path = cache / file_key(scene)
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


def _contours(part, z, jump):
    """Choose exactly the nearer pixel of each adjacent pair. No image seam."""
    edge = np.zeros(part.shape, bool)
    for p, depth, e in [(part, z, edge), (part.T, z.T, edge.T)]:
        a, b = p[:-1], p[1:]
        x, y = depth[:-1], depth[1:]
        change = (a != b) | (np.abs(x-y) > jump)
        e[:-1] |= change & (a >= 0) & ((b < 0) | (x <= y))
        e[1:] |= change & (b >= 0) & ((a < 0) | (y < x))
    return edge


def _color(index):
    r, g, b = hsv_to_rgb((index*.618034+.12)%1, .85, 1)
    # Lift dark blues toward sky blue while keeping violet distinct.
    if b == 1:
        g += (1-g)*(.6-.35*r)
    return r, g, b


def _title(image, title, keys=()):
    font = ImageFont.load_default(size=16)
    result = Image.new('RGB', (max(image.width, 320), image.height+34), BG)
    result.paste(image, (0, 34))
    draw = ImageDraw.Draw(result)
    x = 10
    for label, color in [(title, 'white'), *keys]:
        label = label.replace('•', '-')
        width = draw.textlength(label, font)
        if x+width > result.width-8:
            break
        draw.text((x, 7), label, color, font)
        x += width+22
    return result


class Review:
    def __init__(self, context, scene, out, *, before=None, cache=None):
        self.out = Path(out).resolve()
        self.cache = Path(cache).resolve() if cache else self.out / 'cache'
        self.out.mkdir(parents=True, exist_ok=True)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.s = Survey.open(context, scratch=self.cache / 'survey')
        self.times = dict.fromkeys(('export', 'build', 'cast', 'reduce', 'encode'), 0.)
        self.sides = [_Side(self.s.context, Path(p).resolve(), self.cache, self.times)
                      for p in (before, scene) if p]
        self.current = self.sides[-1]
        self.names = sorted(set().union(*(side.roots.tolist() for side in self.sides)))
        self.colors = np.array([_color(i) for i in range(len(self.names))]).reshape(-1, 3)
        self.colors = (self.colors*255).astype('u1')
        for side in self.sides:
            side.labels = np.searchsorted(self.names, side.roots).astype('i')
        self.full = [0, 0, *self.s.size]
        self.rank = {}
        self.frame = np.asarray(self.s.context.get('_review_frame', np.eye(4)))

    def _rays(self, slot, stride):
        frame = self.s.measured().data[slot, stride//2::stride, stride//2::stride]
        pose = self.s.poses[slot]
        o = pose[:3, 3].astype('f')
        d = frame['xyz'][frame['valid']] - o
        z = d @ pose[:3, 2]
        return o, d[z > 0], z[z > 0]

    def _measure(self, slots, stride, extra=(), *, current_only=False):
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
                if side is self.current:
                    yield from extra
            batch = side.batch(jobs())
            for i in missing:
                ids, t = next(batch)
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
            yield from batch

    def _count(self, slot, owner):
        counts = np.bincount(owner[owner >= 0])
        for r in np.flatnonzero(counts):
            self.rank.setdefault(r, {})[slot] = int(counts[r])

    def _reduce(self, boxes, stride, per_view=False, zone=None):
        start = monotonic()
        rows, views, arrays = [], {}, []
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
                o, d, z = self._rays(i, stride)
                p = d @ self.s.inverse[i, :3, :3].T @ self.s.k[i].T
                uv = p[:, :2]/p[:, 2:]
                keep = ((uv >= box[:2]) & (uv < box[2:])).all(1)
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
        pooled = {}
        if arrays:
            ids, e, index = (np.concatenate(a, axis=-1) for a in zip(*arrays))
            group, pooled = _summary(ids, e, index, len(ids) == 2)
            if not per_view:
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
              colors=dict(zip(self.names, self.colors.tolist())), backend=self.current.backend))
        result = dict(status='ok' if images or pooled.get('rays') else 'unavailable',
                      images=[im['path'] for im in images], rows=top, omitted=len(rows)-len(top),
                      details=str(details), timings_ms=self.times.copy(), backend=self.current.backend,
                      pooled=pooled, sign=SIGN, notes=list(notes))
        if per_view:
            result['views'] = {i:v['pooled'] for i,v in views.items()}
        self.times.update(dict.fromkeys(self.times, 0.))
        return result

    def depth_table(self, stride=2):
        out = Path(mkdtemp(prefix='depth_', dir=self.out))
        boxes = dict.fromkeys(range(len(self.s.frames)), self.full)
        list(self._measure(boxes, stride))
        if stride != 2 and not self.rank:
            list(self._measure(boxes, 2))
        return self._result(out, boxes, stride=stride)

    def _fit_rays(self, stride, part_name, names):
        side = self.current
        slots = range(len(self.s.frames))
        rays = [self._rays(i, stride) for i in slots]
        origins = np.vstack([np.broadcast_to(o, d.shape) for o, d, _ in rays])
        directions = np.vstack([d for _, d, _ in rays])
        z = np.concatenate([depth for _, _, depth in rays])
        if part_name is None:
            list(self._measure(slots, stride, current_only=True))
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

    def _photo(self, slot, box):
        a, b = np.array(box).reshape(2, 2)
        size = b-a
        limit = 1120 if box == self.full else 768
        w, h = np.maximum(1, np.rint(size*limit/size.max()).astype(int))
        if box == self.full:
            w, h = w+w%2, h+h%2
        y, x = np.indices((h, w), dtype='f')
        pixels = np.stack([a[0]+(x+.5)*size[0]/w, a[1]+(y+.5)*size[1]/h, np.ones_like(x)], -1)
        pose = self.s.poses[slot]
        d = pixels.reshape(-1, 3) @ (pose[:3, :3] @ self.s.inv_k[slot]).T
        return (w, h), (pose[:3, 3], d.astype('f'), 30.)

    def _draw(self, canvas, hit, jump, targets=(), mask=None, *, casing=False):
        ids, z = hit
        part = np.full(len(ids), -1, 'i')
        valid = ids >= 0
        if mask is not None:
            valid &= mask
        part[valid] = self.current.parts[ids[valid]]
        root = np.full_like(part, -1)
        root[valid] = self.current.labels[part[valid]]
        part, root, z = (a.reshape(canvas.shape[:2]) for a in (part, root, z))
        edge_all = _contours(part, z, jump)
        edge_root = _contours(root, z, jump)
        if targets:
            edge_all &= np.isin(root, np.flatnonzero(np.isin(self.names, targets)))
            edge_root &= edge_all
        if casing:
            halo = np.zeros_like(edge_root)
            halo[1:] |= edge_root[:-1]
            halo[:-1] |= edge_root[1:]
            halo[:, 1:] |= edge_root[:, :-1]
            halo[:, :-1] |= edge_root[:, 1:]
            halo &= ~edge_all
            canvas[halo] = .38*canvas[halo] + .62*np.array([10, 12, 16])
        seams = edge_all & ~edge_root
        canvas[seams] = .8*self.colors[root[seams]] + .2*canvas[seams]
        canvas[edge_root] = self.colors[root[edge_root]]
        counts = np.bincount(root[edge_all])
        return [int(r) for r in np.argsort(-counts) if counts[r]]

    def _overlay(self, slot, box, size, hit, roots, zone):
        frame = self.s.frames[slot]
        with Image.open(frame['path']) as photo:
            image = photo.crop(box).convert('RGB').resize(size, Image.Resampling.LANCZOS)
        canvas = (np.asarray(image)*.78).astype('u1')
        mask = None
        if zone is not None:
            o, d, _ = self._photo(slot, box)[1]
            xyz = o+d*hit[1][:, None]
            mask = ((xyz >= zone[0]) & (xyz <= zone[1])).all(1)
        visible = self._draw(canvas, hit, .05, roots, mask, casing=True)
        keys = [(self.names[r].removeprefix('object:'), tuple(self.colors[r])) for r in visible[:6]]
        title = f"Slot {slot}   /   frame {frame['timeline_frame']}"
        return _title(Image.fromarray(canvas), title, keys), [self.names[r] for r in visible]

    def _sections(self, bounds, slot):
        inv = np.linalg.inv(self.frame)
        points = np.array(list(product(*bounds.T))) @ inv[:3, :3].T + inv[:3, 3]
        lo, hi = points.min(0), points.max(0)
        center = (hi+lo)/2
        margin = np.maximum(.035, (hi-lo)*.06)
        lo, hi = lo-margin, hi+margin
        camera = inv[:3, :3] @ self.s.poses[slot, :3, 3]+inv[:3, 3]-center
        axis = int(np.argmax(np.abs(camera[:2])))
        for t in (2, axis):
            u, v = (0, 1) if t == 2 else (1-t, 2)
            sign = 1 if t == 2 or camera[t] >= 0 else -1
            flip = 1 if t == 2 else sign*(1 if t == 0 else -1)
            low, high = lo.copy(), hi.copy()
            if t == 2 and min((hi-lo)[:2]) > 3 and hi[2]-lo[2] > 2:
                low[2] += margin[2]+.12
                high[2] -= margin[2]+.28
            scale = min(536/(hi[u]-lo[u]), 460/(hi[v]-lo[v]))
            y, x = np.indices((480, 560), dtype='f')
            origin = np.empty((480, 560, 3), 'f')
            origin[..., u] = center[u]+(x+.5-280)*flip/scale
            origin[..., v] = center[v]-(y+.5-240)/scale
            origin[..., t] = high[t] if sign > 0 else low[t]
            o = origin.reshape(-1, 3) @ self.frame[:3, :3].T+self.frame[:3, 3]
            d = np.broadcast_to(-sign*self.frame[:3, t], o.shape)
            job = o.astype('f'), d.astype('f'), high[t]-low[t]
            yield job, (u, v, t, flip, sign, scale, low, high)

    def _cloud(self, bounds):
        if self.s.grid is None:
            return np.empty((0, 3)), np.empty((0, 3))
        points, colors = [], []
        for i, frame in enumerate(self.s.grid.frames()):
            xyz = frame['xyz']
            inside = frame['valid'] & ((xyz >= bounds[0]) & (xyz <= bounds[1])).all(2)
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
            return np.empty((0, 3)), np.empty((0, 3))
        inv = np.linalg.inv(self.frame)
        return np.vstack(points) @ inv[:3, :3].T+inv[:3, 3], np.vstack(colors)

    def _sheet(self, bounds, panels, batch):
        margin = np.maximum(.035, np.ptp(bounds, axis=0)*.06)
        xyz, colors = self._cloud(bounds+np.array([-margin, margin]))
        result = Image.new('RGB', (1120, 514), BG)
        for i, (_, (u, v, t, flip, sign, scale, low, high)) in enumerate(panels):
            canvas = np.full((480, 560, 3), BG, 'u1')
            center = (high+low)*.5
            px = ((xyz[:, [u, v]]-center[[u, v]])*[flip*scale, -scale]+[280, 240]).astype(int)
            keep = ((xyz >= low) & (xyz <= high)).all(1)
            selected = np.flatnonzero(keep)
            x, y = px[selected].T
            depth = sign*xyz[selected, t]
            nearest = np.full(canvas.shape[:2], -np.inf)
            np.maximum.at(nearest, (y, x), depth)
            selected = selected[nearest[y, x] == depth]
            x, y = px[selected].T
            canvas[y, x] = (colors[selected]*.58+22).astype('u1')
            o, d, limit = panels[i][0]
            hit = next(batch)
            local = (o-self.frame[:3, 3]) @ self.frame[:3, :3]
            mask = ((local[:, [u, v]] >= low[[u, v]]) & (local[:, [u, v]] <= high[[u, v]])).all(1)
            self._draw(canvas, hit, .032, mask=mask)
            label = 'Plan' if not i else 'Elevation'
            axes = 'XYZ'
            title = (f"{label}   {'+' if flip > 0 else '-'}{axes[u]} right  +{axes[v]} up    "
                     f"{axes[t]} {low[t]:.2f}..{high[t]:.2f} m    {1000/scale:.1f} mm/px")
            result.paste(_title(Image.fromarray(canvas), title), (560*i, 0))
        return result

    def _query(self, boxes, roots, *, bounds=None, zone=None, k=None, visual=True, per_view=False, shared=None):
        from aha3d.engine.evidence import display
        out = Path(mkdtemp(prefix='views_' if per_view else 'objects_', dir=self.out))
        notes, images = [], []
        panels = list(self._sections(bounds, next(iter(boxes), 0))) if visual and bounds is not None and boxes else []
        def jobs():
            if visual:
                for i, box in boxes.items():
                    if k and len(chosen) == k:
                        break
                    if shared and shared.get((i, tuple(box))) is not None:
                        continue
                    sizes[i], job = self._photo(i, box)
                    yield job
                for job, _ in panels:
                    yield job
        sizes = {}
        batch = self._measure(range(len(self.s.frames)), 2, jobs())
        chosen = {}
        if visual:
            for i, box in boxes.items():
                if k and len(chosen) == k and self.current.backend == 'embreex':
                    break
                key = (i, tuple(box))
                if shared and shared.get(key) is not None:
                    sizes[i], hit = shared[key]
                else:
                    hit = next(batch)
                    if shared and key in shared:
                        shared[key] = sizes[i], hit
                if k and len(chosen) == k:
                    continue
                start = monotonic()
                image, visible = self._overlay(i, box, sizes[i], hit, roots, zone)
                if roots and not visible:
                    notes.append(f'Slot {i}: no visible target contours')
                    if k and zone is None and len(self.sides) == 1:
                        continue
                path = display(image, out / f'slot_{i}.jpg', overlay=True)
                images.append(dict(slot=i, role='xray', path=path, visible=visible, box=box))
                chosen[i] = box
                self.times['encode'] += _ms(start)
            if panels:
                section_hits = iter([next(batch) for _ in panels])
                start = monotonic()
                image = self._sheet(bounds, panels, section_hits)
                path = display(image, out / 'sections.jpg', overlay=True)
                images.insert(2, dict(role='section', path=path, bounds=bounds.tolist()))
                self.times['encode'] += _ms(start)
        list(batch)
        if k and len(chosen) < k and visual:
            notes.append(f'{len(chosen)}/{k} views available')
        if self.s.grid is None:
            notes.append('No measured grid. Model contours only.')
        return self._result(out, chosen if visual else boxes, targets=roots, images=images,
                            per_view=per_view, zone=zone, notes=notes)

    def xray_view(self, slot_or_slots, *, roots=None, crop=False):
        slots = [slot_or_slots] if isinstance(slot_or_slots, int) else list(slot_or_slots)
        selected_slots(self.s, slots)
        bounds = self._bounds(roots) if roots and crop else None
        return self._query({i: self._box(i, bounds) for i in slots}, roots or [], per_view=True)

    def inspect_objects(self, roots_or_bbox, *, k=3):
        zone = None
        if isinstance(roots_or_bbox, str) or len(roots_or_bbox) == 0 or k < 1:
            raise ValueError('Provide roots or XYZ bounds and a positive view count')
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
        views = self.s.best_views(bounds, k=2*k, pad=.15)
        if self.current.backend == 'embreex':
            list(self._measure(range(len(self.s.frames)), 2))
        counts = [self.rank.get(r, {}) for r in np.flatnonzero(np.isin(self.names, roots))]
        views.sort(key=lambda v: not any(c.get(v['slot']) for c in counts))
        boxes = {v['slot']: v['bbox_xyxy'] for v in views}
        return self._query(boxes, roots, bounds=bounds, zone=zone, k=k)

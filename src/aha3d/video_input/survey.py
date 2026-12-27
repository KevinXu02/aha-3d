"""Calibrated measurements and source selection, also usable inside Blender."""
from collections import Counter
from functools import cached_property
from pathlib import Path

import numpy as np

from aha3d.io import read
from .frames import source_intrinsics
from .reference_grid import open_grid
from .view_search import ViewSearch


def mirror_quadrant(patch, corner):
    """Reflect an explicitly chosen TL/TR/BR/BL patch into a complete image."""
    if corner not in ('TL', 'TR', 'BR', 'BL'):
        raise ValueError('Expected TL, TR, BR or BL')
    if corner[0] == 'B':
        patch = patch[::-1]
    if corner[1] == 'R':
        patch = patch[:, ::-1]
    top = np.hstack((patch, patch[:, ::-1]))
    return np.vstack((top, top[::-1]))


def _section(xyz, rgb, lo, hi, axis, start, end, frame):
    """Orthographic first hits from above or from inside the room."""
    from PIL import Image, ImageDraw, ImageFont
    t = 'XYZ'.index(axis)
    u, v = (i for i in range(3) if i != t)
    scale = min(160, 800 / max(hi[u]-lo[u], hi[v]-lo[v]))
    w, h = np.ceil((hi-lo)[[u, v]]*scale).astype(int)
    keep = np.flatnonzero((xyz[:, t] >= start) & (xyz[:, t] <= end))
    x = np.rint((xyz[keep, u]-lo[u])*scale).astype(int)
    y = np.rint((hi[v]-xyz[keep, v])*scale).astype(int)
    sign = 1 if t == 2 or start+end <= lo[t]+hi[t] else -1
    depth = sign*xyz[keep, t]
    nearest = np.full((h+1, w+1), -np.inf, depth.dtype)
    np.maximum.at(nearest, (y, x), depth)
    front = nearest[y, x] == depth
    bg = (15, 20, 28)
    canvas = np.full((h+2, w+2, 3), bg, 'u1')
    # Two-pixel splats keep thin edges visible on sparsely sampled walls.
    y, x, color = y[front], x[front], rgb[keep[front]]
    for dy, dx in ((1, 1), (1, 0), (0, 1), (0, 0)):
        canvas[y+dy, x+dx] = color
    image = Image.new('RGB', (max(420, w+68), h+66), bg)
    image.paste(Image.fromarray(canvas), (46, 34))
    draw = ImageDraw.Draw(image, 'RGBA')
    font = ImageFont.load_default(size=14)
    draw.text((12, 7), f"{frame}   +{'XYZ'[u]} right   +{'XYZ'[v]} up    {axis} {start:.2f} to {end:.2f} m",
              'white', font)
    for a in (u, v):
        for tick in range(round(lo[a]*10), round(hi[a]*10)+1):
            major = tick % 5 == 0
            color = (110, 216, 255, 155 if major else 55)
            if a == u:
                p = 46+round((tick/10-lo[u])*scale)
                draw.line((p, 34, p, 34+h), color)
                label = (p, h+49)
            else:
                p = 34+round((hi[v]-tick/10)*scale)
                draw.line((46, p, 46+w, p), color)
                label = (22, p)
            if major:
                draw.text(label, f'{tick/10:.1f}', '#c8edff', font, anchor='mm')
    return image


def render_sections(cloud, out, layout=None, *, bands=None):
    """Render a plan and four wall bands, or custom (axis, low, high) slices in metres."""
    from aha3d.engine.evidence import display
    if cloud is None or not len(cloud[0]):
        return []
    xyz, rgb = cloud
    frame = 'World'
    if layout and layout.get('structural_frame'):
        inv = np.linalg.inv(layout['structural_frame']['world_from_parts']).astype('f')
        xyz = xyz @ inv[:3, :3].T + inv[:3, 3]
        frame = 'Shell parts'
    if layout:
        corners = np.array([[*xy, z] for p in layout['parts'] for xy in p['xy']
                            for z in ([p['z'][0] + np.dot(xy, p['z'][1:])] if len(p['z']) == 3 else p['z'])])
        lo, hi = corners.min(0), corners.max(0)
    else:
        lo, hi = np.percentile(xyz, [.5, 99.5], axis=0)
    if bands is None:
        inset = min(.15, (hi[2]-lo[2])*.1)
        bands = [('Z', lo[2]+inset, min(lo[2]+1.4, hi[2]-inset))]
        for i, axis in enumerate('XY'):
            bands.extend([(axis, lo[i]-.15, lo[i]+1.25), (axis, hi[i]-1.25, hi[i]+.15)])
    lo, hi = np.floor(lo*10-1)/10, np.ceil(hi*10+1)/10
    inside = ((xyz >= lo) & (xyz <= hi)).all(1)
    xyz, rgb = xyz[inside], rgb[inside]
    return [display(_section(xyz, rgb, lo, hi, axis, start, end, frame),
                    Path(out)/f'{n}_{axis}.jpg') for n, (axis, start, end) in enumerate(bands)]


class Survey(ViewSearch):
    @classmethod
    def open(cls, context, *, scratch=None):
        self = cls()
        if not isinstance(context, dict):
            scratch = scratch or Path(context).resolve().parent / 'survey'
            context = read(context)
        self.context, self.scratch = context, scratch
        path = Path(context['frames'])
        self.manifest = read(path)
        self.frames = self.manifest['frames']
        if not self.frames:
            raise ValueError('Survey needs at least one frame')
        self.size = tuple(self.manifest['size_wh'])
        cameras = read(context['cameras'])
        for i, (frame, camera) in enumerate(zip(self.frames, cameras['frames'], strict=True)):
            if frame['source_frame'] != camera['source_frame']:
                raise ValueError('Camera and source order differ')
            frame.update(slot=i, timeline_frame=frame.get('timeline_frame', frame['source_frame']+1))
            if 'path' in frame:
                frame['path'] = str(path.parent / frame['path'])
        self.poses = np.asarray([f['c2w'] for f in cameras['frames']], float)
        self.inverse = np.linalg.inv(self.poses)
        n = len(self.frames)
        if cameras.get('calibration_mode') == 'per_frame':
            self.k = np.array([source_intrinsics(cameras, self.size, i) for i in range(n)])
        else:
            self.k = np.repeat([source_intrinsics(cameras, self.size, 0)], n, axis=0)
        self.inv_k = np.linalg.inv(self.k)
        # Predictions use processed pixel centers, independent of the starter's native K.
        self.grid_k = [f.get('intrinsics') for f in cameras['frames']]
        return self

    @cached_property
    def grid(self):
        return open_grid(self.context, self.scratch)

    def measured(self):
        if self.grid is None:
            raise ValueError('Measured layers or Pi3X predictions required')
        return self.grid

    def sample(self, slot, uv, *, size=None, origin=(0, 0), radius=1):
        """Origin is the crop offset in the supplied full resized raster."""
        pixel = (np.asarray(uv)+origin) / (self.size if size is None else size)
        if not np.all((pixel >= 0) & (pixel < 1)):
            raise ValueError('Pixel outside the photo')
        grid = self.measured()
        x, y = (pixel * grid.valid.shape[1:][::-1]).astype(int)
        patch = grid.patch(slot, (x, y), radius)
        xyz = patch['xyz'][patch['valid']]
        valid = grid.valid[slot, y, x]
        return dict(valid_count=len(xyz), center=grid.xyz[slot, y, x].tolist() if valid else None,
                    confidence=float(grid.confidence[slot, y, x]) if valid and grid.confidence is not None else None,
                    median=np.median(xyz, 0).tolist() if len(xyz) else None,
                    span=np.ptp(xyz, 0).tolist() if len(xyz) else None)

    def peaks(self, axis, bin_m=.01):
        counts = Counter()
        for frame in self.measured().frames():
            values = frame['xyz'][..., axis][frame['valid']]
            bins, n = np.unique(np.floor(values/bin_m).astype(int), return_counts=True)
            counts.update(dict(zip(bins.tolist(), n.tolist())))
        return [(i*bin_m, n) for i, n in counts.most_common()]

    def slice_map(self, axes, band):
        """Bounded colored XYZ samples in a band along the omitted axis."""
        axis, = set(range(3)) - set(axes)
        rows = []
        limit = max(1, 500000 // len(self.frames))
        for frame in self.measured().frames():
            z = frame['xyz'][..., axis]
            inside = frame[frame['valid'] & (z >= band[0]) & (z <= band[1])]
            step = max(1, (len(inside)+limit-1)//limit)
            rows.append(inside[::step].copy())
        samples = np.concatenate(rows)
        colors = samples['colors'] if 'colors' in samples.dtype.names else None
        return samples['xyz'][:, list(axes)], colors

    def section_points(self):
        """Bounded world XYZ and RGB samples from the streaming measurement grid."""
        from PIL import Image
        if self.grid is None:
            return None
        # Sample the measured raster once for all five projections.
        step = max(1, int(np.ceil(np.sqrt(self.grid.valid.size / 3_000_000))))
        points, colors = [], []
        for i, frame in enumerate(self.grid.frames()):
            samples = frame[::step, ::step]
            mask = samples['valid']
            points.append(samples['xyz'][mask])
            if 'colors' in samples.dtype.names:
                colors.append(samples['colors'][mask])
            else:
                with Image.open(self.frames[i]['path']) as photo:
                    size = frame.shape[::-1]
                    photo.draft('RGB', size)
                    colors.append(np.asarray(photo.resize(size).convert('RGB'))[::step, ::step][mask])
        return np.vstack(points), np.vstack(colors)

    def project(self, slot, xyz):
        """Project a source-world point to the native top-left photo raster."""
        if not 0 <= slot < len(self.frames):
            raise ValueError('Invalid camera slot')
        camera = self.inverse[slot][:3] @ np.r_[xyz, 1]
        depth = float(camera[2])
        if depth == 0:
            return dict(u=None, v=None, depth_m=depth, in_frame=False)
        u, v = (self.k[slot] @ camera)[:2] / depth
        w, h = self.size
        return dict(u=float(u), v=float(v), depth_m=depth,
                    in_frame=bool(depth > 0 and 0 <= u < w and 0 <= v < h))

    def _ray(self, slot, uv):
        if not 0 <= slot < len(self.frames):
            raise ValueError('Invalid camera slot')
        pose = self.poses[slot]
        return pose[:3, 3], pose[:3, :3] @ self.inv_k[slot] @ np.r_[uv, 1]

    def triangulate(self, observations):
        """Least-squares intersection of native-pixel rays, with errors by slot."""
        rows = observations.items() if isinstance(observations, dict) else (
            (slot, (u, v)) for slot, u, v in observations)
        views = {}
        for slot, (u, v) in rows:
            if isinstance(slot, (float, np.floating)) and slot.is_integer():
                slot = int(slot)
            if isinstance(slot, bool) or not isinstance(slot, (int, np.integer)):
                raise ValueError('Camera slot must be an integer')
            slot = int(slot)
            if slot in views and views[slot] != (u, v):
                raise ValueError(f'Conflicting observations for slot {slot}')
            views[slot] = (u, v)
        if len(views) < 2:
            raise ValueError('Triangulation needs at least two distinct views')
        origins, directions = np.array([self._ray(i, uv) for i, uv in views.items()]).transpose(1, 0, 2)
        if np.all(origins == origins[0]):
            raise ValueError('Coincident camera centers cannot determine depth')
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        # Project residuals onto the plane perpendicular to each sight line.
        planes = np.eye(3) - directions[:, :, None] * directions[:, None, :]
        rhs = (planes @ origins[..., None]).ravel()
        world, _, _, singular = np.linalg.lstsq(planes.reshape(-1, 3), rhs, rcond=None)
        if singular[-1] / singular[0] < 1e-4:
            raise ValueError('Parallel or nearly parallel rays cannot determine depth')
        ray_errors, reprojection = {}, {}
        for (slot, uv), origin, plane in zip(views.items(), origins, planes):
            pixel = self.project(slot, world)
            if pixel['depth_m'] <= 0:
                raise ValueError('Triangulated point behind camera')
            ray_errors[slot] = float(np.linalg.norm(plane @ (world-origin)))
            reprojection[slot] = float(np.linalg.norm(np.array([pixel['u'], pixel['v']])-uv))
        return dict(world=world.tolist(), ray_errors_m=ray_errors, reprojection_px=reprojection,
                    rms_px=float(np.sqrt(np.mean(np.square(list(reprojection.values()))))))

    def ray_plane(self, slot, uv, point, normal):
        origin, direction = self._ray(slot, uv)
        denom = direction @ normal
        if abs(denom) < 1e-10:
            raise ValueError('Ray parallel to plane')
        t = ((point-origin) @ normal) / denom
        if t <= 0:
            raise ValueError('Plane behind camera')
        return (origin + direction*t).tolist()

    def rectify(self, slot, quad, size, *, world=False):
        """Return an RGB patch from TL, TR, BR, BL photo or world corners."""
        import cv2
        from PIL import Image
        if not 0 <= slot < len(self.frames):
            raise ValueError('Invalid camera slot')
        corners = np.asarray(quad, float)
        if world:
            camera = self.inverse[slot]
            p = (corners @ camera[:3, :3].T + camera[:3, 3]) @ self.k[slot].T
            if np.any(p[:, 2] <= 0):
                raise ValueError('Corner behind camera')
            corners = p[:, :2] / p[:, 2:]
        w, h = size
        if corners.shape != (4, 2) or not np.isfinite(corners).all() or min(w, h) < 2:
            raise ValueError('Expected four finite corners and a patch at least 2x2')
        dest = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
        matrix = cv2.getPerspectiveTransform(np.float32(corners), dest)
        with Image.open(self.frames[slot]['path']) as image:
            return cv2.warpPerspective(np.asarray(image.convert('RGB')), matrix, (w, h))

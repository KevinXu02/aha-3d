"""Source measurements the fixed geometry author receives instead of probing the data itself.

The bounded authors spent about a fifth of their cost on their own numpy probes:
mostly "which 3D point lies under this photo pixel", plus floor height, room extents
and data-format discovery. The program computes those once, draws a gridded photo
and a plan view, and answers further pixel queries on request (`probe`).
"""
import json
import math
from pathlib import Path

import numpy as np

from aha3d.preview_size import preview_size
from aha3d.io import file_record, read, write

LAYER_NAMES = {0: 'static', 1: 'person', 2: 'glass', 3: 'mirror', 4: 'geometry_invalid', 5: 'semantic_unknown'}


class Reference:
    """One allowed reference: photo, aligned camera, reference mesh layers and SAM3 class masks."""

    def __init__(self, allowed):
        from PIL import Image
        self.allowed = allowed
        with Image.open(allowed['input']) as image:
            self.size = image.size
        self.cameras = read(allowed['cameras'])
        frame = self.cameras['frames'][0]
        self.c2w = np.asarray(frame['c2w'], float)
        self.processed = tuple(self.cameras['processed_size_wh'])
        layers = np.load(allowed['reference'])
        self.vertices = layers['vertices'].astype(float)
        self.pixel_yx = layers['pixel_yx'].astype(int)
        self.layer = layers['layer']
        valid = layers['measurement_valid'] if 'measurement_valid' in layers.files else np.ones(len(self.vertices), bool)
        self.valid = valid & np.isfinite(self.vertices).all(1)
        self.confidence = layers['confidence'] if 'confidence' in layers.files else np.ones(len(self.vertices))
        self.scale = np.array([self.size[0] / self.processed[0], self.size[1] / self.processed[1]])
        self._index = None
        self.masks = {}
        masks = Path(allowed['semantic_cache']) / 'masks.npz'
        if masks.exists():
            data = np.load(masks)
            for name in data.files:
                if name != 'frame_indices' and data[name].ndim == 3:
                    self.masks[name] = data[name][0].astype(bool)

    def photo_xy(self, yx):
        """Processed integer pixel (row, column) to photo pixel centre (x, y)."""
        yx = np.atleast_2d(yx)
        return (yx[:, ::-1] + .5) * self.scale - .5

    def index(self):
        """Processed raster -> vertex index, static and confident vertices first."""
        if self._index is None:
            pw, ph = self.processed
            table = -np.ones((ph, pw), int)
            order = np.lexsort((self.confidence, self.layer == 0))
            for i in order[self.valid[order]]:
                y, x = self.pixel_yx[i]
                if 0 <= y < ph and 0 <= x < pw:
                    table[y, x] = i
            self._index = table
        return self._index

    def lookup(self, x, y, radius=4):
        """Nearest measured vertex to photo pixel (x, y) within RADIUS processed pixels."""
        table = self.index()
        ph, pw = table.shape
        cx, cy = (x + .5) / self.scale[0] - .5, (y + .5) / self.scale[1] - .5
        best = None
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                yy, xx = int(round(cy)) + dy, int(round(cx)) + dx
                if 0 <= yy < ph and 0 <= xx < pw and table[yy, xx] >= 0:
                    distance = math.hypot(yy - cy, xx - cx)
                    if best is None or distance < best[0]:
                        best = (distance, table[yy, xx])
        if best is None:
            return None
        i = best[1]
        return dict(xyz=[round(float(v), 3) for v in self.vertices[i]], pixel_distance=round(best[0] * float(self.scale.mean()), 1),
                    layer=LAYER_NAMES.get(int(self.layer[i]), str(int(self.layer[i]))))


def percentiles(points, q=(2, 50, 98)):
    if len(points) == 0:
        return None
    return {axis: [round(float(v), 3) for v in np.percentile(points[:, k], q)] for k, axis in enumerate('xyz')}


def class_summary(ref):
    found = {}
    pix = ref.pixel_yx
    ph, pw = ref.processed[1], ref.processed[0]
    inside = (pix[:, 0] >= 0) & (pix[:, 0] < ph) & (pix[:, 1] >= 0) & (pix[:, 1] < pw)
    for name, mask in ref.masks.items():
        if not mask.any():
            continue
        ys, xs = np.nonzero(mask)
        box = ref.photo_xy(np.array([[ys.min(), xs.min()], [ys.max(), xs.max()]]))
        hit = np.zeros(len(pix), bool)
        hit[inside] = mask[pix[inside, 0], pix[inside, 1]]
        points = ref.vertices[hit & ref.valid]
        found[name] = dict(photo_bbox_xyxy=[int(round(v)) for v in (*box[0], *box[1])],
                           image_fraction=round(float(mask.mean()), 4),
                           xyz_percentiles_2_50_98=percentiles(points), vertices=int(len(points)))
    return found


def probe_grid(ref, columns=8, rows=6):
    w, h = ref.size
    grid = []
    for r in range(rows):
        for c in range(columns):
            x, y = int((c + .5) * w / columns), int((r + .5) * h / rows)
            hit = ref.lookup(x, y)
            grid.append(dict(x=x, y=y, xyz=hit['xyz'] if hit else None, layer=hit['layer'] if hit else None))
    return grid


def colour(t):
    """Height colour ramp blue -> cyan -> yellow -> red for t in [0, 1]."""
    stops = np.array([[40, 70, 200], [40, 190, 220], [235, 210, 60], [210, 50, 40]], float)
    t = np.clip(t, 0, 1) * (len(stops) - 1)
    i = np.minimum(t.astype(int), len(stops) - 2)
    f = (t - i)[:, None]
    return (stops[i] * (1 - f) + stops[i + 1] * f).astype(np.uint8)


def plan_image(ref, out, size=1000):
    """Top view of the static reference points coloured by height, with a metre grid and the camera."""
    from PIL import Image, ImageDraw
    size, _ = preview_size(size, size)
    points = ref.vertices[ref.valid & (ref.layer == 0)]
    if len(points) == 0:
        points = ref.vertices[ref.valid]
    lo, hi = np.percentile(points[:, :2], 1, axis=0), np.percentile(points[:, :2], 99, axis=0)
    camera = ref.c2w[:3, 3]
    lo, hi = np.minimum(lo, camera[:2]) - .5, np.maximum(hi, camera[:2]) + .5
    span = float(max(hi - lo))
    px = (size - 80) / span
    width, height = int((hi[0] - lo[0]) * px) + 80, int((hi[1] - lo[1]) * px) + 80
    to = lambda x, y: (40 + (x - lo[0]) * px, height - 40 - (y - lo[1]) * px)
    image = Image.new('RGB', (width, height), (24, 26, 30))
    draw = ImageDraw.Draw(image)
    font = label_font(16)
    step = 1.0 if span > 4 else .5
    for value in np.arange(math.floor(lo[0] / step) * step, hi[0] + step, step):
        x = to(value, lo[1])[0]
        draw.line([(x, 30), (x, height - 30)], fill=(70, 72, 78))
        draw.text((x + 2, height - 30), '%g' % value, fill=(220, 220, 220), font=font)
    for value in np.arange(math.floor(lo[1] / step) * step, hi[1] + step, step):
        y = to(lo[0], value)[1]
        draw.line([(30, y), (width - 30, y)], fill=(70, 72, 78))
        draw.text((2, y - 9), '%g' % value, fill=(220, 220, 220), font=font)
    z = points[:, 2]
    zlo, zhi = np.percentile(z, 2), np.percentile(z, 98)
    order = np.argsort(z)
    xy = np.stack(to(points[order, 0], points[order, 1]), 1).astype(int)
    rgb = colour((z[order] - zlo) / max(1e-6, zhi - zlo))
    canvas = np.asarray(image).copy()
    keep = (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
    canvas[xy[keep, 1], xy[keep, 0]] = rgb[keep]
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    cx, cy = to(*camera[:2])
    forward = ref.c2w[:3, 2][:2]
    forward = forward / max(1e-9, np.linalg.norm(forward))
    draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], outline=(255, 255, 255), width=2)
    draw.line([(cx, cy), (cx + forward[0] * 60, cy - forward[1] * 60)], fill=(255, 255, 255), width=3)
    draw.text((8, 6), 'Plan (top view, +x right, +y up), metres. Colour = height z from %.2f (blue) to %.2f (red). '
              'White circle/line = camera and view direction.' % (zlo, zhi), fill=(240, 240, 240), font=label_font(15))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    return str(out)


def label_font(size):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 has one fixed-size default font
        return ImageFont.load_default()


def grid_image(photo, out, step=100):
    """The photo with a labelled pixel grid, for exact top-left pixel coordinates."""
    from PIL import Image, ImageDraw
    with Image.open(photo) as image:
        w, h = image.size
        size = preview_size(w, h)
        image.draft('RGB', size)
        image = image.convert('RGB').resize(size, Image.Resampling.LANCZOS, reducing_gap=2)
    overlay = Image.new('RGBA', size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    sx, sy = size[0] / w, size[1] / h
    font = label_font(max(12, size[0] // 70))

    def label(xy, text):
        box = draw.textbbox(xy, text, font=font)
        draw.rectangle([box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1], fill=(0, 0, 0, 170))
        draw.text(xy, text, fill=(255, 255, 0, 255), font=font)
    for x in range(0, w, step):
        draw.line([(x * sx, 0), (x * sx, size[1])], fill=(255, 255, 0, 110), width=1)
    for y in range(0, h, step):
        draw.line([(0, y * sy), (size[0], y * sy)], fill=(255, 255, 0, 110), width=1)
    for x in range(step, w, step):
        label((x * sx + 3, 3), str(x))
    for y in range(step, h, step):
        label((3, y * sy + 3), str(y))
    image = Image.alpha_composite(image.convert('RGBA'), overlay).convert('RGB')
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out, quality=90)
    return str(out)


def report(allowed, out):
    """Write OUT/measurements.json, OUT/photo_grid.jpg and OUT/plan.png; return the report."""
    out = Path(out)
    if (out / 'measurements.json').exists():
        return read(out / 'measurements.json')
    ref = Reference(allowed)
    static = ref.vertices[ref.valid & (ref.layer == 0)]
    floor = class_summary(ref).get('floor')
    floor_z = floor['xyz_percentiles_2_50_98']['z'][1] if floor and floor['xyz_percentiles_2_50_98'] else (
        round(float(np.percentile(static[:, 2], 2)), 3) if len(static) else None)
    k = np.asarray(ref.cameras['frames'][0]['intrinsics'], float)
    result = dict(
        photo=dict(path=allowed['input'], size_wh=list(ref.size), pixel_convention='top-left origin, x right, y down'),
        camera=dict(position=[round(float(v), 3) for v in ref.c2w[:3, 3]],
                    forward=[round(float(v), 3) for v in ref.c2w[:3, 2]], up=[round(float(v), 3) for v in -ref.c2w[:3, 1]],
                    horizontal_fov_degrees=round(math.degrees(2 * math.atan(ref.processed[0] / 2 / k[0, 0])), 2),
                    note='Aligned world basis, Z up, approximate predicted metres, uniform scale 1'),
        static_extents_percentiles_2_50_98=percentiles(static), floor_z=floor_z,
        classes=class_summary(ref), probe_grid=probe_grid(ref),
        reference_layers={name: int((ref.layer == value).sum()) for value, name in LAYER_NAMES.items()},
        images=dict(photo_grid=grid_image(allowed['input'], out / 'photo_grid.jpg'), plan=plan_image(ref, out / 'plan.png')),
        inputs={key: dict(path=str(allowed[key]), file=file_record(allowed[key])) for key in ('input', 'cameras', 'reference')},
        policy='Program measurements of source-only references; a reference, not the authored room')
    write(out / 'measurements.json', result)
    return result


def probe(allowed, points, radius=6):
    """Answer pixel queries [{name, x, y}] with the nearest measured 3D point."""
    ref = Reference(allowed)
    answers = []
    for point in points:
        x, y = point['x'], point['y']
        if not (0 <= x < ref.size[0] and 0 <= y < ref.size[1]):
            answers.append(dict(name=point['name'], x=x, y=y, xyz=None, note='outside the photo'))
            continue
        hit = ref.lookup(x, y, radius)
        answers.append(dict(name=point['name'], x=x, y=y, **(hit or dict(xyz=None, note='no measured point within %d px' % radius))))
    return answers


def compact(report_value):
    """The report as prompt text: everything except file provenance."""
    keep = {k: v for k, v in report_value.items() if k not in ('inputs', 'images')}
    return json.dumps(keep, separators=(',', ':'))

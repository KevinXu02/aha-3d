"""Window screens before appearance lighting; program step, no model call.

A window pane is treated as a screen: camera and glossy rays see the photographed exterior, and a
constant emission of the same mean colour lights the room as an ordinary fitted light group. Each
pane is one plane, handled like planar completion from ONE photo:

1. Blender (window_screens_blender.py --mode export) finds window glazing and blinds from the
   authored semantics and exports the input cameras and camera-visible triangles; analyze() casts a
   per-object visibility map per input camera (Embree) and records each pane's face rectangle and
   its candidate photos.
2. SAM3 (window_glass_sam3.py) cuts the photographed glass ("window pane": frames, muntins and
   objects in front are not glass) and shade cloth in the candidate photos.
3. Here: every texel of the pane's rectangle is projected into a photo exactly (no per-vertex
   interpolation); texels that land on SAM3 glass are observed, the rest are filled by smooth
   extension of the surrounding exterior colours (no repeated tiles). The photo with the largest
   observed share, weighted by how squarely it sees the pane, is used. An overlay of the cut is
   written for agent review.
4. Blender (--mode apply) assigns the rectified texture through a planar UV of the pane and the
   room-light emission, and saves a new scene.

Blinds are screens only when the photographs show them backlit (mostly near-white).
"""
import json
import os
import re
from pathlib import Path
import subprocess

import numpy as np

from aha3d.io import file_record, read, write

WINDOW_CLASSES = ('window', 'skylight', 'window_pane', 'glass_door', 'french_door', 'sliding_door_glass')
BLIND_CLASSES = ('blind', 'window_shade', 'shade', 'roller_shade', 'curtain', 'drape', 'sheer_curtain')
# Whole words (\b), so 'pane' does not match 'panel' nor 'bar' match 'barrel'.
GLAZING_WORDS = re.compile(r'\b(?:glaz\w*|glass\w*|panes?|exterior|outside|sky|view|daylight|daylit|openings?|apertures?)\b')
GLAZING_BARS = re.compile(r'\bglazing[ _-]?bars?\b')
FRAME_WORDS = re.compile(r'\b(?:jambs?|frames?|sills?|stiles?|rails?|muntins?|mullions?|trims?|casings?|sash\w*|handles?|'
                         r'latch\w*|locks?|hinges?|stools?|aprons?|mou?ld\w*|headers?|bars?|grilles?|hems?|cords?|brackets?)\b')
BRIGHT_LEVEL = .98       # sRGB channel value treated as clipped, as the lighting fit does
BRIGHT_FRACTION = .30    # a blind part is lit when this share of its visible pixels is near-white
MIN_PIXELS = 40          # visible pixels (at the 512-px map) needed to judge or texture a part
MIN_VALID = .05          # below this observed share of a pane every candidate photo is rejected (constant colour)
CANDIDATES = 4           # photos per pane cut by SAM3 (most visible pixels first)
ATLAS_LONG_SIDE = 1024   # texels along the long side of a pane texture
VERSION = 'window_screens_v3'


def option(config, key, default):
    value = config.get(key, default)
    if type(value) is not bool:
        raise ValueError('%s must be true or false' % key)
    return value


def part_role(root_class, part_name, material_names=()):
    """Classify a window or blind part by name and material."""
    cls = (root_class or '').lower()
    text = ' '.join([part_name, *material_names]).lower()
    if cls in WINDOW_CLASSES:
        if GLAZING_BARS.search(text):
            return 'frame'  # glazing bars are the muntins between panes, not glass
        if GLAZING_WORDS.search(text):
            return 'glazing'
        return 'frame' if FRAME_WORDS.search(text) else 'window_other'
    if cls in BLIND_CLASSES:
        return 'frame' if FRAME_WORDS.search(text) else 'blind'
    return None


def resolve_glazing(parts):
    """parts: [(name, role)] of one window root. Without named glazing, every non-frame part is glass."""
    named = [n for n, r in parts if r == 'glazing']
    return named or [n for n, r in parts if r == 'window_other']


def lit(stats):
    """stats: per-view dicts with pixels and bright fraction. A part is lit when its best-seen view is mostly near-white."""
    seen = [s for s in stats if s['pixels'] >= MIN_PIXELS]
    if not seen:
        return False
    best = max(seen, key=lambda s: s['pixels'])
    return best['bright'] >= BRIGHT_FRACTION


def face_rectangle(points, toward):
    """Room-side face of a thin pane: origin corner, unit axes u (right) and v (up) as seen from the
    room, inward normal n and size [su, sv]. points: world vertices; toward: a point on the room side
    (a camera centre). v follows world +Z unless the pane is horizontal."""
    points = np.asarray(points, dtype=float); center = points.mean(0)
    _, _, vt = np.linalg.svd(points - center)
    n = vt[2] / np.linalg.norm(vt[2])
    if np.dot(n, np.asarray(toward, dtype=float) - center) < 0:
        n = -n
    a, b = vt[0], vt[1]
    v = a if abs(a[2]) >= abs(b[2]) else b
    v = v - np.dot(v, n) * n; v = v / np.linalg.norm(v)
    if v[2] < 0:
        v = -v
    u = np.cross(v, n)
    rel = points - center
    pu, pv, pn = rel @ u, rel @ v, rel @ n
    origin = center + pu.min() * u + pv.min() * v + pn.max() * n
    return dict(origin=origin.tolist(), u=u.tolist(), v=v.tolist(), n=n.tolist(),
                size=[float(np.ptp(pu)), float(np.ptp(pv))], center=center.tolist())


def atlas_shape(rect, long_side=ATLAS_LONG_SIDE):
    """(rows, cols) of a pane texture with the pane's aspect."""
    su, sv = rect['size']
    if su <= 0 or sv <= 0:
        raise ValueError('degenerate pane rectangle')
    scale = long_side / max(su, sv)
    return max(8, round(sv * scale)), max(8, round(su * scale))


def texel_points(rect, shape):
    """World points of texel centres, top row first (row 0 is the top of the pane, t = 1)."""
    rows, cols = shape
    s = (np.arange(cols) + .5) / cols; t = 1 - (np.arange(rows) + .5) / rows
    origin, u, v = (np.asarray(rect[k], dtype=float) for k in ('origin', 'u', 'v'))
    su, sv = rect['size']
    return origin + s[None, :, None] * su * u + t[:, None, None] * sv * v


def plane_uv(points, rect):
    """Planar UV (bottom-left origin, 0..1 over the face) of world points; matches texel_points."""
    rel = np.asarray(points, dtype=float) - np.asarray(rect['origin'], dtype=float)
    return np.stack([rel @ np.asarray(rect['u']) / rect['size'][0], rel @ np.asarray(rect['v']) / rect['size'][1]], -1)


def project(points, world_to_clip, size):
    """Top-left pixel coordinates (x, y; pixel centres at +.5) and an in-front mask of world points."""
    points = np.asarray(points, dtype=float)
    clip = np.concatenate([points, np.ones(points.shape[:-1] + (1,))], -1) @ np.asarray(world_to_clip, dtype=float).T
    front = clip[..., 3] > 1e-6
    w = np.where(front, clip[..., 3], 1.)
    x = (clip[..., 0] / w * .5 + .5) * size[0]
    y = (1 - (clip[..., 1] / w * .5 + .5)) * size[1]
    return x, y, front


def bilinear(image, x, y):
    """Sample a top-left HxWxC image at pixel coordinates (centres at +.5), clamped at the border."""
    image = np.asarray(image, dtype=np.float64); h, w = image.shape[:2]
    x = np.clip(np.asarray(x) - .5, 0, w - 1); y = np.clip(np.asarray(y) - .5, 0, h - 1)
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, w - 1); y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[..., None]; fy = (y - y0)[..., None]
    top = image[y0, x0] * (1 - fx) + image[y0, x1] * fx
    bottom = image[y1, x0] * (1 - fx) + image[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


def rectify(photo, glass, world_to_clip, rect, shape):
    """Front-on pane texture from one photo: every texel projected into the photo exactly.

    photo: top-left HxWx3 sRGB; glass: HxW bool (photographed glass usable for this pane). Returns
    (colors, observed, inside): observed texels land on glass; inside texels land in the photo.
    Pass photo=None to compute only the observed mask."""
    h, w = glass.shape
    x, y, front = project(texel_points(rect, shape), world_to_clip, (w, h))
    inside = front & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    xi = np.clip(x.astype(int), 0, w - 1); yi = np.clip(y.astype(int), 0, h - 1)
    observed = inside & glass[yi, xi]
    if photo is None:
        return None, observed, None
    return bilinear(photo, x, y), observed, inside


def resize_bilinear(image, shape):
    """Bilinear resize of an HxWxC array to shape (rows, cols), pixel-centre aligned."""
    h, w = image.shape[:2]; rows, cols = shape
    y = np.clip((np.arange(rows) + .5) * h / rows - .5, 0, h - 1)
    x = np.clip((np.arange(cols) + .5) * w / cols - .5, 0, w - 1)
    y0 = np.floor(y).astype(int); x0 = np.floor(x).astype(int)
    y1 = np.minimum(y0 + 1, h - 1); x1 = np.minimum(x0 + 1, w - 1)
    fy = (y - y0)[:, None, None]; fx = (x - x0)[None, :, None]
    top = image[y0][:, x0] * (1 - fx) + image[y0][:, x1] * fx
    bottom = image[y1][:, x0] * (1 - fx) + image[y1][:, x1] * fx
    return top * (1 - fy) + bottom * fy


def smooth_fill(image, known, relax=40):
    """Fill unknown pixels by smooth extension of the known ones; known pixels are kept exactly.

    A push-pull pyramid weighted by each cell's known share, with bilinear upsampling (no blocks),
    then neighbour-averaging passes over the unknown pixels only. No pattern is repeated."""
    image = np.asarray(image, dtype=np.float64); known = np.asarray(known, dtype=bool)
    if not known.any():
        raise ValueError('no known pixels to fill from')
    if known.all():
        return image.copy()
    levels = [(np.where(known[..., None], image, 0.), known.astype(np.float64), 1.)]
    while min(levels[-1][1].shape) > 2 and not (levels[-1][1] > 0).all():
        p, wsum, area = levels[-1]
        ph, pw = wsum.shape[0] % 2, wsum.shape[1] % 2
        p = np.pad(p, ((0, ph), (0, pw), (0, 0))); wsum = np.pad(wsum, ((0, ph), (0, pw)))
        p = p.reshape(p.shape[0] // 2, 2, p.shape[1] // 2, 2, -1).sum((1, 3))
        wsum = wsum.reshape(wsum.shape[0] // 2, 2, wsum.shape[1] // 2, 2).sum((1, 3))
        levels.append((p, wsum, area * 4))
    p, wsum, _ = levels[-1]
    mean = levels[0][0].sum((0, 1)) / levels[0][1].sum()
    color = np.where(wsum[..., None] > 0, p / np.maximum(wsum, 1e-12)[..., None], mean)
    for p, wsum, area in reversed(levels[:-1]):
        up = resize_bilinear(color, wsum.shape)
        share = np.clip(wsum / area, 0, 1)[..., None]
        own = p / np.maximum(wsum, 1e-12)[..., None]
        color = np.where(wsum[..., None] > 0, share * own + (1 - share) * up, up)
    out = np.where(known[..., None], image, color)
    unknown = ~known
    for _ in range(relax):
        padded = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode='edge')
        average = (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]) / 4
        out[unknown] = average[unknown]
    return out


def view_score(observed_fraction, facing):
    """Prefer the photo that shows most of the pane as glass, and squarely."""
    return float(observed_fraction) * float(np.sqrt(max(0., facing)))


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def load_photo(path, grid=None):
    from PIL import Image
    with Image.open(path) as source:
        rgb = np.asarray(source.convert('RGB'))
    if grid is not None:
        rgb = sample_grid(rgb, *grid)
    return rgb / 255.


def save_png(path, srgb):
    from PIL import Image
    Image.fromarray(np.clip(np.round(np.asarray(srgb) * 255), 0, 255).astype(np.uint8)).save(path)


def review_image(path, photo, cut, rect, matrix, colors, observed, texture, title):
    """Agent review overlay: the cut on the photo (cyan = glass used, yellow = modelled pane), the
    rectified photo (texels to fill tinted magenta) and the final texture."""
    from PIL import Image, ImageDraw
    h, w = cut.shape
    origin, u, v = (np.asarray(rect[k], dtype=float) for k in ('origin', 'u', 'v'))
    su, sv = rect['size']
    corners = np.array([origin + a * su * u + b * sv * v for a, b in ((0, 1), (1, 1), (1, 0), (0, 0))])
    x, y, _ = project(corners, matrix, (w, h))
    pad = .25 * max(np.ptp(x), np.ptp(y), 40)
    x0, y0 = int(max(0, x.min() - pad)), int(max(0, y.min() - pad))
    x1, y1 = int(min(w, x.max() + pad)), int(min(h, y.max() + pad))
    if x1 - x0 < 8 or y1 - y0 < 8:
        x0, y0, x1, y1 = 0, 0, w, h
    view = photo[y0:y1, x0:x1].copy(); g = cut[y0:y1, x0:x1]
    view[g] = .55 * view[g] + .45 * np.array([0., .9, .9])
    left = Image.fromarray((view * 255).clip(0, 255).astype(np.uint8))
    outline = [(float(a - x0), float(b - y0)) for a, b in zip(x, y)]
    ImageDraw.Draw(left).line(outline + outline[:1], fill=(255, 220, 0), width=max(2, (x1 - x0) // 250))
    middle = np.asarray(colors).copy(); middle[~observed] = .35 * middle[~observed] + .65 * np.array([.85, .1, .6])
    panels = [left, Image.fromarray((middle * 255).clip(0, 255).astype(np.uint8)),
              Image.fromarray((np.asarray(texture) * 255).clip(0, 255).astype(np.uint8))]
    height = 360
    panels = [p.resize((max(1, round(p.width * height / p.height)), height)) for p in panels]
    sheet = Image.new('RGB', (sum(p.width for p in panels) + 20, height + 28), (24, 24, 24))
    xpos = 0
    for p in panels:
        sheet.paste(p, (xpos, 28)); xpos += p.width + 10
    ImageDraw.Draw(sheet).text((6, 8), title, fill=(255, 230, 120))
    sheet.save(path, quality=88)


def blender(runtime, mode, request, out, timeout):
    command = [runtime['blender'], '-b', '-t', '8', '--python-exit-code', '1', '--python',
               str(Path(__file__).with_name('window_screens_blender.py')), '--', '--mode', mode,
               '--spec', str(request), '--out', str(out)]
    with (out / ('blender_%s.log' % mode)).open('w') as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), timeout=timeout)


def sam3_masks(config, runtime, jobs, out):
    """Run SAM3 on the photos that do not have masks yet, on one GPU of the run's GPU slots."""
    todo = [j for j in jobs if not (Path(j['out']).exists() and Path(j['out']).with_suffix('.json').exists())]
    if not todo:
        return
    sam = runtime.get('sam3') or {}
    if not sam.get('python') or not sam.get('checkpoint'):
        raise ValueError('window_screens needs runtime.sam3 (python, checkpoint) to cut the photographed glass')
    from aha3d.runtime import gpu_choices, gpu_env, gpu_lease_fds, gpu_slot
    jobs_path = out / 'sam3_jobs.json'; write(jobs_path, todo)
    with gpu_slot(config.get('gpu_lock') or runtime.get('gpu_lock'), gpu_choices(runtime)) as gpu:
        with (out / 'sam3.log').open('w') as log:
            subprocess.run([sam['python'], '-I', str(Path(__file__).with_name('window_glass_sam3.py')), str(jobs_path),
                            sam['checkpoint']], check=True, stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, **gpu_env(gpu)), pass_fds=gpu_lease_fds(), timeout=1800)


def cut_for(row, masks):
    """Photographed pixels usable for this part (glass without shade cloth, or the shade cloth
    itself), shrunk by the shared edge margin so the rim of frames and muntins is not copied."""
    from aha3d.appearance.tile_frame import edge_margin_px, erode
    mask = masks['shade'] if row['role'] == 'blind' else masks['glass'] & ~masks['shade']
    return erode(mask, edge_margin_px(mask.shape[::-1]))


def textures(analysis, out):
    """Choose one photo per screen pane, rectify it, fill it, and write textures and review images."""
    cuts, photos = {}, {}
    (out / 'textures').mkdir(exist_ok=True); (out / 'review').mkdir(exist_ok=True)
    for row in analysis['parts']:
        if row['action'] != 'screen':
            continue
        rect = row['rect']; shape = atlas_shape(rect); small = atlas_shape(rect, 160)
        scored = []
        for cand in row['candidates']:
            slot = cand['slot']
            key = slot, row['role']
            if key not in cuts:
                with np.load(out / 'sam3' / ('slot_%03d.npz' % slot)) as masks:
                    cuts[key] = cut_for(row, masks)
            cut = cuts[key]
            _, observed, _ = rectify(None, cut, cand['matrix'], rect, small)
            scored.append(dict(slot=slot, observed_fraction=float(observed.mean()), facing=cand['facing'],
                               score=view_score(observed.mean(), cand['facing']), cut=cut, cand=cand))
        row['view_scores'] = [{k: c[k] for k in ('slot', 'observed_fraction', 'facing', 'score')} for c in scored]
        best = max(scored, key=lambda c: c['score']) if scored else None
        if best is None or best['observed_fraction'] < MIN_VALID:
            row.update(action='constant_screen', reason='no candidate photo shows enough of this part')
            continue
        cand = best['cand']
        if cand['path'] not in photos:
            photos[cand['path']] = load_photo(cand['path'])
        photo = photos[cand['path']]
        colors, observed, _ = rectify(photo, best['cut'], cand['matrix'], rect, shape)
        texture = smooth_fill(colors, observed)
        name = re.sub(r'[^A-Za-z0-9_.-]+', '_', row['object'])
        texture_path = out / 'textures' / (name + '.png'); save_png(texture_path, texture)
        review_path = out / 'review' / (name + '.jpg')
        review_image(review_path, photo, best['cut'], rect, cand['matrix'], colors, observed, texture,
                     '%s | slot %d | glass seen %.0f%% | left: cut (cyan used, yellow modelled pane), middle: '
                     'rectified (magenta = filled), right: texture' % (row['object'], cand['slot'], 100 * observed.mean()))
        row.update(slot=cand['slot'], observed_fraction=float(observed.mean()), texture=str(texture_path),
                   review=str(review_path), atlas_shape=list(shape),
                   mean_linear=[float(c) for c in srgb_to_linear(colors[observed]).mean(0)])
    means = [r['mean_linear'] for r in analysis['parts'] if r['action'] == 'screen']
    fallback = np.mean(means, axis=0).tolist() if means else [.8, .8, .8]
    plan = []
    for row in analysis['parts']:
        if row['action'] == 'constant_screen':
            row['mean_linear'] = fallback
        if row['action'] in ('screen', 'constant_screen'):
            plan.append({k: row.get(k) for k in ('object', 'action', 'light_group', 'mean_linear', 'texture', 'rect')})
    return plan


def sample_grid(photo, w, h):
    H, W = photo.shape[:2]
    ys = ((np.arange(h) + .5) * H / h).astype(int); xs = ((np.arange(w) + .5) * W / w).astype(int)
    return photo[np.ix_(ys, xs)]


def analyze(out):
    """DIR/analysis.json from the Blender export (DIR/scene_data.*): per window or blind part, its visible
    pixels and near-white share in each photo, from first camera-ray hits through the pixel centres of a
    512-px-wide map, starting at the near clip plane (Embree); its action; and, for a screen pane, its
    room-side face rectangle and candidate photos (camera matrix, how squarely the camera sees the pane)."""
    data = read(out / 'scene_data.json')
    size = data['size_wh']
    w = 512; h = max(1, round(w * size[1] / size[0]))
    views, cams = {}, {}
    if data['candidates']:
        from trimesh import Trimesh
        from trimesh.ray.ray_pyembree import RayMeshIntersector
        with np.load(out / 'scene_data.npz') as arrays:
            labels = arrays['labels']
            caster = RayMeshIntersector(Trimesh(arrays['vertices'], arrays['faces'], process=False, validate=False))
        names = data['objects']
        wanted = {i for i, name in enumerate(names) if name in data['parts']}
        near, far = data['clip']
        x, y = np.meshgrid((np.arange(w) + .5) * 2 / w - 1, 1 - (np.arange(h) + .5) * 2 / h)   # top row first
        ndc = np.stack([x, y, np.zeros_like(x), np.ones_like(x)], -1).reshape(-1, 4)
        for cam in data['cameras']:
            matrix, origin = np.asarray(cam['matrix']), np.asarray(cam['location'])
            point = ndc @ np.linalg.inv(matrix).T
            directions = point[:, :3] / point[:, 3:] - origin
            directions /= np.linalg.norm(directions, axis=1, keepdims=True)
            starts = origin + directions * (near / (directions @ matrix[3, :3]))[:, None]   # matrix[3]: camera depth
            tri, ray, location = caster.intersects_id(starts, directions, multiple_hits=False, return_locations=True)
            inside = location @ matrix[3, :3] + matrix[3, 3] <= far
            ids = np.full(h * w, -1, np.int64)
            ids[ray[inside]] = labels[tri[inside]]
            ids = ids.reshape(h, w)
            hit = wanted.intersection(np.unique(ids))
            if not hit:
                continue
            bright = (load_photo(cam['path'], (w, h)) >= BRIGHT_LEVEL).any(axis=2)
            cams[cam['slot']] = cam
            for index in hit:
                mask = ids == index
                views.setdefault(names[index], []).append(
                    dict(slot=cam['slot'], pixels=int(mask.sum()), bright=float(bright[mask].mean())))
    rows = []
    for name in data['candidates']:
        part = data['parts'][name]; seen = sorted(views.get(name, []), key=lambda v: -v['pixels'])
        role = 'blind' if part['role'] == 'blind' else 'glazing'
        usable = [v for v in seen if v['pixels'] >= MIN_PIXELS]
        if role == 'glazing':
            action = 'screen' if usable else 'constant_screen'
        else:
            action = 'screen' if lit(seen) else 'unchanged'
        row = dict(object=name, root=part['root'], semantic_class=part['semantic_class'], role=role, action=action,
                   light_group='screen_' + part['root'], views=seen)
        if action == 'screen':
            toward = np.mean([cams[v['slot']]['location'] for v in usable], axis=0)
            rect = face_rectangle(data['part_vertices'][name], toward)
            centre, normal = np.asarray(rect['center']), np.asarray(rect['n'])
            row['rect'] = rect
            row['candidates'] = []
            for v in usable[:CANDIDATES]:
                cam = cams[v['slot']]; ray = np.asarray(cam['location']) - centre
                row['candidates'].append(dict(slot=v['slot'], path=cam['path'], matrix=cam['matrix'], pixels=v['pixels'],
                                              facing=float(abs(np.dot(normal, ray)) / max(np.linalg.norm(ray), 1e-9))))
        rows.append(row)
    write(out / 'analysis.json', dict(version=VERSION, frames=[f['slot'] for f in data['frames']], visibility_size=[w, h],
                                      parts=rows))
    for name in ('scene_data.npz', 'scene_data.json'):
        (out / name).unlink(missing_ok=True)


def run(config, scene, frames, cameras, out, runtime):
    """Apply window screens to SCENE; returns the result record (cached)."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    spec = dict(version=VERSION, source_scene=str(scene), source_scene_file=file_record(scene), frames=str(frames),
                cameras=str(cameras))
    request = out / 'request.json'
    if request.exists() and read(request) != spec:
        raise ValueError('Window screen request changed; use a new appearance output')
    write(request, spec)
    result_path = out / 'result.json'
    if result_path.exists():
        result = read(result_path)
        if file_record(result['scene']) != result['scene_file']:
            raise ValueError('Saved window-screen scene changed')
        return result
    timeout = config.get('blender_timeout', 1800)
    if not (out / 'analysis.json').exists():
        blender(runtime, 'export', request, out, timeout)
        analyze(out)
    analysis = read(out / 'analysis.json')
    slots = sorted({c['slot'] for r in analysis['parts'] if r['action'] == 'screen' for c in r['candidates']})
    (out / 'sam3').mkdir(exist_ok=True)
    paths = {f['slot']: f['path'] for f in read(frames)['frames']}
    sam3_masks(config, runtime, [dict(photo=paths[s], out=str(out / 'sam3' / ('slot_%03d.npz' % s))) for s in slots], out)
    write(out / 'plan.json', dict(items=textures(analysis, out)))
    blender(runtime, 'apply', request, out, timeout)
    result = dict(version=VERSION, scene=str(out / 'scene.blend'), source_scene=spec['source_scene'],
                  frames=analysis['frames'], visibility_size=analysis['visibility_size'], screens=analysis['parts'],
                  review=sorted(r['review'] for r in analysis['parts'] if r.get('review')),
                  policy=' '.join(__doc__.split('\n\n')[1].split()))
    result['scene_file'] = file_record(result['scene'])
    write(result_path, result)
    return result


def summary(result):
    """Compact text for the lighting prompt."""
    screens = [s for s in result.get('screens', []) if s['action'] == 'screen']
    if not screens:
        return ''
    groups = sorted({s['light_group'] for s in screens})
    return ('\nWINDOW SCREENS (program step before lighting): window glazing%s now shows the photographed exterior '
            'to camera/glossy rays and emits a constant colour that lights the room. Their emitters are fitted '
            'like lights (groups: %s). Do not add lights to imitate window openings; sun patches or interior '
            'fixtures still need source evidence. Screen materials are not texture targets.' %
            (' and backlit blinds' if any(s['role'] == 'blind' for s in screens) else '', json.dumps(groups)))

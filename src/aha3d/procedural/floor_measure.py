"""Measure wood-floor orientation and plank spacing from a calibrated top-down orthophoto.

Projects visible, evenly lit floor pixels onto the floor mesh's top horizontal plane in world XY
metres, removes low-frequency lighting gradients with a band-pass filter, and estimates:
- `axis_deg`: pattern direction in world XY (degrees from +X toward +Y) for `_floor_frame()`.
  For `wood_plank`, this is the plank direction; for `wood_herringbone`, this is the chevron spine
  so `_floor_frame()`'s +45 deg shift aligns the herringbone blocks with the photographed legs.
- `plank_width_m`: board spacing (metres) for `wood_plank` when periodic dark seams are clear.
"""
import math

import numpy as np

from aha3d.appearance.tile_frame import LUMA, box_blur, dominant_orientation, erode, even_light, max_rectangle

ORTHO_STEP_M = .004        # 4 mm / texel: resolves plank seams (2–5 mm) and grain
GRID_CELL_M = .02          # 2 cm cells for finding the largest clean floor rectangle
MIN_RECT_M = .24           # minimum width and height of the clean floor patch
MAX_RECT_M = 2.4           # cap orthophoto extent to keep memory and runtime small
BANDPASS_FINE_M = .004     # smooth pixel noise
BANDPASS_COARSE_M = .036   # remove broad illumination gradients while keeping plank seams
MIN_RADON_RATIO = 1.35     # peak / orthogonal variance ratio required to trust a plank direction
MIN_TENSOR_COHERENCE = .30 # minimum band-passed structure-tensor coherence for herringbone legs
HULL_SNAP_DEG = 12.0       # snap measured angle to a floor convex-hull edge (mod 90 deg) within this
PLANK_WIDTH_RANGE_M = (.06, .24)
MIN_WIDTH_CORR = .30


def _angular_diff_mod(a, b, period):
    """Smallest signed difference (a - b) wrapped to [-period/2, period/2)."""
    return ((a - b + period / 2.0) % period) - period / 2.0


def _snap_to_hull(angle_deg, hull_angle_deg, *, period=180.0):
    """Snap `angle_deg` to `hull_angle_deg` or `hull_angle_deg + 90` when within HULL_SNAP_DEG."""
    if hull_angle_deg is None:
        return angle_deg % period
    candidates = [hull_angle_deg % period, (hull_angle_deg + 90.0) % period]
    best = min(candidates, key=lambda c: abs(_angular_diff_mod(angle_deg, c, period)))
    if abs(_angular_diff_mod(angle_deg, best, period)) <= HULL_SNAP_DEG:
        return best % period
    return angle_deg % period


def _radon_profile_scores(bandpass):
    """Equal-disk Radon profile variance across 0..179 deg (0 = lines along +X, 90 = along +Y)."""
    h, w = bandpass.shape
    r = min(h, w) / 2.0
    if r < 12:
        return np.zeros(180), 0.0
    yy, xx = np.mgrid[0:h, 0:w]
    n_disks = max(1, min(6, int(round(max(h, w) / min(h, w)))))
    if w >= h:
        centers = [(h / 2.0, (i + .5) * w / n_disks) for i in range(n_disks)]
    else:
        centers = [((i + .5) * h / n_disks, w / 2.0) for i in range(n_disks)]
    scores = np.zeros(180, dtype=np.float64)
    radius_sq = (r * .92) ** 2
    for cy, cx in centers:
        disk = ((yy - cy) ** 2 + (xx - cx) ** 2) <= radius_sq
        yd, xd, hd = yy[disk] - cy, xx[disk] - cx, bandpass[disk]
        if len(hd) < 64:
            continue
        for deg in range(180):
            rad = math.radians(deg)
            s = -math.sin(rad) * xd + math.cos(rad) * yd
            si = np.floor(s + .5).astype(np.int32)
            si -= si.min()
            n = int(si.max()) + 1
            cnt = np.bincount(si, minlength=n)
            tot = np.bincount(si, weights=hd, minlength=n)
            ok = cnt >= max(8, int(.5 * cnt.max()))
            if ok.sum() < 8:
                continue
            prof = tot[ok] / cnt[ok]
            prof -= prof.mean()
            scores[deg] += float(np.mean(prof * prof)) / len(centers)
    peak = int(np.argmax(scores))
    orth = (peak + 90) % 180
    ratio = float(scores[peak] / max(scores[orth], 1e-12))
    return scores, ratio


def _plank_width_from_grooves(lum, angle_deg, step_m):
    """Estimate plank spacing (metres) perpendicular to `angle_deg` from narrow dark-groove autocorrelation."""
    h, w = lum.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rad = math.radians(angle_deg)
    s = -math.sin(rad) * (xx - (w - 1) / 2.0) + math.cos(rad) * (yy - (h - 1) / 2.0)
    si = np.floor(s + .5).astype(np.int32)
    si -= si.min()
    n = int(si.max()) + 1
    cnt = np.bincount(si.ravel(), minlength=n)
    tot = np.bincount(si.ravel(), weights=lum.ravel(), minlength=n)
    ok = cnt >= max(12, int(.4 * cnt.max()))
    if ok.sum() < 24:
        return None, 0.0
    prof = tot[ok] / cnt[ok]
    # Narrow 1D local trough detector (half-window ~1.6 cm): isolates thin dark seams without broad step echoes.
    half = max(2, int(round(.016 / step_m)))
    pad = np.pad(prof, half, mode='edge')
    cs = np.concatenate([[0.0], np.cumsum(pad)])
    local_mean = (cs[2 * half + 1:] - cs[:-2 * half - 1]) / (2 * half + 1)
    grooves = np.maximum(local_mean - prof, 0.0)
    grooves -= grooves.mean()
    ac = np.correlate(grooves, grooves, mode='full')[len(grooves) - 1:]
    if ac[0] <= 1e-12:
        return None, 0.0
    ac = ac / ac[0]
    lo = max(2, int(round(PLANK_WIDTH_RANGE_M[0] / step_m)))
    hi = min(len(ac) - 1, int(round(PLANK_WIDTH_RANGE_M[1] / step_m)))
    if hi <= lo:
        return None, 0.0
    best = lo + int(np.argmax(ac[lo:hi + 1]))
    corr = float(ac[best])
    return (round(best * step_m, 4) if corr >= MIN_WIDTH_CORR else None), corr


def measure_floor_pattern(ortho_rgb, step_m=ORTHO_STEP_M, *, kind='wood_plank', hull_angle_deg=None):
    """Estimate `axis_deg` (and optional `plank_width_m`) from a bottom-up world-XY orthophoto.

    `ortho_rgb` is H x W x 3 float sRGB in [0, 1] with row 0 at minimum world Y and col 0 at
    minimum world X (so angle 0 = +X, angle 90 = +Y). Returns None when no reliable signal exists.
    """
    rgb = np.asarray(ortho_rgb, dtype=np.float64)[..., :3]
    h, w = rgb.shape[:2]
    if min(h, w) * step_m < MIN_RECT_M or min(h, w) < 24:
        return None
    lum = rgb @ LUMA
    r_fine = max(1, int(round(BANDPASS_FINE_M / step_m)))
    r_coarse = max(r_fine + 2, int(round(BANDPASS_COARSE_M / step_m)))
    fine = box_blur(lum, r_fine)
    coarse = box_blur(box_blur(lum, r_coarse), r_coarse)
    bandpass = fine - coarse

    scores, ratio = _radon_profile_scores(bandpass)
    radon_deg = float(int(np.argmax(scores)))
    hp_rgb = np.repeat(bandpass[..., None], 3, axis=2)
    tensor_rad, coherence = dominant_orientation(hp_rgb)
    tensor_deg = math.degrees(tensor_rad) % 180.0

    if kind == 'wood_herringbone':
        if coherence >= MIN_TENSOR_COHERENCE:
            block_deg = tensor_deg
            method = 'bandpass_tensor'
        elif ratio >= MIN_RADON_RATIO:
            block_deg = radon_deg
            method = 'bandpass_radon'
        else:
            return None
        # `_floor_frame` adds +45 deg for herringbone, so subtract 45 deg to get the chevron spine.
        spine_deg = _snap_to_hull((block_deg - 45.0) % 90.0, hull_angle_deg, period=90.0)
        return dict(axis_deg=round(float(spine_deg), 2), block_deg=round(float(block_deg), 2),
                    coherence=round(float(coherence), 3), radon_ratio=round(float(ratio), 2),
                    method=method)

    # Straight planks (`wood_plank`): prefer equal-disk Radon because knots/blur weaken pixel gradients.
    if ratio >= MIN_RADON_RATIO:
        raw_deg = radon_deg
        method = 'bandpass_radon'
    elif coherence >= MIN_TENSOR_COHERENCE:
        raw_deg = tensor_deg
        method = 'bandpass_tensor'
    else:
        return None
    axis_deg = _snap_to_hull(raw_deg, hull_angle_deg, period=180.0)
    width_m, width_corr = _plank_width_from_grooves(lum, axis_deg, step_m)
    result = dict(axis_deg=round(float(axis_deg), 2), raw_deg=round(float(raw_deg), 2),
                  coherence=round(float(coherence), 3), radon_ratio=round(float(ratio), 2),
                  method=method, width_corr=round(float(width_corr), 3))
    if width_m is not None:
        result['plank_width_m'] = width_m
    return result


def _hull_angle_deg(obj):
    if obj is None or obj.type != 'MESH':
        return None
    from mathutils.geometry import convex_hull_2d
    points = [(obj.matrix_world @ v.co).to_2d() for v in obj.data.vertices]
    if len(points) < 2:
        return None
    hull = [points[i] for i in convex_hull_2d(points)]
    edges = [b - a for a, b in zip(hull, hull[1:] + hull[:1])]
    if not edges:
        return None
    edge = max(edges, key=lambda e: e.length_squared)
    return math.degrees(math.atan2(edge.y, edge.x)) % 180.0


def measure_floor_in_scene(scene, obj, photo_path, out, cache, *, kind='wood_plank'):
    """Project visible evenly-lit floor pixels onto `obj`'s top horizontal plane and measure pattern."""
    if obj is None or obj.type != 'MESH' or not photo_path:
        return None
    from aha3d.appearance.source_texture import bilinear
    from aha3d.appearance.source_texture_blender import depth_texture, guard_own, projection_matrix, source_photo, srgb_pixels

    pts = np.asarray([list(obj.matrix_world @ v.co) for v in obj.data.vertices], dtype=np.float64)
    if len(pts) < 3:
        return None
    z_floor = float(pts[:, 2].max())
    im = source_photo(str(photo_path), cache)
    if 'root_ids' not in cache:
        cache['depth'] = depth_texture(scene, out, im.size, cache)
    own = guard_own(cache, {obj.name: obj})
    mh, mw = own.shape
    if int(own.sum()) < 64:
        return None
    pix_bot = srgb_pixels(im, cache)
    photo_top = pix_bot[::-1, :, :3]
    ph, pw = photo_top.shape[:2]
    ys = ((np.arange(mh) + .5) * ph / mh).astype(int)
    xs = ((np.arange(mw) + .5) * pw / mw).astype(int)
    mask = even_light(photo_top[ys][:, xs], own)
    if int(mask.sum()) < 64:
        mask = own
    dist = cache['distance']

    origin = np.asarray(scene.camera.matrix_world.translation, dtype=np.float64)
    P = np.asarray(projection_matrix(scene), dtype=np.float64)
    Pinv = np.linalg.inv(P)
    rr, cc = np.nonzero(mask)
    uu, vv = (cc + .5) / mw, 1.0 - (rr + .5) / mh
    ndc = np.stack([2 * uu - 1, 2 * vv - 1, np.zeros_like(uu), np.ones_like(uu)], -1) @ Pinv.T
    rays = ndc[:, :3] / ndc[:, 3:] - origin
    ok = np.abs(rays[:, 2]) > 1e-6
    t = np.where(ok, (z_floor - origin[2]) / np.where(ok, rays[:, 2], 1.0), -1.0)
    hits = origin + t[:, None] * rays
    along = np.linalg.norm(hits - origin, axis=1)
    ok &= (t > 0) & (np.abs(dist[rr, cc] - along) < .04 + .015 * along)
    if int(ok.sum()) < 64:
        return None
    xy = hits[ok][:, :2]
    x0, y0 = xy.min(0)
    x1, y1 = xy.max(0)
    if x1 - x0 < MIN_RECT_M or y1 - y0 < MIN_RECT_M:
        return None

    gx = np.arange(x0, x1, GRID_CELL_M) + GRID_CELL_M / 2.0
    gy = np.arange(y0, y1, GRID_CELL_M) + GRID_CELL_M / 2.0
    if len(gx) < 4 or len(gy) < 4:
        return None
    GX, GY = np.meshgrid(gx, gy)
    world = np.stack([GX, GY, np.full_like(GX, z_floor)], -1)
    clip = np.concatenate([world, np.ones(world.shape[:2] + (1,))], -1) @ P.T
    front = clip[..., 3] > 1e-6
    u = .5 * (clip[..., 0] / np.where(front, clip[..., 3], 1.0) + 1)
    v = .5 * (clip[..., 1] / np.where(front, clip[..., 3], 1.0) + 1)
    inside = front & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    mc = np.clip((u * mw).astype(int), 0, mw - 1)
    mr = np.clip(((1 - v) * mh).astype(int), 0, mh - 1)
    reach = np.linalg.norm(world - origin, axis=-1)
    valid = inside & mask[mr, mc] & (np.abs(dist[mr, mc] - reach) < .04 + .015 * reach)
    rect = max_rectangle(erode(valid, 1))
    if rect is None:
        return None
    r0, c0, r1, c1 = rect
    rx0, ry0 = x0 + c0 * GRID_CELL_M, y0 + r0 * GRID_CELL_M
    rx1, ry1 = x0 + c1 * GRID_CELL_M, y0 + r1 * GRID_CELL_M
    if rx1 - rx0 < MIN_RECT_M or ry1 - ry0 < MIN_RECT_M:
        return None
    # Cap centered at MAX_RECT_M
    if rx1 - rx0 > MAX_RECT_M:
        cx = .5 * (rx0 + rx1); rx0, rx1 = cx - MAX_RECT_M / 2.0, cx + MAX_RECT_M / 2.0
    if ry1 - ry0 > MAX_RECT_M:
        cy = .5 * (ry0 + ry1); ry0, ry1 = cy - MAX_RECT_M / 2.0, cy + MAX_RECT_M / 2.0

    ox = np.arange(rx0, rx1, ORTHO_STEP_M) + ORTHO_STEP_M / 2.0
    oy = np.arange(ry0, ry1, ORTHO_STEP_M) + ORTHO_STEP_M / 2.0
    OX, OY = np.meshgrid(ox, oy)
    w3 = np.stack([OX, OY, np.full_like(OX, z_floor)], -1)
    cl = np.concatenate([w3, np.ones(w3.shape[:2] + (1,))], -1) @ P.T
    if np.any(cl[..., 3] <= 1e-6):
        return None
    uu2 = .5 * (cl[..., 0] / cl[..., 3] + 1)
    vv2 = .5 * (cl[..., 1] / cl[..., 3] + 1)
    ortho = bilinear(pix_bot, uu2 * pw - .5, vv2 * ph - .5)[..., :3]
    measured = measure_floor_pattern(ortho, ORTHO_STEP_M, kind=kind, hull_angle_deg=_hull_angle_deg(obj))
    if measured is not None:
        measured['rect_m'] = [round(float(rx1 - rx0), 3), round(float(ry1 - ry0), 3)]
        measured['z_floor'] = round(z_floor, 4)
    return measured

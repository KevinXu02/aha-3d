"""Clean photo regions and seamless repeated tiles (numpy only; also runs inside Blender).

Two rules shared by every photo-sampled texture (box_repeat swatches, planar completion, window
screens):

1. Edge margin: a photo region is shrunk inward before its pixels are used, so the anti-aliased
   or slightly misaligned rim of a neighbouring object (frames, edges, occluders) is not copied.
   `edge_margin_px` gives the margin for a photo size; `erode` shrinks a mask by it.
2. Seamless tile: a rectified tile is cropped to a length whose far edge continues into its near
   edge in the photo (a whole number of periods for a periodic pattern such as stripes or planks),
   then its first rows/columns cross-fade from the photo's own continuation just past the far
   edge. Both layers are in phase, so the wrap joins neighbouring photo rows. Prototype and
   measurements: runs/_tile_research/README.md.
"""
import math

import numpy as np

EDGE_MARGIN = 0.003          # share of the photo's larger side (about 8 px at 2787 px)
EDGE_MARGIN_MIN_PX = 3
BAND_FRACTION = 0.08         # cross-fade band = this share of the side (>= 3 px)
KEEP_FRACTION = 0.6          # a matched tile keeps at least this share of each available side
NEAR_MIN = 0.1               # longest length whose mismatch is within this share of (median - min) above min
SHORTEN_GAIN = 0.8           # shorten a side only if that cuts the edge mismatch to <= 80% of the full length's
CONTRAST_KEPT_MIN = 0.85     # a cross-fade that keeps less texture contrast near the seams ghosts visibly
CONTRAST_ADDED_MAX = 1.25    # one that adds more is not blending a texture (e.g. a dark corner in the crop)
MIN_AXIS_PX = 16             # an axis shorter than this keeps its full length and gets no cross-fade
EVEN_LIGHT_RATIO = 1.35      # auto_region keeps pixels whose broad brightness is within this factor of the surface median
EVEN_LIGHT_SIGMA = 0.02      # broad brightness: blur over this share of the image width (pattern detail averages out)
CLIP_LEVEL = 0.98            # an sRGB channel at or above this is clipped (no information)
LUMA = np.array([.299, .587, .114])


def edge_margin_px(size):
    """Photo pixels removed from the rim of a sampled region for a photo of size (w, h)."""
    return max(EDGE_MARGIN_MIN_PX, int(round(EDGE_MARGIN * max(size))))


def erode(mask, radius):
    """Square erosion of a boolean mask by `radius` pixels (integral image); outside counts as False."""
    mask = np.asarray(mask, dtype=bool)
    if radius <= 0:
        return mask.copy()
    r = int(radius); k = 2 * r + 1
    padded = np.pad(mask, r, constant_values=False).astype(np.int32)
    s = np.pad(padded.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    h, w = mask.shape
    window = s[k:k + h, k:k + w] - s[:h, k:k + w] - s[k:k + h, :w] + s[:h, :w]
    return window == k * k


def box_blur(values, radius):
    """Mean over a (2*radius+1)^2 window (integral image), edge pixels averaged over the part inside."""
    values = np.asarray(values, dtype=np.float64)
    if radius <= 0:
        return values.copy()
    r = int(radius); k = 2 * r + 1; h, w = values.shape
    def window(a):
        s = np.pad(np.pad(a, r).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return s[k:k + h, k:k + w] - s[:h, k:k + w] - s[k:k + h, :w] + s[:h, :w]
    return window(values) / window(np.ones_like(values))


def even_light(srgb, region, ratio=EVEN_LIGHT_RATIO, sigma=EVEN_LIGHT_SIGMA):
    """Pixels of `region` lit like most of it: not clipped, and broad brightness (three box blurs of
    linear luminance, about a Gaussian of `sigma` x width, normalized by the region's own blurred
    coverage) within `ratio` of the region's median. Sun patches, glare and cast shadows fall
    outside; pattern contrast finer than the blur does not. srgb: HxWx3 in [0, 1], same raster as
    region (any orientation, both alike)."""
    srgb = np.asarray(srgb, dtype=np.float64)[..., :3]; region = np.asarray(region, dtype=bool)
    if region.sum() < 16:
        return region.copy()
    clipped = (srgb >= CLIP_LEVEL).any(-1)
    linear = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4) @ LUMA
    use = region & ~clipped
    radius = max(1, int(round(sigma * srgb.shape[1] * 3 ** .5 / 3)))
    weight, total = use.astype(np.float64), np.where(use, linear, 0.)
    for _ in range(3):
        weight, total = box_blur(weight, radius), box_blur(total, radius)
    broad = total / np.maximum(weight, 1e-9)
    if not use.any():
        return use
    median = np.median(broad[use])
    if median <= 0:
        return use
    return use & (np.abs(np.log(np.maximum(broad, 1e-9) / median)) <= np.log(ratio))


def inset_bounds(bounds, size, margin_px):
    """Normalized [u0, v0, u1, v1] crop shrunk by margin_px photo pixels on every side, never
    below a third of its extent per side."""
    u0, v0, u1, v1 = bounds; w, h = size
    du = min(margin_px / w, (u1 - u0) / 3); dv = min(margin_px / h, (v1 - v0) / 3)
    return [u0 + du, v0 + dv, u1 - du, v1 - dv]


def max_rectangle(mask):
    """Largest all-True axis-aligned rectangle of a boolean grid: (r0, c0, r1, c1) end-exclusive, or None."""
    mask = np.asarray(mask, dtype=bool); h, w = mask.shape
    heights = np.zeros(w, dtype=int); best_area, best = 0, None
    for r, row in enumerate(mask):
        columns = np.flatnonzero(row)
        if not columns.size:
            heights.fill(0)
            continue
        heights = np.where(row, heights + 1, 0)
        # The first trailing zero flushes the stack. Outer zeros have zero area.
        left, right = int(columns[0]), int(columns[-1]) + 1
        stack = []
        for c, height in enumerate(heights[left:right].tolist() + [0], left):
            start = c
            while stack and stack[-1][1] >= height:
                s, hs = stack.pop()
                area = hs * (c - s)
                if area > best_area:
                    best_area, best = area, (r - hs + 1, s, r + 1, c)
                start = s
            stack.append((start, height))
    return best


def matched_length(raster, axis):
    """Tile length along `axis` whose far edge continues into its near edge in the photo.

    For every length L (at least KEEP_FRACTION of what is available) and start, the band of rows
    from the start is compared with the band from start + L (the photo's own continuation after
    the tile). The longest length within NEAR_MIN of the best mismatch wins (a whole number of
    periods for a periodic pattern); the side is shortened only when that cuts the mismatch to
    SHORTEN_GAIN of the full length's. Returns start, length, band and the mismatches (0-255)."""
    a = raster if axis == 0 else raster.transpose(1, 0, 2)
    n = a.shape[0]
    band = max(3, int(round(BAND_FRACTION * n)))
    longest = n - band
    # never thinner than MIN_AXIS_PX: a sliver carries no pattern direction
    shortest = min(longest, max(2, int(math.ceil(KEEP_FRACTION * longest)), MIN_AXIS_PX))
    rows = []
    for length in range(shortest, longest + 1):
        diff = np.abs(a[:n - length] - a[length:]).mean(axis=(1, 2))
        cs = np.concatenate([[0.], np.cumsum(diff)])
        mismatch = (cs[band:] - cs[:-band]) / band
        start = int(np.argmin(mismatch))
        rows.append((length, start, float(mismatch[start])))
    values = np.array([v for _, _, v in rows])
    low, median = values.min(), float(np.median(values))
    length, start, value = max((r for r in rows if r[2] <= low + NEAR_MIN * (median - low)), key=lambda r: r[0])
    full = rows[-1]
    shortened = value <= SHORTEN_GAIN * full[2]
    if not shortened:
        length, start, value = full
    return dict(start=start, length=length, band=band, available=n, shortened=bool(shortened),
                mismatch=value * 255, full_mismatch=full[2] * 255, median_mismatch=median * 255)


def smoothstep(n):
    t = (np.arange(n) + .5) / n
    return t * t * (3 - 2 * t)


def crossfade(raster, y0, ly, by, x0, lx, bx, preserve_variance=False):
    """The tile [y0, y0+ly) x [x0, x0+lx) whose first rows/columns fade from the photo rows/columns
    that follow its last ones. preserve_variance: variance-preserving blend for unrelated layers."""
    a = np.asarray(raster, dtype=np.float64)[y0:y0 + ly + by, x0:x0 + lx + bx]
    mu = a.reshape(-1, a.shape[2]).mean(0)

    def mix(p, q, wp):
        out = wp * p + (1 - wp) * q
        return mu + (out - mu) / np.sqrt(wp ** 2 + (1 - wp) ** 2) if preserve_variance else out
    tile = a[:ly].copy()
    tile[:by] = mix(a[:by], a[ly:ly + by], smoothstep(by)[:, None, None])
    out = tile[:, :lx].copy()
    out[:, :bx] = mix(tile[:, :bx], tile[:, lx:lx + bx], smoothstep(bx)[None, :, None])
    return np.clip(out, 0, 1)


def dominant_orientation(raster):
    """Direction of the stripes/grain of a raster and how clear it is (structure tensor).

    Returns (angle, coherence): angle in radians from the column axis toward the row axis along
    which brightness stays constant (0 = stripes along the columns axis, pi/2 = along the rows
    axis), in [0, pi); coherence in [0, 1] (about 0 for weave or noise, near 1 for clean stripes)."""
    lum = np.pad(np.asarray(raster, dtype=np.float64)[..., :3] @ LUMA, 1, mode='edge')
    gx = (lum[1:-1, 2:] - lum[1:-1, :-2]) / 2   # along columns (x)
    gy = (lum[2:, 1:-1] - lum[:-2, 1:-1]) / 2   # along rows (y)
    jxx, jyy, jxy = (gx * gx).sum(), (gy * gy).sum(), (gx * gy).sum()
    total = jxx + jyy
    if total <= 1e-12:
        return 0., 0.
    coherence = float(math.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / total)
    gradient_angle = .5 * math.atan2(2 * jxy, jxx - jyy)   # direction of strongest change
    return float((gradient_angle + math.pi / 2) % math.pi), coherence


def align_rotation(angle):
    """Smallest rotation (radians, within +-45 degrees) that turns `angle` onto a raster axis."""
    return (angle + math.pi / 4) % (math.pi / 2) - math.pi / 4


def gradient(image):
    """Sobel gradient magnitude of the luminance (numpy only)."""
    lum = np.pad(np.asarray(image, dtype=np.float64)[..., :3] @ LUMA, 1, mode='edge')
    gx = (lum[:-2, 2:] + 2 * lum[1:-1, 2:] + lum[2:, 2:]) - (lum[:-2, :-2] + 2 * lum[1:-1, :-2] + lum[2:, :-2])
    gy = (lum[2:, :-2] + 2 * lum[2:, 1:-1] + lum[2:, 2:]) - (lum[:-2, :-2] + 2 * lum[:-2, 1:-1] + lum[:-2, 2:])
    return np.hypot(gx, gy)


def contrast_kept(processed, original, by, bx):
    """Texture contrast left in the cross-faded rows/columns, relative to the same pixels before."""
    h, w = original.shape[:2]
    m = np.zeros((h, w), bool)
    if by:
        m[1:max(2, by), 1:-1] = True
    if bx:
        m[1:-1, 1:max(2, bx)] = True
    if not m.any():
        return 1.
    return float(gradient(processed)[m].mean() / max(gradient(original)[m].mean(), 1e-9))


def seam_ratio(tile, eps=1e-3):
    """Worse axis of: mean colour step across the tile's wrap (as when repeated) over the mean
    step between neighbours inside it along the same axis. About 1 = no visible seam."""
    t = np.asarray(tile, dtype=np.float64)[..., :3]
    rows = (np.abs(t[0] - t[-1]).mean() + eps) / (np.abs(np.diff(t, axis=0)).mean() + eps)
    cols = (np.abs(t[:, 0] - t[:, -1]).mean() + eps) / (np.abs(np.diff(t, axis=1)).mean() + eps)
    return float(max(rows, cols))


def seamless_tile(raster):
    """Seamless repeated tile from a rectified raster (HxWxC, values 0..1, any row order).

    Returns (tile, info). info: x0, y0 (tile origin in the raster), lx, ly (tile size), the
    matched lengths per axis, the cross-fade mode and the seam ratio before and after. The
    axis whose full-length wrap mismatches more (the one across stripes) is matched first; the
    other is matched inside the chosen band. An axis shorter than MIN_AXIS_PX keeps its full
    length without cross-fade; a raster with both axes that short is returned unchanged."""
    raster = np.asarray(raster, dtype=np.float64); h, w = raster.shape[:2]
    before = seam_ratio(raster)
    if max(h, w) < MIN_AXIS_PX:
        return raster.copy(), dict(applied=False, reason='tile smaller than %d px' % MIN_AXIS_PX, x0=0, y0=0, lx=w, ly=h,
                                   seam_ratio_before=before, seam_ratio_after=before)
    whole = lambda n: dict(start=0, length=n, band=0, available=n, shortened=False, skipped='shorter than %d px' % MIN_AXIS_PX)
    match = lambda r, axis: matched_length(r, axis) if r.shape[axis] >= MIN_AXIS_PX else whole(r.shape[axis])
    rows, cols = match(raster, 0), match(raster, 1)
    if rows.get('full_mismatch', -1) >= cols.get('full_mismatch', -1):
        y0, ly, by = rows['start'], rows['length'], rows['band']
        cols = match(raster[y0:y0 + ly + by], 1)
        x0, lx, bx = cols['start'], cols['length'], cols['band']
    else:
        x0, lx, bx = cols['start'], cols['length'], cols['band']
        rows = match(raster[:, x0:x0 + lx + bx], 0)
        y0, ly, by = rows['start'], rows['length'], rows['band']
    plain = raster[y0:y0 + ly, x0:x0 + lx]
    mode, tile = 'in-phase', crossfade(raster, y0, ly, by, x0, lx, bx)
    kept = contrast_kept(tile, plain, by, bx)
    if not CONTRAST_KEPT_MIN <= kept <= CONTRAST_ADDED_MAX:
        mode, tile = 'variance-preserving', crossfade(raster, y0, ly, by, x0, lx, bx, preserve_variance=True)
        kept = contrast_kept(tile, plain, by, bx)
        if not CONTRAST_KEPT_MIN <= kept <= CONTRAST_ADDED_MAX:
            mode, tile = 'none (cross-fade would ghost)', plain.copy()
    return tile, dict(applied=True, x0=int(x0), y0=int(y0), lx=int(lx), ly=int(ly), band=[int(bx), int(by)],
                      rows=rows, cols=cols, fade=mode, contrast_kept=kept, area_kept=float(lx * ly / (w * h)),
                      seam_ratio_before=before, seam_ratio_after=seam_ratio(tile))

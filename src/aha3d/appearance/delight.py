"""Remove photographed low-frequency shading from source texture pixels.

The photograph contains illumination. A source texture keeps its local pattern and
its mean color, while broad brightness variation is divided out so Cycles lighting
does not shade it a second time. Arrays are top-left, sRGB-encoded floats in [0, 1].
"""
import math

import numpy as np

LUMINANCE = np.asarray([.2126, .7152, .0722])
RATIO_LIMITS = (.25, 4.)
DELIGHT_MAX_DEVIATION = math.log(1.5)
DELIGHT_MIN_PIXELS = 400


def srgb_to_linear(values):
    values = np.clip(np.asarray(values, dtype=np.float64), 0, 1)
    return np.where(values <= .04045, values / 12.92, ((values + .055) / 1.055) ** 2.4)


def linear_to_srgb(values):
    values = np.clip(np.asarray(values, dtype=np.float64), 0, 1)
    return np.where(values <= .0031308, 12.92 * values, 1.055 * values ** (1 / 2.4) - .055)


def _box(values, radius, axis):
    """Zero-padded running sum of width 2*radius+1 along one axis."""
    pad = [(0, 0)] * values.ndim
    pad[axis] = (radius + 1, radius)
    total = np.cumsum(np.pad(values, pad), axis=axis)
    size = values.shape[axis]
    upper = np.take(total, np.arange(2 * radius + 1, 2 * radius + 1 + size), axis=axis)
    lower = np.take(total, np.arange(size), axis=axis)
    return upper - lower


def masked_blur(values, mask, radius):
    """Normalized three-pass box blur (approximately Gaussian, sigma ~ radius).

    Computed on the mask's bounding box grown by the three passes' reach: outside it the masked data
    and weights are exactly zero at every pass, so the running sums inside are the same numbers and
    the result outside is 0, as on the whole raster."""
    values = np.asarray(values, dtype=np.float64)
    weight = np.asarray(mask, dtype=np.float64)
    if values.ndim != 2 or values.shape != weight.shape or not np.isfinite(values).all():
        return _masked_blur(values, mask, radius)
    rows = np.flatnonzero((weight != 0).any(axis=1))
    columns = np.flatnonzero((weight != 0).any(axis=0))
    if not len(rows):
        return _masked_blur(values, mask, radius)
    reach = 3 * max(1, int(round(radius))) + 2
    y0, y1 = max(0, rows[0] - reach), min(values.shape[0], rows[-1] + 1 + reach)
    x0, x1 = max(0, columns[0] - reach), min(values.shape[1], columns[-1] + 1 + reach)
    result = np.zeros(values.shape, dtype=np.float64)
    result[y0:y1, x0:x1] = _masked_blur(values[y0:y1, x0:x1], weight[y0:y1, x0:x1], radius)
    return result


def _masked_blur(values, mask, radius):
    """masked_blur over the whole raster."""
    radius = max(1, int(round(radius)))
    weight = np.asarray(mask, dtype=np.float64)
    data = np.asarray(values, dtype=np.float64) * weight
    for _ in range(3):
        for axis in (0, 1):
            data = _box(data, radius, axis)
            weight = _box(weight, radius, axis)
    return np.where(weight > 1e-9, data / np.maximum(weight, 1e-9), 0.)


def delight(pixels, mask, radius):
    """Divide masked RGB by its blurred luminance and restore the masked mean luminance.

    Unmasked pixels and alpha are returned unchanged. Chroma of each pixel is kept,
    only the low-frequency luminance (illumination estimate) is normalized.
    """
    pixels = np.asarray(pixels, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4) or pixels.shape[:2] != mask.shape:
        raise ValueError('delight requires HxWx3/4 pixels and an HxW mask')
    if mask.sum() < 16:
        raise ValueError('delight requires at least 16 masked source pixels')
    linear = srgb_to_linear(pixels[..., :3])
    luminance = linear @ LUMINANCE
    shading = masked_blur(luminance, mask, radius)
    mean = float(luminance[mask].mean())
    ratio = np.clip(mean / np.maximum(shading, 1e-6), *RATIO_LIMITS)
    result = pixels.copy()
    result[..., :3] = np.where(mask[..., None], linear_to_srgb(linear * ratio[..., None]), pixels[..., :3])
    delit = srgb_to_linear(result[..., :3]) @ LUMINANCE
    report = dict(radius=max(1, int(round(radius))), masked_pixels=int(mask.sum()),
        mean_luminance_before=mean, mean_luminance_after=float(delit[mask].mean()),
        ratio_min=float(ratio[mask].min()), ratio_max=float(ratio[mask].max()),
        clipped_ratio_fraction=float(((ratio[mask] <= RATIO_LIMITS[0]) | (ratio[mask] >= RATIO_LIMITS[1])).mean()),
        method='linear luminance / normalized box-blur luminance; pixel chroma and masked mean kept')
    return result.astype(np.float32), report


def default_radius(mask, fraction=.1):
    """Blur scale tied to the masked region size: broad gradients, not pattern detail."""
    return max(2., fraction * float(np.sqrt(np.asarray(mask, dtype=bool).sum())))


def broad_luminance(srgb):
    """Linear luminance of an sRGB raster, as delight_gate compares it."""
    return srgb_to_linear(np.asarray(srgb, dtype=np.float64)) @ LUMINANCE


def delight_gate(source_srgb, render_srgb, mask, threshold=DELIGHT_MAX_DEVIATION, luminance=None):
    """Allow de-lighting only where current render shading resembles the photograph.

    Global brightness is excluded: de-lit and photographed textures keep the same
    mean. The decision uses the spatial pattern of broad luminance on the surface.
    luminance: optional (source, render) broad_luminance of the same rasters, when
    several surfaces of one photograph are judged.
    """
    mask = np.asarray(mask, dtype=bool)
    source_srgb = np.asarray(source_srgb, dtype=np.float64)
    render_srgb = np.asarray(render_srgb, dtype=np.float64)
    record = dict(threshold=threshold, masked_pixels=int(mask.sum()),
        criterion='90th percentile |log(photo/render) broad luminance| after removing the median ratio')
    if source_srgb.shape != render_srgb.shape:
        return dict(record, apply=False, reason='render and source rasters differ')
    if mask.sum() < DELIGHT_MIN_PIXELS:
        return dict(record, apply=False, reason='too few source surface pixels to judge lighting')
    radius = default_radius(mask)
    photo_luminance, render_luminance = luminance or (broad_luminance(source_srgb), broad_luminance(render_srgb))
    photo = masked_blur(photo_luminance, mask, radius)[mask]
    render = masked_blur(render_luminance, mask, radius)[mask]
    ratio = np.log(photo + 1e-4) - np.log(render + 1e-4)
    scale = float(np.median(ratio))
    deviation = float(np.percentile(np.abs(ratio - scale), 90))
    apply = deviation <= threshold
    return dict(record, apply=bool(apply), radius=radius, deviation=deviation, global_log_ratio=scale,
        reason='render broad shading agrees with photograph' if apply else
               'render broad shading differs from photograph; keep photographed pixels')

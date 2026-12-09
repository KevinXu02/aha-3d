"""Deterministic appearance fits against the source photograph.

Light transport is linear in emitter power: a render is the fixed contribution plus
each light group's contribution times its intensity scale. Group scales are fitted
by bounded least squares; the model chooses light structure, not raw watts. Albedo
gains follow from Cycles diffuse passes. Neither establishes physical measurements.
"""
import json
import math
import re
from pathlib import Path

import numpy as np

from aha3d.appearance.delight import LUMINANCE, default_radius, linear_to_srgb, masked_blur, srgb_to_linear

WEIGHT_BOUNDS = (1e-3, 1e3)
LIGHT_CCT_WEIGHT_BOUNDS = (.1, 10.)
LIGHT_TAU_BOUND = .45
LIGHT_GAMMA_BOUND = .15
LIGHT_TAU_RIDGE = 1e-3
LIGHT_GAMMA_RIDGE = 4e-3
GAIN_BOUNDS = (.01, 100.)  # absolute bounds for scalar and RGB gains
GAIN_SEARCH = (.005, 200.)  # an optimum at either end of this search is treated as unreliable
GAIN_TOLERANCE = .02
CHROMA_BOUNDS = (.85, 1.18)  # relative to the geometric mean
CHROMA_MIN_PIXELS = 256
CHROMA_MAX_PIXELS = 4096
CHROMA_RIDGE = 3e-3
MIN_COST_DROP = .02
EXTREME_GAIN_BOUNDS = (.25, 4.)
EXTREME_MIN_COST_DROP = .85
PROCEDURAL_GAIN_BOUNDS = (.5, 2.)
PROCEDURAL_DAMPED_BOUNDS = (.45, 2.4)
PROCEDURAL_MIN_PIXELS = 1000
SOURCE_CLIP = .98
DELIGHT_MAX_DEVIATION = math.log(1.5)
DELIGHT_MIN_PIXELS = 400
RESERVED_GROUPS = {'render', 'combined', 'neutral', 'window_only'}


def load_source(path, shape=None):
    """Return (srgb, linear, clipped) top-left arrays, area-averaged to shape (h, w)."""
    from PIL import Image
    with Image.open(path) as image:
        srgb = np.asarray(image.convert('RGB'), dtype=np.float64) / 255.
    clipped = (srgb >= SOURCE_CLIP).any(axis=2).astype(np.float64)
    linear = srgb_to_linear(srgb)
    if shape is None or tuple(shape) == srgb.shape[:2]:
        return srgb, linear, clipped > 0
    def resize(values):
        return np.asarray(Image.fromarray(values.astype(np.float32), mode='F').resize(
            (shape[1], shape[0]), Image.Resampling.BOX), dtype=np.float64)
    linear = np.stack([resize(linear[..., c]) for c in range(3)], axis=-1)
    srgb = np.stack([resize(srgb[..., c]) for c in range(3)], axis=-1)
    return srgb, linear, resize(clipped) > 0


def display(linear):
    """Standard view transform: clip scene-linear values, then sRGB encode."""
    return linear_to_srgb(np.clip(linear, 0, 1))


def _light_color_mult(tau, gamma):
    """Luminance-preserving RGB multiplier for Planckian warm-cool tilt TAU and green-magenta tint GAMMA."""
    mult = np.array([math.exp(float(tau)), math.exp(float(gamma)), math.exp(-float(tau))], dtype=np.float64)
    return mult / float(mult @ LUMINANCE)


def fit_light_weights(bases, fixed, source_srgb, valid, bounds=None, ridge=1e-4, max_pixels=60000, *,
                      fit_color=False, color_editable=None):
    """Per-group intensity (and optional color-temperature/tint) scales minimizing robust display-space error.

    Linear contributions are summed, then clipped and sRGB encoded exactly as the
    Standard view does, so neither dark nor bright pixels dominate by construction.
    With fit_color, color_editable can restrict individual groups to intensity only.
    """
    from scipy.optimize import least_squares
    if bounds is None:
        bounds = LIGHT_CCT_WEIGHT_BOUNDS if fit_color else WEIGHT_BOUNDS
    fixed = np.asarray(fixed, dtype=np.float64)
    source_srgb = np.asarray(source_srgb, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(source_srgb).all(axis=2) & np.isfinite(fixed).all(axis=2)
    for basis in bases:
        valid &= np.isfinite(basis).all(axis=2)
    if valid.sum() < 100:
        raise ValueError('Light fit requires at least 100 unclipped source pixels')
    index = np.flatnonzero(valid.ravel())
    index = index[np.linspace(0, len(index) - 1, min(len(index), max_pixels)).astype(int)]
    flat = lambda image: np.asarray(image, dtype=np.float64).reshape(-1, 3)[index]
    f, s = flat(fixed), flat(source_srgb)
    b = np.stack([flat(basis) for basis in bases], axis=-1)
    strength = np.abs(b).sum(axis=(0, 1))
    peak = np.abs(b).max(axis=(0, 1))
    active = (strength > 1e-3 * max(strength.max(initial=0), 1e-12)) | (peak > .25)
    weights = np.ones(len(bases))
    color_mults = np.ones((len(bases), 3), dtype=np.float64)
    taus = np.zeros(len(bases), dtype=np.float64)
    gammas = np.zeros(len(bases), dtype=np.float64)
    def error(w, mults=None):
        if mults is None:
            pred = f + b @ w
        else:
            pred = f + np.einsum('ncg,cg->nc', b, (w[:, None] * mults).T)
        residual = display(pred) - s
        return dict(srgb_rmse=float(np.sqrt(np.mean(residual ** 2))), srgb_mae=float(np.mean(np.abs(residual))))
    before = error(weights)
    if active.any():
        count = s.size
        n_act = int(active.sum())
        if not fit_color:
            def residual(theta):
                w = np.ones(len(bases)); w[active] = np.exp(theta)
                # Weak pull toward current power only matters when the photo cannot constrain a group.
                return np.concatenate([(display(f + b @ w) - s).ravel(), math.sqrt(ridge * count) * theta])
            solution = least_squares(residual, np.zeros(n_act), loss='soft_l1', f_scale=.1,
                                     bounds=(math.log(bounds[0]), math.log(bounds[1])))
            weights[active] = np.exp(solution.x)
        else:
            editable = np.ones(len(bases), dtype=bool) if color_editable is None else np.asarray(color_editable, dtype=bool)
            color_idx = np.flatnonzero(editable[active])
            n_color = len(color_idx)
            f_eff = f + sum(b[..., g] for g in range(len(bases)) if not active[g])
            b_act = b[..., active]
            n_px = len(index)
            lo = np.concatenate([np.full(n_act, math.log(bounds[0])), np.full(n_color, -LIGHT_TAU_BOUND),
                                 np.full(n_color, -LIGHT_GAMMA_BOUND)])
            hi = np.concatenate([np.full(n_act, math.log(bounds[1])), np.full(n_color, LIGHT_TAU_BOUND),
                                 np.full(n_color, LIGHT_GAMMA_BOUND)])
            def residual(theta):
                lw, tau, gam = np.split(theta, [n_act, n_act + n_color])
                gains = np.repeat(np.exp(lw)[:, None], 3, axis=1)
                for k, idx in enumerate(color_idx):
                    gains[idx] *= _light_color_mult(tau[k], gam[k])
                pred = f_eff + np.einsum('ncg,gc->nc', b_act, gains)
                return np.concatenate([
                    (display(pred) - s).ravel(),
                    math.sqrt(ridge * n_px) * lw,
                    math.sqrt(LIGHT_TAU_RIDGE * n_px) * tau,
                    math.sqrt(LIGHT_GAMMA_RIDGE * n_px) * gam,
                ])
            solution = least_squares(residual, np.zeros(n_act + 2 * n_color), loss='soft_l1', f_scale=.05,
                                     bounds=(lo, hi), max_nfev=150)
            lw, tau, gam = np.split(solution.x, [n_act, n_act + n_color])
            weights[active] = np.exp(lw)
            for k, g in enumerate(np.flatnonzero(active & editable)):
                taus[g], gammas[g] = float(tau[k]), float(gam[k])
                color_mults[g] = _light_color_mult(taus[g], gammas[g])
    after = error(weights, color_mults if fit_color else None)
    report = dict(method='robust bounded least squares of Standard-view sRGB on linear Cycles group contributions',
        bounds=list(bounds), ridge_log_scale=ridge, pixels=int(len(index)), valid_pixels=int(valid.sum()),
        active=[bool(x) for x in active], weights=[float(w) for w in weights], before=before, after=after)
    if fit_color:
        report['method'] += ' with per-group color-temperature and tint'
        report['color_mults'] = [[float(c) for c in row] for row in color_mults]
        report['color_params'] = [dict(tau=float(t), gamma=float(g)) for t, g in zip(taus, gammas)]
    return weights, report


def predicted_image(bases, fixed, weights, color_mults=None):
    if color_mults is None:
        return np.asarray(fixed, dtype=np.float64) + sum(w * np.asarray(b, dtype=np.float64) for w, b in zip(weights, bases))
    return np.asarray(fixed, dtype=np.float64) + sum(
        (float(w) * np.asarray(m, dtype=np.float64)) * np.asarray(b, dtype=np.float64)
        for w, m, b in zip(weights, color_mults, bases))


def save_preview(path, linear):
    """Standard-view sRGB preview of a linear prediction (diagnostic, not a candidate)."""
    from PIL import Image
    from aha3d.preview_size import preview_size
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    height, width = linear.shape[:2]
    preview = Image.fromarray((display(linear) * 255 + .5).astype(np.uint8))
    preview.thumbnail(preview_size(width, height), Image.Resampling.LANCZOS)
    preview.save(path)


def erode(mask):
    mask = np.asarray(mask, dtype=bool)
    result = mask.copy()
    result[1:] &= mask[:-1]; result[:-1] &= mask[1:]
    result[:, 1:] &= mask[:, :-1]; result[:, :-1] &= mask[:, 1:]
    return result


def eroded_labels(labels):
    """Pixels whose 4-neighbours inside the array all share their label: erode(labels == L) for every label L."""
    labels = np.asarray(labels)
    keep = np.ones(labels.shape, dtype=bool)
    keep[1:] &= labels[1:] == labels[:-1]; keep[:-1] &= labels[:-1] == labels[1:]
    keep[:, 1:] &= labels[:, 1:] == labels[:, :-1]; keep[:, :-1] &= labels[:, :-1] == labels[:, 1:]
    return keep


def reliable_albedo_pixels(labels, valid, diffuse):
    return eroded_labels(labels) & np.asarray(valid, dtype=bool) & ((diffuse @ LUMINANCE) > 1e-4)


def _huber(residual, scale=.05):
    a = np.abs(residual)
    return np.where(a <= scale, .5 * a * a, scale * (a - .5 * scale))


def _refine_color_gain(d, o, s, gain, cost_scalar, bounds=GAIN_BOUNDS):
    """Refine the scalar gain on sampled pixels and judge the result on all pixels."""
    if len(d) < CHROMA_MIN_PIXELS or cost_scalar <= 1e-12:
        return None
    from scipy.optimize import least_squares

    idx = np.linspace(0, len(d) - 1, min(len(d), CHROMA_MAX_PIXELS)).astype(int)
    ds, os_, ss = d[idx], o[idx], s[idx]
    chroma_bounds = (math.log(CHROMA_BOUNDS[0]), math.log(CHROMA_BOUNDS[1]))
    ridge = math.sqrt(CHROMA_RIDGE * ss.size)

    def residual(delta):
        cg = np.clip(gain * np.exp(delta), *bounds)
        return np.concatenate([(display(os_ + ds * cg) - ss).ravel(), ridge * (delta - delta.mean())])

    solution = least_squares(residual, np.zeros(3), loss='soft_l1', f_scale=.05, bounds=chroma_bounds)
    raw_cg = np.clip(gain * np.exp(solution.x), *bounds)
    log_cg = np.log(raw_cg)
    log_gm = log_cg.mean()
    gm = float(np.exp(log_gm))
    u = np.clip(log_cg - log_gm, *chroma_bounds)
    u -= u.mean()
    cg = np.clip(gm * np.exp(u), *bounds)
    cg_list = [float(np.clip(round(float(x), 4), *bounds)) for x in cg]
    # Rounding near the lower gain bound can widen the channel ratio.
    max_channel = min(cg_list) * (CHROMA_BOUNDS[1] / CHROMA_BOUNDS[0])
    if max(cg_list) > max_channel:
        rounded_limit = math.floor(max_channel * 10_000) / 10_000
        cg_list = [max(bounds[0], min(x, rounded_limit)) for x in cg_list]

    gm_r = float(np.exp(np.mean(np.log(cg_list))))
    if max(abs(x / gm_r - 1.) for x in cg_list) < GAIN_TOLERANCE:
        return None
    cost_rgb = float(_huber(display(o + d * np.asarray(cg_list, dtype=np.float64)) - s).mean())
    if cost_rgb >= cost_scalar:
        return None
    return cg_list, cost_rgb


def albedo_gains(passes, labels, source_srgb, valid, targets, min_pixels=64, bounds=GAIN_BOUNDS, search=None):
    """Per-target diffuse gain g minimizing robust display error of other + g * diffuse.

    The unbounded optimum is reported as raw_gain; the applied gain is the optimum
    inside the joint bounds. Eligible targets also receive an RGB refinement of the scalar fit.
    Indirect coupling between surfaces is not modelled.
    search(items, wide, narrow, bounds) fits all targets' (diffuse, other, source) pixels at once (default
    gain_search_cpu; aha3d.workflow.gain_search.GpuSearch runs the same search on a GPU).
    """
    diffuse = passes['diffuse_color'] * (passes['diffuse_direct'] + passes['diffuse_indirect'])
    other = passes['combined'] - diffuse
    source_srgb = np.asarray(source_srgb, dtype=np.float64)
    wide = np.exp(np.linspace(math.log(GAIN_SEARCH[0]), math.log(GAIN_SEARCH[1]), 241))
    narrow = np.exp(np.linspace(math.log(bounds[0]), math.log(bounds[1]), 241))
    # erode(labels == label) & valid & lit for every label at once: the pixels of each label, in image order.
    labels = np.asarray(labels)
    usable = np.flatnonzero(reliable_albedo_pixels(labels, valid, diffuse))
    usable = usable[np.argsort(labels.ravel()[usable], kind='stable')]
    by_label = labels.ravel()[usable]
    flat = lambda a: a.reshape(-1, a.shape[-1])
    diffuse_px, other_px, source_px = flat(diffuse), flat(other), flat(source_srgb)
    records, items = [], []
    for target in targets:
        lo, hi = np.searchsorted(by_label, target['label'], 'left'), np.searchsorted(by_label, target['label'], 'right')
        pixels = usable[lo:hi]
        count = int(hi - lo)
        record = dict(root=target['root'], source_material=target['material'], pixels=count)
        if count < min_pixels:
            record.update(status='insufficient visible diffuse pixels')
        else:
            items.append((record, (diffuse_px[pixels], other_px[pixels], source_px[pixels]),
                          target.get('allow_color_gain', True)))
        records.append((target['label'], record))
    fields = (search or gain_search_cpu)([item for _, item, _ in items], wide, narrow, bounds) if items else []
    for (record, (d, o, s), target_allows_color), values in zip(items, fields):
        record.update(values)
        if target_allows_color and record.get('status') == 'fitted':
            refined = _refine_color_gain(d, o, s, record['gain'], record['cost_at_gain'], bounds=bounds)
            if refined is not None:
                color_gain, cost_rgb = refined
                record.update(color_gain=color_gain, cost_at_scalar=record['cost_at_gain'], cost_at_gain=cost_rgb)
    return {label: record for label, record in records}


def gain_search_cpu(items, wide, narrow, bounds):
    """The fit fields of each (diffuse, other, source) target: grids, then refinement between grid points."""
    return [_gain_fit(_gain_cost(d, o, s), wide, narrow, bounds, wide_costs, narrow_costs)
            for (d, o, s), (wide_costs, narrow_costs) in zip(items, grid_costs(items, wide, narrow))]


def _gain_cost(d, o, s):
    return lambda g: float(_huber(display(o + g * d) - s).mean())


def grid_costs(items, wide, narrow):
    """Mean cost of each (d, o, s) target at every gain of WIDE, and of NARROW unless the wide optimum is at an end."""
    results = []
    for d, o, s in items:
        cost = _gain_cost(d, o, s)
        wide_costs = [cost(g) for g in wide]
        best = int(np.argmin(wide_costs))
        results.append((wide_costs, None if best in (0, len(wide) - 1) else [cost(g) for g in narrow]))
    return results


def _gain_fit(cost, wide, narrow, bounds, wide_costs, narrow_costs):
    """One target's fit from its grid costs: status, raw (wide search) and bounded gain refined between grid points."""
    best = int(np.argmin(wide_costs))
    raw = float(wide[best])
    if best in (0, len(wide) - 1):
        # No plausible gain explains it: misaligned geometry, reflection or wrong material.
        return dict(status='unreliable: optimum outside %g..%g' % GAIN_SEARCH, raw_gain=raw)
    from scipy.optimize import minimize_scalar
    if narrow_costs is None:
        narrow_costs = [cost(g) for g in narrow]
    k = int(np.argmin(narrow_costs))
    at_grid = float(narrow_costs[k])
    # refine between the grid neighbours of the best bounded gain
    lo, hi = narrow[max(k - 1, 0)], narrow[min(k + 1, len(narrow) - 1)]
    refined = minimize_scalar(cost, bounds=(lo, hi), method='bounded', options=dict(xatol=1e-7))
    gain = float(refined.x) if refined.fun <= at_grid else float(narrow[k])
    return dict(status='fitted', raw_gain=raw, gain=gain, clamped=not bounds[0] <= raw <= bounds[1],
                cost_at_1=cost(1.), cost_at_gain=min(cost(gain), at_grid))


def polygon_mask(spec, shape):
    """Annotated planar source surface minus occluders on top-left pixel centers."""
    from aha3d.appearance.texture_completion import observed_source
    h, w = shape
    x, y = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5)
    return observed_source(np.stack([x, y], axis=-1), spec, (w, h))


def bounds_mask(bounds, shape):
    """Normalized bottom-left crop bounds as a top-left pixel mask."""
    from aha3d.appearance.source_texture import crop_pixel_bounds
    h, w = shape
    x0, y0, x1, y1 = crop_pixel_bounds((w, h), bounds)
    mask = np.zeros(shape, dtype=bool)
    mask[h - y1:h - y0, x0:x1] = True
    return mask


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


def group_id(key, used):
    name = 'fit_' + (re.sub(r'[^A-Za-z0-9_.-]+', '_', key).strip('._') or 'group')[:56]
    candidate, index = name, 2
    while candidate in used or candidate in RESERVED_GROUPS:
        candidate = f'{name}_{index}'; index += 1
    used.add(candidate)
    return candidate


def _scale_light_color(old_rgb, mult):
    """Scale linear RGB by MULT, folding any >1 overflow into an energy multiplier so color stays in [0, 1]."""
    raw = [max(float(c) * float(m), 0.) for c, m in zip(old_rgb[:3], mult[:3])]
    peak = max(raw)
    if peak > 1.:
        return [min(1., max(0., round(c / peak, 6))) for c in raw], peak
    return [min(1., max(0., round(c, 6))) for c in raw], 1.


def lighting_recipe_groups(manifest, weights, color_mults=None):
    """Bind every scene light; scale fitted members' power (and optional color), keep geometry/direction."""
    used, groups = set(), []
    mults = color_mults if color_mults is not None else [None] * len(weights)
    for element, weight, mult in zip(manifest['elements'], weights, mults):
        if not element['members']:
            continue
        kind = 'environment' if element['kind'] == 'world' else 'window' if 'window' in element['key'].lower() else 'fixture'
        color_note = f' and color x{[round(float(x), 3) for x in mult]}' if mult is not None else ''
        group = dict(id=group_id(element['key'], used), kind=kind,
            reason=f"Deterministic intensity fit x{weight:.4g}{color_note} of saved '{element['key']}' contribution against the source photograph")
        for member in element['members']:
            value = float(member['value'] * (weight if element['active'] else 1.))
            new_color = None
            if mult is not None and element['active'] and 'color' in member:
                new_color, extra = _scale_light_color(member['color'], mult)
                value *= extra
            if member['type'] == 'light':
                item = dict(object=member['object'], energy=value)
                if new_color is not None:
                    item['color'] = new_color
                group.setdefault('lights', []).append(item)
            elif member['type'] == 'world':
                item = dict(node=member['node'], strength=value)
                if new_color is not None:
                    item['color'] = new_color
                group['world'] = item
            else:
                item = dict(material=member['material'], node=member['node'], socket=member['socket'], strength=value)
                if new_color is not None:
                    item['color'] = new_color
                group.setdefault('emissions', []).append(item)
        groups.append(group)
    return groups


def family_key(name):
    """Material family without Blender duplicate suffixes or per-instance numbering."""
    return re.sub(r'(\.\d{3})+$', '', re.sub(r'\s+\d+$', '', re.sub(r'(\.\d{3})+$', '', name))) or name


def bounded_procedural_gain(record, kind):
    """Return the response fit and record how the original scalar request was handled."""
    requested = record.get('gain', record.get('raw_gain'))
    record.update(requested_gain=requested, applied_gain=1.)
    low, high = PROCEDURAL_GAIN_BOUNDS
    minimum, maximum = EXTREME_GAIN_BOUNDS
    if record['pixels'] < PROCEDURAL_MIN_PIXELS:
        reason = 'insufficient reliable pixels'
    elif record['status'] != 'fitted' or not minimum <= requested <= maximum:
        reason = 'unreliable or extreme procedural gain'
    elif low <= requested <= high:
        return record
    elif kind == 'sheer':
        reason = 'large gain on transmitting cloth'
    else:
        # Anchor the damping at the old bounds so crossing them never resets or reverses the correction.
        edge = low if requested < low else high
        applied = float(np.clip(edge * (requested / edge) ** .75, *PROCEDURAL_DAMPED_BOUNDS))
        record['gain_reason'] = 'damped and bounded procedural gain'
        adjusted = dict(record, gain=applied)
        if 'color_gain' in record:
            adjusted['color_gain'] = [float(np.clip(x * applied / requested, *PROCEDURAL_DAMPED_BOUNDS))
                                      for x in record['color_gain']]
        return adjusted
    record['gain_reason'] = reason
    return dict(record, status='discarded')


def joint_responses(gains, targets, tolerance=GAIN_TOLERANCE, min_cost_drop=None, filter_extreme=True):
    """One response per member slot material; members of a family share the family gain."""
    responses = []
    low, high = EXTREME_GAIN_BOUNDS
    for target in sorted(targets, key=lambda t: (t['root'], t['material'])):
        record = gains[target['label']]
        color_gain = record.get('color_gain')
        cost_drop = min_cost_drop
        if cost_drop is None:
            cost_drop = 0. if color_gain is not None else MIN_COST_DROP
        if (record.get('status') != 'fitted'
                or record['cost_at_gain'] >= (1. - cost_drop) * record['cost_at_1']):
            continue
        gain = record['gain']
        effective = color_gain if color_gain is not None else [gain]
        if max(abs(x - 1.) for x in effective) < tolerance:
            continue
        if (filter_extreme
                and any(x < low or x > high for x in (record['raw_gain'], *effective))
                and record['cost_at_gain'] > (1. - EXTREME_MIN_COST_DROP) * record['cost_at_1']):
            continue
        response = dict(root=target['root'], source_material=target['material'],
            material_family=target['family'], brightness_gain=round(gain, 4),
            roughness_delta=0, metallic_delta=0,
            reason=f"Deterministic albedo gain {gain:.3f} (unbounded display-error optimum {record['raw_gain']:.3f}) over {record['pixels']} visible pixels")
        if color_gain is not None:
            response['color_gain'] = [round(float(x), 4) for x in color_gain]
            response['reason'] += f" with color_gain {response['color_gain']}"
        responses.append(response)
    return responses

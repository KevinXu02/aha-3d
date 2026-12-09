"""Multi-keyframe light and albedo fits over the unchanged single-image solvers.

Keyframe arrays are stacked along the image height, so fit_light_weights and
albedo_gains see one tall image and return one weight per light group (or one gain per
material family) shared by every keyframe. The source cameras auto-expose, so each
keyframe also gets a linear exposure factor e_k (geometric mean fixed at 1), estimated
by alternating with the light fit. e_k is reported and never applied to the scene.
"""

import numpy as np

from aha3d.workflow import appearance_fit as fit

LUMINANCE = np.array([.2126, .7152, .0722])


def _ratio(source_linear, predicted, valid):
    s, p = source_linear @ LUMINANCE, predicted @ LUMINANCE
    mask = valid & (p > .02) & (s > .02) & (s < .95)
    if mask.sum() < 200:
        return None
    return float(np.exp(np.median(np.log(s[mask] / p[mask]))))


def stacked_light_fit(views, iterations=3, *, fit_color=False, color_editable=None):
    """views: [dict(bases, fixed, source_srgb, source_linear, valid)] at one raster.

    Returns (weights, report) with per-keyframe exposure factors.
    """
    shapes = {v['fixed'].shape for v in views}
    if len(shapes) != 1 or len({len(v['bases']) for v in views}) != 1:
        raise ValueError('Keyframe light bases must share raster and light groups')
    exposure = np.ones(len(views))
    history = []
    for _ in range(iterations):
        bases = [np.concatenate([e * v['bases'][g] for e, v in zip(exposure, views)]) for g in range(len(views[0]['bases']))]
        fixed = np.concatenate([e * v['fixed'] for e, v in zip(exposure, views)])
        source = np.concatenate([v['source_srgb'] for v in views])
        valid = np.concatenate([v['valid'] for v in views])
        weights, report = fit.fit_light_weights(bases, fixed, source, valid, fit_color=fit_color,
                                               color_editable=color_editable)
        color_mults = report.get('color_mults')
        ratios = []
        for v in views:
            predicted = fit.predicted_image(v['bases'], v['fixed'], weights, color_mults=color_mults)
            ratios.append(_ratio(v['source_linear'], predicted, v['valid']))
        known = [r for r in ratios if r]
        if not known:
            break
        update = np.array([r if r else float(np.exp(np.mean(np.log(known)))) for r in ratios])
        update /= float(np.exp(np.mean(np.log(update))))
        entry = dict(weights=[float(w) for w in weights], exposure=[float(e) for e in update], after=report['after'])
        if color_mults is not None:
            entry['color_mults'] = color_mults
        history.append(entry)
        change = float(np.max(np.abs(np.log(update / exposure))))
        exposure = update
        if change < .02:
            break
    report.update(method='stacked keyframes: ' + report['method'] + '; per-keyframe exposure nuisance (geometric mean 1)',
                  keyframes=len(views), exposure=[float(e) for e in exposure],
                  exposure_spread=float(exposure.max() / exposure.min()), exposure_warning=bool(exposure.max() / exposure.min() > 1.5),
                  iterations=history)
    return weights, report


def stacked_albedo(views, targets, search=None):
    """views: [dict(passes, labels, source_srgb, valid, exposure)]; one gain per label over all keyframes.
    search: how albedo_gains fits the gains (default on the CPU; see aha3d.workflow.gain_search)."""
    # Exposure scales the whole linear render: the light passes and the combined image, not albedo.
    lit = ('diffuse_direct', 'diffuse_indirect', 'combined')
    passes = {k: np.concatenate([(v.get('exposure', 1.) if k in lit else 1.) * v['passes'][k] for v in views])
              for k in ('diffuse_color', *lit)}
    labels = np.concatenate([v['labels'] for v in views])
    source = np.concatenate([v['source_srgb'] for v in views])
    valid = np.concatenate([v['valid'] for v in views])
    return fit.albedo_gains(passes, labels, source, valid, targets, search=search)



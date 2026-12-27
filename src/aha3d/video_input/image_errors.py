"""Source-view RGB diagnostics; no model calls, candidate selection or GT fitting."""
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from aha3d.engine.budget import BudgetStop
from aha3d.io import file_snapshot, signature, write
from aha3d.video_input import adaptive_tools as atomic
from aha3d.video_input import pose_icp

POLICY = 'source_rgb_workbench_errors_v1'
METRICS = ('mse', 'rmse', 'mae', 'psnr_db')


def reference(function, *args, **kwargs):
    """A failed advisory render must not hide otherwise valid X-ray/ICP evidence."""
    try:
        return function(*args, **kwargs)
    except BudgetStop:raise
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        return dict(status='unavailable', policy=POLICY, reason=str(error),
                    interpretation='Source-image error computation failed; no score or acceptance is inferred. Inspect the diagnostic log and retain the original geometry evidence.')


def _validate_pixels(source, rendered):
    if source.shape != rendered.shape or source.ndim != 3 or source.shape[2] != 3 or not source.size:
        raise ValueError('RGB diagnostics require matching nonempty HxWx3 rasters')
    if source.dtype != np.uint8 or rendered.dtype != np.uint8:
        raise ValueError('RGB diagnostics require decoded uint8 display RGB')


def metrics(source, rendered, mask=None):
    source, rendered = np.asarray(source), np.asarray(rendered)
    _validate_pixels(source, rendered)
    difference = (rendered.astype(np.float64) - source.astype(np.float64)) / 255.0
    pixels = source.shape[0] * source.shape[1]
    if mask is not None:
        pixels = int(mask.sum())
        if not pixels:
            return dict(mse=None, rmse=None, mae=None, psnr_db=None,
                        psnr_status='no_valid_pixels', pixels=0)
        difference = difference[mask]
    mse = float(np.mean(difference ** 2))
    return dict(mse=mse, rmse=math.sqrt(mse), mae=float(np.mean(np.abs(difference))),
                psnr_db=-10.0 * math.log10(mse) if mse else None,
                psnr_status='finite' if mse else 'positive_infinity_exact_match',
                pixels=pixels)


def pooled(rows):
    valid = [row for row in rows if row['pixels']]
    count = sum(row['pixels'] for row in valid)
    if not count:
        raise ValueError('Cannot summarize empty RGB diagnostics')
    mse = sum(row['mse'] * row['pixels'] for row in valid) / count
    return dict(mse=mse, rmse=math.sqrt(mse),
                mae=sum(row['mae'] * row['pixels'] for row in valid) / count,
                psnr_db=-10.0 * math.log10(mse) if mse else None,
                psnr_status='finite' if mse else 'positive_infinity_exact_match', pixels=count)


def _decoded_rgb(path, size, cache):
    key = None
    images = None
    if cache is not None:
        stat = Path(path).stat()
        # Per-unit hard links share bytes; link creation changes ctime/nlink,
        # but does not change this immutable image's decoded pixel identity.
        key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, tuple(size))
        images = cache.setdefault('decoded_rgb', {})
        if key in images:
            return images[key], key
    with Image.open(path) as image:
        pixels = np.asarray(image.convert('RGB'))
    pixels.setflags(write=False)
    if images is not None:
        images[key] = pixels
    return pixels, key


def measure(data, rendered, roi_boxes=(), *, cache=None, candidate_id=None):
    """Compare untouched source RGB to plain renders, never X-ray overlays."""
    if rendered['renderer'].get('policy') != atomic.RENDER_POLICY or rendered['renderer'].get('mode') != 'material':
        raise ValueError('Image-error rendering must use the fixed material-color Workbench policy')
    rois = {}
    for row in roi_boxes:
        slot, box = row['slot'], row['bbox_xyxy']
        if slot in rois:
            raise ValueError('Image-error ROI slots must be unique')
        atomic.validate_roi(box, data.size)
        rois[slot] = box
    frames, seen = [], set()
    full_cache = cache.setdefault('rgb_full_metrics', {}) if cache is not None else None
    renderer_key = signature(rendered['renderer']) if full_cache is not None else None
    for view in rendered['images']:
        slot = view['slot']
        if slot in seen:
            raise ValueError('Duplicate rendered source slot')
        seen.add(slot)
        if (not np.allclose(view['K'], data.K(slot), rtol=0, atol=1e-5)
                or not np.allclose(view['c2w'], data.pose(slot), rtol=0, atol=1e-5)):
            raise ValueError('Image-error camera differs from the source camera')
        source_path, render_path = data.frames[slot]['path'], view['path']
        source, source_key = _decoded_rgb(source_path, data.size, cache)
        candidate, render_key = _decoded_rgb(render_path, data.size, cache)
        if source.shape[:2][::-1] != tuple(data.size) or candidate.shape != source.shape:
            raise ValueError('Image-error images must share the calibrated diagnostic raster')
        _validate_pixels(source, candidate)
        key = (candidate_id, source_key, render_key, tuple(data.size), renderer_key)
        scalars = full_cache.get(key) if full_cache is not None else None
        if scalars is None:
            scalars = (metrics(source, candidate), float(candidate.mean() / 255.0),
                       float(np.mean(np.all(candidate == 0, axis=2))))
            if full_cache is not None:
                full_cache[key] = scalars
        row = dict(slot=slot, native_source=data.frames[slot].get('native_path', source_path), source_frame=data.frames[slot]['source_frame'],
                   source=source_path, render=render_path, full=dict(scalars[0]),
                   rendered_mean_rgb01=scalars[1], rendered_black_pixel_fraction=scalars[2])
        if slot in rois:
            x0, y0, x1, y1 = rois[slot]
            row['roi'] = dict(bbox_xyxy=rois[slot], **metrics(source[y0:y1, x0:x1], candidate[y0:y1, x0:x1]))
        frames.append(row)
    if set(rois) - seen:
        raise ValueError('Image-error ROI has no matching rendered source slot')
    return dict(status='available', policy=POLICY, renderer=rendered['renderer'],
                domain='Decoded display RGB normalized to [0,1]; calibrated diagnostic raster and unchanged inferred source cameras; no warp/exposure fit',
                interpretation='Workbench base-color reference errors. Lower MSE can guide visual pose review.',
                aggregation='Pixel-weighted MSE/MAE; pooled PSNR = -10 log10(pooled MSE), not mean per-frame PSNR',
                frames=frames, aggregate=pooled([row['full'] for row in frames]))


def render(config, data, record, slots, out, roi_boxes=()):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    from .diagnostic_batch import rgb_views
    from .fixed_inputs import diagnostic_inputs, scale_box
    native_size = data.size
    data = diagnostic_inputs(data, config.get('_diagnostic_frames') or out / 'frames')
    if data.size != native_size:
        from .refinement_diagnostics import pixel_box
        for row in roi_boxes:
            atomic.validate_roi(row['bbox_xyxy'], native_size)
        roi_boxes = [dict(row, bbox_xyxy=pixel_box(scale_box(row['bbox_xyxy'], data.scale))) for row in roi_boxes]
    result = rgb_views(config, data, record, slots, out / 'render')
    if result is None:
        result = atomic.render_views(config, data, record, slots, out / 'render',
                                     style='clay', samples=8, percent=100, diagnostic='material')
    report = measure(data, result, roi_boxes, cache=config.get('_diagnostic_cache'),
                     candidate_id=record['candidate_id'])
    write(out / 'errors.json', report)
    return report


def difference(before, after):
    if before['policy'] != after['policy'] or before['renderer'] != after['renderer']:
        raise ValueError('Before/after image errors use different render policies')
    def cohort(report):
        return [(r['slot'], r['native_source'], r['full']['pixels'], r.get('roi', {}).get('bbox_xyxy')) for r in report['frames']]
    if cohort(before) != cohort(after):
        raise ValueError('Before/after image errors require identical source views and ROIs')
    def delta(a, b):
        return {key: b[key] - a[key] if a[key] is not None and b[key] is not None else None for key in METRICS}
    return dict(aggregate=delta(before['aggregate'], after['aggregate']),
                frames=[dict(slot=a['slot'], full=delta(a['full'], b['full']),
                             **({'roi': delta(a['roi'], b['roi'])} if 'roi' in a else {}))
                        for a, b in zip(before['frames'], after['frames'])])


def proposals(config, data, record, slots, fits, out):
    """Independently preview each selectable proposal without registering a candidate."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    scene = record['scene']['path']
    original = file_snapshot(scene)
    config = dict(config, _diagnostic_frames=config.get('_diagnostic_frames') or out / 'frames')
    before = render(config, data, record, slots, out / 'before')
    rows = []
    for proposal in fits:
        identity = proposal['proposal_id']
        row = dict(proposal_id=identity, root_id=proposal['id'], formal_candidate_changed=False)
        if not proposal.get('selectable'):
            rows.append(dict(row, status='not_previewed', reason='Proposal is not selectable'))
            continue
        preview = pose_icp.apply_saved(config, scene, [proposal], out / ('proposal_' + identity) / 'applied')
        row.update(application_results=preview['results'])
        if not any(r['status'] == 'applied' for r in preview['results']):
            rows.append(dict(row, status='not_previewed', reason='Pose was not applied in the preview copy'))
            continue
        bound = dict(record, candidate_id=str(record['candidate_id']) + ':proposal:' + identity,
                     scene=dict(path=preview['scene']))
        after = render(config, data, bound, slots, out / ('proposal_' + identity) / 'after')
        rows.append(dict(row, status='available', after=after,
                         delta_after_minus_before=difference(before, after)))
    if file_snapshot(scene) != original:
        raise ValueError('Source candidate changed during proposal diagnostics')
    report = dict(policy=POLICY, status='available', before=before, proposals=rows,
                  proposal_applied=False,
                  interpretation='Each proposal is previewed independently on a saved copy. This does not score their combination or select/apply a formal candidate.')
    write(out / 'errors.json', report)
    return report

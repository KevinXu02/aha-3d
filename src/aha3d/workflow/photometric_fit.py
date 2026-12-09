"""Post-render source-image calibration, separate from scene and candidate selection."""
import argparse
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import least_squares

from aha3d.appearance.delight import linear_to_srgb, srgb_to_linear
from aha3d.io import digest, read, signature, write

METHOD = 'linear_rgb_ev_geometric_mean_wb_shared_power_v1'
BOUNDS = ([-3., -.35, -.35, .6], [3., .35, .35, 1.6])
IDENTITY = np.array([0., 0., 0., 1.])


def transform(rgb, parameters):
    """Display sRGB -> linear RGB -> EV/WB -> shared power curve -> sRGB.

    WB log gains sum to zero, separating their global scale from exposure.
    The tone curve pivots at linear 18% grey. This is display-image calibration,
    not recovery of the original camera response or scene radiance.
    """
    ev, red, blue, tone = parameters
    gains = np.exp([red, -red - blue, blue])
    linear = np.maximum(srgb_to_linear(np.asarray(rgb, dtype=np.float64)), 0)
    linear = linear * (2. ** ev) * gains
    mapped = .18 * np.power(linear / .18, tone)
    return np.clip(linear_to_srgb(mapped), 0, 1)


def fit_parameters(before, source, max_pixels=20000):
    if before.shape != source.shape or before.ndim != 3 or before.shape[2] != 3:
        raise ValueError('Source and render must have identical H x W x RGB shape')
    if not np.isfinite(before).all() or not np.isfinite(source).all():
        raise ValueError('Nonfinite image values')
    if max_pixels < 100:
        raise ValueError('Fit needs at least 100 sampled pixels')
    # Saturated source pixels do not constrain the camera response reliably.
    valid = ((source > .01) & (source < .99)).all(axis=2)
    indices = np.flatnonzero(valid.ravel())
    if len(indices) < 100:
        raise ValueError('Fit requires at least 100 unclipped source pixels')
    indices = indices[np.linspace(0, len(indices) - 1, min(max_pixels, len(indices))).astype(int)]
    b, s = before.reshape(-1, 3)[indices], source.reshape(-1, 3)[indices]
    solution = least_squares(lambda p: (transform(b, p) - s).ravel(), IDENTITY,
                             bounds=BOUNDS, loss='soft_l1', f_scale=.05, max_nfev=150)
    if not solution.success:
        raise ValueError('Photometric fit did not converge: ' + solution.message)
    ev, red, blue, tone = solution.x
    return solution.x, dict(exposure_ev=float(ev), white_balance_rgb=np.exp([red, -red-blue, blue]).tolist(),
        tone_power=float(tone), tone_pivot_linear=.18, parameters=solution.x.tolist(), bounds=BOUNDS,
        sampled_pixels=len(indices), valid_pixels=int(valid.sum()), objective='robust sRGB residual; no CLIP optimization',
        evaluations=solution.nfev, converged=True)


def binding(path):
    return dict(path=str(Path(path).resolve()), sha256=digest(path))


def pixel_metrics(image, source):
    error = image - source
    mse = float(np.mean(error ** 2))
    return dict(srgb_mse=mse, srgb_rmse=float(np.sqrt(mse)), srgb_mae=float(np.mean(np.abs(error))),
                psnr_db=float(-10 * np.log10(mse)) if mse > 0 else None)


def metric_comparison(scores):
    """Harmony defines N-CLIP as 1 - CLIP cosine similarity (lower is better)."""
    values = {}
    for name in ('before', 'after'):
        row = scores['values'][name]['__full__']
        if not row['available'] or row['clip_cosine'] is None:
            raise ValueError('Full-image CLIP scores are required')
        values[name] = dict(n_clip=1. - row['clip_cosine'], lpips=row['lpips'])
    delta = {k: values['after'][k] - values['before'][k] if values['after'][k] is not None
             and values['before'][k] is not None else None for k in ('n_clip', 'lpips')}
    change = delta['n_clip']
    return dict(**values, delta_after_minus_before=delta, primary_metric='n_clip',
                directions={'n_clip': 'lower is better', 'lpips': 'lower is better'},
                n_clip_outcome='improved' if change < -1e-8 else 'regressed' if change > 1e-8 else 'unchanged')


def score_pair(root, config, out, images):
    """Use the same built-in scorer, preprocessing, caches and GPU lock as refinement."""
    from aha3d.workflow.appearance_metrics import POLICY, image_binding, validate_packet
    from aha3d.core import process as shared
    from aha3d.runtime import gpu_choices, gpu_env, gpu_slot
    runtime = config['appearance_metrics']
    with Image.open(images['source']['path']) as im:
        w, h = im.size
    packet = dict(source=image_binding(images['source']['path']),
                  candidates={k: image_binding(images[k]['path']) for k in ('before', 'after')},
                  regions={'__full__': [0, 0, w, h]}, incumbent='before', preprocessing={'policy': POLICY})
    validate_packet(packet)
    packet_path, runtime_path, result_path = out/'metric_packet.json', out/'metric_runtime.json', out/'scores.json'
    for path, value in ((packet_path, packet), (runtime_path, runtime)):
        if path.exists() and read(path) != value:
            raise ValueError('Photometric score inputs changed; use a new output')
        write(path, value)
    if not result_path.exists():
        env = {'PYTHONPATH': str(Path(root)/'src')}
        env.update({k: runtime[k] for k in ('HF_HOME', 'TORCH_HOME') if runtime.get(k)})
        command = [runtime['python'], '-m', 'aha3d.workflow.appearance_metrics', '--packet', str(packet_path),
                   '--runtime', str(runtime_path), '--out', str(result_path)]
        with gpu_slot(config.get('gpu_lock'), gpu_choices(config['runtime'])) as gpu:
            shared.execute_process(command, out/'metrics.log', cwd=root, timeout=3600, env=env | gpu_env(gpu))
    result = read(result_path)
    if result['packet'] != packet or result['packet_sha256'] != signature(packet):
        raise ValueError('Photometric score packet mismatch')
    return dict(**metric_comparison(result), evidence=binding(result_path))


def comparison(source, render, out, *, root=None, config=None):
    """Save an immutable source/before/after comparison; never replace input files."""
    source, render, out = Path(source).resolve(), Path(render).resolve(), Path(out).resolve()
    if out in source.parents or out in render.parents:
        raise ValueError('Comparison output must be separate from its input images')
    identity = dict(method=METHOD, code_sha256=digest(__file__), source=binding(source), render=binding(render),
                    metric_runtime=(config or {}).get('appearance_metrics'))
    out.mkdir(parents=True, exist_ok=True)
    identity_path = out/'inputs.json'
    if not identity_path.exists() and any(out.iterdir()):
        raise ValueError('Comparison output is not empty; choose a new output directory')
    if identity_path.exists() and read(identity_path) != identity:
        raise ValueError('Photometric inputs changed; choose a new output directory')
    if (out/'comparison.json').exists():
        result = read(out/'comparison.json')
        if result['identity'] != identity:
            raise ValueError('Photometric result identity changed')
        records = [*result['images'].values(), result['html']]
        if result['perceptual_metrics'].get('evidence'):
            records.append(result['perceptual_metrics']['evidence'])
        for record in records:
            if binding(record['path']) != record:
                raise ValueError('Photometric comparison artifact changed: ' + record['path'])
        return summary(out, result)
    write(identity_path, identity)
    with Image.open(source) as im:
        source_image = im.convert('RGB')
    with Image.open(render) as im:
        before_image = im.convert('RGB')
    if source_image.size != before_image.size:
        raise ValueError('Source and render raster mismatch; no resizing or alignment is applied')
    s, b = np.asarray(source_image)/255., np.asarray(before_image)/255.
    parameters, fit = fit_parameters(b, s)
    after_image = Image.fromarray(np.rint(transform(b, parameters) * 255).astype(np.uint8))
    images = {}
    for name, im in (('source', source_image), ('before', before_image), ('after', after_image)):
        path = out/(name+'.png')
        im.save(path)
        images[name] = binding(path)
    # Score the actual quantized output, including every pixel and clipped regions.
    pixel = dict(before=pixel_metrics(b, s), after=pixel_metrics(np.asarray(after_image)/255., s))
    pixel['delta_after_minus_before'] = {k: pixel['after'][k]-pixel['before'][k]
        if pixel['after'][k] is not None and pixel['before'][k] is not None else None for k in pixel['before']}
    has_metrics = bool(config and (config.get('appearance_metrics') or (config.get('runtime') or {}).get('python')))
    metrics = score_pair(root, config, out, images) if has_metrics else dict(
        status='unavailable', reason='No configured appearance_metrics runtime; N-CLIP and LPIPS were not measured')
    result = dict(schema_version=1, identity=identity, fit=fit, images=images, pixel_metrics=pixel, perceptual_metrics=metrics,
                  status='diagnostic source-fitted comparison; not an accepted scene or held-out evaluation',
                  selection='original scene/render retained; corrected image is a separate postprocess artifact')
    page = '<!doctype html><meta charset="utf-8"><title>Source photometric fit</title>'
    page += '<meta name="viewport" content="width=device-width, initial-scale=1">'
    page += '<style>body{font:16px system-ui;margin:24px}section{display:flex;gap:12px}figure{margin:0;flex:1}img{width:100%}pre{white-space:pre-wrap}td,th{padding:8px 20px;text-align:right;border-bottom:1px solid #ddd}@media(max-width:700px){section{display:block}}</style>'
    page += '<h1>Exposure / tone / white balance fit</h1><p>N-CLIP: lower is better; delta = after − before. Negative means improvement.</p><section>'
    for name in images:
        page += f'<figure><figcaption>{name.title()}</figcaption><img src="{name}.png"></figure>'
    page += '</section><h2>N-CLIP and LPIPS</h2>'
    if 'n_clip_outcome' in metrics and 'before' in metrics:
        page += '<p>N-CLIP '+html.escape(metrics['n_clip_outcome'])+'.</p>'
        page += '<table><tr><th>Metric ↓</th><th>Before</th><th>After</th><th>Change</th></tr>'
        for key, label in (('n_clip', 'N-CLIP'), ('lpips', 'LPIPS')):
            values = [metrics['before'][key], metrics['after'][key], metrics['delta_after_minus_before'][key]]
            cells = ''.join('<td>'+('unavailable' if v is None else f'{v:.6f}')+'</td>' for v in values)
            page += '<tr><th>'+label+'</th>'+cells+'</tr>'
        page += '</table>'
    else:
        page += '<p>'+html.escape(metrics.get('reason', 'Perceptual metrics unavailable'))+'</p>'
    page += '<h2>Fit and pixel metrics</h2><pre>'+html.escape(json.dumps(dict(fit=fit, pixel_metrics=pixel), indent=2))+'</pre>'
    page += '<p>Fit uses this source image. Pixel improvement does not guarantee N-CLIP improvement. Saved scene and original render are unchanged.</p>'
    (out/'comparison.html').write_text(page)
    result['html'] = binding(out/'comparison.html')
    write(out/'comparison.json', result)
    return summary(out, result)


def summary(out, result):
    return dict(report=binding(out/'comparison.json'), html=result['html'], corrected_render=result['images']['after'],
                perceptual_metrics=result['perceptual_metrics'], pixel_metrics=result['pixel_metrics'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--render', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--config', help='Refinement config containing runtime, appearance_metrics and optional gpu_lock')
    args = parser.parse_args(argv)
    result = comparison(args.source, args.render, args.out, root=Path(__file__).resolve().parents[3],
                        config=read(args.config) if args.config else None)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

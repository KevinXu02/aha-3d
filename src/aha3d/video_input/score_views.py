"""Calibrated Cycles contact sheet, paired RGB errors and optional learned metrics."""
import os
from pathlib import Path
from statistics import mean
from time import monotonic

import numpy as np

from PIL import Image, ImageDraw

from aha3d import owned_process, runtime
from aha3d.io import read, write
from aha3d.preview_size import blender_preview_size
from aha3d.video_input import frames, image_errors
from aha3d.video_input.adaptive_tools import selected_slots
from aha3d.video_input.fixed_inputs import load_inputs
from aha3d.workflow import appearance_metrics as metrics


def worker(config, gpus, command, log, extra_env=None):
    with runtime.gpu_slot(config.get('gpu_lock'), gpus) as gpu:
        env = {**os.environ, **runtime.gpu_env(gpu), **(extra_env or {})}
        receipt = owned_process.run(command, log, env=env)
    if receipt['returncode']:
        raise RuntimeError(f'Scoring worker failed, see {log}')


def learned(config, gpus, views, size, out):
    if not config['runtime'].get('appearance_metrics'):
        return dict(status='unavailable', reason='Configure runtime.appearance_metrics for CLIP and LPIPS')
    if not views:
        return dict(status='unavailable', reason='No views have valid non-exterior pixels')
    settings = metrics.metrics_runtime(config)
    write(out / 'metrics_runtime.json', settings)
    jobs = []
    for view in views:
        folder = out / 'metrics' / str(view['slot'])
        packet = dict(preprocessing=dict(policy=metrics.POLICY), incumbent='render',
                      source=metrics.image_binding(view['source']), regions={'__full__': [0, 0, *size]},
                      candidates={'render': metrics.image_binding(view['render'])})
        write(folder / 'packet.json', packet)
        jobs.append(dict(packet=str(folder / 'packet.json'), runtime=str(out / 'metrics_runtime.json'),
                         out=str(folder / 'values.json')))
    write(out / 'jobs.json', jobs)
    worker(config, gpus, [settings['python'], '-m', 'aha3d.workflow.appearance_metrics', '--jobs', out / 'jobs.json'],
           out / 'metrics.log', metrics.cache_environment(settings))
    rows = []
    for view, job in zip(views, jobs):
        values = read(job['out'])['values']['render']['__full__']
        rows.append(dict(slot=view['slot'], clip_cosine=values['clip_cosine'], lpips=values['lpips']))
    return dict(status='available', views=rows)


def score(context, scene, slots, out, *, samples=32, max_side=800, device="auto", metrics=False, page_size=None):
    config = context if isinstance(context, dict) else read(context)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rt = config['runtime']
    data = load_inputs(config['frames'], config['cameras'])
    slots = selected_slots(data, list(slots))
    if page_size is not None and (type(page_size) != int or page_size < 1):
        raise ValueError('page_size must be a positive integer')
    if device == 'auto':
        device = 'gpu' if rt.get('gpus') and not runtime.cpu_only(rt) else 'cpu'
    if device not in ('cpu', 'gpu'):
        raise ValueError('device must be auto, cpu or gpu')
    gpus = runtime.gpu_choices(rt) if device == 'gpu' else []
    if device == 'gpu' and not gpus:
        raise ValueError('GPU scoring requires a GPU runtime')
    size = blender_preview_size(*data.size, max_edge=max_side)
    views = [dict(slot=s, timeline_frame=data.frames[s]['timeline_frame'],
                  source=str(out / f'source_{s}.png'), render=str(out / f'render_{s}.png')) for s in slots]
    request = out / 'render.json'
    write(request, dict(views=views, device=device, samples=samples, size=size))
    script = Path(frames.__file__).with_name('score_views_blender.py')
    command = [rt['blender'], '-b', str(Path(scene).resolve()), '-noaudio', '-t', str(runtime.threads(rt)),
               '--python-exit-code', '1', '-P', script, '--', request]
    start = monotonic()
    worker(config, gpus, command, out / 'render.log')
    done = monotonic()

    w, h = blender_preview_size(*size, max_edge=360)
    pages = []
    rows = page_size or len(views)
    for i, view in enumerate(views):
        if i % rows == 0:
            sheet = Image.new('RGB', (2*w, (h+22)*min(rows, len(views)-i)), '#161616')
            draw = ImageDraw.Draw(sheet)
        slot = view['slot']
        with Image.open(data.frames[slot]['path']) as photo:
            source = photo.convert('RGB').resize(size, Image.Resampling.BOX)
        source.save(view['source'])
        with Image.open(view['render']) as image:
            mask = np.asarray(image.getchannel('A')) >= 250 if 'A' in image.getbands() else None
            rendered = image.convert('RGB')
        view.update(image_errors.metrics(source, rendered, mask=mask))
        diff = np.asarray(rendered, float) - np.asarray(source)
        pixels = diff[mask] if mask is not None else diff.reshape(-1, 3)
        view['channel_bias_rgb'] = (pixels.mean(axis=0)/255).tolist() if len(pixels) else None
        y = (i % rows) * (h+22)
        draw.text((5, y+4), f'Slot {slot}   Photo', fill='white')
        mae_text = f"{view['mae']:.4f}" if view['mae'] is not None else 'N/A'
        draw.text((w+5, y+4), f"Cycles   MAE {mae_text}", fill='white')
        sheet.paste(source.resize((w, h)), (0, y+22))
        sheet.paste(rendered.resize((w, h)), (w, y+22))
        if (i+1) % rows == 0 or i+1 == len(views):
            path = out / (f'comparison_{len(pages)+1}.png' if page_size else 'comparison.png')
            sheet.save(path)
            pages.append(str(path))
    valid = [view for view in views if view['pixels']]
    scores = [view['psnr_db'] for view in valid]
    pooled = image_errors.pooled(valid) if valid else dict(
        mse=None, rmse=None, mae=None, psnr_db=None, psnr_status='no_valid_pixels', pixels=0)
    pooled['channel_bias_rgb'] = (
        np.average([v['channel_bias_rgb'] for v in valid], axis=0, weights=[v['pixels'] for v in valid]).tolist()
        if valid else None)
    result = dict(device=device, views=views, pooled=pooled,
                  mean_view_psnr_db=mean(scores) if scores and None not in scores else None, sheet=pages[0], pages=pages,
                  samples=samples, size=list(size), source_resize='Pillow BOX',
                  worker_seconds=done-start, sheet_seconds=monotonic()-done)
    if metrics:
        result['learned_metrics'] = learned(config, gpus, valid, size, out)
    return result

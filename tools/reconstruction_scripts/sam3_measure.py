"""Lift text-selected visible pixels to 3D without fitting a surface."""
import os
from pathlib import Path

import numpy as np
from PIL import Image

from aha3d import owned_process, runtime
from aha3d.io import read, write
from aha3d.video_input import reference_points
from aha3d.video_input.adaptive_tools import selected_slots
from aha3d.video_input.fixed_inputs import load_inputs


def run(spec, out):
    config = read(spec['config'])
    rt = config['runtime']
    sam = rt.get('sam3') or {}
    if not sam.get('python') or not sam.get('checkpoint'):
        raise ValueError('Configure runtime.sam3.python and runtime.sam3.checkpoint for sam3_measure')
    if runtime.cpu_only(rt):
        raise ValueError('sam3_measure requires a CUDA GPU. Select one with --gpus.')
    data = load_inputs(config['frames'], config['cameras'])
    if not spec['items']:
        raise ValueError('Supply at least one text prompt in items')
    jobs = {}
    for i, item in enumerate(spec['items']):
        slots = item.get('slots', spec.get('slots', list(range(len(data.frames)))))
        for slot in selected_slots(data, slots):
            job = jobs.setdefault(slot, dict(photo=data.frames[slot]['path'], items=[]))
            job['items'].append(dict(index=i, prompt=item['prompt'], path=str(out / f'mask_{i}_{slot}.npz')))
    request = out / 'jobs.json'
    write(request, dict(jobs=list(jobs.values()), confidence=spec.get('confidence', .3)))
    worker = Path(reference_points.__file__).with_name('sam3_text_worker.py')
    log = out / 'sam3.log'
    with runtime.gpu_slot(config.get('gpu_lock'), runtime.gpu_choices(rt)) as gpu:
        receipt = owned_process.run([sam['python'], '-I', worker, request, sam['checkpoint']], log,
                                    env=dict(os.environ, **runtime.gpu_env(gpu)))
    if receipt['returncode']:
        raise RuntimeError(f'SAM3 failed. Check CUDA and runtime.sam3, see {log}')
    lift = reference_points.mask_lifter(config, data, jobs)
    points = [[] for _ in spec['items']]
    rows = [dict(id=item['id'], overlays=[]) for item in spec['items']]
    for slot, job in jobs.items():
        photo = Image.open(job['photo']).convert('RGB')
        for entry in job['items']:
            i = entry['index']
            with np.load(entry['path']) as archive:
                mask = archive['mask']
            points[i].append(lift(slot, mask))
            overlay = photo.copy()
            overlay.paste((0, 220, 200), mask=Image.fromarray(mask.astype(np.uint8) * 110))
            path = out / f'overlay_{i}_{slot}.png'
            overlay.save(path)
            rows[i]['overlays'].append(dict(slot=slot, path=str(path), mask=entry['path']))
    for i, row in enumerate(rows):
        xyz = np.concatenate(points[i]) if points[i] else np.empty((0, 3))
        path = out / f'points_{i}.npz'
        np.savez_compressed(path, vertices=xyz)
        row.update(cloud=str(path), count=len(xyz))
        if len(xyz):
            low, high = np.percentile(xyz, [5, 95], axis=0)
            row.update(bounds=[xyz.min(0).tolist(), xyz.max(0).tolist()], bounds_05_95=[low.tolist(), high.tolist()],
                       center=((low + high) / 2).tolist(), extents=(high - low).tolist())
    return dict(items=rows)

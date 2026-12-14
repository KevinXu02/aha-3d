"""Metric orthographic plots and optional photo-pixel measurements."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from aha3d.io import read
from aha3d.video_input.fixed_inputs import load_inputs
from aha3d.video_input.reference_points import predictions


def plot(path, xyz, colors, cameras, axes):
    a, b = axes
    points = xyz[:, [a, b]]
    low, high = np.percentile(points, [2, 98], axis=0)
    center = (high + low) / 2
    span = max(float(max(high - low)) * 1.2, .1)
    scale = 900 / span

    def project(p):
        return np.rint((p - center) * [scale, -scale] + [520, 500]).astype(int)

    pixels = np.full((1024, 1024, 3), 32, np.uint8)
    x, y = project(points).T
    inside = (x >= 70) & (x <= 970) & (y >= 50) & (y <= 950)
    pixels[y[inside], x[inside]] = colors[inside] if colors is not None else 220
    image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image)
    draw.rectangle((70, 50, 970, 950), outline='white')
    draw.text((70, 20), f'{"XYZ"[a]} / {"XYZ"[b]} (m)    camera slots in orange', fill='white')
    for i in range(11):
        delta = (i / 10 - .5) * span
        draw.text((55 + i * 90, 962), f'{center[0] + delta:.2f}', fill='white')
        draw.text((15, 945 - i * 90), f'{center[1] + delta:.2f}', fill='white')
    for i, (u, v) in enumerate(project(cameras[:, [a, b]])):
        draw.ellipse((u-4, v-4, u+4, v+4), fill='orange', outline='black')
        if i % max(1, len(cameras) // 10) == 0:
            draw.text((u+5, v), str(i), fill='orange', stroke_width=1, stroke_fill='black')
    image.save(path)


def measure(spec, data, config):
    if not config.get('pi3x') or not (Path(config['pi3x']) / 'predictions.npz').is_file():
        raise ValueError('Landmarks require pi3x/predictions.npz and inputs.json')
    rasters = predictions(config, data, [p['slot'] for p in spec['landmarks']])
    points, rows = {}, []
    for item in spec['landmarks']:
        xyz, confidence = rasters[item['slot']]
        uv = np.asarray(item['pixel_uv'])
        if np.any(uv < 0) or np.any(uv >= data.size):
            raise ValueError('pixel_uv outside the native photo')
        x, y = (uv * xyz.shape[1::-1] / data.size).astype(int)
        patch = xyz[max(0, y-2):y+3, max(0, x-2):x+3]
        points[item['id']] = xyz[y, x]
        rows.append(dict(item, point=xyz[y, x].tolist(), confidence=float(confidence[y, x]),
                         patch_span=np.ptp(patch, axis=(0, 1)).tolist()))
    measurements = []
    for request in spec.get('measurements', []):
        kind = request['kind']
        p = np.array([points[key] for key in request['landmarks']])
        if kind == 'median_height':
            value = np.median(p[:, 2])
        else:
            a, b = p
            axes = {'horizontal_distance': [0, 1], 'distance_3d': [0, 1, 2], 'vertical_distance': [2]}[kind]
            value = np.linalg.norm((a - b)[axes])
        measurements.append(dict(request, value=float(value)))
    return dict(landmarks=rows, measurements=measurements)


def run(spec, out):
    config = read(spec['config'])
    result = {}
    if spec.get('landmarks'):
        data = load_inputs(config['frames'], config['cameras'])
        result.update(measure(spec, data, config))
    reference = spec.get('reference') or config.get('reference')
    if result and (not reference or spec.get('views') == []):
        return result
    if not reference:
        raise ValueError('Cloud plots require a reference_samples.npz with vertices')
    with np.load(reference) as cloud:
        xyz = cloud['vertices']
        colors = cloud.get('colors')
    keep = np.isfinite(xyz).all(axis=1)
    if 'z_slice' in spec:
        lo, hi = spec['z_slice']
        keep &= (xyz[:, 2] >= lo) & (xyz[:, 2] <= hi)
    xyz = xyz[keep]
    if not len(xyz):
        raise ValueError('No finite reference points in this slice')
    if colors is not None:
        colors = colors[keep, :3]
        if colors.max() <= 1:
            colors = colors * 255
    cameras = np.array([f['c2w'] for f in read(config['cameras'])['frames']])[:, :3, 3]
    result.update(count=len(xyz), bounds=np.percentile(xyz, [0, 100], axis=0).tolist(),
                  bounds_02_98=np.percentile(xyz, [2, 98], axis=0).tolist(), views={})
    for name in spec.get('views', ['top']):
        path = out / (name + '.png')
        axes = {'top': (0, 1), 'xz': (0, 2), 'yz': (1, 2)}[name]
        plot(path, xyz, colors, cameras, axes)
        result['views'][name] = str(path)
    return result

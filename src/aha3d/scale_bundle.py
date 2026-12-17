"""Derive a uniformly scaled camera and measurement bundle without changing its sources."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from aha3d.io import file_matches, file_record, read, write, write_frozen


def _scale(data, scale):
    # Keep subpixel projections stable when depth review bins points at pixel edges.
    for key in data.keys() & {'points', 'local_points', 'vertices', 'display_vertices'}:
        data[key] = np.multiply(data[key], scale, dtype=float)
    poses = {'camera_poses', 'camera_c2w', 'world_transform', 'c2w', 'transform', 'world_transform_raw_to_aligned'}
    for key in data.keys() & poses:
        pose = np.asarray(data[key], float)
        pose[..., :3, 3] *= scale
        data[key] = pose.tolist() if isinstance(data[key], list) else pose
    if 'plane_offset_raw' in data:
        data['plane_offset_raw'] *= scale
    for name in ('plane_residual_predicted_m', 'camera_height_predicted_m'):
        stats = data.get(name, {})
        for key in stats.keys() & {'median', 'p90'}:
            stats[key] *= scale


def _rebind(src, dst, camera, bundle, dense):
    meta = json.loads(src.read_text(), object_hook=lambda d: {k: v for k, v in d.items() if not k.endswith('_sha256')})
    original = read(camera)
    frame_indices = [f['source_frame'] for f in original['frames']]
    world = original['world_transform']
    if (Path(meta.get('cameras') or camera).resolve() != camera.resolve() or
            (bundle and Path(meta.get('bundle') or bundle).resolve() != bundle) or
            ('cameras_file' in meta and not file_matches(camera, meta['cameras_file'])) or
            ('frame_indices' in meta and meta['frame_indices'] != frame_indices) or
            not np.allclose(meta.get('world_transform', world), world, atol=1e-6, rtol=0)):
        raise ValueError('Reference producer differs from the supplied cameras or bundle')
    scaled = dst.with_name('cameras.json')
    meta.update(cameras=str(scaled), cameras_file=file_record(scaled), world_transform=read(scaled)['world_transform'])
    if bundle and meta.get('bundle'):
        meta['bundle'] = str(dense)
    write(dst, meta)


def _records(paths):
    return {str(p): file_record(p) if p.is_file() else None for p in paths}


def rescale_inputs(config, out, scale):
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError('Scale must be finite and positive')
    root = Path(out).resolve() / 'scaled_inputs'
    dense, manifest = root / 'pi3x', root / 'manifest.json'
    bundle = Path(config['pi3x']).resolve() if config.get('pi3x') else None
    if not bundle and not (config.get('cameras') and config.get('reference')):
        raise ValueError('Metric scaling needs a Pi3X bundle or both cameras and reference')
    result, files = dict(config), {}
    if bundle:
        result['pi3x'] = str(dense)
        names = ('cameras.json', 'reference_samples.npz', 'predictions.npz', 'capture_alignment.json',
                 'inputs.json', 'inputs.npz', 'manifest.json')
        files = {dense / n: bundle / n for n in names if (bundle / n).is_file()}
        files.update({dense / 'frames' / p.name: p for p in (bundle / 'frames').glob('*') if p.is_file()})
    camera = Path(config.get('cameras') or bundle / 'cameras.json').resolve()
    reference = Path(config.get('reference') or bundle / 'reference_samples.npz').resolve()
    shared = bundle and camera == bundle / 'cameras.json' and reference == bundle / 'reference_samples.npz'
    target = dense if shared else root / 'reference'
    files.update({target / 'cameras.json': camera, target / reference.name: reference})
    if reference.with_name('manifest.json').is_file():
        files[target / 'manifest.json'] = reference.with_name('manifest.json')
    result.update(cameras=str(target / 'cameras.json'), reference=str(target / reference.name))
    sources = set(files.values())
    if config.get('frames'):
        frames = Path(config['frames']).resolve()
        sources.add(frames)
        if frames.is_file():
            sources.update(frames.parent / f['path'] for f in read(frames)['frames'])
    binding = dict(scale=scale, sources=_records(sorted(sources)))
    if root.exists():
        if not manifest.is_file() or read(manifest) != dict(binding, derived=_records(files)):
            raise ValueError('Scaled inputs changed or incomplete. Use a new output directory.')
        return result
    for dst, src in files.items():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.parent.name == 'frames' or (dst.parent == dense and dst.stem == 'inputs'):
            dst.symlink_to(src)
        elif dst.name == 'manifest.json':
            _rebind(src, dst, files[dst.with_name('cameras.json')], bundle, dense)
        elif dst.suffix == '.npz':
            with np.load(src) as archive:
                data = dict(archive)
            _scale(data, scale)
            np.savez(dst, **data)
        else:
            doc = read(src)
            if dst.name == 'cameras.json':
                if doc.get('units') not in (None, 'm'):
                    doc['source_units'] = doc['units']
                doc['units'] = 'm'
            for row in [doc, doc.get('floor_alignment', {}), *doc.get('frames', [])]:
                _scale(row, scale)
            write(dst, doc)
    write_frozen(manifest, dict(binding, derived=_records(files)))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--scale', type=float, required=True)
    for key in ('cameras', 'reference', 'pi3x'):
        parser.add_argument('--' + key)
    args = parser.parse_args()
    if bool(args.cameras) != bool(args.reference) or not (args.pi3x or args.cameras):
        parser.error('Supply --pi3x or both --cameras and --reference')
    inputs = {k: v for k, v in vars(args).items() if k not in ('out', 'scale') and v}
    print(json.dumps(rescale_inputs(inputs, args.out, args.scale)))

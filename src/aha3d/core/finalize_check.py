"""Technical checks of an exported static scene; no edits, no acceptance.

blender -b scene.blend --python-exit-code 1 --python finalize_check.py -- --cameras CAMERAS --furniture-ids FILE --out REPORT
"""
import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.core.blender_export import calibration
from aha3d.io import digest, read, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cameras', type=Path, required=True)
    p.add_argument('--furniture-ids', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(sys.argv[sys.argv.index('--') + 1:])
    scene = bpy.context.scene
    actual = calibration(scene)
    bundle = read(a.cameras)
    if len(bundle['frames']) != 1:
        raise ValueError('Expected one source camera')
    frame = bundle['frames'][0]
    w, h = actual['width_px'], actual['height_px']
    pw, ph = bundle['processed_size_wh']
    K = np.asarray(frame['intrinsics'], float).copy()
    K[0] *= w / pw; K[1] *= h / ph; K[0, 2] += .5 * w / pw; K[1, 2] += .5 * h / ph
    problems = []
    if not np.allclose(actual['K'], K, atol=.02) or not np.allclose(actual['c2w'], frame['c2w'], atol=2e-5):
        problems.append('camera differs from the allowed source camera')
    renderer = dict(engine=scene.render.engine, device=scene.cycles.device, samples=scene.cycles.samples,
                    seed=scene.cycles.seed, denoise=scene.cycles.use_denoising, threads=scene.render.threads,
                    raster=[w, h], view=scene.view_settings.view_transform, look=scene.view_settings.look,
                    exposure=scene.view_settings.exposure, gamma=scene.view_settings.gamma)
    expected = dict(engine='CYCLES', device='CPU', samples=16, seed=0, denoise=True, threads=8, view='Standard', look='None')
    problems += ['renderer %s=%r, expected %r' % (k, renderer[k], v) for k, v in expected.items() if renderer[k] != v]
    if abs(renderer['exposure']) > 1e-6 or abs(renderer['gamma'] - 1) > 1e-6:
        problems.append('exposure/gamma must be 0/1')
    if bpy.data.actions or any(o.type == 'ARMATURE' or 'person_id' in o for o in scene.objects):
        problems.append('scene contains animation or human actors')
    if any(im.source == 'FILE' and not im.packed_file for im in bpy.data.images):
        problems.append('unpacked file images')
    roots = [o.get('instance_id', o.get('aha3d_id')) for o in scene.objects if o.get('instance_id', o.get('aha3d_id'))]
    if len(roots) != len(set(roots)) or len(roots) < 3:
        problems.append('semantic roots must be distinct and at least three')
    missing = [i for i in read(a.furniture_ids) if i not in roots]
    if missing:
        problems.append('furniture roots missing: ' + ', '.join(missing))
    report = dict(status='failed' if problems else 'passed', problems=problems, scene=bpy.data.filepath,
                  scene_sha256=digest(bpy.data.filepath), camera=actual, renderer=renderer, semantic_roots=roots,
                  meshes=sum(o.type == 'MESH' for o in scene.objects),
                  policy='Technical checks only; source fidelity requires visual review')
    write(a.out, report)
    if problems:
        raise SystemExit('; '.join(problems))


if __name__ == '__main__':
    main()

"""Render frames of a scene: the scene's animated camera, or the aligned source trajectory.

    blender -b SCENE.blend --python render_frames.py -- OUT_DIR [--source-cameras source_cameras.json]
        [--workbench | --eevee] [--part I --parts N] [--scale 0.5] [--samples 64] [--depth] [--cpu]

Frames are split round-robin (I of N). Each frame writes OUT_DIR/rgb/NNNN.png (scene view transform) and,
with --depth, OUT_DIR/exr/NNNN.exr (uncompressed multilayer EXR: Combined, Depth and Object Index).
With --source-cameras, frame NNNN is the NNNN-th photo (cuts skipped) seen through a new pinhole camera
with the COLMAP intrinsics. The opened scene is never saved.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import bpy
from mathutils import Matrix

p = argparse.ArgumentParser()
p.add_argument('out', type=Path)
p.add_argument('--source-cameras', type=Path)
p.add_argument('--part', type=int, default=0)
p.add_argument('--parts', type=int, default=1)
p.add_argument('--scale', type=float, default=.5)
p.add_argument('--samples', type=int, default=64)
p.add_argument('--depth', action='store_true')
p.add_argument('--cpu', action='store_true')
p.add_argument('--only', type=str, help='comma-separated frame numbers (debug)')
p.add_argument('--every', type=int, default=1, help='render every Nth frame (previews)')
engine = p.add_mutually_exclusive_group()
engine.add_argument('--eevee', action='store_true', help='preview fitted lighting with EEVEE')
engine.add_argument('--workbench', action='store_true', help='fast Workbench preview (material colours, no lighting)')
A = p.parse_args(sys.argv[sys.argv.index('--') + 1:])
scene = bpy.context.scene
render = scene.render

render.engine = 'CYCLES'
if A.workbench:
    render.engine = 'BLENDER_WORKBENCH'
    shading = scene.display.shading
    shading.light, shading.color_type = 'STUDIO', 'MATERIAL'
    shading.show_cavity = True
elif A.eevee:
    render.engine = 'BLENDER_EEVEE'
elif A.cpu:
    scene.cycles.device = 'CPU'
else:
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for kind in ('OPTIX', 'CUDA'):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        devices = [d for d in prefs.devices if d.type == kind]
        if devices:
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = 'GPU'
            print('render_frames: device', kind, [d.name for d in devices], flush=True)
            break
    else:
        raise SystemExit('No GPU device for Cycles')
scene.cycles.samples = A.samples
scene.cycles.use_denoising = True
scene.cycles.seed = 0
render.use_persistent_data = True

if A.source_cameras:
    src = json.loads(A.source_cameras.read_text())
    k = src['intrinsics']
    render.resolution_x, render.resolution_y = k['width'], k['height']
    data = bpy.data.cameras.new('Aligned source camera')
    data.sensor_fit, data.sensor_width = 'HORIZONTAL', 36.
    data.lens = k['fx'] / k['width'] * 36.
    data.shift_x = -(k['cx'] - k['width'] / 2) / k['width']
    aspect = k['fx'] / k['fy']
    data.shift_y = (k['cy'] - k['height'] / 2) / k['width'] * aspect
    render.pixel_aspect_x, render.pixel_aspect_y = max(1., 1 / aspect), max(1., aspect)
    data.clip_start, data.clip_end = .02, 200.
    cam = bpy.data.objects.new('Aligned source camera', data)
    scene.collection.objects.link(cam)
    for marker in scene.timeline_markers:  # camera-bound markers override scene.camera (even on assignment)
        marker.camera = None
    scene.camera = cam
    poses = [f['c2w'] for f in src['frames'] if 'cut' not in f]
    flip = Matrix.Diagonal((1, -1, -1, 1))
    frames = list(range(1, len(poses) + 1))

    def place(f):
        cam.matrix_world = Matrix(poses[f - 1]) @ flip
else:
    frames = list(range(scene.frame_start, scene.frame_end + 1))

    def place(f):
        scene.frame_set(f)
render.resolution_percentage = int(round(A.scale * 100))
if A.depth:
    bpy.context.view_layer.use_pass_z = True
    # instance segmentation: every mesh gets the index of its nearest ancestor with an instance_id (stable order)
    bpy.context.view_layer.use_pass_object_index = True

    def instance_root(o):
        while o is not None and 'instance_id' not in o.keys():
            o = o.parent
        return o
    roots = {o: instance_root(o) for o in bpy.data.objects if o.type in ('MESH', 'CURVE', 'SURFACE', 'META', 'FONT')}
    ids = {iid: n for n, iid in enumerate(sorted({r['instance_id'] for r in roots.values() if r}), 1)}
    for o, r in roots.items():
        o.pass_index = ids[r['instance_id']] if r else 0
if A.only:
    frames = [int(x) for x in A.only.split(',')]
frames = frames[::A.every][A.part::A.parts]
(A.out / 'rgb').mkdir(parents=True, exist_ok=True)
if A.depth:
    (A.out / 'exr').mkdir(parents=True, exist_ok=True)

settings = render.image_settings
for f in frames:
    t = time.time()
    place(f)
    bpy.ops.render.render(write_still=False)
    result = bpy.data.images['Render Result']
    settings.media_type = 'IMAGE'
    settings.file_format, settings.color_mode, settings.color_depth = 'PNG', 'RGB', '8'
    result.save_render(filepath=str(A.out / 'rgb' / ('%04d.png' % f)), scene=scene)
    if A.depth:
        settings.media_type = 'MULTI_LAYER_IMAGE'
        settings.file_format, settings.color_depth, settings.exr_codec = 'OPEN_EXR_MULTILAYER', '16', 'NONE'
        settings.color_mode = 'RGBA'
        result.save_render(filepath=str(A.out / 'exr' / ('%04d.exr' % f)), scene=scene)
    print('frame', f, round(time.time() - t, 1), 's', flush=True)
print('render_frames complete', len(frames), 'frames', flush=True)

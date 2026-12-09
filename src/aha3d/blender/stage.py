"""Generic assembly, saved-scene verification and resumable rendering in Blender."""
import argparse
from fractions import Fraction
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bpy
import numpy as np
from mathutils import Vector

from aha3d.blender.camera import camera_matrices
from aha3d.io import digest, read, signature, write


def gpu(scene):
    scene.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'OPTIX'; prefs.get_devices()
    for device in prefs.devices:
        device.use = device.type == 'OPTIX'
    selected = [d.name for d in prefs.devices if d.use]
    if not selected:
        raise RuntimeError('No allocated OptiX device available')
    scene.cycles.device = 'GPU'
    scene.render.use_persistent_data = True
    return selected


def sample_frames(recipe):
    timing = recipe['timing']
    selected = recipe['validation'].get('sample_frames')
    if selected == 'all':
        return list(range(timing['start'], timing['end'] + 1))
    return selected or sorted(set(np.linspace(timing['start'], timing['end'], min(5, timing['frames']), dtype=int).tolist()))


def camera_export(scene, out, recipe):
    matrices, intrinsics = [], []
    timing = recipe['timing']
    for frame in range(timing['start'], timing['end'] + 1):
        scene.frame_set(frame)
        K, rt, width, height, near, far = camera_matrices(scene, bpy.context.evaluated_depsgraph_get())
        if not np.isfinite(K).all() or not np.allclose(rt[:3, :3] @ rt[:3, :3].T, np.eye(3), atol=1e-5):
            raise ValueError('Invalid camera calibration')
        matrices.append(rt); intrinsics.append(K)
    np.savez_compressed(out / 'camera.npz', K=np.array(intrinsics), world_to_camera=np.array(matrices),
        camera_to_world=np.linalg.inv(np.array(matrices)), frames=np.arange(timing['start'], timing['end'] + 1),
        time_seconds=np.arange(timing['frames']) / float(Fraction(timing['fps'])), image_size=[width, height])


def assemble(run, recipe):
    scene = bpy.context.scene
    timing, rendering = recipe['timing'], recipe['render']
    original_engine = scene.render.engine
    if bpy.data.libraries or any(image.source == 'FILE' and image.filepath and not image.packed_file for image in bpy.data.images):
        raise ValueError('Source must localize linked libraries and pack file textures before preparation')
    out = run / 'stages/assemble'; out.mkdir(parents=True, exist_ok=True)
    target_fps = float(Fraction(timing['fps']))
    current_fps = scene.render.fps / scene.render.fps_base
    animated = any(o.animation_data and o.animation_data.action for o in scene.objects)
    if animated and abs(current_fps - target_fps) > 1e-4:
        raise ValueError('Existing animated source timing differs from recipe; provide an explicitly retimed source')
    scene.render.fps = max(1, round(target_fps)); scene.render.fps_base = scene.render.fps / target_fps
    scene.frame_start, scene.frame_end = timing['start'], timing['end']
    scene.frame_set(timing['start'])
    for name in recipe['assembly'].get('hide_collections', []):
        matches = [c for c in bpy.data.collections if c.name.startswith(name)]
        if not matches:
            raise ValueError(f'Missing collection: {name}')
        for collection in matches:
            collection.hide_render = True
    if recipe['assembly'].get('close_cabinets'):
        for obj in scene.objects:
            if obj.name.startswith(('CTRL |', 'CABINET MASTER')):
                if obj.animation_data:
                    obj.animation_data.action = None
                for prop in ('Demo', 'Open all', 'Open', 'Auto open', 'Stool clearance'):
                    if prop in obj:
                        obj[prop] = 0.
    camera = recipe['assembly'].get('camera')
    if camera:
        cam = bpy.data.objects.new('Pipeline camera', bpy.data.cameras.new('Pipeline camera'))
        scene.collection.objects.link(cam)
        cam.location = camera['location']
        cam.rotation_euler = (Vector(camera['target']) - cam.location).to_track_quat('-Z', 'Y').to_euler()
        cam.data.lens = camera['lens']; cam.data.clip_start = .05; cam.data.clip_end = 150
        scene.camera = cam
        for marker in scene.timeline_markers:
            if marker.camera:
                marker.camera = cam
    if scene.camera is None:
        raise ValueError('Source needs an active camera or an explicit camera recipe')
    from aha3d.blender.rendering import configure_render
    renderer = configure_render(scene, rendering['mode'], rendering['samples'], rendering.get('engine', 'auto'))
    devices = renderer['gpu_devices']
    scene.cycles.seed = rendering['seed']
    scene.render.resolution_x, scene.render.resolution_y = rendering['width'], rendering['height']
    scene.render.resolution_percentage = 100
    scene.render.use_border = False; scene.render.use_motion_blur = False
    scene.render.image_settings.file_format = 'PNG'; scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.color_depth = '8'; scene.render.film_transparent = False
    for field in ('view_transform', 'look', 'exposure'):
        if field in rendering:
            setattr(scene.view_settings, field, rendering[field])
    camera_export(scene, out, recipe)
    # Deliverable source dependencies must be contained in the saved copy.
    if any(lib for lib in bpy.data.libraries):
        raise ValueError('Source contains linked libraries; localize an authorized source copy before running')
    bpy.ops.file.pack_all()
    scene.frame_set(timing['start']); scene.render.filepath = str(run / 'stages/render/frames/frame_')
    scene['indoor_recipe'] = recipe['id']; scene['indoor_run'] = run.name
    bpy.ops.wm.save_as_mainfile(filepath=str(out / 'scene.blend'))
    write(out / 'assembly.json', {'gpu_devices': devices, 'materials_preserved': True,
        'source_engine': original_engine, 'render_engine': scene.render.engine, 'renderer': renderer,
        'color_management': {field: getattr(scene.view_settings, field) for field in ('view_transform', 'look', 'exposure')}})


def verify(run, recipe):
    scene = bpy.context.scene; timing = recipe['timing']
    camera_error = 0.
    with np.load(run / 'stages/assemble/camera.npz', allow_pickle=False) as expected:
        cameras = expected['world_to_camera']
    for frame in sample_frames(recipe):
        i = frame - timing['start']
        scene.frame_set(int(frame))
        K, rt, *_ = camera_matrices(scene, bpy.context.evaluated_depsgraph_get())
        camera_error = max(camera_error, float(np.abs(rt - cameras[i]).max()))
    if camera_error > 1e-5:
        raise ValueError('Saved camera differs from assembled camera')
    if scene.frame_start != timing['start'] or scene.frame_end != timing['end'] or abs(scene.render.fps / scene.render.fps_base - float(Fraction(timing['fps']))) > 1e-4:
        raise ValueError('Saved scene timing mismatch')
    if bpy.data.libraries or any(image.source == 'FILE' and image.filepath and not image.packed_file for image in bpy.data.images):
        raise ValueError('Saved scene has external library/texture dependencies')
    write(run / 'stages/verify/validation.json', {'reopen_pass': True, 'maximum_camera_error': camera_error, 'frames': timing['frames'], 'fps': timing['fps'], 'self_contained_playback': True})


def render(run, recipe, budget):
    from aha3d.blender.rendering import configure_render
    scene = bpy.context.scene
    # Reopened scenes already carry mode, overrides and color management. Only
    # reconfigure the saved engine's process-local devices and sampling here.
    renderer = configure_render(scene, 'preserve', recipe['render']['samples'])
    out = run / 'stages/render'; folder = out / 'frames'; folder.mkdir(parents=True, exist_ok=True)
    receipt_path = out / 'frames.json'
    receipt = read(receipt_path) if receipt_path.exists() else {}
    settings = signature({'source': digest(run / 'stages/assemble/scene.blend'), 'render': recipe['render'], 'renderer': renderer})
    if receipt and receipt['settings'] != settings:
        raise ValueError('Existing frames belong to another scene/render configuration')
    receipt = receipt or {'settings': settings, 'frames': {}}
    selected = recipe['render'].get('stills') if recipe['render']['kind'] == 'stills' else list(range(recipe['timing']['start'], recipe['timing']['end'] + 1))
    started = time.monotonic(); rendered = reused = 0
    for frame in selected:
        target = folder / f'frame_{frame:06d}.png'
        if target.is_file() and receipt['frames'].get(str(frame)) == digest(target):
            reused += 1
            continue
        if budget is not None and rendered >= budget:
            print('FRAME_BUDGET_REACHED', rendered, 'new frames;', reused, 'reused', flush=True)
            os._exit(75)
        temporary = folder / f'frame_{frame:06d}.partial.png'
        scene.frame_set(frame); scene.render.filepath = str(temporary)
        bpy.ops.render.render(write_still=True)
        temporary.replace(target)
        receipt['frames'][str(frame)] = digest(target); write(receipt_path, receipt)
        rendered += 1
        if rendered % 15 == 0:
            print('RENDER_PROGRESS', frame, '/', selected[-1], flush=True)
    for temporary in folder.glob('*.partial.png'):
        temporary.unlink()
    write(out / 'validation.json', {'complete': True, 'frames': len(selected), 'new_frames': rendered,
          'reused_frames': reused, 'seconds': time.monotonic() - started, 'fps': recipe['timing']['fps'], 'renderer': renderer})


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run', required=True, type=Path)
    p.add_argument('--stage', choices=['assemble', 'verify', 'render'], required=True); p.add_argument('--frame-budget', type=int)
    args = p.parse_args(sys.argv[sys.argv.index('--') + 1:])
    recipe = read(args.run / 'snapshot/recipe.json')
    if args.stage == 'assemble':
        assemble(args.run, recipe)
    elif args.stage == 'verify':
        verify(args.run, recipe)
    else:
        render(args.run, recipe, args.frame_budget)


if __name__ == '__main__':
    main()

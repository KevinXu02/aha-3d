"""Keyframe views of a video scene and their restoration (Blender side).

view:    open a master scene (animated source camera), bake the camera static at one
         timeline frame, make the frame range that single frame and save a copy. The
         unchanged single-image appearance backends then see one photo and one camera.
restore: open a backend output saved from a view, replace its static camera with the
         master's animated camera rebuilt from the same Pi3X keys, check every key and save.
         restore_saved does the same inside another job (a texture group's apply), and can
         reopen the saved master and check its appearance against the view's saved appearance.

  blender -b MASTER.blend --python views_blender.py -- view --frame T --out VIEW.blend
  blender -b VIEW_OUT.blend --python views_blender.py -- restore --cameras C --frames F --out MASTER.blend
"""
import argparse
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.io import file_record, read, write  # noqa: E402
from aha3d.video_input import camera as video_camera  # noqa: E402


def make_view(frame, out):
    bake_view(frame)
    bpy.ops.wm.save_as_mainfile(filepath=str(out), copy=True)


def bake_view(frame):
    """Make the open master scene the keyframe view at timeline FRAME (camera static, one-frame range)."""
    scene = bpy.context.scene
    cam = scene.camera
    if cam is None or cam.name != video_camera.CAMERA_NAME or not (cam.animation_data and cam.animation_data.action):
        raise ValueError('A master scene with the animated source video camera is required')
    if not scene.frame_start <= frame <= scene.frame_end:
        raise ValueError('View frame outside the source timeline')
    video_camera.set_frame(scene, frame)
    matrix = cam.matrix_world.copy()
    # A calibrated master may animate lens, shift and render pixel aspect as well.
    optics = {key: getattr(cam.data, key) for key in ('lens', 'shift_x', 'shift_y')}
    aspect = (scene.render.pixel_aspect_x, scene.render.pixel_aspect_y)
    cam.data.animation_data_clear()
    cam.animation_data_clear()
    cam.rotation_mode = 'QUATERNION'
    cam.matrix_world = matrix
    for key, value in optics.items(): setattr(cam.data, key, value)
    scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = aspect
    scene.frame_start = scene.frame_end = frame
    scene.frame_set(frame)
    cam['source_video_view_frame'] = frame


def restore(cameras, frames, out):
    scene = bpy.context.scene
    old = scene.camera
    if old is None or old.name != video_camera.CAMERA_NAME or old.get('source_video_view_frame') is None:
        raise ValueError('Restore expects a keyframe view saved by this script')
    data = old.data
    bpy.data.objects.remove(old, do_unlink=True)
    if data.users == 0:
        bpy.data.cameras.remove(data)
    info = video_camera.video_camera(scene, cameras, frames)
    deviation = video_camera.check(scene, info['keys'], info['K'])
    bpy.ops.wm.save_as_mainfile(filepath=str(out), copy=True)
    return deviation


def receipt(out, report, source):
    """The receipt beside a view or restore output (appearance.make_view / restore read source_file)."""
    write(Path(str(out) + '.json'), dict(report, source=source, source_file=file_record(source), out=str(out),
                                           out_file=file_record(out)))


def restore_saved(view_scene, cameras, frames, out, expected=None):
    """What `restore` does in its own process, for the saved view VIEW_SCENE inside another job: open it, restore
    the master camera, save OUT and its receipt. EXPECTED (appearance_blender.run's checked state of the saved
    view: appearance, surfaces, geometry) reopens OUT first and requires the same materials, slots, lights,
    world, images, UV/material-index state and geometry: only the camera differs. OUT and its receipt appear
    only after that check."""
    import time
    from aha3d.appearance.appearance_blender import appearance_state, geometry
    from aha3d.appearance.source_texture_blender import state_hash, surface_assignment_state
    out = Path(out)
    if out.exists():
        raise ValueError('Output exists: ' + str(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    bpy.ops.wm.open_mainfile(filepath=str(view_scene))
    source = bpy.data.filepath
    partial = out.with_name('.partial-' + out.name)
    if partial.exists():
        partial.unlink()  # left by an earlier attempt that did not pass the check
    report = dict(mode='restore', camera_deviation=restore(cameras, frames, partial))
    seconds = dict(restore=round(time.time() - start, 2))
    if expected is not None:
        start = time.time()
        bpy.ops.wm.open_mainfile(filepath=str(partial))
        actual = dict(appearance=appearance_state(bpy.context.scene), surfaces=surface_assignment_state(),
                      geometry=geometry(bpy.context.scene))
        changed = sorted(k for k in ('appearance', 'surfaces', 'geometry') if state_hash(actual[k]) != state_hash(expected[k]))
        if changed:
            raise ValueError('Restored scene changed %s of the saved view' % ', '.join(changed))
        report['saved_view_check'] = dict(verified=True, **{k + '_sha256': state_hash(actual[k]) for k in actual})
        seconds['check'] = round(time.time() - start, 2)
    report['seconds'] = seconds
    partial.replace(out)
    receipt(out, report, source)
    return report


def texture_projections(plan, frames):
    """Project requested parts once in the animated source scene, without rendering."""
    from aha3d.appearance.source_texture_blender import projected_objects
    from aha3d.core.blender_export import calibration
    from aha3d.workflow.appearance_refinement import compact_inventory
    from aha3d.workflow.appearance_metrics import crop_regions
    scene = bpy.context.scene
    requested = {}
    for root, row in plan['texture'].items():
        for slot in row['frames'] + ([row['held_out']] if row['held_out'] is not None else []):
            requested.setdefault(slot, set()).add(root)
    result = {}
    for slot, roots in sorted(requested.items()):
        video_camera.set_frame(scene, frames[slot]['timeline_frame'])
        camera = calibration(scene)
        objects = projected_objects(scene, roots)
        inv = dict(objects=objects, renderer=dict(camera=camera))
        size = (camera['width_px'], camera['height_px'])
        result[str(slot)] = dict(parts=compact_inventory(inv)['roots'], boxes=crop_regions(inv, size))
    return result


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='mode', required=True)
    v = sub.add_parser('view'); v.add_argument('--frame', type=int, required=True); v.add_argument('--out', type=Path, required=True)
    r = sub.add_parser('restore'); r.add_argument('--out', type=Path, required=True)
    r.add_argument('--cameras', type=Path, required=True); r.add_argument('--frames', type=Path, required=True)
    inv = sub.add_parser('inventory')
    inv.add_argument('--plan', type=Path, required=True)
    inv.add_argument('--frames', type=Path, required=True)
    inv.add_argument('--out', type=Path, required=True)
    a = p.parse_args(sys.argv[sys.argv.index('--') + 1:])
    if a.out.exists():
        raise ValueError('Output exists: ' + str(a.out))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    source = bpy.data.filepath
    if a.mode == 'inventory':
        write(a.out, texture_projections(read(a.plan), read(a.frames)['frames']))
        return
    if a.mode == 'view':
        make_view(a.frame, a.out)
        report = dict(mode='view', frame=a.frame)
    else:
        report = dict(mode='restore', camera_deviation=restore(a.cameras, a.frames, a.out))
    receipt(a.out, report, source)


if __name__ == '__main__':
    main()

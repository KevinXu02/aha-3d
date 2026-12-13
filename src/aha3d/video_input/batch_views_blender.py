"""Several keyframe views of one master candidate in one Blender process: what `views_blender view` and the
per-view `source_texture_blender --inventory --render-baseline` job do for each view, one process per step.

Phase 1, per view: open the master, bake the view (views_blender.bake_view), save the view scene copy and its
receipt exactly as `views_blender view` does, open that copy and write its inventory as the per-view job does
(same file, so the same source_scene and paths; with the view's `store`, in the stored form of inventory_store),
and note the copy's camera. The scene-wide inventory parts (saved appearance, material node types, surface
assignments) are computed at the first view and reused at the others while the views are static
(source_texture_blender.SceneParts).
Phase 2: open the master once, give it each view's camera from its copy and render, with Cycles persistent data
so the scene is synchronised to the GPU once; nothing is saved after a render. The session's CUDA context lasts
from the first render until persistent data is switched off after the last, so the GPU lock is kept across the
renders (gpu_execution.render_lock): on an Exclusive_Process GPU another process's render fails meanwhile.

  blender -b MASTER [--python-expr <configure_gpu>] --python batch_views_blender.py -- SPEC.json
SPEC: {source_file, report, views: [{slot, frame, scene, result, store?}]}
REPORT: per slot the steps done (scene, inventory, render) with seconds and how its scene-wide inventory parts
were obtained (scene_wide: computed, reused or the reason they were computed), rewritten after each step.
"""
import json
from pathlib import Path
import sys
import time

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.appearance.appearance_blender import render  # noqa: E402
from aha3d.appearance.source_texture_blender import SceneParts, inventory  # noqa: E402
from aha3d.io import file_record, write  # noqa: E402
from aha3d.procedural.materials_blender import FrozenInlineFootprints  # noqa: E402
from aha3d.video_input.views_blender import bake_view  # noqa: E402

CAMERA = ('location', 'rotation_quaternion', 'scale')
OPTICS = ('lens', 'shift_x', 'shift_y')


def main():
    spec = json.loads(Path(sys.argv[sys.argv.index('--') + 1]).read_text())
    master = bpy.data.filepath
    report = dict(master=master, views={}, phases={})
    note = lambda: write(spec['report'], report)
    cameras = {}
    parts = SceneParts()
    start = time.time()
    for view in spec['views']:
        t, slot, scene_path = time.time(), str(view['slot']), Path(view['scene'])
        if scene_path.exists():
            raise ValueError('Output exists: ' + str(scene_path))
        if bpy.data.filepath != master:
            bpy.ops.wm.open_mainfile(filepath=master)
        scene_path.parent.mkdir(parents=True, exist_ok=True)
        bake_view(view['frame'])
        bpy.ops.wm.save_as_mainfile(filepath=str(scene_path), copy=True)
        write(Path(str(scene_path) + '.json'), dict(mode='view', frame=view['frame'], source=master,
                                                    source_file=spec['source_file'], out=str(scene_path),
                                                    out_file=file_record(scene_path)))
        report['views'][slot] = dict(scene=round(time.time() - t, 1)); note()
        t = time.time()
        bpy.ops.wm.open_mainfile(filepath=str(scene_path))
        scene = bpy.context.scene
        how = inventory(scene, view['result'], render_baseline=False, store=view.get('store'), parts=parts)
        cam = scene.camera
        cameras[slot] = dict(mode=cam.rotation_mode, **{k: tuple(getattr(cam, k)) for k in CAMERA},
                             **{k: getattr(cam.data, k) for k in OPTICS},
                             aspect=(scene.render.pixel_aspect_x, scene.render.pixel_aspect_y))
        report['views'][slot].update(inventory=round(time.time() - t, 1), scene_wide=how); note()
    report['phases']['views_and_inventories'] = round(time.time() - start, 1)
    start = time.time()
    bpy.ops.wm.open_mainfile(filepath=master)
    scene = bpy.context.scene
    cam = scene.camera
    cam.data.animation_data_clear(); cam.animation_data_clear()
    footprints = FrozenInlineFootprints(scene)
    scene.render.use_persistent_data = True
    try:
        for view in spec['views']:
            t, slot, values = time.time(), str(view['slot']), cameras[str(view['slot'])]
            cam.rotation_mode = values['mode']
            for key in CAMERA:
                setattr(cam, key, values[key])
            for key in OPTICS:
                setattr(cam.data, key, values[key])
            scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = values['aspect']
            scene.frame_start = scene.frame_end = view['frame']
            scene.frame_set(view['frame'])
            cam['source_video_view_frame'] = view['frame']
            footprints.update(scene)
            render(scene, Path(view['result']) / 'render.png')
            report['views'][slot]['render'] = round(time.time() - t, 1); note()
    finally:
        # Free the persistent Cycles session before the process releases its GPU lock.
        scene.render.use_persistent_data = False
    report['phases']['renders'] = round(time.time() - start, 1); note()


if __name__ == '__main__':
    main()

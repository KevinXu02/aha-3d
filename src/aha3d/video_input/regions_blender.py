"""Planned pixel regions of several keyframe views of one master candidate in one Blender process
(appearance.render_regions).

Each view's camera is the master's camera at its timeline frame with the recorded intrinsics (video_camera.set_frame,
as views_blender.bake_view does), made static. Every region is rendered with Cycles persistent data, cropped to the
region, and written to its own PNG; a view's smaller frame (appearance.small_frame) is rendered whole at its
resolution_percentage first. Nothing is saved. The session's CUDA context lasts from the first render until
persistent data is switched off after the last, so the GPU lock is kept across the renders (gpu_execution.render_lock),
as in batch_views_blender.

  blender -b MASTER [--python-expr <configure_gpu>] --python regions_blender.py -- SPEC.json
SPEC: {report, views: [{slot, frame, regions: [[x0, y0, x1, y1], ...], out: [one PNG path per region],
                         small: null or {percentage, out}}]}
(pixels, top-left origin, x1 and y1 exclusive). REPORT: per slot the regions rendered and their seconds.
"""
import json
from pathlib import Path
import sys
import time

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.appearance.appearance_blender import render  # noqa: E402
from aha3d.io import write  # noqa: E402
from aha3d.procedural.materials_blender import FrozenInlineFootprints  # noqa: E402
from aha3d.video_input import camera as video_camera  # noqa: E402


def main():
    spec = json.loads(Path(sys.argv[sys.argv.index('--') + 1]).read_text())
    scene = bpy.context.scene
    cam, settings = scene.camera, scene.render
    if cam is None or cam.name != video_camera.CAMERA_NAME or not (cam.animation_data and cam.animation_data.action):
        raise ValueError('A master scene with the animated source video camera is required')
    percentage = settings.resolution_percentage
    width, height = settings.resolution_x * percentage // 100, settings.resolution_y * percentage // 100
    cameras = {}
    for view in spec['views']:
        video_camera.set_frame(scene, view['frame'])
        cameras[view['slot']] = (cam.matrix_world.copy(), cam.data.lens, cam.data.shift_x, cam.data.shift_y,
                                 settings.pixel_aspect_x, settings.pixel_aspect_y)
    cam.data.animation_data_clear()
    cam.animation_data_clear()
    cam.rotation_mode = 'QUATERNION'
    report = dict(master=bpy.data.filepath, size=[width, height], views={})
    footprints = FrozenInlineFootprints(scene)
    settings.use_persistent_data = True
    try:
        for view in spec['views']:
            matrix, lens, shift_x, shift_y, aspect_x, aspect_y = cameras[view['slot']]
            cam.matrix_world = matrix
            cam.data.lens, cam.data.shift_x, cam.data.shift_y = lens, shift_x, shift_y
            settings.pixel_aspect_x, settings.pixel_aspect_y = aspect_x, aspect_y
            scene.frame_start = scene.frame_end = view['frame']
            scene.frame_set(view['frame'])
            started = time.time()
            if view.get('small'):
                settings.use_border = False
                settings.resolution_percentage = view['small']['percentage']
                footprints.update(scene)
                render(scene, Path(view['small']['out']))
                settings.resolution_percentage = percentage
            footprints.update(scene)
            settings.use_border = settings.use_crop_to_border = True
            for (x0, y0, x1, y1), out in zip(view['regions'], view['out']):
                # Blender truncates border * size to whole pixels; the half pixel keeps exactly [x0, x1) x [y0, y1).
                settings.border_min_x, settings.border_max_x = (x0 + .5) / width, (x1 + .5) / width
                settings.border_min_y, settings.border_max_y = (height - y1 + .5) / height, (height - y0 + .5) / height
                render(scene, Path(out))
            report['views'][str(view['slot'])] = dict(regions=len(view['regions']), seconds=round(time.time() - started, 1))
            write(spec['report'], report)
    finally:
        # Frees Cycles' persistent session and its CUDA context before the GPU lock is released (batch_views_blender).
        settings.use_persistent_data = False


if __name__ == '__main__':
    main()

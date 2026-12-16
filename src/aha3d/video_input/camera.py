"""Animated source camera from calibrated per-frame poses and intrinsics.

Each pose is keyed at its source frame on the Blender timeline. When only a
shared calibration is available, the camera uses the median focal length.
"""
from contextlib import contextmanager
import math
import json

import bpy
import numpy as np
from mathutils import Matrix, Quaternion

from aha3d.io import read
from aha3d.blender.workbench import preview_raster as set_preview_raster
from aha3d.video_input.frames import intrinsics, source_intrinsics, timeline_end  # noqa: F401

CAMERA_NAME = 'Source video camera'
CV_TO_BLENDER = np.diag([1., -1., -1., 1.])


def fcurves(obj):
    """F-curves of an object's action across the legacy and layered (4.4+) action APIs."""
    action = obj.animation_data.action
    if hasattr(action, 'layers'):
        if not action.layers:
            return []
        from bpy_extras import anim_utils
        bag = anim_utils.action_get_channelbag_for_slot(action, obj.animation_data.action_slot)
        return list(bag.fcurves) if bag else []
    return list(action.fcurves)


def video_camera(scene, cameras_json, frames_json):
    """Create the animated camera; returns per-key records [(timeline_frame, K, c2w)]."""
    cameras, frames = read(cameras_json), read(frames_json)
    if len(cameras['frames']) != len(frames['frames']):
        raise ValueError('Camera and keyframe counts differ')
    w, h = frames['size_wh']
    calibrated = cameras.get('calibration_mode') == 'per_frame'
    calib = intrinsics(cameras, (w, h)) if not calibrated else dict(mode='per_frame')
    if not calibrated and calib['principal_offset_px'] > 1.:
        raise ValueError('Pi3X principal point is not centred; the shared camera assumes it is')
    data = bpy.data.cameras.new(CAMERA_NAME)
    cam = bpy.data.objects.new(CAMERA_NAME, data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    short = min(w, h)
    data.sensor_fit = 'VERTICAL' if w >= h else 'HORIZONTAL'
    data.sensor_width = data.sensor_height = 24.
    data.lens = calib.get('focal_px', 50.) * 24. / short
    data.shift_x = data.shift_y = 0.
    data.clip_start, data.clip_end = .02, 200.
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = w, h, 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.
    indexed = frames.get('source_kind') in ('posed_rgb_sequence', 'unposed_rgb_sequence')
    photo = frames.get('source_kind') == 'image'
    fps = None if (indexed or photo) and frames.get('source_fps') is None else float(frames['source_fps'])
    if fps is not None:
        if not math.isfinite(fps) or fps <= 0: raise ValueError('Invalid source video frame rate')
        scene.render.fps = max(1, round(fps))
        scene.render.fps_base = scene.render.fps / fps
    if photo:
        scene['source_timing_kind'] = 'Single photograph; no playback rate'
    elif indexed:
        scene['source_timing_kind'] = ('Indexed still views; capture timing unknown; values are ordinal only'
            if frames.get('source_kind') == 'unposed_rgb_sequence' else
            'Indexed still views; capture timestamps retained separately; Blender playback is not capture timing')
    scene.frame_start, scene.frame_end = 1, timeline_end(frames)
    cam.rotation_mode = 'QUATERNION'
    previous, keys = None, []
    for slot, (record, frame) in enumerate(zip(cameras['frames'], frames['frames'])):
        if record['source_frame'] != frame['source_frame']:
            raise ValueError('Camera and keyframe order differ')
        c2w = np.asarray(record['c2w'], float)
        matrix = Matrix((c2w @ CV_TO_BLENDER).tolist())
        location, rotation, _ = matrix.decompose()
        if previous is not None and previous.dot(rotation) < 0:
            rotation = Quaternion([-x for x in rotation])
        previous = rotation
        cam.location, cam.rotation_quaternion = location, rotation
        t = frame['timeline_frame']
        cam.keyframe_insert('location', frame=t)
        cam.keyframe_insert('rotation_quaternion', frame=t)
        key = dict(slot=frame['slot'], timeline_frame=t, c2w=c2w.tolist())
        if 'timestamp_seconds' in frame: key['timestamp_seconds'] = frame['timestamp_seconds']
        if calibrated:
            k = np.asarray(source_intrinsics(cameras, (w, h), slot), float)
            fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
            data.sensor_fit = 'HORIZONTAL'; data.sensor_width = 32
            data.lens = fx * 32 / w
            data.shift_x = (w / 2 - cx) / w
            data.shift_y = (cy - h / 2) / w * fx / fy
            scene.render.pixel_aspect_x = float(max(1., fy / fx))
            scene.render.pixel_aspect_y = float(max(1., fx / fy))
            for prop in ('lens', 'shift_x', 'shift_y'):
                data.keyframe_insert(prop, frame=t)
            key['K'] = k.tolist()
        keys.append(key)
    for curve in fcurves(cam):
        for point in curve.keyframe_points:
            if curve.data_path == 'rotation_quaternion':
                point.interpolation = 'LINEAR'
            else:
                point.interpolation = 'BEZIER'
                point.handle_left_type = point.handle_right_type = 'AUTO_CLAMPED'
        curve.update()
    if calibrated:
        for owner in (data,):
            for curve in fcurves(owner):
                for point in curve.keyframe_points:
                    point.interpolation = 'LINEAR'
        cam['source_calibration_json'] = json.dumps([dict(frame=k['timeline_frame'], K=k['K']) for k in keys])
    cam['source_video_camera'] = (('Pi3X inferred per-frame intrinsics' if frames.get('source_kind') == 'unposed_rgb_sequence'
        else 'Recorded per-frame intrinsics') if calibrated else 'Pi3X keyed; fixed median intrinsics; short-side sensor fit')
    set_frame(scene, keys[0]['timeline_frame'])
    K = source_intrinsics(cameras, (w, h), 0)
    return dict(K=K, size_wh=[w, h], fps=fps, keys=keys, intrinsics=calib,
                timing_mode='image' if photo else ('indexed_sequence_stills' if indexed else 'source_video'))


def evaluated(scene, frame):
    """K and OpenCV c2w of the scene camera at a timeline frame, at the current raster."""
    set_frame(scene, frame)
    return current_camera(scene)


def current_camera(scene, size=None):
    """Read the evaluated camera without resetting the timeline or reapplying source intrinsics."""
    dg = bpy.context.evaluated_depsgraph_get()
    camera = scene.camera.evaluated_get(dg)
    r = scene.render
    w, h = size or (round(r.resolution_x * r.resolution_percentage / 100),
                    round(r.resolution_y * r.resolution_percentage / 100))
    p = camera.calc_matrix_camera(dg, x=w, y=h, scale_x=r.pixel_aspect_x, scale_y=r.pixel_aspect_y)
    K = [[w * .5 * p[0][0], 0, w * .5 * (1 - p[0][2])], [0, h * .5 * p[1][1], h * .5 * (1 + p[1][2])], [0, 0, 1]]
    c2w = np.asarray(camera.matrix_world) @ CV_TO_BLENDER
    return np.asarray(K), c2w


def set_frame(scene, frame, *, subframe=0.0):
    """Apply recorded K too: Blender render pixel aspect is not animatable."""
    scene.frame_set(frame, subframe=subframe)
    cam = scene.camera
    if cam is None or not cam.get('source_calibration_json') or cam.get('source_video_view_frame') is not None:
        return
    records = json.loads(cam['source_calibration_json'])
    frame += subframe
    times = [r['frame'] for r in records]
    upper = min(int(np.searchsorted(times, frame)), len(times) - 1)
    lower = max(0, upper - 1)
    ratio = float(np.clip((frame - times[lower]) / max(1, times[upper] - times[lower]), 0, 1))
    k = (1 - ratio) * np.asarray(records[lower]['K']) + ratio * np.asarray(records[upper]['K'])
    w, h = scene.render.resolution_x, scene.render.resolution_y
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    cam.data.lens = fx * 32 / w
    cam.data.shift_x = (w / 2 - cx) / w
    cam.data.shift_y = (cy - h / 2) / w * fx / fy
    scene.render.pixel_aspect_x = float(max(1., fy / fx))
    scene.render.pixel_aspect_y = float(max(1., fx / fy))


def check(scene, keys, K, tolerance_m=1e-3, tolerance_deg=.05):
    """Largest key pose and intrinsic deviations of the saved camera; raises above tolerance."""
    worst = dict(translation_m=0., rotation_deg=0., focal_rel=0., principal_error_px=0.)
    for key in keys:
        k, c2w = evaluated(scene, key['timeline_frame'])
        target = np.asarray(key['c2w'])
        worst['translation_m'] = max(worst['translation_m'], float(np.linalg.norm(c2w[:3, 3] - target[:3, 3])))
        # ||R1 - R2||_F = 2 sqrt(2) sin(theta / 2); stable for small angles, unlike acos of the trace.
        chord = np.linalg.norm(c2w[:3, :3] - target[:3, :3]) / (2 * math.sqrt(2))
        worst['rotation_deg'] = max(worst['rotation_deg'], math.degrees(2 * math.asin(min(1., chord))))
        expected = np.asarray(key.get('K', K))
        worst['focal_rel'] = max(worst['focal_rel'], abs(k[0][0] / expected[0][0] - 1), abs(k[1][1] / expected[1][1] - 1))
        worst['principal_error_px'] = max(worst['principal_error_px'], abs(k[0, 2] - expected[0, 2]), abs(k[1, 2] - expected[1, 2]))
    if worst['translation_m'] > tolerance_m or worst['rotation_deg'] > tolerance_deg or worst['focal_rel'] > 1e-3 or worst['principal_error_px'] > .01:
        raise ValueError('Saved camera does not reproduce the Pi3X keys: %s' % worst)
    return worst


@contextmanager
def preview_raster(scene, size=None):
    """Size a single still after evaluating its native camera, then restore the scene."""
    render = scene.render
    w, h = render.resolution_x, render.resolution_y
    percentage = render.resolution_percentage
    ax, ay = render.pixel_aspect_x, render.pixel_aspect_y
    try:
        set_preview_raster(render, size)
        yield
    finally:
        render.resolution_x, render.resolution_y = w, h
        render.resolution_percentage = percentage
        render.pixel_aspect_x, render.pixel_aspect_y = ax, ay


def render_frames(scene, frames, out, prefix='render'):
    """Render timeline frames to OUT/<prefix>_NNNNNN.png using a calibrated geometry preview raster."""
    from pathlib import Path
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    scene.render.image_settings.file_format = 'PNG'
    for frame in frames:
        set_frame(scene, frame)
        path = out / ('%s_%06d.png' % (prefix, frame - 1))
        scene.render.filepath = str(path)
        with preview_raster(scene):
            bpy.ops.render.render(write_still=True)
        paths.append(str(path))
    return paths

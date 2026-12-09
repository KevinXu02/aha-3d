"""Camera calibration and animation keys shared by scene tools."""
from fractions import Fraction

import bpy
import numpy as np
from mathutils import Matrix

from aha3d.workflow.preflight import pixel_aspect_pair


def linear_keys(id_block):
    action = id_block.animation_data.action
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    for key in curve.keyframe_points:
                        key.interpolation = 'LINEAR'


def camera_matrices(scene, depsgraph):
    if scene.render.use_border:
        raise ValueError('Disable render border before exporting full-frame camera calibration')
    camera = scene.camera.evaluated_get(depsgraph)
    if camera.data.type != 'PERSP':
        raise ValueError('Camera exporter currently supports perspective cameras only')
    width = int(scene.render.resolution_x * scene.render.resolution_percentage / 100)
    height = int(scene.render.resolution_y * scene.render.resolution_percentage / 100)
    p = np.array(camera.calc_matrix_camera(depsgraph, x=width, y=height,
        scale_x=scene.render.pixel_aspect_x, scale_y=scene.render.pixel_aspect_y))
    k = np.array([[p[0, 0]*width/2, 0, (1-p[0, 2])*width/2],
                  [0, p[1, 1]*height/2, (1+p[1, 2])*height/2], [0, 0, 1]])
    # OpenCV camera: +X right, +Y down, +Z forward.
    world_to_cv = np.diag([1., -1., -1., 1.]) @ np.array(camera.matrix_world.normalized().inverted())
    return k, world_to_cv, width, height, camera.data.clip_start, camera.data.clip_end



def bake_camera(scene, cache, t, size):
    with np.load(cache, allow_pickle=False) as z:
        poses, K = z['c2w'], z['K']
        if len(poses) != t['frames'] or len(K) != t['frames'] or not np.array_equal(z['image_size'], size):
            raise ValueError('Camera sample count or raster differs from camera timeline')
        if not np.isfinite(poses).all() or not np.isfinite(K).all():
            raise ValueError('Nonfinite camera cache')
        if not np.allclose(np.diff(z['time_seconds']), 1 / float(Fraction(t['fps'])), atol=1e-7):
            raise ValueError('Camera cache cadence differs from camera timeline')
    if not np.allclose(K[:, 0, 1], 0) or not np.allclose(K[:, 1, 0], 0):
        raise ValueError('Blender perspective camera cannot represent skew')
    cam = bpy.data.objects.new('Workflow reference camera', bpy.data.cameras.new('Workflow reference camera'))
    scene.collection.objects.link(cam); scene.camera = cam
    cam.rotation_mode = 'QUATERNION'; cam.data.sensor_fit = 'HORIZONTAL'; cam.data.sensor_width = 36
    cam.data.clip_start = .035; cam.data.clip_end = 150
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.resolution_percentage = 100; scene.render.use_border = False
    aspect = float(np.median(K[:, 0, 0] / K[:, 1, 1]))
    # Each axis is clamped to [1,200]; y=ratio silently failed for ratios below 1.
    scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = pixel_aspect_pair(aspect)
    aspect = scene.render.pixel_aspect_y / scene.render.pixel_aspect_x
    width, height = size
    previous = None
    for frame, pose, k in zip(range(t['start'], t['end'] + 1), poses, K):
        mat = Matrix((pose @ np.diag([1, -1, -1, 1])).tolist())
        quat = mat.to_quaternion()
        if previous is not None and previous.dot(quat) < 0:
            quat.negate()
        previous = quat.copy()
        cam.location = mat.translation; cam.rotation_quaternion = quat
        cam.keyframe_insert('location', frame=frame); cam.keyframe_insert('rotation_quaternion', frame=frame)
        cam.data.lens = k[0, 0] * 36 / width
        cam.data.shift_x = (width / 2 - k[0, 2]) / width
        cam.data.shift_y = (k[1, 2] - height / 2) * aspect / width
        for prop in ('lens', 'shift_x', 'shift_y'):
            cam.data.keyframe_insert(prop, frame=frame)
    linear_keys(cam); linear_keys(cam.data)
    for marker in scene.timeline_markers:
        if marker.camera:
            marker.camera = cam
    return aspect


def camera_check(scene, cache, t, size, policy):
    with np.load(cache, allow_pickle=False) as z:
        poses, intrinsics = z['c2w'], z['K']
    if len(poses) != t['frames']:
        raise ValueError('Camera count changed')
    pose_error = intrinsic_error = 0.
    for i, frame in enumerate(range(t['start'], t['end'] + 1)):
        scene.frame_set(frame)
        k, rt, width, height, *_ = camera_matrices(scene, bpy.context.evaluated_depsgraph_get())
        if [width, height] != size or not np.isfinite(k).all() or not np.isfinite(rt).all():
            raise ValueError('Invalid evaluated camera or output raster')
        pose_error = max(pose_error, float(np.abs(np.linalg.inv(rt)-poses[i]).max()))
        intrinsic_error = max(intrinsic_error, float(np.abs(k-intrinsics[i]).max()))
    result = dict(frames_checked=t['frames'], maximum_c2w_element_error=pose_error,
        maximum_K_element_error_px=intrinsic_error, pixel_aspect_policy='fixed median fx/fy; keyed lens and shifts',
        pixel_aspect_xy=[scene.render.pixel_aspect_x, scene.render.pixel_aspect_y])
    if pose_error > policy.get('camera_pose_tolerance', 1e-4) or intrinsic_error > policy.get('intrinsics_tolerance_px', 2.):
        raise ValueError(f'Camera representation exceeds configured tolerance: {result}')
    return result

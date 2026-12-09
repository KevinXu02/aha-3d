"""Read two saved scenes and compare transient evaluated semantic-root records.

No scene is saved, no rendering/model/inference is performed, and no GPU lock
is acquired. Projection uses source OpenCV c2w: +Z forward, +X right, +Y down.
"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from aha3d.io import file_record, read, write
from aha3d.video_input.bounds_projection import project_box

UNOWNED = '__unowned_renderable__:'


def exact_records(scene):
    """Reuse the existing numeric producer, including unowned mesh geometry.

    Temporary in-memory tags give otherwise unowned renderables private keys.
    They are restored immediately and neither input scene is ever saved.
    """
    from aha3d.video_input.geometry_support.shell_runner import root_geometry
    renderable = {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'}
    unsupported = {'CURVES', 'VOLUME', 'POINTCLOUD', 'GPENCIL', 'GREASEPENCIL'}
    temporary = []
    for obj in scene.objects:
        if obj.type in unsupported:
            raise ValueError('root_geometry cannot certify this renderable type: ' + obj.type)
        if obj.get('instance_id') and str(obj['instance_id']).startswith(UNOWNED):
            raise ValueError('Reserved unowned-geometry identity prefix')
        if obj.type not in renderable:
            continue
        owner = obj
        while owner and not owner.get('instance_id'):
            owner = owner.parent
        if owner is None:
            temporary.append((obj, 'instance_id' in obj, obj.get('instance_id')))
    try:
        for obj, _, _ in temporary:
            obj['instance_id'] = UNOWNED + obj.name
        return root_geometry(scene)
    finally:
        for obj, existed, value in temporary:
            if existed:
                obj['instance_id'] = value
            else:
                del obj['instance_id']


def world_bounds(rows):
    points = []
    for row in rows:
        matrix, geometry = np.asarray(row[2], dtype=float), row[5]
        if geometry and geometry[0]:
            vertices = np.asarray(geometry[0], dtype=float)
            points.append(vertices @ matrix[:3, :3].T + matrix[:3, 3])
    if not points:
        return None  # Empty/light-only roots still have exact tracked transforms.
    points = np.concatenate(points)
    if not np.isfinite(points).all():
        raise ValueError('Nonfinite evaluated geometry cannot be compared')
    return [points.min(axis=0).tolist(), points.max(axis=0).tolist()]


def union_bounds(bounds):
    bounds = [b for b in bounds if b is not None]
    if not bounds:
        return None
    values = np.asarray(bounds)
    return [values[:, 0].min(axis=0).tolist(), values[:, 1].max(axis=0).tolist()]


def project_bounds(bounds, world_to_camera, K, size, margin=2.0):
    """Project the evaluated world bounds into the source view used for the change report."""
    projected = project_box(bounds, world_to_camera, K, size, margin)
    return projected.bbox_xyxy if projected else None


def near(a, b, margin):
    return a is not None and b is not None and all(
        a[0][i] <= b[1][i] + margin and b[0][i] <= a[1][i] + margin for i in range(3))


def overlap(a, b):
    return a is not None and b is not None and (
        a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3])


def _is_static_scene(scene):
    import bpy
    from aha3d.video_input import camera
    # Source video cameras keyframe transforms (Object) and per-frame intrinsics
    # (Camera data-block) while room geometry stays static. Admit only those
    # known channels, with no drivers, NLA tracks, children, or instance_id keys.
    parented = {obj.parent for obj in bpy.data.objects if obj.parent is not None}
    cam_obj_paths = {'location', 'rotation_euler', 'rotation_quaternion', 'rotation_axis_angle', 'scale'}
    cam_data_paths = {'lens', 'shift_x', 'shift_y'}

    def tracked(obj):
        while obj is not None:
            if 'instance_id' in obj:
                return True
            obj = obj.parent
        return False

    # Include dependency IDs outside the scene and embedded shader node trees.
    for block in bpy.data.user_map():
        for owner in (block, getattr(block, 'node_tree', None)):
            animation = getattr(owner, 'animation_data', None)
            if not animation or not (animation.action or animation.drivers or animation.nla_tracks):
                continue
            if animation.drivers or animation.nla_tracks:
                return False
            if (isinstance(owner, bpy.types.Object) and owner.type == 'CAMERA'
                    and owner not in parented and not tracked(owner)
                    and all(fc.data_path in cam_obj_paths for fc in camera.fcurves(owner))):
                continue
            if (isinstance(owner, bpy.types.Camera)
                    and all(fc.data_path in cam_data_paths for fc in camera.fcurves(owner))):
                continue
            return False
    if scene.rigidbody_world or bpy.app.handlers.frame_change_pre or bpy.app.handlers.frame_change_post:
        return False
    # Only admit known frame-independent modifiers. Constraints can transmit
    # motion from other objects into evaluated root records.
    static_modifiers = {'BEVEL', 'WEIGHTED_NORMAL', 'SOLIDIFY', 'SUBSURF', 'TRIANGULATE', 'WELD', 'DECIMATE'}
    return not any(obj.constraints or obj.particle_systems
                   or (obj.pose and any(bone.constraints for bone in obj.pose.bones))
                   or any(mod.type not in static_modifiers for mod in obj.modifiers)
                   for obj in bpy.data.objects)


def snapshot(record, frames, views, size, margin):
    import bpy
    if file_record(record['scene']) != record['scene_file']:
        raise ValueError('Input scene metadata changed before comparison')
    bpy.ops.wm.open_mainfile(filepath=record['scene'], load_ui=False)
    scene = bpy.context.scene
    from aha3d.video_input import camera
    calibration=read(record['camera'])
    camera.check(scene,calibration['keys'],calibration['K'])
    identities = [obj['instance_id'] for obj in scene.objects if obj.get('instance_id')]
    if len(identities) != len(set(identities)):
        raise ValueError('Duplicate semantic-root instance_id')
    by_frame, bounds_by_frame, unique_rows = {}, {}, {}
    static = frames and _is_static_scene(scene)
    for frame in frames[:1] if static else frames:
        scene.frame_set(frame)
        rows = exact_records(scene)
        # Static rooms commonly repeat across every source view. Retain only
        # unique exact records per root, rather than dozens of full mesh copies.
        frame_bounds = {}
        for identity, value in rows.items():
            choices = unique_rows.setdefault(identity, [])
            match = next((state for state in choices if state[0] == value), None)
            if match is None:
                match = (value, world_bounds(value))
                choices.append(match)
            rows[identity], frame_bounds[identity] = match
        by_frame[frame] = rows
        bounds_by_frame[frame] = frame_bounds
    if static:
        by_frame = dict.fromkeys(frames, rows)
        bounds_by_frame = dict.fromkeys(frames, frame_bounds)
    identities = set().union(*(rows.keys() for rows in by_frame.values()))
    bounds = {i: union_bounds(rows.get(i) for rows in bounds_by_frame.values()) for i in identities}
    projections = {}
    for view in views:
        inverse = np.linalg.inv(view['c2w'])
        frame_bounds = bounds_by_frame[view['timeline_frame']]
        projections[str(view['slot'])] = {i: project_bounds(frame_bounds.get(i), inverse, view['K'], size, margin)
                                          for i in identities}
    return by_frame, bounds, projections


def run(spec, out):
    frames = sorted({1, *(view['timeline_frame'] for view in spec['views'])})
    before, before_bounds, before_projection = snapshot(spec['before'], frames, spec['views'], spec['size'], spec['projection_margin_px'])
    after, after_bounds, after_projection = snapshot(spec['after'], frames, spec['views'], spec['size'], spec['projection_margin_px'])
    all_ids = set(before_bounds) | set(after_bounds)
    unowned = {i for i in all_ids if i.startswith(UNOWNED)}
    changed_unowned = sorted(i[len(UNOWNED):] for i in unowned
        if any(before[f].get(i) != after[f].get(i) for f in frames))
    before_ids, after_ids = set(before_bounds) - unowned, set(after_bounds) - unowned
    added, removed = sorted(after_ids - before_ids), sorted(before_ids - after_ids)
    modified = sorted(i for i in before_ids & after_ids if any(before[f].get(i) != after[f].get(i) for f in frames))
    changed = sorted(set(added + removed + modified)); shell = set(spec['shell_ids'])
    changed_shell = sorted((set(changed) & shell) | (shell - (before_ids & after_ids)))
    affected = {}
    swept = {i: union_bounds([before_bounds.get(i), after_bounds.get(i)])
             for i in before_ids | after_ids}
    for identity in sorted((before_ids | after_ids) - set(changed) - shell):
        spatial, projected, slots = set(), set(), set()
        for target in changed:
            if near(swept.get(target), swept.get(identity), spec['world_margin']):
                spatial.add(target)
            for slot in before_projection:
                if any(overlap(a, b)
                       for a in (before_projection[slot].get(target), after_projection[slot].get(target))
                       for b in (before_projection[slot].get(identity), after_projection[slot].get(identity))):
                    projected.add(target); slots.add(int(slot))
        if spatial or projected:
            affected[identity] = dict(world_near_ids=sorted(spatial), projected_overlap_ids=sorted(projected), slots=sorted(slots))
    result = dict(changed_ids=changed, modified_ids=modified, added_ids=added, removed_ids=removed,
        shell_unchanged=not changed_shell, changed_shell_ids=changed_shell,
        affected_neighbors=sorted(affected), neighbor_reasons=affected,
        world_aabbs={i: dict(before=before_bounds.get(i), after=after_bounds.get(i), swept=swept[i]) for i in sorted(before_ids | after_ids)},
        projected_bboxes=dict(before=before_projection, after=after_projection),
        compared_frames=frames, slots=[v['slot'] for v in spec['views']],
        world_margin=spec['world_margin'], projection_margin_px=spec['projection_margin_px'],
        before_candidate_id=spec['before']['candidate_id'], after_candidate_id=spec['after']['candidate_id'],
        ownership_valid=not changed_unowned, changed_unowned_objects=changed_unowned,
        unchanged_unowned_objects=sorted(i[len(UNOWNED):] for i in unowned
                                        if i[len(UNOWNED):] not in changed_unowned),
        comparison='Exact shell_runner.root_geometry rows: names/types, evaluated mesh vertices/topology, world matrices and render/view visibility. Sampled at common frame1 plus fixed source coverage frames.',
        neighbor_policy='Union of swept before/after world AABB proximity and source-camera before/after projected AABB overlap; conservative and may over-invalidate. No occlusion inference.',
        appearance_tracked=False,
        untracked='Materials/shaders and light-data appearance settings are untracked. Static unowned renderables are reported; changing/adding/removing them fails semantic ownership. Renderable types unsupported by root_geometry fail closed. No appearance immutability or source-fidelity claim.')
    write(Path(out) / 'worker.json', result)
    return result


if __name__ == '__main__':
    request, out = sys.argv[sys.argv.index('--') + 1:]
    run(read(request), out)

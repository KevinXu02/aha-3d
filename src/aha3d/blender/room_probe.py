"""Export evaluated camera geometry once. Blender also supplies the CPU fallback."""
from time import monotonic

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from aha3d.appearance.source_texture_blender import instance_key, render_instance_visibility
from aha3d.io import write
from .placement_check import evaluated_parts


def export_mesh(scene, out):
    visible = render_instance_visibility(scene, bpy.context.evaluated_depsgraph_get())
    vertices, faces, names, roots, bounds, counts, yaw = [], [], [], [], [], [], []
    offset = 0
    # A mesh can occur through multiple collection paths at the same transform.
    # Keep authored scene order deterministic for coincident surfaces.
    order = {obj.name:i for i,obj in enumerate(scene.objects)}
    parts = (p for p in evaluated_parts(scene) if visible.pop(instance_key(p['original'], p['matrix']), False))
    for part in sorted(parts, key=lambda p: order.get(p['name'], len(order))):
        v, f = part['v'].astype('f'), part['f'].astype('i')
        vertices.append(v)
        faces.append(f + offset)
        offset += len(v)
        counts.append(len(f))
        names.append(part['name'])
        roots.append(part['id'])
        axis = part['root'].matrix_world.col[0]
        yaw.append(np.arctan2(axis.y, axis.x))
        bounds.append([v.min(0), v.max(0)])
    np.savez(out / 'mesh.npz', vertices=np.vstack(vertices or [np.empty((0, 3), 'f')]),
             faces=np.vstack(faces or [np.empty((0, 3), 'i')]),
             parts=np.repeat(np.arange(len(names), dtype='i'), counts or np.empty(0, 'i')),
             roots=np.asarray(roots, str), names=np.asarray(names, str), yaw=yaw,
             bounds=np.asarray(bounds, 'f').reshape(-1, 2, 3))
    return dict(frame=scene.frame_current, scale=scene.unit_settings.scale_length,
                parts=len(names), triangles=sum(counts))


def _cast(tree, origins, directions, limit):
    ids = np.full(len(directions), -1, 'i')
    t = np.full(len(ids), np.nan, 'f')
    for j, (o, d) in enumerate(zip(np.broadcast_to(origins, directions.shape), directions)):
        ray = Vector(d)
        length = ray.length
        if length:
            _, _, idx, distance = tree.ray_cast(Vector(o), ray / length, limit)
            if idx is not None:
                ids[j], t[j] = idx, distance / length
    return ids, t


def _target_cast(vertices, faces):
    tree = BVHTree.FromPolygons(vertices.tolist(), faces.tolist(), all_triangles=True)
    return lambda o, d: _cast(tree, o, d, 1e30)[1]


def cast_bvh(mesh, jobs, out):
    start = monotonic()
    with np.load(mesh) as data:
        tree = BVHTree.FromPolygons(data['vertices'].tolist(), data['faces'].tolist(), all_triangles=True)
    built = monotonic()
    for i, path in enumerate(jobs):
        with np.load(path) as job:
            origins, directions, limit = job['origins'], job['directions'], float(job['max_m'])
        ids, t = _cast(tree, origins, directions, limit)
        np.savez(out / f'{i}.npz', ids=ids, t=t)
    return dict(build=(built-start)*1000, cast=(monotonic()-built)*1000)


def probe(scene, spec, out):
    if 'fits' in spec:
        from aha3d.video_input.review_fit import fit_targets

        def jobs():
            for path in spec['fits']:
                with np.load(path) as job:
                    yield job

        result = dict(rows=fit_targets(spec['mesh'], jobs(), _target_cast))
    elif 'jobs' in spec:
        result = cast_bvh(spec['mesh'], spec['jobs'], out)
    else:
        if 'frame' in spec:
            scene.frame_set(spec['frame'])
        from aha3d.video_input.adaptive_blender import static_room
        result = export_mesh(scene, out)
        result['static'] = static_room(scene, include_render_handlers=False)
        if spec.get('world_from_frame') is not None:
            from aha3d.video_input.diagnostic_layout_blender import extract
            result['layout'] = extract(np.linalg.inv(spec['world_from_frame']))
    write(out / 'worker.json', result)

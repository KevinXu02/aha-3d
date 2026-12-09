"""Run one fixed-pipeline author script in background Blender.

The model writes only `def build(ctx)`. This runner owns what every bounded
author used to rewrite: the exact source camera, the renderer contract, the
semantic-root check, packing, saving, the source-view render and a numeric
summary of the saved scene that the program turns into review evidence.

blender -b -t 8 --python-exit-code 1 --python author_runner.py -- --script S --context C --out DIR
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import re
import sys

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.core.author import camera, make_material, projected_texture  # noqa: E402
from aha3d.blender import roomkit  # noqa: E402
from aha3d.blender.semantics import tag_root  # noqa: E402
from aha3d.blender.workbench import neutral, preview_raster  # noqa: E402
from aha3d.blender.furniture_symmetry import furniture_frame, finish as finish_furniture
from aha3d.io import file_record, now, read, write  # noqa: E402

GEOMETRY = ('MESH', 'CURVE', 'SURFACE', 'FONT', 'META')


class Context:
    """What build(ctx) receives; the camera and renderer are already fixed."""

    def __init__(self, scene, K, c2w, spec):
        self.scene, self.K, self.c2w = scene, np.asarray(K), np.asarray(c2w)
        self.size, self.photo, self.version = tuple(spec['size']), spec['photo'], spec['version']
        self.project_root = spec['project_root']


def renderer(scene, size):
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 16
    scene.cycles.seed = 0
    scene.cycles.use_denoising = True
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 8
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'


def owner(obj):
    while obj is not None:
        if obj.get('instance_id'):
            return obj
        obj = obj.parent
    return None


def summary(scene, K, c2w, size):
    """Per-root world bounds and source-view pixel bounds (clipped to the image, not occlusion-aware).

    in_view_fraction is the share of the root's vertices inside the image."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    w, h = size
    rotation, origin = c2w[:3, :3], c2w[:3, 3]
    rows, untagged = {}, []
    for obj in scene.objects:
        if obj.type not in GEOMETRY:
            continue
        root = owner(obj)
        if root is None:
            untagged.append(obj.name)
            continue
        row = rows.setdefault(root['instance_id'], dict(
            id=root['instance_id'], semantic_class=root.get('semantic_class'), asset_id=root.get('asset_id'), parts=0,
            lo=np.full(3, np.inf), hi=np.full(3, -np.inf), px_lo=np.full(2, np.inf), px_hi=np.full(2, -np.inf),
            vertices=0, in_view=0))
        row['parts'] += 1
        evaluated = obj.evaluated_get(depsgraph)
        try:
            mesh = evaluated.to_mesh()
        except RuntimeError:
            continue
        if mesh is None:
            continue
        co = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get('co', co)
        edges = np.empty(len(mesh.edges) * 2, dtype=np.int64)
        mesh.edges.foreach_get('vertices', edges)
        matrix = np.asarray(evaluated.matrix_world)
        evaluated.to_mesh_clear()
        if not len(co):
            continue
        world = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
        row['lo'], row['hi'] = np.minimum(row['lo'], world.min(0)), np.maximum(row['hi'], world.max(0))
        local = (world - origin) @ rotation          # OpenCV camera axes: right, down, forward
        near = 1e-3
        front = local[:, 2] > near
        points = [local[front]]
        # Large faces with vertices behind the camera: add their edges' near-plane crossings.
        a, b = local[edges.reshape(-1, 2)[:, 0]], local[edges.reshape(-1, 2)[:, 1]]
        cross = (a[:, 2] > near) != (b[:, 2] > near)
        if cross.any():
            s = (near - a[cross, 2]) / (b[cross, 2] - a[cross, 2])
            points.append(a[cross] + s[:, None] * (b[cross] - a[cross]))
        points = np.concatenate(points)
        row['vertices'] += len(world)
        if len(points):
            pix = (points / points[:, 2:3]) @ K.T
            inside = (pix[:len(local[front]), 0] >= 0) & (pix[:len(local[front]), 0] < w) & \
                     (pix[:len(local[front]), 1] >= 0) & (pix[:len(local[front]), 1] < h)
            row['in_view'] += int(inside.sum())
            row['px_lo'] = np.minimum(row['px_lo'], pix[:, :2].min(0))
            row['px_hi'] = np.maximum(row['px_hi'], pix[:, :2].max(0))
    roots = []
    for row in sorted(rows.values(), key=lambda r: r['id']):
        finite = np.isfinite(row['lo']).all()
        # The projected extent clipped to the image; None when it misses the image.
        row['px_lo'], row['px_hi'] = np.maximum(row['px_lo'], 0), np.minimum(row['px_hi'], [w, h])
        seen = np.isfinite(row['px_lo']).all() and (row['px_hi'] - row['px_lo'] >= 1).all()
        roots.append(dict(id=row['id'], semantic_class=row['semantic_class'], asset_id=row['asset_id'], parts=row['parts'],
                          bbox_min=[round(float(v), 3) for v in row['lo']] if finite else None,
                          bbox_max=[round(float(v), 3) for v in row['hi']] if finite else None,
                          size=[round(float(v), 3) for v in row['hi'] - row['lo']] if finite else None,
                          projected_bbox_xyxy=[int(math.floor(row['px_lo'][0])), int(math.floor(row['px_lo'][1])),
                                               int(math.ceil(row['px_hi'][0])), int(math.ceil(row['px_hi'][1]))] if seen else None,
                          in_view_fraction=round(row['in_view'] / row['vertices'], 3) if row['vertices'] else 0.0))
    lights = [dict(name=o.name, type=o.data.type, energy=round(float(o.data.energy), 2),
                   location=[round(float(v), 3) for v in o.matrix_world.translation],
                   size=round(float(getattr(o.data, 'size', 0)), 3)) for o in scene.objects if o.type == 'LIGHT']
    bounded = [r for r in roots if r['bbox_min']]
    bounds = dict(min=[min(r['bbox_min'][k] for r in bounded) for k in range(3)],
                  max=[max(r['bbox_max'][k] for r in bounded) for k in range(3)]) if bounded else None
    return dict(roots=roots, untagged=sorted(untagged), lights=lights, bounds=bounds,
                objects=len(scene.objects), materials=len(bpy.data.materials))


def face(obj, target=None, front='-y', direction=None):
    """Turn a complete root about the vertical axis through its centre so its FRONT side faces TARGET.

    FRONT names the side of the root as built ('-y', '+y', '-x', '+x'); TARGET is a world point or another
    root, or DIRECTION a horizontal world vector. The root's origin moves to the centre of its parts (the parts
    keep their world placement), its front is recorded (aha3d.blender.orientation) and the program's facing
    guard records its final transform and checks for later changes after build()."""
    from aha3d.blender.orientation import face_towards, place_root, tag_orientation
    if not isinstance(obj, bpy.types.Object) or not obj.get('instance_id'):
        raise ValueError('face() needs a root made by root() or tag_root()')
    axis = str(front).upper().lstrip('+')
    if axis not in ('X', '-X', 'Y', '-Y'):
        raise ValueError("face(): front must be '-y', '+y', '-x' or '+x', got %r" % (front,))
    if (target is None) == (direction is None):
        raise ValueError('face(): give exactly one target (point or root) or direction')
    bpy.context.view_layer.update()

    def bounds(root):
        corners = [c.matrix_world @ Vector(v) for c in root.children_recursive if c.type in GEOMETRY for v in c.bound_box]
        if not corners:
            raise ValueError('face(): attach the parts of %s before calling face()' % root.get('instance_id', root.name))
        return (Vector([min(c[k] for c in corners) for k in range(3)]), Vector([max(c[k] for c in corners) for k in range(3)]))

    lo, hi = bounds(obj)
    if isinstance(target, bpy.types.Object):
        # Roots sit at the world origin with their parts placed in world coordinates: aim at the parts' centre.
        if target == obj:
            raise ValueError('face(): a root cannot face itself')
        tlo, thi = bounds(target)
        target = ((tlo.x + thi.x) / 2, (tlo.y + thi.y) / 2)
    children = {c: c.matrix_world.copy() for c in obj.children}
    moved = obj.matrix_world.copy()
    moved.translation = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    obj.matrix_world = moved
    bpy.context.view_layer.update()
    for child, world in children.items():
        child.matrix_world = world
    tag_orientation(obj, dict(schema_version=1, front_axis=axis, up_axis='Z', symmetry='none', origin='source_root',
                              semantic_front='generic', status='authored',
                              evidence='front side declared by the author with face() in the fixed-pipeline script'))
    if direction is not None:
        place_root(obj, facing_direction=(float(direction[0]), float(direction[1]), 0.0))
    else:
        if isinstance(target, (list, tuple, Vector)) and len(target) == 2:
            target = (target[0], target[1], moved.translation.z)
        if isinstance(target, (list, tuple, Vector)):
            target = tuple(float(v) for v in target)
        face_towards(obj, target)
    bpy.context.view_layer.update()
    obj['fixed_face_matrix'] = [float(v) for row in obj.matrix_world for v in row]
    obj['fixed_face_children_json'] = json.dumps({c.name: [float(v) for row in c.matrix_world for v in row]
                                                 for c in obj.children_recursive})
    return obj


def facing_problems(scene):
    """Roots whose world transform changed after their last face() call."""
    found = []
    for obj in scene.objects:
        saved = obj.get('fixed_face_matrix')
        if obj.get('instance_id') and saved is not None:
            current = [float(v) for row in obj.matrix_world for v in row]
            if not np.allclose(current, saved, rtol=0, atol=1e-5):
                found.append(obj['instance_id'])
                continue
            children = json.loads(obj.get('fixed_face_children_json', '{}'))
            current_children = {c.name: c for c in obj.children_recursive}
            if set(children) != set(current_children) or any(
                    not np.allclose([float(v) for row in current_children[name].matrix_world for v in row],
                                    matrix, rtol=0, atol=1e-5) for name, matrix in children.items()):
                found.append(obj['instance_id'] + ' (parts changed after face())')
    return found


def face_usage(scene):
    """Report directional roots that did not use face(); semantic front accuracy still needs visual review."""
    directional = {'chair', 'chairs', 'sofa', 'sofas', 'couch', 'couches', 'seat', 'seats', 'bed', 'beds',
                   'desk', 'desks', 'cabinet', 'cabinets', 'shelf', 'shelves', 'tv', 'television', 'televisions',
                   'appliance', 'appliances', 'sink', 'sinks', 'toilet', 'toilets'}
    roots = [o for o in scene.objects if o.get('instance_id')]
    candidates = [o for o in roots if set(re.findall(r'[a-z]+', o.get('semantic_class', '').lower())) & directional]
    return dict(directional_roots=sorted(o['instance_id'] for o in candidates),
                faced_roots=sorted(o['instance_id'] for o in roots if o.get('fixed_face_matrix') is not None),
                missing_face=sorted(o['instance_id'] for o in candidates if o.get('fixed_face_matrix') is None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--script', type=Path, required=True)
    parser.add_argument('--context', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    spec, out = read(args.context), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    size = tuple(spec['size'])
    renderer(scene, size)
    scene.world = bpy.data.worlds.new('Indoor ambient')
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes['Background']
    background.inputs[0].default_value = (.05, .05, .05, 1)
    background.inputs[1].default_value = 1.0
    K, c2w = camera(scene, spec['cameras'], list(size))
    cam = scene.camera
    pose, lens = cam.matrix_world.copy(), cam.data.lens
    random.seed(0)
    np.random.seed(0)
    ctx = Context(scene, K, c2w, spec)

    def root(identity, semantic_class):
        obj = bpy.data.objects.new(identity, None)
        scene.collection.objects.link(obj)
        return tag_root(obj, semantic_class, identity)

    def attach(obj, parent):
        """Parent a part to its root, keeping its world placement."""
        bpy.context.view_layer.update()
        obj.parent = parent
        obj.matrix_parent_inverse = parent.matrix_world.inverted()
        return obj

    def place_asset(asset_id, **kwargs):
        kwargs.setdefault('project_root', spec['project_root'])
        return roomkit.place_asset(asset_id, **kwargs)

    names = dict(bpy=bpy, np=np, math=math, random=random, Vector=Vector, Matrix=Matrix, Euler=Euler, ctx=ctx,
                 box=roomkit.box, area_light=roomkit.area_light, make_material=make_material, tag_root=tag_root,
                 root=root, attach=attach, place_asset=place_asset, furniture_frame=furniture_frame,
                 projected_texture=lambda obj: projected_texture(obj, spec['photo'], K, c2w, list(size)))
    # Optional helpers of the improved pipeline (aha3d.engine.improved sets AHA3D_AUTHOR_HELPERS).
    helpers = set(filter(None, os.environ.get('AHA3D_AUTHOR_HELPERS', '').split(',')))
    if 'face' in helpers:
        names['face'] = face
    source = args.script.read_text()
    exec(compile(source, str(args.script), 'exec'), names)
    if not callable(names.get('build')):
        raise SystemExit('FIXED_AUTHOR_ERROR: the script must define build(ctx)')
    names['build'](ctx)
    furniture = finish_furniture(scene, bake=True)
    bpy.context.view_layer.update()
    if scene.camera != cam or not np.allclose(np.asarray(cam.matrix_world), np.asarray(pose), atol=1e-6) or cam.data.lens != lens:
        raise SystemExit('FIXED_AUTHOR_ERROR: build() must not replace or move the source camera')
    renderer(scene, size)
    result = summary(scene, np.asarray(K), np.asarray(c2w), size)
    result['furniture_symmetry'] = furniture
    problems = []
    if result['untagged']:
        problems.append('geometry outside any semantic root (use root()/attach()): ' + ', '.join(result['untagged'][:25]))
    if len(result['roots']) < 3:
        problems.append('at least three semantic roots are required, found %d' % len(result['roots']))
    hidden = [r['id'] for r in result['roots'] if not r['projected_bbox_xyxy']]
    if hidden:
        problems.append('roots outside the source view (the inspection needs every root in view): %s; attach their '
                        'parts to a visible root such as room_envelope' % ', '.join(hidden))
    if 'face' in helpers:
        result['face_usage'] = face_usage(scene)
        turned = facing_problems(scene)
        if turned:
            problems.append('roots transformed after face(): %s; do not rotate or move a root after face() '
                            '(call face() last)' % ', '.join(turned))
    write(out / 'scene_summary.json', result)
    if problems:
        raise SystemExit('FIXED_AUTHOR_ERROR: ' + '; '.join(problems))
    scene['author_model'] = spec.get('model', '')
    scene['appearance_refinement'] = False
    scene['uniform_scale'] = 1.0
    scene.frame_start = scene.frame_end = 1
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(out / 'room.blend'))
    with neutral(scene):
        preview_raster(scene.render)
        scene.render.filepath = str(out / 'input_view.png')
        bpy.ops.render.render(write_still=True)
    write(out / 'authoring.json', dict(script=str(args.script), script_file=file_record(args.script), context=spec,
                                       preview_renderer='Workbench neutral studio; geometry preview only',
                                       runner_file=file_record(__file__), finished_at=now(),
                                       status='authored; source and object review required'))
    print('FIXED_AUTHOR_COMPLETE', out)


if __name__ == '__main__':
    main()

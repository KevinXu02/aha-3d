"""Program-owned Blender authoring and multi-view geometry inspection."""
import argparse
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.io import file_record, now, read, write
from aha3d.engine.author_runner import renderer, summary
from aha3d.core.author import make_material
from aha3d.blender import roomkit
from aha3d.blender.semantics import tag_root, tag_surface
from aha3d.video_input import camera
from aha3d.video_input.fixed_glazing import apply_glazing
from aha3d.blender.furniture_symmetry import furniture_frame, finish as finish_furniture
from aha3d.blender.grounding import flush_to_wall, part_clearance, place_on_support, support_height
from aha3d.blender.soft_furnishings import cloth_drape, pillow_craft
from aha3d.video_input.fixed_scene_helpers import BoxFactory,attach,cutaway
from aha3d.video_input.review_runner import diagnostic_views, neutral, placement, owner


def room_frame(layout):
    """Validate coordinate algebra, without asserting a physical gravity direction."""
    supplied = layout.get('room_frame') or {}
    world = np.asarray(supplied.get('world_from_room', np.eye(4)), dtype=float)
    if (world.shape != (4, 4) or not np.isfinite(world).all()
            or not np.allclose(world[3], [0, 0, 0, 1], atol=1e-7)
            or not np.allclose(world[:3, :3].T @ world[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(world[:3, :3]), 1., atol=1e-5)):
        raise ValueError('Authored room coordinates require a finite rigid scale-one frame')
    inverse = np.linalg.inv(world)
    if 'room_from_world' in supplied:
        declared = np.asarray(supplied['room_from_world'], dtype=float)
        if declared.shape != (4, 4) or not np.isfinite(declared).all() or not np.allclose(declared @ world, np.eye(4), atol=1e-5):
            raise ValueError('Authored room coordinate matrices must be inverses')
    # Legacy room_frame describes convenience furniture axes; structural parts
    # already live in native coordinates. Their separate embedding defines up.
    structural = layout.get('structural_frame') or {}
    embedding = np.asarray(structural.get('world_from_parts', np.eye(4)), dtype=float)
    if (embedding.shape != (4, 4) or not np.isfinite(embedding).all()
            or not np.allclose(embedding[3], [0, 0, 0, 1], atol=1e-7)
            or not np.allclose(embedding[:3, :3].T @ embedding[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(embedding[:3, :3]), 1., atol=1e-5)):
        raise ValueError('Structural part embedding requires a finite rigid scale-one frame')
    if 'parts_from_world' in structural:
        declared = np.asarray(structural['parts_from_world'], dtype=float)
        if declared.shape != (4, 4) or not np.isfinite(declared).all() or not np.allclose(declared @ embedding, np.eye(4), atol=1e-5):
            raise ValueError('Structural part coordinate matrices must be inverses')
    up = embedding[:3, 2]
    if 'working_up' in structural:
        declared = np.asarray(structural['working_up'], dtype=float)
        if declared.shape != (3,) or not np.isfinite(declared).all() or not np.allclose(declared, up, atol=1e-5):
            raise ValueError('Authored working up must match the structural part embedding')
    return dict(world_from_room=world.tolist(), room_from_world=inverse.tolist(), working_up=up.tolist())


def build(script, spec, out):
    out = Path(out)
    if out.exists():
        raise ValueError('Version output exists: ' + str(out))
    out.mkdir(parents=True)
    if spec.get("source_scene"):
        bpy.ops.wm.open_mainfile(filepath=spec["source_scene"])
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    size = tuple(spec['size'])
    renderer(scene, size)
    scene.cycles.samples = int(spec.get('render_samples', 16))
    if spec.get('source_scene'):
        info = read(spec['source_camera'])
        camera.check(scene, info['keys'], info['K'])
    else:
        scene.world = bpy.data.worlds.new('Indoor ambient')
        scene.world.use_nodes = True
        scene.world.node_tree.nodes['Background'].inputs[0].default_value = (.05, .05, .05, 1)
        info = camera.video_camera(scene, spec['cameras'], spec['frames'])
    manifest = read(spec['frames'])
    slots = spec['slots']
    anchor = slots[0]
    scene.frame_set(manifest['frames'][anchor]['timeline_frame'])
    k, pose = camera.evaluated(scene, manifest['frames'][anchor]['timeline_frame'])
    seed_roots = {}
    def no_seed(*args): raise ValueError('No RoomPlan seed was configured')
    clear_seed = remove_seed = no_seed
    shell = None
    basis = room_frame(spec['authoring_frame_layout']) if spec.get('authoring_frame_layout') else None
    if spec.get('shell_layout'):
        from aha3d.video_input.shell_blender import Shell
        from aha3d.video_input.shell_fit import load
        shell_layout = load(spec['shell_layout'])
        basis = room_frame(shell_layout)
        shell = Shell(scene, shell_layout)
    ctx = SimpleNamespace(scene=scene, K=k, c2w=pose, size=size,
                          photo=manifest['frames'][anchor]['path'], version=spec['version'],
                          project_root=spec['project_root'], frames=manifest['frames'], cameras=info['keys'],
                          world_from_room=Matrix(basis['world_from_room']) if basis else None,
                          room_from_world=Matrix(basis['room_from_world']) if basis else None,
                          working_up=Vector(basis['working_up']) if basis else None,
                          roomplan=None, seed_roots=seed_roots, retain_authored_geometry=set())
    def root(identity, semantic_class):
        if spec.get('source_scene'):
            existing = [o for o in scene.objects if o.get('instance_id') == identity]
            if len(existing) > 1: raise ValueError('Duplicate semantic root: ' + identity)
            if existing: return tag_root(existing[0], semantic_class, identity)
        if shell and identity in shell.roots:
            return shell.roots[identity]
        if identity in seed_roots:return tag_root(seed_roots[identity],semantic_class,identity)
        obj = bpy.data.objects.new(identity, None)
        scene.collection.objects.link(obj)
        return tag_root(obj, semantic_class, identity)
    def place_asset(identity, **kwargs):
        kwargs.setdefault('project_root', spec['project_root'])
        return roomkit.place_asset(identity, **kwargs)
    random.seed(0); np.random.seed(0)
    names = dict(bpy=bpy, np=np, math=math, random=random, Vector=Vector, Matrix=Matrix, Euler=Euler,
                 ctx=ctx, root=root, attach=attach, box=BoxFactory(), make_material=make_material,
                 clear_seed=clear_seed,remove_seed=remove_seed,
                 area_light=roomkit.area_light, place_asset=place_asset, tag_root=tag_root, tag_surface=tag_surface,
                 furniture_frame=furniture_frame, pillow_craft=pillow_craft, cloth_drape=cloth_drape,
                 place_on_support=place_on_support, flush_to_wall=flush_to_wall,
                 part_clearance=part_clearance, support_height=support_height)
    if shell:
        names.update(shell_opening=shell.opening, shell_material=shell.material)
    exec(compile(Path(script).read_text(), str(script), 'exec'), names)
    if not callable(names.get('build')):
        raise ValueError('The author script must define build(ctx)')
    names['build'](ctx)
    if getattr(ctx, '_soft_furnishing_failures', None):
        raise ValueError('Failed inline soft-furnishing fit: ' + ', '.join(ctx._soft_furnishing_failures))
    glazing = apply_glazing(scene)
    bpy.context.view_layer.update()
    pose_results = []
    if spec.get('pose_selection'):
        from aha3d.video_input.pose_icp_blender import apply_selected
        pose_results = apply_selected(scene, spec['pose_selection'])
    furniture = (dict(status='not_requested') if spec.get('build_only') else
        finish_furniture(scene, external_ids=[],
        targets=spec.get('furniture_symmetry_targets'), bake=True))
    shell_result = shell.finish() if shell else None
    if [o for o in scene.objects if o.type == 'CAMERA'] != [scene.camera]:
        raise ValueError('Author must preserve the single source camera')
    deviation = camera.check(scene, info['keys'], info['K'])
    renderer(scene, size); scene.cycles.samples = int(spec.get('render_samples', 16))
    views = []
    for slot in slots:
        frame = manifest['frames'][slot]['timeline_frame']
        k, pose = camera.evaluated(scene, frame)
        views.append(dict(slot=slot, **summary(scene, k, pose, size)))
    ids = {r['id'] for r in views[0]['roots']}
    if not ids or any(v['untagged'] for v in views):
        raise ValueError('Tagged semantic roots required; no untagged geometry')
    if spec.get('expected_roots') is not None and ids != set(spec['expected_roots']):
        raise ValueError('Declared and authored semantic root IDs differ: expected %s; actual %s' % (spec['expected_roots'], sorted(ids)))
    visible = {r['id'] for v in views for r in v['roots'] if r['projected_bbox_xyxy']}
    # Objects can be outside this small review subset; report rather than merge/delete them.
    result = dict(root_ids=sorted(ids), views=views, camera_deviation=deviation,
                  outside_review_views=sorted(ids - visible), visibility='frustum bounds; not occlusion-aware')
    result['furniture_symmetry'] = furniture
    if shell_result:
        result['shell'] = shell_result
    if glazing:
        result['glazing'] = glazing
    if pose_results:
        result['pose_icp'] = pose_results
    write(out / 'scene_summary.json', result)
    write(out / 'camera.json', info)
    if not spec.get('build_only') and not spec.get('asset_seed') and not spec.get('placement_in_review'):
        placement(scene, out / 'placement', physics=spec.get('placement_physics', 'auto'))
    from aha3d.video_input.scene_dependencies import capture
    capture(out)
    camera.set_frame(scene, manifest['frames'][anchor]['timeline_frame'])
    bpy.ops.wm.save_as_mainfile(filepath=str(out / 'room.blend'))
    if spec.get('asset_seed') or spec.get('build_only'):
        write(out / 'authoring.json', dict(script_file=file_record(script), context=spec))
        return result
    # These are geometry-development previews, not appearance or final renders.
    # Save the authored scene first, then restore its render settings after preview.
    with neutral(scene):
        targets = camera.render_frames(scene, [manifest['frames'][s]['timeline_frame'] for s in slots], out / 'frames')
    # Simple authored colors help distinguish adjacent objects and architecture;
    # they are diagnostic Workbench colors, not fitted materials or lighting.
    with neutral(scene, material_color=True):
        color_targets = camera.render_frames(scene, [manifest['frames'][s]['timeline_frame'] for s in slots], out / 'frames_color')
    # Independent plan/side diagnostics make camera-facing approximations easier to detect.
    probes = diagnostic_views(scene, views[0]['bounds'], out, include_color=True)
    write(out / 'authoring.json', dict(script_file=file_record(script), context=spec,diagnostic_views=probes,
          preview_renderer='Workbench neutral studio; geometry preview only',
          renders=[str(Path(p).relative_to(out)) for p in targets], render_paths_relative_to='authoring.json parent',
          color_preview_renderer='Workbench authored diffuse colors; approximate geometry preview, not final appearance',
          color_renders=[str(Path(p).relative_to(out)) for p in color_targets],
          color_preview_scene_file=file_record(out / 'room.blend'),
          color_render_file={str(Path(p).relative_to(out)): file_record(p) for p in color_targets},
          color_diagnostic_file={name: file_record(out / name) for name in ('plan_color.png', 'side_color.png')},
          runner_file=file_record(__file__), finished_at=now(), status='authored; source fidelity unaccepted'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('script', 'context', 'out'): parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    build(args.script, read(args.context), args.out)


if __name__ == '__main__':
    main()

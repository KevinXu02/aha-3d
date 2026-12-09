"""Read-only, CPU Workbench geometry evidence for a calibrated image sequence.

Background Blender entrypoint; source camera views never use diagnostic cutaways.
The saved input is never overwritten. Low-resolution ID visibility covers every
provided frame; bounded mesh/ID/solo passes cover each object's chosen view.
"""
import argparse
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.blender.workbench import neutral
from aha3d.engine.author_runner import summary
from aha3d.engine.review_images import authored_ceiling_cut, structural_root
from aha3d.io import file_record, read, write
from aha3d.preview_size import blender_preview_size
from aha3d.video_input import camera
from aha3d.video_input.bounds_projection import project_box
from aha3d.video_input.fixed_scene_helpers import cutaway
from aha3d.video_input.geometry_review import best_views, render_slots
from aha3d.video_input.surface_depth_blender import GEOMETRY, first_surface_index, first_surfaces, owner

def static_geometry(scene):
    """Conservatively allow BVH reuse in a camera-only, statically modified room."""
    static_modifiers = {'BEVEL', 'WEIGHTED_NORMAL', 'SOLIDIFY', 'SUBSURF', 'TRIANGULATE', 'WELD', 'DECIMATE'}
    animated_objects = any(obj.animation_data or obj.constraints or obj.particle_systems
                           or getattr(obj.data, 'animation_data', None)
                           or getattr(obj.data, 'shape_keys', None)
                           or any(m.type not in static_modifiers for m in obj.modifiers)
                           for obj in bpy.data.objects if obj != scene.camera)
    animated_materials = any(m.animation_data or getattr(m.node_tree, 'animation_data', None)
                             for m in bpy.data.materials)
    return not (animated_objects or animated_materials)


def render(scene, path, size=None):
    scene.render.image_settings.file_format, scene.render.image_settings.color_mode = 'PNG', 'RGB'
    scene.render.filepath = str(path)
    with camera.preview_raster(scene, size):
        bpy.ops.render.render(write_still=True)


def diagnostic_views(scene, bounds, out, *, include_color=False):
    """Plan and oblique side probes under neutral lighting, with reversible architecture cutaways."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    original = scene.camera
    original_aspect = scene.render.pixel_aspect_x, scene.render.pixel_aspect_y
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.
    centre = (np.asarray(bounds['min']) + np.asarray(bounds['max'])) / 2
    extent = max(np.ptp(np.asarray([bounds['min'], bounds['max']]), axis=0).max(), 1.)
    data = bpy.data.cameras.new('P2 inspection'); data.type = 'ORTHO'
    probe = bpy.data.objects.new(data.name, data); scene.collection.objects.link(probe)
    result = {}
    try:
        scene.camera = probe
        with neutral(scene):
            for label, offset in [('plan', (0, 0, 2)), ('side', (2, -2, 1))]:
                probe.location = Vector(centre + extent * np.array(offset))
                probe.rotation_euler = (Vector(centre) - probe.location).to_track_quat('-Z', 'Y').to_euler()
                bpy.context.view_layer.update()
                corners = np.array([probe.matrix_world.inverted() @ Vector((x, y, z))
                    for x in (bounds['min'][0], bounds['max'][0]) for y in (bounds['min'][1], bounds['max'][1])
                    for z in (bounds['min'][2], bounds['max'][2])])
                aspect = scene.render.resolution_x * scene.render.pixel_aspect_x / (scene.render.resolution_y * scene.render.pixel_aspect_y)
                data.sensor_fit, data.ortho_scale = 'HORIZONTAL', float(1.15 * max(np.ptp(corners[:, 0]), np.ptp(corners[:, 1]) * aspect))
                with cutaway(scene, label, probe.location, centre) as hidden:
                    render(scene, out / (label + '.png'))
                    if include_color:
                        with neutral(scene, material_color=True):
                            render(scene, out / (label + '_color.png'))
                    result[label] = dict(hidden_architecture=hidden, renderer='Workbench neutral studio',
                                         exposure=0, policy='Inspection-only cutaway; saved scene and source views unchanged',
                                         color_preview=(label + '_color.png') if include_color else None)
    finally:
        scene.camera = original
        scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = original_aspect
        bpy.data.objects.remove(probe, do_unlink=True); bpy.data.cameras.remove(data)
    write(out / 'diagnostic_views.json', result)
    return result


def placement(scene, out, *, physics='auto'):
    from aha3d.blender.placement_check import check
    from aha3d.placement.report import write_report
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    result = check(dict(frame=scene.frame_current, physics=physics))
    write_report(out, result)
    return result


def id_pixels(path, roots, palette):
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        arr = np.empty(len(image.pixels), dtype=np.float32); image.pixels.foreach_get(arr)
        rgb = np.rint(arr.reshape(-1, 4)[:, :3] * 255).astype(np.int16)
        return {r: int(np.all(abs(rgb - np.array(palette[r])) <= 2, axis=1).sum()) for r in roots}
    finally:
        bpy.data.images.remove(image)


def projected(row, k, pose, size):
    p = project_box((row['bbox_min'], row['bbox_max']), np.linalg.inv(pose), k, size)
    if p is None or p.area < 1:
        return None, 0.
    lo, hi = p.bbox_xyxy[:2], p.bbox_xyxy[2:]
    box = [int(math.floor(v)) for v in lo] + [int(math.ceil(v)) for v in hi]
    return box, p.in_view_share


def build_review(scene, spec, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    frames = spec['frames']; source = scene.camera
    camera.set_frame(scene, frames[0]['timeline_frame'])
    size = (scene.render.resolution_x, scene.render.resolution_y)
    scene.render.resolution_percentage = 100
    k, pose = camera.evaluated(scene, frames[0]['timeline_frame'])
    static = summary(scene, k, pose, size)
    if static['untagged']:
        raise ValueError('Review found untagged scene geometry: ' + str(static['untagged']))
    roots = [r['id'] for r in static['roots']]
    root_indices = {identity: i for i, identity in enumerate(roots)}
    depth_slots = set(spec.get('depth_slots', ()))
    depth_candidates = set(spec.get('depth_candidate_slots', ()))
    if len(roots) > 1023:
        raise ValueError('P1 ID palette supports at most 1023 semantic roots')
    palette = {root: ((i + 1) % 32 * 8, (i + 1) // 32 * 8, 200) for i, root in enumerate(roots)}
    objects = [o for o in scene.objects if o.type in GEOMETRY and not o.hide_render]
    colors = {o: o.color[:] for o in objects}
    for obj in objects:
        root = owner(obj)
        rgb = palette[root['instance_id']] if root else (0, 0, 0)
        obj.color = (*[v / 255 for v in rgb], 1.)
    placement(scene, out / 'placement', physics=spec.get('placement_physics', 'auto'))
    coverage = []
    try:
        low = out / 'visibility'; low.mkdir()
        depth_out = out / 'depth_samples'
        depth_index = None
        if depth_candidates:
            depth_out.mkdir()
            if static_geometry(scene):
                depth_index = first_surface_index(scene, root_indices)
        width = min(size[0], int(spec.get('coverage_width', 240)))
        visibility_size = blender_preview_size(width, max(1, round(width * size[1] / size[0])))
        with neutral(scene, flat=True):
            for frame in frames:
                slot = frame['slot']
                # Calibration is expressed in the ORIGINAL raster. Apply lens,
                # shift and nonanimatable pixel aspect there before downsampling.
                scene.render.resolution_x, scene.render.resolution_y = size
                k, pose = camera.evaluated(scene, frame['timeline_frame'])
                if slot in depth_candidates:
                    np.savez_compressed(depth_out / ('slot_%06d.npz' % slot),
                                        **first_surfaces(scene, size, k, pose, root_indices, index=depth_index))
                path = low / ('slot_%06d.png' % slot); render(scene, path, visibility_size)
                pixels = id_pixels(path, roots, palette)
                projections = {r['id']: projected(r, k, pose, size) for r in static['roots']}
                shares = {identity: result[1] for identity, result in projections.items()}
                coverage.append(dict(slot=slot, source_frame=frame['source_frame'], source_path=frame['path'],
                                     boxes={identity: result[0] for identity, result in projections.items()},
                                     visible_pixels=pixels,
                                     scores={r: round(pixels[r] * math.sqrt(shares[r]), 4) for r in roots}))
        selected = best_views(coverage, roots, spec.get('source_boxes'),
                              source_quality=spec.get('source_quality'))
        scene.render.resolution_x, scene.render.resolution_y = size
        diagnostic_views(scene, static['bounds'], out)
        # Use one common top-camera mapping, optionally supplied by a source-only reference render.
        bounds = static['bounds']; lo, hi = np.array(bounds['min']), np.array(bounds['max'])
        top = spec.get('top') or dict(centre=((lo[:2] + hi[:2]) / 2).tolist(),
                                    extent=float(max(hi[:2] - lo[:2]) * 1.1), size=900, cut_z=float(hi[2] - .3))
        top = dict(top, size=blender_preview_size(top['size'], top['size'])[0])
        clip = authored_ceiling_cut(static['roots'], top['cut_z'])
        top_cam = bpy.data.objects.new('P2 top', bpy.data.cameras.new('P2 top'))
        scene.collection.objects.link(top_cam)
        top_cam.data.type, top_cam.data.ortho_scale = 'ORTHO', top['extent']
        top_cam.data.clip_start, top_cam.data.clip_end = 50., 1000.
        top_cam.location = (top['centre'][0], top['centre'][1], clip + 50.)
        scene.camera = top_cam
        source_aspect = scene.render.pixel_aspect_x, scene.render.pixel_aspect_y
        scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.
        scene.render.resolution_x = scene.render.resolution_y = top['size']
        saved = {o: o.hide_render for o in objects}
        structure = {r['id'] for r in static['roots'] if structural_root(r['id'], r['semantic_class'])}
        for o in objects:
            if owner(o) is None or owner(o)['instance_id'] in structure:
                o.hide_render = True
        with neutral(scene):
            render(scene, out / 'mesh_top.png')
        with neutral(scene, flat=True):
            render(scene, out / 'id_top.png')
            for root in roots:
                for obj in objects:
                    obj.hide_render = owner(obj) is None or owner(obj)['instance_id'] != root
                render(scene, out / ('solo_top_%s.png' % root))
        for obj, hidden in saved.items():
            obj.hide_render = hidden
        scene.camera = source
        scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = source_aspect
        bpy.data.objects.remove(top_cam, do_unlink=True)
        scene.render.resolution_x, scene.render.resolution_y = size
        frames_by_slot = {f['slot']: f for f in frames}
        for slot in render_slots(selected, spec.get('overview_slots', [])):
            frame = frames_by_slot[slot]; camera.set_frame(scene, frame['timeline_frame'])
            folder = out / ('slot_%06d' % slot); folder.mkdir()
            with neutral(scene):
                render(scene, folder / 'mesh_source.png')
            with neutral(scene, flat=True):
                render(scene, folder / 'id_source.png')
                for root, chosen in selected.items():
                    if chosen['slot'] != slot:
                        continue
                    for obj in objects:
                        obj.hide_render = owner(obj) is None or owner(obj)['instance_id'] != root
                    render(scene, folder / ('solo_source_%s.png' % root))
                    # Keep the same calibrated preview raster. This isolated pass
                    # exposes shape even when the full-scene object is occluded.
                    with neutral(scene):
                        render(scene, folder / ('solo_clay_%s.png' % root))
                    for obj, hidden in saved.items():
                        obj.hide_render = hidden
            k, pose = camera.evaluated(scene, frame['timeline_frame'])
            if slot in depth_slots:
                np.savez_compressed(folder / 'first_surfaces.npz', **first_surfaces(scene, size, k, pose, root_indices))
            view_roots = []
            for row in static['roots']:
                box, share = projected(row, k, pose, size)
                view_roots.append(dict(row, projected_bbox_xyxy=box, in_view_fraction=share))
            forward = source.matrix_world.to_quaternion() @ Vector((0, 0, -1))
            for name in ['id_top.png', *['solo_top_%s.png' % r for r, chosen in selected.items() if chosen['slot'] == slot]]:
                (folder / name).symlink_to('../' + name)
            write(folder / 'views.json', dict(roots=roots, palette=palette, source_size=list(size), render_size=list(blender_preview_size(*size)),
                camera=dict(location=list(source.matrix_world.translation), forward=list(forward), angle_x=source.data.angle_x),
                top=dict(top, clip_z=clip, structure=sorted(structure))))
            write(folder / 'summary.json', dict(slot=slot, roots=view_roots))
        write(out / 'render_manifest.json', dict(roots=roots, palette=palette, selected=selected, coverage=coverage,
              source_size=list(size), render_size=list(blender_preview_size(*size)), static_summary=static, top=dict(top, clip_z=clip),
              renderer='Workbench fixed neutral studio; exposure=0 gamma=1',
              isolated_clay='same calibrated preview raster; other roots hidden', source_saved=False))
    finally:
        scene.camera = source
        scene.render.resolution_x, scene.render.resolution_y = size
        for obj, color in colors.items():
            obj.color = color
        for obj in objects:
            obj.hide_render = False
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True); parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pairs-only', action='store_true')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    spec = read(args.spec)
    scene = bpy.context.scene
    if args.pairs_only:
        args.out.mkdir(parents=True, exist_ok=True)
        clay_slots = set(spec.get('clay_slots', [row['slot'] for row in spec['frames']]))
        depth_slots = set(spec.get('depth_slots', ()))
        size = (scene.render.resolution_x, scene.render.resolution_y)
        roots = {identity: i for i, identity in enumerate(spec.get('roots', ()))}
        tree = first_surface_index(scene, roots) if depth_slots and static_geometry(scene) else None
        with neutral(scene):
            clay_size = blender_preview_size(*size, 700)
            for row in spec['frames']:
                camera.set_frame(scene, row['timeline_frame'])
                slot = row['slot']
                if slot in depth_slots:
                    scene.render.resolution_percentage = 100
                    k, pose = camera.evaluated(scene, row['timeline_frame'])
                    np.savez_compressed(args.out / ('depth_%06d.npz' % slot),
                                        **first_surfaces(scene, size, k, pose, roots, index=tree))
                if slot in clay_slots:
                    render(scene, args.out / ('slot_%06d.png' % slot), clay_size)
    else:
        build_review(scene, spec, args.out)
    print('VIDEO_REVIEW_RENDER_DONE', args.out, flush=True)


if __name__ == '__main__':
    main()

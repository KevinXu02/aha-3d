"""Background Blender worker for bounded, independently callable room operations."""
from pathlib import Path
import sys
import os
import math
from contextlib import contextmanager

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.io import file_snapshot, read, write
from aha3d.video_input import camera, review_runner, surface_depth_blender as surface
from aha3d.video_input.pose_icp_blender import camera_record


def roots(scene):
    result = {}
    for obj in scene.objects:
        identity = obj.get('instance_id')
        if identity:
            if identity in result:
                raise ValueError('Duplicate semantic root: ' + identity)
            result[identity] = obj
    return result


def frame_camera(scene, size, view):
    """Check the saved camera at its calibrated source raster, then output the requested diagnostic raster.

    Rounded output dimensions can scale the two axes by slightly different factors.
    """
    render = scene.render
    if '_diagnostic_native_aspect' in scene:
        render.pixel_aspect_x, render.pixel_aspect_y = scene['_diagnostic_native_aspect']
        del scene['_diagnostic_native_aspect']
    source = view['source_wh']
    scale = np.asarray(size, float) / source
    scene.render.resolution_x, scene.render.resolution_y = source
    scene.render.resolution_percentage = 100
    k, pose = camera.evaluated(scene, view['timeline_frame'])
    native = np.diag([*1 / scale, 1.]) @ np.asarray(view['K'])
    if not (np.allclose(k, native, atol=.03) and np.allclose(pose, view['c2w'], atol=2e-4)):
        raise ValueError('Saved camera differs from calibrated source at slot %s' % view['slot'])
    render.resolution_x, render.resolution_y = size
    if scale[0] != scale[1]:
        scene['_diagnostic_native_aspect'] = [render.pixel_aspect_x, render.pixel_aspect_y]
        ratio = render.pixel_aspect_x / render.pixel_aspect_y * scale[1] / scale[0]
        render.pixel_aspect_x, render.pixel_aspect_y = max(1., ratio), max(1., 1 / ratio)
    return np.asarray(view['K']), pose


def check_render_camera(scene, size, view):
    k, pose = camera.current_camera(scene, size)
    if not (np.allclose(k, view['K'], atol=.03) and np.allclose(pose, view['c2w'], atol=2e-4)):
        raise ValueError('Render changed the calibrated camera at slot %s' % view['slot'])


def static_object(obj):
    """Check for animation or deformation on the object and its data."""
    return not (
        obj.type in {'GPENCIL', 'GREASEPENCIL', 'VOLUME', 'POINTCLOUD', 'ARMATURE'}
        or (obj.type == 'FONT' and getattr(obj, 'instance_type', None) == 'VERTS')
        or obj.animation_data or obj.constraints or obj.particle_systems
        or getattr(obj, 'rigid_body', None) is not None
        or (getattr(obj, 'parent', None) is not None
            and getattr(obj, 'parent_type', None) in {'BONE', 'BONE_RELATIVE', 'ARMATURE'})
        or getattr(obj.data, 'animation_data', None) or getattr(obj.data, 'shape_keys', None)
        or any(mod.type not in {'BEVEL', 'WEIGHTED_NORMAL', 'SOLIDIFY', 'SUBSURF',
                                'TRIANGULATE', 'WELD', 'DECIMATE'} for mod in obj.modifiers)
    )


def static_scene_settings(scene, *, include_render_handlers=True):
    handlers = getattr(getattr(bpy, 'app', None), 'handlers', None)
    names = ('frame_change_pre', 'frame_change_post', 'depsgraph_update_pre', 'depsgraph_update_post')
    if include_render_handlers:
        names += ('render_init', 'render_pre', 'render_post', 'render_write',
                  'render_complete', 'render_cancel', 'render_stats')
    if any(getattr(handlers, name, None) for name in names):
        return False
    if (getattr(scene, 'animation_data', None) is not None
            or getattr(scene, 'background_set', None) is not None):
        return False
    return not any(mat.animation_data or getattr(mat.node_tree, 'animation_data', None)
                   for mat in bpy.data.materials)


def static_room(scene, *, include_render_handlers=True):
    """Check scene objects and their dependencies before reusing evaluated geometry."""
    if not static_scene_settings(scene, include_render_handlers=include_render_handlers):
        return False

    scene_collection = getattr(scene, 'collection', None)
    if scene_collection is None:
        objects = [obj for obj in scene.objects
                   if obj.type != 'CAMERA' or getattr(obj, 'instance_collection', None) is not None]
    else:
        objects = []
        scene_collections = [scene_collection]
        seen_scene_collections = set()
        while scene_collections:
            collection = scene_collections.pop()
            if collection in seen_scene_collections:
                continue
            seen_scene_collections.add(collection)
            if getattr(collection, 'animation_data', None) is not None:
                return False
            objects.extend(obj for obj in collection.objects
                           if obj.type != 'CAMERA' or getattr(obj, 'instance_collection', None) is not None)
            scene_collections.extend(collection.children)

    # Traverse instanced collections separately so their cameras are checked too.
    collections = []
    seen_objects = set()
    seen_collections = set()
    while objects or collections:
        if collections:
            collection = collections.pop()
            if collection in seen_collections:
                continue
            seen_collections.add(collection)
            if getattr(collection, 'animation_data', None) is not None:
                return False
            objects.extend(collection.objects)
            collections.extend(collection.children)
            continue

        obj = objects.pop()
        if obj in seen_objects:
            continue
        seen_objects.add(obj)
        if obj.type == 'CAMERA':
            if obj.animation_data or obj.constraints or getattr(obj, 'rigid_body', None) is not None:
                return False
        elif not static_object(obj):
            return False

        if obj.parent is not None:
            if obj.type == 'CAMERA' and obj.parent_type in {'BONE', 'BONE_RELATIVE', 'ARMATURE'}:
                return False
            objects.append(obj.parent)

        if (collection := obj.instance_collection) is not None:
            collections.append(collection)

        for dep_attr in ('bevel_object', 'taper_object', 'follow_curve'):
            if (dep := getattr(obj.data, dep_attr, None)) is not None:
                objects.append(dep)

    return True


def root_metadata(scene, objects):
    """Classify assemblies from verified descendants, never from an EMPTY root."""
    rows = {identity: dict(descendant_types=set(), geometry_objects=set(), descendants=set())
            for identity in objects}
    def collect(source, obj):
        root = review_runner.owner(source)
        if root is None or root['instance_id'] not in rows:
            return
        row = rows[root['instance_id']]
        row['descendants'].add(obj.name)
        row['descendant_types'].add(obj.type)
        if obj.type in review_runner.GEOMETRY | {'VOLUME', 'POINTCLOUD', 'CURVES', 'GPENCIL', 'GREASEPENCIL'}:
            row['geometry_objects'].add(obj.name)
    for obj in scene.objects:
        collect(obj, obj)
    for instance in bpy.context.evaluated_depsgraph_get().object_instances:
        source = instance.parent.original if instance.is_instance and instance.parent else instance.object.original
        collect(source, instance.object.original)
    return {identity: dict(root_kind=('geometry' if row['geometry_objects'] else
                    'non_geometric' if 'LIGHT' in row['descendant_types'] and
                    row['descendant_types'] <= {'EMPTY', 'LIGHT'} else 'missing_geometry'),
                descendant_types=sorted(row['descendant_types']),
                descendant_count=len(row['descendants']),
                geometry_object_count=len(row['geometry_objects']),
                classification='Verified semantic descendants and evaluated instances')
            for identity, row in rows.items()}


def feature_edges(scene, selected, angle_degrees=25., max_edges=2_000_000):
    """Same boundary/crease definition as mesh_xray.extract_edges, with instances.

    Uses the same render-instance membership/ownership as the first-surface BVH.
    Hidden/rear edges are retained; this export has no per-view depth test.
    """
    import bmesh
    from aha3d.appearance.source_texture_blender import instance_key, render_instance_visibility
    dg = bpy.context.evaluated_depsgraph_get()
    visible = render_instance_visibility(scene, dg)
    pieces, ranges, total = [], [], 0
    for instance in dg.object_instances:
        obj, matrix = instance.object, instance.matrix_world.copy()
        if obj.type not in review_runner.GEOMETRY or not visible.get(instance_key(obj, matrix), False):
            continue
        source = instance.parent.original if instance.is_instance and instance.parent else obj.original
        root = review_runner.owner(source)
        if root is None or root['instance_id'] not in selected:
            continue
        mesh = obj.to_mesh()
        if mesh is None:
            continue
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh); bm.transform(matrix); bm.normal_update()
            segments = [[tuple(vertex.co) for vertex in edge.verts] for edge in bm.edges
                        if len(edge.link_faces) != 2
                        or edge.calc_face_angle(0) >= np.deg2rad(angle_degrees)]
            array = np.asarray(segments, np.float32).reshape(-1, 2, 3)
            array = array[np.isfinite(array).all(axis=(1, 2)) &
                          (np.linalg.norm(array[:, 1] - array[:, 0], axis=1) > 1e-10)]
            ranges.append(dict(object_name=source.name, root_id=str(root['instance_id']),
                               start=total, stop=total + len(array)))
            pieces.append(array); total += len(array)
            if total > max_edges:
                raise ValueError('Feature-edge budget exceeded; increase max_edges, never silently subsample')
        finally:
            bm.free(); obj.to_mesh_clear()
    return (np.concatenate(pieces) if pieces else np.empty((0, 2, 3), np.float32),
            dict(feature_edges=total, edge_ranges=ranges, edge_angle_degrees=angle_degrees,
                 policy='Complete evaluated world boundary/nonmanifold and crease edges; render-visible instances; no depth test'))


def edit(scene, spec, out, objects):
    before = camera_record(scene)
    matrices = {identity: obj.matrix_world.copy() for identity, obj in objects.items()}
    for item in spec['transforms']:
        obj = objects[item['id']]
        pivot = Vector(item.get('pivot_m', matrices[item['id']].translation))
        rotation = Matrix.Rotation(np.deg2rad(item.get('yaw_deg', 0)), 4, 'Z')
        delta = Matrix.Translation(Vector(item.get('translation_m', (0, 0, 0))) + pivot)
        obj.matrix_world = delta @ rotation @ Matrix.Translation(-pivot) @ matrices[item['id']]
    bpy.context.view_layer.update()
    changed = {identity for identity, obj in objects.items()
               if not np.allclose(obj.matrix_world, matrices[identity], rtol=0, atol=1e-6)}
    requested = {item['id'] for item in spec['transforms']}
    if changed - requested or camera_record(scene) != before:
        raise ValueError('Transform changes undeclared roots or saved camera calibration')
    if not changed:
        raise ValueError('Requested transforms produce no change')
    bpy.ops.wm.save_as_mainfile(filepath=str(out / 'room.blend'), relative_remap=True)
    write(out / 'worker.json', dict(changed_ids=sorted(changed)))


def used_materials(scene):
    return {slot.material.name: slot.material for obj in scene.objects
            for slot in obj.material_slots if slot.material is not None}


def linked_node(socket, require_color=False):
    """Follow only a single direct link and transparent reroute nodes."""
    seen = set()
    while socket.is_linked:
        if len(socket.links) != 1:
            return None
        link = socket.links[0]
        node = link.from_node
        if node.mute:
            return None
        if node.type != 'REROUTE':
            if require_color and link.from_socket.type != 'RGBA':
                return None
            return node
        if node.as_pointer() in seen:
            return None
        seen.add(node.as_pointer())
        socket = node.inputs[0]
    return None


def constant_base_color(material):
    if not material.use_nodes or material.node_tree is None:
        return None, 'viewport_non_node_material'
    tree = material.node_tree
    if tree.animation_data is not None:
        return None, 'viewport_animated_node_tree'
    outputs = [node for node in tree.nodes
               if node.type == 'OUTPUT_MATERIAL' and node.is_active_output]
    if len(outputs) != 1:
        return None, 'viewport_no_unique_active_output'
    if outputs[0].mute:
        return None, 'viewport_muted_active_output'
    shader = linked_node(outputs[0].inputs['Surface'])
    if shader is None or shader.type != 'BSDF_PRINCIPLED':
        return None, 'viewport_surface_not_direct_principled'
    base = shader.inputs['Base Color']
    if base.is_linked:
        color_node = linked_node(base, require_color=True)
        if color_node is not None and color_node.type == 'RGB':
            value, source = color_node.outputs[0].default_value, 'principled_linked_rgb_constant'
        elif color_node is not None and color_node.type == 'VALTORGB':
            value = color_node.color_ramp.evaluate(.5)
            source = 'procedural_palette_midpoint_approximation'
        else:
            return None, 'viewport_base_color_not_supported_constant_or_palette'
    else:
        value, source = base.default_value, 'principled_base_color_constant'
    color = tuple(float(channel) for channel in value)
    if len(color) != 4 or any(not math.isfinite(c) or c < 0 or c > 1 for c in color):
        return None, 'viewport_constant_outside_supported_rgba_range'
    return color, source


@contextmanager
def basic_material_colors(scene, enabled):
    """Temporarily expose actual constant node colors to Workbench, then restore."""
    originals, rows = [], []
    try:
        for name, material in sorted(used_materials(scene).items()):
            before = tuple(material.diffuse_color)
            color, source = constant_base_color(material) if enabled else (None, 'gray_mode_no_override')
            if color is not None:
                originals.append((material, before))
                material.diffuse_color = color
            rows.append(dict(material=name, source=source, viewport_rgba_before=list(before),
                             workbench_rgba=list(material.diffuse_color)))
        yield dict(applied=enabled, materials=rows,
                   applied_override_count=len(originals),
                   extracted_constant_count=sum(row['source'].startswith('principled_') for row in rows),
                   extracted_palette_approximation_count=sum(row['source'] == 'procedural_palette_midpoint_approximation' for row in rows),
                   viewport_fallback_count=sum(row['source'].startswith('viewport_') for row in rows),
                   limitation='Only active-output Surface directly connected to Principled (through reroutes), with unlinked constant Base Color, linked RGB constant, or direct Color Ramp palette midpoint at factor 0.5. Palette midpoint is an approximation, not evaluated spatial texture. Muted nodes, image textures, groups, mixed shaders, animated node trees and unsupported values retain saved viewport colors. No semantic colors invented; no spatial shader, texture, lighting or PBR evaluation.')
    finally:
        for material, color in originals:
            material.diffuse_color = color


def render_preview(scene, spec, out, rows):
    """Select a diagnostic or shader preview without saving the source scene."""
    if spec['style'] == 'material':
        return render_material_preview(scene, spec, out, rows)
    from aha3d.blender.workbench import graphics_metadata, neutral

    if spec['style'] != 'clay':
        raise ValueError('Geometry preview requires clay; use material for a shader preview')
    mode = spec['diagnostic_mode']
    if mode not in ('material', 'gray'):
        raise ValueError('Geometry diagnostic_mode must be material or gray')
    source = Path(bpy.data.filepath)
    before = file_snapshot(source)
    old_compositing, old_sequencer = scene.render.use_compositing, scene.render.use_sequencer
    try:
        scene.render.use_compositing = scene.render.use_sequencer = False
        with basic_material_colors(scene, mode == 'material') as extraction, neutral(scene, material_color=mode == 'material'):
            for view in spec['views']:
                frame_camera(scene, spec['size'], view)
                scene.render.resolution_percentage = spec.get('percent', 100)
                review_runner.render(scene, out / ('slot_%06d.png' % view['slot']))
                check_render_camera(scene, spec['size'], view)
            renderer = dict(policy='atomic_workbench_geometry_v1', mode=mode,
                engine=scene.render.engine, color_type=scene.display.shading.color_type,
                aa=scene.display.render_aa, raytracing=False, shader_materials=False,
                geometry_evidence=True,
                color_source='Authored constant Base Color/RGB, palette midpoint approximation, or saved viewport fallback' if mode == 'material' else 'Uniform middle gray',
                CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
                LIBGL_ALWAYS_SOFTWARE=os.environ.get('LIBGL_ALWAYS_SOFTWARE'))
            renderer.update(graphics_metadata())
    finally:
        scene.render.use_compositing, scene.render.use_sequencer = old_compositing, old_sequencer
    if file_snapshot(source) != before:
        raise ValueError('Saved source scene changed during geometry preview')
    write(out / 'worker.json', dict(purpose='geometry_diagnostic', roots=rows, renderer=renderer, basic_color_extraction=extraction,
        scene_saved=False, source_scene_unchanged=True, material_overrides_restored=True,
        source_preservation='Opened saved scene in background; exact source cameras checked before and after render; no save'))


def render_material_preview(scene, spec, out, rows):
    """Authored shaders/lights with admitted GPU Cycles or explicitly configured hardware EEVEE."""
    from aha3d.blender.rendering import configure_render
    if spec['engine'] not in ('cycles', 'eevee') or spec.get('diagnostic_mode') is not None:
        raise ValueError('Material preview requires an explicit shader renderer, without diagnostic_mode')
    graphics = None
    if spec['engine'] == 'eevee':
        import gpu
        graphics = dict(vendor=gpu.platform.vendor_get(), renderer=gpu.platform.renderer_get())
        if 'nvidia' not in (graphics['vendor'] + ' ' + graphics['renderer']).lower():
            raise RuntimeError('EEVEE material preview requires the admitted NVIDIA GPU context; software fallback is disabled')
    source = Path(bpy.data.filepath)
    before = file_snapshot(source)
    color = dict(view_transform=scene.view_settings.view_transform, look=scene.view_settings.look,
                 exposure=scene.view_settings.exposure, gamma=scene.view_settings.gamma)
    overrides = [(layer, layer.material_override) for layer in scene.view_layers]
    compositing, sequencer = scene.render.use_compositing, scene.render.use_sequencer
    try:
        # Preserve authored color management. Clear transient clay overrides in
        # this process only so the saved mesh materials are actually evaluated.
        renderer = configure_render(scene, mode='preserve', engine=spec['engine'],
                                    samples=spec['samples'], cycles_device='GPU')
        for layer, _ in overrides:
            layer.material_override = None
        scene.render.use_compositing = scene.render.use_sequencer = False
        for view in spec['views']:
            frame_camera(scene, spec['size'], view)
            scene.render.resolution_percentage = spec['percent']
            review_runner.render(scene, out / ('slot_%06d.png' % view['slot']))
            check_render_camera(scene, spec['size'], view)
        renderer.update(mode='material', shader_materials=True,
                        geometry_evidence=False, color_management=color, compositing=False,
                        CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
                        LIBGL_ALWAYS_SOFTWARE=os.environ.get('LIBGL_ALWAYS_SOFTWARE'))
        if graphics:
            renderer['graphics_renderer'] = graphics['renderer']
            renderer['graphics_vendor'] = graphics['vendor']
    finally:
        for layer, override in overrides:
            layer.material_override = override
        scene.render.use_compositing, scene.render.use_sequencer = compositing, sequencer
    if file_snapshot(source) != before:
        raise ValueError('Saved source scene changed during material preview')
    write(out / 'worker.json', dict(purpose='material_preview', roots=rows, renderer=renderer, scene_saved=False,
        source_scene_unchanged=True, material_overrides_restored=True,
        source_preservation='Background saved-scene render; source cameras verified before/after; authored shaders/lights/color settings; no save',
        interpretation='Material/light preview, not neutral geometry diagnostics or formal acceptance'))


def root_rows(scene, objects):
    metadata = root_metadata(scene, objects)
    return [dict(id=identity, semantic_class=obj.get('semantic_class', ''),
                 role=obj.get('placement_role'), matrix_world=[list(row) for row in obj.matrix_world],
                 **metadata[identity])
            for identity, obj in objects.items()]


def render_views(scene, spec, out):
    from aha3d.video_input.frames import calibrated_preview

    size, views = calibrated_preview(spec['size'], spec['views'], spec.get('percent', 100))
    spec = dict(spec, size=size, views=views, percent=100)
    render_preview(scene, spec, out, root_rows(scene, roots(scene)))


def main():
    spec_file, destination = sys.argv[sys.argv.index('--') + 1:]
    spec, out = read(spec_file), Path(destination)
    scene = bpy.context.scene
    operation = spec['operation']
    if operation == 'room_probe':
        from aha3d.blender.room_probe import probe
        return probe(scene, spec, out)
    if operation == 'inventory_support':
        from aha3d.blender.placement_check import inventory_support
        previous = read(spec['previous']) if spec.get('previous') else None
        placement = {}
        rows = inventory_support(scene, previous, spec['changed'], placement)
        write(out / 'placement.json', dict(placement, support=rows))
        write(out / 'support.json', rows)
        return
    if operation == 'render_views':
        render_views(scene, spec, out)
        return
    objects = roots(scene)
    rows = root_rows(scene, objects)
    if operation == 'inventory':
        write(out / 'worker.json', dict(roots=rows))
        return
    if operation == 'edit_scene':
        if not np.isclose(scene.unit_settings.scale_length, 1.):
            raise ValueError('World-space edits require a metric scene at scale 1')
        edit(scene, spec, out, objects)
        return
    if operation == 'check_placement':
        from aha3d.blender.placement_check import check
        from aha3d.placement.report import write_report
        result = check(spec['placement'])
        write_report(out, result)
        return
    ids = {identity: i for i, identity in enumerate(objects)}
    if operation == 'sample_depth' and not np.isclose(scene.unit_settings.scale_length, 1.):
        raise ValueError('Metric depth comparison requires a scene at scale 1')
    focus = spec.get('object_ids', [])
    if set(focus) - objects.keys():
        raise ValueError('Unknown semantic roots: ' + str(sorted(set(focus) - objects.keys())))
    renderer, fill = None, None
    coverage = {}
    static = operation in ('view_coverage', 'sample_depth', 'suggest_views', 'object_xray') and static_room(scene)
    index = None
    features, feature_record = {}, None
    for view in spec['views']:
        slot = view['slot']
        k, pose = frame_camera(scene, spec['size'], view)
        if operation == 'render_views':
            scene.render.resolution_percentage = spec.get('percent', 100)
            if fill is not None:
                fill.location = Vector(pose[:3, 3])
            review_runner.render(scene, out / ('slot_%06d.png' % slot))
        else:
            if static and index is None:
                index = surface.first_surface_index(scene, ids)
            result = surface.first_surfaces(scene, spec['size'], k, pose, ids, index=index)
            if operation == 'view_coverage':
                mask = result['owner'] == ids[focus[0]] if focus else result['owner'] >= 0
                yy, xx = np.nonzero(mask)
                box = None
                if len(xx):
                    sx, sy = np.asarray(spec['size']) / np.asarray(mask.shape[::-1])
                    box = [int(np.floor(xx.min()*sx)), int(np.floor(yy.min()*sy)),
                           int(np.ceil((xx.max()+1)*sx)), int(np.ceil((yy.max()+1)*sy))]
                coverage[slot] = dict(visible_fraction=float(mask.mean()), bbox_xyxy=box)
                continue
            if operation == 'object_xray':
                if feature_record is None or not static:
                    edges, geometry = feature_edges(scene, set(focus), spec.get('edge_angle_degrees', 25.),
                                                     spec.get('max_edges', 2_000_000))
                    path = out / ('feature_edges_%06d.npz' % slot)
                    np.savez_compressed(path, edges=edges)
                    feature_record = dict(path=str(path), geometry=geometry,
                                          model_frame=view['timeline_frame'])
                features[str(slot)] = dict(feature_record, near=scene.camera.data.clip_start)
                for identity in focus:
                    selected = {identity: ids[identity]}
                    isolated_index = surface.first_surface_index(scene, selected, only_roots=True)
                    isolated = surface.first_surfaces(scene, spec['size'], k, pose, selected, index=isolated_index)
                    result['isolated_%d' % ids[identity]] = isolated['owner'] == ids[identity]
            np.savez_compressed(out / ('slot_%06d.npz' % slot), **result)
    write(out / 'worker.json', dict(roots=rows, renderer=renderer, coverage=coverage, features=features,
          policy=spec.get('policy'), full_scene_sample_count=len(spec['views']) if operation != 'render_views' else 0,
          source_preservation='Opened saved source in background; no geometry/camera fitting or save'))


if __name__ == '__main__':
    main()

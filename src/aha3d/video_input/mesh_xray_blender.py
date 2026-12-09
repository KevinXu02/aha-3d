"""Background read-only evaluated feature-edge export and full reference views.

This module never saves a .blend, changes authored geometry, runs placement, or
uses the saved scene camera for source evidence. The caller owns output paths.
"""
import json
from pathlib import Path
import sys

import bpy
import bmesh
from mathutils import Matrix
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.io import signature, write


def extract_edges(scene, angle_degrees=25, max_edges=2_000_000):
    """Evaluate renderable geometry once; retain boundaries and crease edges."""
    members = set()
    def collect(layer):
        if layer.exclude or layer.collection.hide_render:
            return
        members.update(layer.collection.objects)
        for child in layer.children:
            collect(child)
    collect(bpy.context.view_layer.layer_collection)
    renderable = {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'}
    sources = [o for o in scene.objects if o in members and o.type in renderable and not o.hide_render]
    dg = bpy.context.evaluated_depsgraph_get()
    pieces, names, bounds, ranges = [], [], [], []
    total = vertices = polygons = 0
    for source in sources:
        evaluated = source.evaluated_get(dg)
        mesh = bpy.data.meshes.new_from_object(evaluated)
        try:
            mesh.transform(evaluated.matrix_world)
            if not len(mesh.vertices):
                continue
            xyz = np.empty(len(mesh.vertices) * 3, np.float32)
            mesh.vertices.foreach_get('co', xyz); xyz = xyz.reshape(-1, 3)
            bounds.extend([xyz.min(0), xyz.max(0)])
            bm = bmesh.new()
            try:
                bm.from_mesh(mesh); bm.normal_update()
                segments = [[tuple(v.co) for v in edge.verts] for edge in bm.edges
                            if len(edge.link_faces) != 2 or edge.calc_face_angle(0) >= np.deg2rad(angle_degrees)]
            finally:
                bm.free()
            array = np.asarray(segments, np.float32).reshape(-1, 2, 3)
            array = array[np.isfinite(array).all(axis=(1, 2)) &
                          (np.linalg.norm(array[:, 1] - array[:, 0], axis=1) > 1e-10)]
            owner = source
            while owner is not None and not owner.get('instance_id'):
                owner = owner.parent
            ranges.append(dict(object_name=source.name,
                               root_id=str(owner['instance_id']) if owner is not None else None,
                               start=total, stop=total + len(array)))
            total += len(array)
            if total > max_edges:
                raise ValueError('Feature-edge budget exceeded; increase explicit max_edges, never silently subsample')
            pieces.append(array); names.append(source.name)
            vertices += len(mesh.vertices); polygons += len(mesh.polygons)
        finally:
            bpy.data.meshes.remove(mesh)
    if not bounds or not total:
        raise ValueError('No finite renderable generated-mesh feature edges')
    return np.concatenate(pieces), dict(object_names=names, objects=len(names), feature_edges=total,
        edge_ranges=ranges,
        evaluated_vertices=vertices, evaluated_polygons=polygons, edge_angle_degrees=angle_degrees,
        bbox_min=np.min(bounds, axis=0).tolist(), bbox_max=np.max(bounds, axis=0).tolist(),
        policy='Evaluated world geometry, boundary/nonmanifold and crease edges; no pose/geometry adjustment')


def reference_mesh(status):
    """Load full static faces and source colors from the persisted reference mesh."""
    with np.load(status['path']) as archive:
        display = all('display_' + k in archive for k in ('vertices', 'colors', 'faces', 'face_layer'))
        prefix = 'display_' if display else ''
        V, C = archive[prefix + 'vertices'], archive[prefix + 'colors']
        F, layer = archive[prefix + 'faces'], archive[prefix + 'face_layer']
        if V.ndim != 2 or V.shape[1] != 3 or C.shape != V.shape or F.ndim != 2 or F.shape[1] != 3 or len(layer) != len(F):
            raise ValueError('Invalid saved reference mesh arrays')
        keep = layer == 0
        if not display and 'non_edge' in archive:
            keep &= archive['non_edge'][F].all(axis=1)
        finite = np.isfinite(V).all(axis=1)
        keep &= finite[F].all(axis=1)
        if not finite.any() or not keep.any():
            raise ValueError('Saved reference has no valid full static faces')
        # Match the established P1 explicit ceiling cut. This is a cutaway, not completion.
        ceiling = float(np.percentile(V[finite, 2], 99)); cut = ceiling - .3
        keep &= (V[F, 2] < cut).all(axis=1)
        F = F[keep]
        if not len(F):
            raise ValueError('Saved reference has no static faces below the ceiling cut')
        used = np.unique(F)
        remap = np.full(len(V), -1, np.int32); remap[used] = np.arange(len(used), dtype=np.int32)
        V, C, F = V[used], C[used], remap[F]
    mesh = bpy.data.meshes.new('X-ray full static source reference')
    mesh.vertices.add(len(V)); mesh.vertices.foreach_set('co', V.astype(np.float32, copy=False).ravel())
    mesh.loops.add(F.size); mesh.loops.foreach_set('vertex_index', F.astype(np.int32, copy=False).ravel())
    mesh.polygons.add(len(F))
    mesh.polygons.foreach_set('loop_start', np.arange(len(F), dtype=np.int32) * 3)
    mesh.polygons.foreach_set('loop_total', np.full(len(F), 3, np.int32)); mesh.update()
    attribute = mesh.color_attributes.new('source RGB', 'FLOAT_COLOR', 'POINT')
    rgb = C.astype(np.float32)
    if rgb.max() > 1:
        rgb /= 255
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    attribute.data.foreach_set('color', np.column_stack([linear, np.ones(len(C), np.float32)]).ravel())
    obj = bpy.data.objects.new('X-ray source-colored static reference', mesh)
    bpy.context.scene.collection.objects.link(obj)
    status = dict(status, representation='full static fused mesh' if display else 'full static grid mesh',
                  vertices=len(V), faces=len(F), ceiling_z=ceiling, cut_z=cut,
                  crop_policy='Static faces only; ceiling faces at/above cut_z removed; no face subsampling')
    return obj, np.percentile(V, [1, 99], axis=0), status


def diagnostic_views(scene, geometry, reference, out, size):
    from aha3d.preview_size import preview_size
    size = preview_size(size, size)[0]
    """One common world frame, camera and crop per model/reference comparison."""
    for obj in scene.objects:
        obj.hide_render = True
    ref = None
    low, high = np.asarray(geometry['bbox_min']), np.asarray(geometry['bbox_max'])
    if reference['status'] == 'available':
        try:
            ref, ref_bounds, reference = reference_mesh(reference)
            low, high = np.minimum(low, ref_bounds[0]), np.maximum(high, ref_bounds[1])
        except (ValueError, KeyError, OSError, IndexError) as exc:
            reference = dict(reference, status='unavailable', reason=str(exc),
                             diagnostic_policy='Model-only diagnostics; saved full reference could not be loaded')
    center = (low + high) / 2
    definitions = [('top', [1, 0, 0], [0, -1, 0], [0, 0, -1]),
                   ('front', [1, 0, 0], [0, 0, -1], [0, 1, 0]),
                   ('side', [0, 1, 0], [0, 0, -1], [-1, 0, 0])]
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    scene.render.image_settings.file_format = 'PNG'; scene.render.image_settings.color_mode = 'RGB'
    scene.render.film_transparent = False
    scene.view_settings.view_transform = 'Standard'; scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0; scene.view_settings.gamma = 1
    shade = scene.display.shading; shade.light = 'FLAT'; shade.color_type = 'VERTEX'
    shade.show_shadows = False; shade.show_cavity = False; shade.show_specular_highlight = False
    shade.background_type = 'WORLD'
    if scene.world is None:
        scene.world = bpy.data.worlds.new('X-ray reference world')
    scene.world.color = (.025, .03, .04); scene.display.render_aa = '8'
    for marker in scene.timeline_markers:
        marker.camera = None
    camera = bpy.data.objects.new('X-ray common orthographic camera', bpy.data.cameras.new('X-ray ortho'))
    scene.collection.objects.link(camera); camera.data.type = 'ORTHO'; camera.data.clip_start = .01
    scene.camera = camera
    distance = max(10., float(np.linalg.norm(high - low)) * 2)
    camera.data.clip_end = distance * 4
    results = []
    for name, right, down, forward in definitions:
        right, down, forward = np.asarray(right), np.asarray(down), np.asarray(forward)
        extent = max(float(np.abs(high - low) @ np.abs(right)), float(np.abs(high - low) @ np.abs(down)), .1) * 1.08
        camera.data.ortho_scale = extent
        pose = np.eye(4); pose[:3, :3] = np.column_stack([right, -down, -forward])
        pose[:3, 3] = center - forward * distance; camera.matrix_world = Matrix(pose.tolist())
        row = dict(name=name, size=size, center=center.tolist(), extent=extent,
                   right=right.tolist(), down=down.tolist(), forward=forward.tolist(),
                   bounds_min=low.tolist(), bounds_max=high.tolist(),
                   frame_policy='Model full bounds union reference 1/99 percentile bounds; common ortho crop',
                   camera_blender_c2w=pose.tolist(), reference_image=None)
        if ref is not None:
            row['reference_image'] = name + '_reference.png'
            scene.render.filepath = str(out / row['reference_image'])
            bpy.ops.render.render(write_still=True)
        results.append(row)
    return results, reference


def main():
    request_path, output_path = sys.argv[sys.argv.index('--') + 1:]
    request, out = json.loads(Path(request_path).read_text()), Path(output_path)
    scene = bpy.context.scene
    if request.get('camera_views'):
        from aha3d.video_input.adaptive_blender import frame_camera, static_room
        if len(request['camera_views']) > 1 and not static_room(scene):
            raise ValueError('Multi-view edge projection requires static geometry. Request one source slot.')
        for view in request['camera_views']:
            frame_camera(scene, request['camera_size'], view)
    scene.frame_set(request['model_frame'])
    options = request['options']
    edges, geometry = extract_edges(scene, options['edge_angle_degrees'], options['max_edges'])
    geometry['model_frame'] = request['model_frame']
    np.savez_compressed(out / 'model_edges.npz', edges=edges)
    views, reference = diagnostic_views(scene, geometry, request['reference'], out, int(options['diagnostic_size']))
    renderer=dict(engine='BLENDER_WORKBENCH',rendered_reference_views=sum(bool(v['reference_image']) for v in views))
    if renderer['rendered_reference_views']:
        import gpu
        renderer.update(graphics_renderer=gpu.platform.renderer_get(),graphics_vendor=gpu.platform.vendor_get(),
            graphics_backend=gpu.platform.backend_type_get())
    else:
        renderer.update(status='not_applicable',reason='No reference view rendered; model-edge export is CPU geometry computation')
    write(out / 'extraction.json', dict(binding_signature=request['binding'], geometry=geometry,
        diagnostic_views=views, reference=reference, source_scene=bpy.data.filepath,renderer=renderer,
        source_preservation='Opened saved source in background; no save operator used'))
    print('MESH_XRAY_EXTRACTED', geometry['feature_edges'], 'edges;', reference['status'], 'reference')


if __name__ == '__main__':
    main()

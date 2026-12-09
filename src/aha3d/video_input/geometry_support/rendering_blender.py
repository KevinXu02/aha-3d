"""Workbench geometry views from the saved native source camera, without saves.

``material`` uses authored constant Principled Base Color or an explicitly
labelled procedural palette midpoint, otherwise saved material.diffuse_color.
It does not evaluate spatial shader/PBR textures.
Launch with CUDA hidden and LIBGL_ALWAYS_SOFTWARE=1 under the Xvfb guard when
no display is present. This worker never fits, moves, or saves scene geometry.
"""
import os
import math
from contextlib import contextmanager
from pathlib import Path
import sys
import time

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from aha3d.io import file_record, read, write
from aha3d.blender.workbench import neutral
from aha3d.video_input.adaptive_blender import check_render_camera, frame_camera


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


def material_colors(scene):
    """Describe only colors Workbench actually consumes; never invent colors."""
    materials = used_materials(scene)
    colors = sorted({tuple(float(x) for x in mat.diffuse_color) for mat in materials.values()})
    chromatic = sum(max(mat.diffuse_color[:3]) - min(mat.diffuse_color[:3]) > .03
                    for mat in materials.values())
    return dict(used_material_count=len(materials), chromatic_material_count=chromatic,
                node_material_count=sum(bool(mat.use_nodes) for mat in materials.values()),
                unique_diffuse_colors=[list(color) for color in colors],
                color_source='Workbench diffuse_color after recorded constant-node extraction or procedural palette midpoint approximation; spatial shader textures are not evaluated',
                warning=('No chromatic diffuse_color was found after supported extraction. Unsupported authored colors may display gray; '
                         'no substitute semantic colors were invented.') if not chromatic else None)


def render(spec, out):
    size, views, mode, percent = spec['size'], spec['views'], spec['mode'], spec.get('percent', 100)
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or any(type(value) is not int or value < 1 for value in size)):
        raise ValueError('size must contain two positive native raster integers')
    if mode not in ('gray', 'material'):
        raise ValueError('Workbench mode must be gray or material')
    if type(percent) is not int or not 10 <= percent <= 100:
        raise ValueError('percent must be an integer from10 to100')
    if (not isinstance(views, list) or not views
            or any(type(view.get('slot')) is not int for view in views)
            or len({view['slot'] for view in views}) != len(views)):
        raise ValueError('views must contain distinct source slots')
    from aha3d.video_input.frames import calibrated_preview
    size, views = calibrated_preview(size, views, percent)
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out / 'worker.json').exists() or any((out / ('slot_%06d.png' % view['slot'])).exists() for view in views):
        raise ValueError('Workbench outputs already exist; use a distinct output')
    if bpy.context.scene.camera is None or not bpy.data.filepath:
        raise ValueError('Open a saved scene with its native source camera before rendering')
    source = Path(bpy.data.filepath).resolve(); before_file = file_record(source)
    scene = bpy.context.scene
    rows = []
    started = time.monotonic()
    with basic_material_colors(scene, mode == 'material') as extraction, neutral(scene, material_color=(mode == 'material')):
        colors = material_colors(scene)
        shading = scene.display.shading
        shading.single_color = (.50, .50, .50)
        shading.show_cavity = True; shading.cavity_type = 'BOTH'
        shading.show_object_outline = True
        for name, value in [('cavity_ridge_factor', 1.25), ('cavity_valley_factor', 1.25),
                            ('curvature_ridge_factor', 1.4), ('curvature_valley_factor', 1.2)]:
            if hasattr(shading, name): setattr(shading, name, value)
        scene.render.use_compositing = False; scene.render.use_sequencer = False
        scene.render.image_settings.file_format = 'PNG'
        scene.render.image_settings.color_mode = 'RGB'
        scene.render.image_settings.color_depth = '8'
        for view in views:
            # Validates saved K/c2w at the native timeline frame. It does not
            # replace the saved camera with a fitted or invented camera.
            k, pose = frame_camera(scene, size, view)
            scene.render.resolution_percentage = 100
            path = out / ('slot_%06d.png' % view['slot'])
            scene.render.filepath = str(path)
            start = time.monotonic()
            bpy.ops.render.render(write_still=True)
            elapsed = time.monotonic() - start
            check_render_camera(scene, size, view)
            native_scale = np.asarray(view['source_wh']) / size
            rows.append(dict(view, path=str(path), file=file_record(path),
                validated_native_K=(np.diag([*native_scale, 1.]) @ k).tolist(), validated_native_c2w=pose.tolist(),
                render_size_wh=list(size),
                elapsed_seconds=elapsed))
        renderer = dict(policy='workbench_geometry_v2', mode=mode, engine=scene.render.engine,
            light=shading.light, studio_light=shading.studio_light,
            color_type=shading.color_type, gray_color=list(shading.single_color),
            cavity=shading.cavity_type, object_outline=shading.show_object_outline,
            view_transform=scene.view_settings.view_transform, exposure=scene.view_settings.exposure,
            aa=scene.display.render_aa, raytracing=False, shader_materials=False,
            color_source='Authored constant Principled Base Color/RGB or procedural palette midpoint approximation; saved viewport fallback' if mode == 'material' else 'Uniform middle gray',
            CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
            LIBGL_ALWAYS_SOFTWARE=os.environ.get('LIBGL_ALWAYS_SOFTWARE'))
        try:
            import gpu
            renderer['graphics_renderer'] = gpu.platform.renderer_get()
            renderer['graphics_vendor'] = gpu.platform.vendor_get()
            if hasattr(gpu.platform, 'backend_type_get'):
                renderer['graphics_backend'] = gpu.platform.backend_type_get()
        except Exception:
            renderer['graphics_renderer'] = 'not reported'
    if file_record(source) != before_file:
        raise ValueError('Saved input scene changed during Workbench rendering')
    result = dict(status='available', renderer=renderer, images=rows,
        material_colors=colors, basic_color_extraction=extraction,
        material_overrides_restored=True, native_bindings=dict(size=views[0]['source_wh'], preview_size=list(size), percent=percent,
            slots=[v['slot'] for v in views], camera_policy='Exact saved source camera checked before and after each render'),
        source_scene=dict(path=str(source), file=before_file), source_scene_unchanged=True,
        scene_saved=False, geometry_edited=False, camera_fitted=False,
        elapsed_seconds=time.monotonic()-started,
        interpretation='Geometry/basic-color diagnostic; not photometric material fidelity or formal acceptance.')
    write(out / 'worker.json', result)
    return result


if __name__ == '__main__':
    spec_path, destination = sys.argv[sys.argv.index('--') + 1:]
    render(read(spec_path), destination)

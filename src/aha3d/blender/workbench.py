"""Reversible neutral Workbench settings for geometry preview and review."""
from contextlib import contextmanager
import os
import subprocess
from xml.etree import ElementTree

import bpy

from aha3d.preview_size import blender_preview_size


def graphics_metadata():
    """Report Blender's graphics backend and its physical NVIDIA Vulkan device."""
    try:
        import gpu
        graphics = dict(graphics_renderer=gpu.platform.renderer_get(),
                        graphics_vendor=gpu.platform.vendor_get())
        if hasattr(gpu.platform, 'backend_type_get'):
            graphics['graphics_backend'] = gpu.platform.backend_type_get()
    except Exception:
        return dict(graphics_renderer='not reported')
    hardware = f"{graphics['graphics_vendor']} {graphics['graphics_renderer']}"
    if 'NVIDIA' not in hardware.upper() or str(graphics.get('graphics_backend')).upper() != 'VULKAN':
        return graphics

    try:
        result = subprocess.run(
            ['nvidia-smi', '-q', '-x'], capture_output=True, text=True, check=True, timeout=10)
        devices = ElementTree.fromstring(result.stdout)
    except (OSError, subprocess.SubprocessError, ElementTree.ParseError):
        return graphics
    pid = str(os.getpid())
    uuids = {}
    for device in devices.iter('gpu'):
        uuid = device.findtext('uuid', '').strip()
        if uuid.casefold().startswith('gpu-') and any(
                process.findtext('pid', '').strip() == pid and 'G' in process.findtext('type', '')
                for process in device.iter('process_info')):
            uuids[uuid.casefold()] = uuid
    if len(uuids) > 1:
        raise ValueError(f'Ambiguous physical NVIDIA GPU UUIDs for Blender PID {pid}: {sorted(uuids.values())}')
    if uuids:
        graphics['graphics_device_uuid'] = next(iter(uuids.values()))
    return graphics


def preview_raster(render, size=None):
    """Use a bounded raster while retaining the physical camera frame on both axes."""
    width, height = render.resolution_x, render.resolution_y
    percent = render.resolution_percentage
    if size is None:
        size = (max(1, width * percent // 100), max(1, height * percent // 100))
    render.resolution_x, render.resolution_y = blender_preview_size(*size)
    render.resolution_percentage = 100
    # Blender rounds the raster and enforces minimum dimensions. Compensate for
    # any resulting aspect change without touching the source lens or shifts.
    w, h = render.resolution_x, render.resolution_y
    if w * height != h * width:
        ratio = (render.pixel_aspect_x / render.pixel_aspect_y) * (width * h) / (height * w)
        render.pixel_aspect_x, render.pixel_aspect_y = max(1., ratio), max(1., 1. / ratio)
    return w, h


@contextmanager
def neutral(scene, *, flat=False, material_color=False):
    """Reversible Workbench diagnostic; optionally show authored diffuse colors."""
    if flat and material_color:
        raise ValueError('Flat ID colors and authored material colors are separate passes')
    shading = scene.display.shading
    fields = ('light', 'studio_light', 'studiolight_rotate_z', 'color_type', 'single_color', 'show_shadows',
              'show_cavity', 'cavity_type', 'show_specular_highlight', 'show_object_outline', 'show_xray',
              'background_type', 'background_color')
    old = {k: getattr(shading, k)[:] if k in ('single_color', 'background_color') else getattr(shading, k) for k in fields}
    engine, exposure, gamma = scene.render.engine, scene.view_settings.exposure, scene.view_settings.gamma
    transform, look, aa = scene.view_settings.view_transform, scene.view_settings.look, scene.display.render_aa
    transparent = scene.render.film_transparent
    try:
        scene.render.engine = 'BLENDER_WORKBENCH'
        scene.render.film_transparent = False
        scene.view_settings.view_transform, scene.view_settings.look = ('Raw' if flat else 'Standard'), 'None'
        scene.view_settings.exposure, scene.view_settings.gamma = 0., 1.
        scene.display.render_aa = 'OFF' if flat else '8'
        shading.light = 'FLAT' if flat else 'STUDIO'
        shading.studio_light, shading.studiolight_rotate_z = 'paint.sl', 0.
        studio = bpy.context.preferences.studio_lights[shading.studio_light]
        for light in studio.solid_lights:
            level = sum(light.diffuse_color) / 3
            light.diffuse_color, light.specular_color = (level,) * 3, (0.,) * 3
        shading.color_type = 'OBJECT' if flat else ('MATERIAL' if material_color else 'SINGLE')
        shading.single_color = (.78,) * 3
        shading.show_shadows = shading.show_specular_highlight = shading.show_object_outline = shading.show_xray = False
        shading.show_cavity, shading.cavity_type = not flat, 'BOTH'
        shading.background_type, shading.background_color = 'WORLD', (0.,) * 3
        if scene.world is None:
            scene.world = bpy.data.worlds.new('review_world')
        world_color = scene.world.color[:]
        scene.world.color = (0.,) * 3 if flat else (.02,) * 3
        yield
    finally:
        if 'world_color' in locals():
            scene.world.color = world_color
        for key, value in old.items():
            setattr(shading, key, value)
        scene.render.engine, scene.render.film_transparent = engine, transparent
        scene.view_settings.view_transform, scene.view_settings.look = transform, look
        scene.view_settings.exposure, scene.view_settings.gamma, scene.display.render_aa = exposure, gamma, aa

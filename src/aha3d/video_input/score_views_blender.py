"""Render calibrated RGB pairs for score_views."""
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.blender.rendering import configure_render
from aha3d.io import read
from aha3d.video_input import camera


def render(request):
    scene = bpy.context.scene
    configure_render(scene, mode='preserve', engine='cycles', samples=request['samples'],
                     cycles_device=request['device'].upper())
    scene.render.film_transparent = True
    if hasattr(scene.cycles, 'film_transparent_glass'):
        scene.cycles.film_transparent_glass = True
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '8'
    for view in request['views']:
        camera.set_frame(scene, view['timeline_frame'])
        with camera.preview_raster(scene, request['size']):
            scene.render.filepath = view['render']
            bpy.ops.render.render(write_still=True)


if __name__ == '__main__':
    render(read(sys.argv[sys.argv.index('--') + 1]))

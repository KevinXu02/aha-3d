"""Prepare or check a Minimum Mode scene inside CPU Blender."""
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.engine.author_runner import renderer
from aha3d.io import read, write
from aha3d.video_input import camera


def prepare(frames, cameras, out):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    renderer(scene, read(frames)['size_wh'])
    scene.world = bpy.data.worlds.new('Indoor ambient')
    scene.world.use_nodes = True
    scene.world.node_tree.nodes['Background'].inputs[0].default_value = (.05, .05, .05, 1)
    info = camera.video_camera(scene, cameras, frames)
    info.update(frames=frames, cameras=cameras, camera_name=scene.camera.name,
                frame_start=scene.frame_start, frame_end=scene.frame_end)
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(out) / 'starter_cameras.blend'))
    write(Path(out) / 'starter_camera.json', info)


def verify(path, starter_path, output):
    bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
    scene = bpy.context.scene
    starter = read(starter_path)
    if ([scene.render.resolution_x, scene.render.resolution_y] != starter['size_wh']
            or scene.frame_start != starter['frame_start'] or scene.frame_end != starter['frame_end']):
        raise ValueError('Source resolution or timeline changed')
    errors = camera.check(scene, starter['keys'], starter['K'])
    if bpy.data.libraries:
        raise ValueError('Scene contains linked libraries')
    images = [im for im in bpy.data.images if im.users and im.source in ('FILE', 'TILED')]
    for im in images:
        if not im.packed_files or (im.source == 'TILED' and len(im.packed_files) < len(im.tiles)):
            raise ValueError('Unpacked image: ' + im.name)
    write(output, dict(camera_errors=errors, camera_keys=len(starter['keys']),
                       roots=sum(bool(o.get('instance_id')) for o in scene.objects),
                       meshes=sum(o.type == 'MESH' for o in scene.objects),
                       lights=sum(o.type == 'LIGHT' for o in scene.objects), packed_images=len(images)))


if __name__ == '__main__':
    action, *args = sys.argv[sys.argv.index('--') + 1:]
    {'prepare': prepare, 'verify': verify}[action](*args)

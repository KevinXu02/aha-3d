"""Native diagnostic operations in one read-only, process-lifetime GPU context."""
from contextlib import contextmanager
import importlib
import json
import os
from pathlib import Path
import socket
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
import bpy
from aha3d.io import read, write


def _identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return (str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _properties(holder):
    """Snapshot only native scalar/array settings; never retain evaluated meshes."""
    saved = {}
    for prop in holder.bl_rna.properties:
        name = prop.identifier
        if prop.is_readonly or prop.type not in ('BOOLEAN', 'INT', 'FLOAT', 'STRING', 'ENUM'):
            continue
        if name in ('name', 'name_full'):
            continue
        value = getattr(holder, name)
        if getattr(prop, 'is_array', False):
            value = tuple(value)
        elif isinstance(value, set):
            value = set(value)
        saved[name] = value
    return holder, saved


@contextmanager
def _native_settings():
    """A native helper sees the same original render/camera state on each call."""
    scene = bpy.context.scene
    frame, subframe, camera = scene.frame_current, scene.frame_subframe, scene.camera
    world = scene.world
    holders = [scene.render, scene.render.image_settings, scene.display, scene.display.shading,
               scene.view_settings, *list(bpy.data.cameras)]
    snapshots = [_properties(holder) for holder in holders]
    studio = [(light, tuple(light.diffuse_color), tuple(light.specular_color))
              for studio in bpy.context.preferences.studio_lights if studio.type == 'STUDIO'
              for light in studio.solid_lights]
    try:
        yield
    finally:
        scene.camera = camera
        if scene.world != world:
            temporary_world = scene.world
            scene.world = world
            if temporary_world is not None and temporary_world.users == 0:
                bpy.data.worlds.remove(temporary_world)
        scene.frame_set(frame, subframe=subframe)
        for holder, values in snapshots:
            for name, value in values.items():
                # Native enum dependencies (engine/format/transform) come before
                # their subordinate settings in their RNA property declarations.
                if getattr(holder, name) != value:
                    setattr(holder, name, value)
        for light, diffuse, specular in studio:
            light.diffuse_color, light.specular_color = diffuse, specular
        if '_diagnostic_native_aspect' in scene:
            del scene['_diagnostic_native_aspect']
        bpy.context.view_layer.update()


@contextmanager
def _arguments(spec, out):
    original = sys.argv
    sys.argv = [original[0], '--', str(spec), str(out)]
    try:
        yield
    finally:
        sys.argv = original


class Operations:
    def __init__(self):
        self.scene_identity = None
        self.scene_load_count = 0

    def load_scene(self, path):
        identity = _identity(path)
        if identity != self.scene_identity:
            bpy.ops.wm.open_mainfile(filepath=identity[0], load_ui=False, use_scripts=False)
            self.scene_identity = identity
            self.scene_load_count += 1
        return identity

    def run(self, operation, payload):
        if operation == 'xray_overlay':
            from aha3d.video_input import gpu_xray_blender
            return gpu_xray_blender.run(payload)
        if operation not in ('adaptive', 'group_xray', 'rendering'):
            raise ValueError('Unknown diagnostic worker operation: ' + operation)
        source = self.load_scene(payload['scene'])
        spec_path, out = Path(payload['spec']).resolve(), Path(payload['out']).resolve()
        request_identity = _identity(spec_path)
        spec = read(spec_path)
        out.mkdir(parents=True, exist_ok=True)
        if (out / 'worker.json').exists():
            raise ValueError('Diagnostic output already exists: ' + str(out))
        started = time.monotonic()
        with _native_settings():
            if operation == 'adaptive':
                if spec['operation'] not in ('render_views', 'sample_depth') or (
                        spec['operation'] == 'render_views' and spec.get('style', 'clay') != 'clay'):
                    raise ValueError('Shared geometry worker accepts only native Workbench/depth diagnostics')
                from aha3d.video_input import adaptive_blender
                with _arguments(spec_path, out):
                    adaptive_blender.main()
            elif operation == 'group_xray':
                from aha3d.video_input import group_xray_blender
                with _arguments(spec_path, out):
                    group_xray_blender.main()
            else:
                module = importlib.import_module('aha3d.video_input.geometry_support.rendering_blender')
                module.render(spec, out)
        if _identity(payload['scene']) != source or _identity(spec_path) != request_identity:
            raise ValueError('Diagnostic scene/request changed during native operation')
        result = read(out / 'worker.json')
        result['shared_process'] = dict(pid=os.getpid(), scene_load_count=self.scene_load_count,
            operation=operation, native_settings_restored=True,
            elapsed_seconds=time.monotonic() - started)
        write(out / 'worker.json', result)
        return result


def main(spec):
    import gpu
    from aha3d.video_input.gpu_visibility_blender import renderer
    # Initialize the Vulkan context before querying this PID's physical GPU.
    gpu.init()
    graphics = renderer()
    actual = str(graphics.get('graphics_vendor', '')) + ' ' + str(graphics.get('graphics_renderer', ''))
    if 'NVIDIA' not in actual.upper() or str(graphics.get('graphics_backend', '')).upper() != 'VULKAN':
        raise RuntimeError('Shared diagnostic worker requires actual NVIDIA Vulkan hardware')
    operations = Operations()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        from aha3d.video_input.diagnostic_worker import socket_address
        with socket_address(spec['socket']) as address:
            server.bind(address)
        os.chmod(spec['socket'], 0o600)
        server.listen(1)
        server.settimeout(spec['idle_timeout'])
        write(spec['ready'], dict(pid=os.getpid(), renderer=graphics, GPU_used=True,
            socket=spec['socket'], scene_load_count=0))
        print('DIAGNOSTIC_WORKER_READY', os.getpid(), flush=True)
        connection, _ = server.accept()
        with connection, connection.makefile('rwb') as stream:
            connection.settimeout(spec['idle_timeout'])
            while True:
                try:
                    line = stream.readline()
                except socket.timeout:
                    break
                if not line:
                    break
                message = json.loads(line)
                if message['operation'] == 'close':
                    break
                print('DIAGNOSTIC_WORKER_REQUEST', message['id'], message['operation'], flush=True)
                try:
                    result = operations.run(message['operation'], message['payload'])
                    response = dict(id=message['id'], ok=True, result=result,
                                    scene_load_count=operations.scene_load_count)
                except Exception as error:
                    detail = traceback.format_exc()
                    print(detail, flush=True)
                    response = dict(id=message['id'], ok=False, error=repr(error), traceback=detail)
                    # The next native request reopens its saved scene after a failed helper.
                    operations.scene_identity = None
                    from aha3d.video_input import gpu_xray_blender
                    gpu_xray_blender.reset()
                stream.write(json.dumps(response).encode() + b'\n')
                stream.flush()
        print('DIAGNOSTIC_WORKER_CLOSED', operations.scene_load_count, flush=True)


if __name__ == '__main__':
    startup = read(sys.argv[sys.argv.index('--') + 1])
    try:
        main(startup)
    except BaseException as error:
        write(startup['failure'], dict(error=repr(error), traceback=traceback.format_exc()))
        raise

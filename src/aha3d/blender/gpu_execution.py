"""Explicit GPU execution without modifying a saved scene's renderer contract.

The device override uses the same Cycles API as Blender's --cycles-device flag.
The caller owns the GPU lease for the complete Blender process lifetime, or, when AHA3D_RENDER_LOCK names the
GPU lock file, the process takes that lock itself only while each render runs (render_lock). Denoising also
runs on the admitted GPU, switched on only while a render runs (render_pre/post handlers),
so the saved scene keeps its denoising_use_gpu value; CPU denoising of a full source raster
took about 7 s of an 11 s render (v2).
"""
import json
import os
from pathlib import Path

POLICY = 'cycles_gpu_execution_v2'


def prepare_command(command, receipt):
    command = list(map(str, command))
    if not command or 'blender' not in Path(command[0]).name:
        raise ValueError('GPU execution requires a Blender command')
    boundary = command.index('--') if '--' in command else len(command)
    positions = [i for i, arg in enumerate(command[:boundary]) if arg in ('--python', '-P')]
    if not positions:
        raise ValueError('Blender GPU execution requires a recorded Python worker')
    i = positions[0]
    if any(arg in ('-f', '--render-frame', '-a', '--render-anim') for arg in command[1:i]):
        raise ValueError('GPU setup must precede every render; render inside the recorded worker')
    worker = str(Path(__file__).resolve())
    expression = ("import runpy; runpy.run_path(" + repr(worker) +
                  ")[" + repr('configure_gpu') + "](" + repr(str(Path(receipt).resolve())) + ")")
    i = positions[0]
    return command[:i] + ['--python-exit-code', '1', '--python-expr', expression] + command[i:]


def gpu_denoising(bpy):
    """Denoise on the GPU during every render of this process (file loads included); the saved
    denoising_use_gpu value is restored when the render ends or is cancelled. False when the
    Blender handler API is unavailable."""
    handlers = getattr(getattr(bpy, 'app', None), 'handlers', None)
    if handlers is None:
        return False
    saved = {}

    @handlers.persistent
    def before(scene, *_):
        cycles = getattr(scene, 'cycles', None)
        if cycles is not None and hasattr(cycles, 'denoising_use_gpu'):
            saved[scene.name] = cycles.denoising_use_gpu
            cycles.denoising_use_gpu = True

    @handlers.persistent
    def after(scene, *_):
        if scene.name in saved:
            scene.cycles.denoising_use_gpu = saved.pop(scene.name)
    handlers.render_pre.append(before)
    handlers.render_post.append(after)
    handlers.render_cancel.append(after)
    return True


def render_lock(bpy, path, record):
    """Hold the GPU lock file PATH only while a render runs (render_init until render_complete or render_cancel,
    file loads included). Jobs of one GPU then prepare scenes, textures and inventories at the same time and
    their renders still run one at a time; a holder of the lock for a whole job (another stage, the metrics)
    excludes every render. RECORD (JSON) lists each render's wait and hold times when the process exits.

    A render of a scene with Cycles persistent data keeps its session, and with it a CUDA context, after it
    ends; on an Exclusive_Process GPU that context makes every other process's render fail ("Failed to retain
    CUDA context"). The lock is then kept until a render without persistent data ends or the process exits,
    so the next renders of this process (a batch of views) follow at once and no other process renders
    meanwhile. Switching use_persistent_data off frees the session and its context; a process does that
    before it exits (batch_views_blender), so the context is gone before the lock is released."""
    import atexit
    import fcntl
    import time
    handlers = bpy.app.handlers
    held, renders = {}, []

    @handlers.persistent
    def acquire(*_):
        asked = time.time()
        if 'stream' not in held:
            stream = open(path, 'a+')
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.seek(0); stream.truncate(); stream.write(str(os.getpid())); stream.flush()
            held['stream'] = stream
        held.update(asked=asked, got=time.time())

    def unlock():
        stream = held.pop('stream', None)
        if stream is not None:
            fcntl.flock(stream, fcntl.LOCK_UN)
            stream.close()

    @handlers.persistent
    def release(scene=None, *_):
        if 'got' not in held:
            return
        renders.append(dict(asked=held.pop('asked'), got=held.pop('got'), released=time.time()))
        render = getattr(scene, 'render', None)
        if getattr(render, 'use_persistent_data', False):
            renders[-1]['kept'] = True  # the session's CUDA context stays; so does the lock
        else:
            unlock()

    def write():
        unlock()
        Path(record).write_text(json.dumps(dict(lock=str(path), pid=os.getpid(), renders=renders,
            waited_seconds=round(sum(r['got'] - r['asked'] for r in renders), 3),
            held_seconds=round(sum(r['released'] - r['got'] for r in renders), 3)), indent=2) + '\n')
    handlers.render_init.append(acquire)
    handlers.render_complete.append(release)
    handlers.render_cancel.append(release)
    atexit.register(write)
    return True


def configure_gpu(receipt):
    import bpy
    import _cycles
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None and visible.strip() in ('', '-1', 'none', 'None', 'void', 'NoDevFiles'):
        raise RuntimeError('Cycles GPU execution was admitted with all CUDA devices hidden')
    preferences = bpy.context.preferences.addons['cycles'].preferences
    selected = []
    backend = None
    for candidate in ('OPTIX', 'CUDA'):
        try:
            preferences.compute_device_type = candidate
            preferences.get_devices()
        except (TypeError, RuntimeError):
            continue
        devices = [device for device in preferences.devices if device.type == candidate]
        if devices:
            for device in preferences.devices:
                device.use = device.type == candidate
            selected = [dict(name=d.name, id=d.id, type=d.type) for d in devices]
            backend = candidate
            break
    if not backend or not _cycles.set_device_override(backend):
        raise RuntimeError('No admitted Cycles GPU device; CPU fallback is disabled')
    denoising = gpu_denoising(bpy)
    lock = os.environ.get('AHA3D_RENDER_LOCK')
    if lock:
        render_lock(bpy, lock, str(Path(receipt).with_suffix('')) + '_render_lock.json')
    value = dict(policy=POLICY, execution_device='GPU', backend=backend, devices=selected,
                 gpu_lease='GPU lock held only while rendering: ' + lock if lock else 'GPU lock held by the caller for the whole process',
                 denoising_device='GPU during renders; saved denoising_use_gpu unchanged' if denoising else 'scene setting',
                 saved_scene_device=bpy.context.scene.cycles.device,
                 saved_scene_engine=bpy.context.scene.render.engine,
                 cuda_visible_devices=visible,
                 source_scene_device_unchanged=True,
                 note='Cycles execution override; not a rewrite of the saved scene or a render acceptance claim')
    target = Path(receipt)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise ValueError('GPU execution receipt already exists: ' + str(target))
    target.write_text(json.dumps(value, indent=2) + '\n')
    print('CYCLES_GPU_EXECUTION ' + json.dumps(value), flush=True)
    return value

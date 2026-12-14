"""Foreground comparison at frozen source cameras."""
from collections import defaultdict
from concurrent.futures import CancelledError
from contextlib import nullcontext
import errno
import fcntl
from hashlib import sha256
import io
import os
from pathlib import Path
import shutil
from stat import S_ISREG
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4
import zlib

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src'))

from aha3d.io import read, signature, write
from aha3d.owned_process import cancel_event


def _open_regular_png(path, *, buffering=-1):
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0))
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
        return None
    except OSError as err:
        if err.errno in (errno.ENXIO, errno.ELOOP):
            return None
        raise
    try:
        if S_ISREG(os.fstat(fd).st_mode):
            return os.fdopen(fd, 'rb', buffering=buffering)
    except BaseException:
        os.close(fd)
        raise
    os.close(fd)
    return None


def _file_identity(stat):
    return dict(file=dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns),
                dev=stat.st_dev, ino=stat.st_ino, ctime_ns=stat.st_ctime_ns)


def _same_file_metadata(first, second):
    return all(first.get(key) == second.get(key) for key in ('file', 'dev', 'ino'))


def _png_matches(recorded, stat, *, resolved=None, path=None):
    return _verify_png_stat(recorded, stat, resolved=resolved, path=path) is not None


def _verify_png_stat(recorded, stat, *, resolved=None, path=None):
    if (not isinstance(recorded, dict) or stat is None or recorded.get('ctime_ns') is None
            or (resolved is not None and recorded.get('resolved') != resolved)):
        return None
    if not _same_file_metadata(recorded, _file_identity(stat)):
        return None
    if recorded.get('ctime_ns') == stat.st_ctime_ns:
        return stat
    # NFS metadata changes can update ctime without changing the PNG bytes.
    if path is None or 'sha256' not in recorded:
        return None
    if resolved is None:
        resolved = recorded.get('resolved') or str(Path(path).resolve())
    try:
        for _ in range(3):
            stream = _open_regular_png(path)
            if stream is None:
                return None
            with stream:
                digest, read_stat = _hash_png(stream, recorded)
            if digest != recorded['sha256'] or read_stat is None:
                return None
            read_identity = _file_identity(read_stat)
            current, target = _png_path_stat(path)
            if current is None or target != resolved:
                return None
            current_identity = _file_identity(current)
            if current_identity == read_identity:
                return current
            if not _same_file_metadata(read_identity, current_identity):
                return None
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
        return None
    return None


def _read_png(stream, expected=None, attempts=3):
    first_payload = None
    first_metadata = None
    for _ in range(attempts):
        stream.seek(0)
        before = os.fstat(stream.fileno())
        before_identity = _file_identity(before)
        if first_metadata is None:
            first_metadata = before_identity
        elif not _same_file_metadata(before_identity, first_metadata):
            return None, None
        if expected is not None and not _same_file_metadata(before_identity, expected):
            return None, None
        payload = stream.read(before.st_size + 1)
        after = os.fstat(stream.fileno())
        if len(payload) != before.st_size:
            break
        if first_payload is not None and payload != first_payload:
            return None, None
        first_payload = payload
        after_identity = _file_identity(after)
        if after_identity == before_identity:
            return payload, after
        if not _same_file_metadata(before_identity, after_identity):
            break
    return None, None


def _hash_png(stream, expected, attempts=3):
    first_digest = None
    first_metadata = None
    for _ in range(attempts):
        stream.seek(0)
        before = os.fstat(stream.fileno())
        before_identity = _file_identity(before)
        if first_metadata is None:
            first_metadata = before_identity
        elif not _same_file_metadata(before_identity, first_metadata):
            return None, None
        if not _same_file_metadata(before_identity, expected):
            return None, None
        hasher = sha256()
        size = 0
        while size <= before.st_size:
            block = stream.read(min(64 * 1024, before.st_size + 1 - size))
            if not block:
                break
            hasher.update(block)
            size += len(block)
        after = os.fstat(stream.fileno())
        if size != before.st_size:
            break
        digest = hasher.hexdigest()
        if first_digest is None:
            first_digest = digest
        elif digest != first_digest:
            return None, None
        after_identity = _file_identity(after)
        if after_identity == before_identity:
            return digest, after
        if not _same_file_metadata(before_identity, after_identity):
            break
    return None, None


def _png_path_stat(raw):
    path = Path(raw)
    try:
        resolved = path.resolve()
        stat = resolved.stat()
        # Path.resolve() can follow more symlinks than the kernel allows in one lookup.
        alias_stat = path.stat()
        after = str(path.resolve())
    except (FileNotFoundError, NotADirectoryError, RuntimeError):
        return None, ''
    except OSError as err:
        if err.errno == errno.ELOOP:
            return None, ''
        raise
    if (after != str(resolved) or not S_ISREG(stat.st_mode)
            or not _same_file_metadata(_file_identity(alias_stat), _file_identity(stat))):
        return None, after
    return alias_stat, after


def _dependency(raw):
    resolved = Path(raw).resolve()
    record = dict(resolved=str(resolved), file=None)
    try:
        stat = resolved.stat()
    except (FileNotFoundError, NotADirectoryError):
        return record
    if S_ISREG(stat.st_mode):
        record.update(_file_identity(stat))
    return record


def _dependencies():
    import bpy

    return {str(Path(raw)): _dependency(raw)
            for raw in bpy.utils.blend_paths(absolute=True, packed=False) if raw}


def _static_geometry(scene):
    from aha3d.video_input import adaptive_blender
    return adaptive_blender.static_room(scene, include_render_handlers=False)


def _inspect(scene, spec, folder):
    import numpy as np
    from aha3d.video_input import adaptive_blender, review_runner, scene_queries

    bound_slots = set(spec['bound_slots'])
    selected = set(spec['roots'])
    bounds_roots = set()
    if bound_slots:
        bounds_roots = set(adaptive_blender.roots(scene)) if spec['all_roots'] else selected
    reuse_geometry = len(spec['views']) > 1 and bool(spec['xray'] or bounds_roots) and _static_geometry(scene)
    world_bounds = edge_frame = None
    frames = {}
    for view in spec['views']:
        k, pose = adaptive_blender.frame_camera(scene, spec['size'], view)
        slot = view['slot']
        boxes = {}
        if slot in bound_slots and bounds_roots:
            if world_bounds is None or not reuse_geometry:
                parts = scene_queries.query(root_ids=bounds_roots, fields=['bounds'], limit=sys.maxsize)['objects']
                by_root = defaultdict(list)
                for part in parts:
                    if not part['hide_render']:
                        by_root[part['root_id']].append(part['bounds_world'])
                world_bounds = {}
                for root, bounds in by_root.items():
                    lo, hi = np.asarray(bounds).transpose(1, 0, 2)
                    world_bounds[root] = dict(bbox_min=lo.min(0), bbox_max=hi.max(0))
            for root, bounds in world_bounds.items():
                boxes[root], _ = review_runner.projected(bounds, k, pose, spec['size'])
        frame = dict(boxes=boxes)
        if spec['xray']:
            if edge_frame is None or not reuse_geometry:
                edges, geometry = adaptive_blender.feature_edges(scene, selected)
                path = folder/f'edges_{slot}.npz'
                np.savez_compressed(path, edges=edges)
                edge_frame = dict(edges=str(path), geometry=geometry)
            frame.update(edge_frame)
        frames[str(slot)] = frame
    return frames


def _inspect_and_render(spec, folder):
    import bpy

    deps_before = _dependencies()
    if deps_before:
        # Blender's initial load may have read linked data before the snapshot.
        bpy.ops.wm.open_mainfile(filepath=spec['scene'], load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    if spec['views'] and spec['render_slots']:
        # Inspection evaluates other timeline frames and applies camera calibration.
        render = scene.render
        fields = ('resolution_x', 'resolution_y', 'resolution_percentage', 'pixel_aspect_x', 'pixel_aspect_y')
        raster = [getattr(render, field) for field in fields]
        frame, subframe, camera = scene.frame_current, scene.frame_subframe, scene.camera
        aspect_key = '_diagnostic_native_aspect'
        native_aspect = tuple(scene[aspect_key]) if aspect_key in scene else None
        cameras = {camera, *(marker.camera for marker in scene.timeline_markers)}
        optics = {obj.data: (obj.data.lens, obj.data.shift_x, obj.data.shift_y)
                  for obj in cameras if obj is not None and obj.get('source_calibration_json')
                  and obj.get('source_video_view_frame') is None}
        try:
            frames = _inspect(scene, spec, folder)
        finally:
            scene.frame_set(frame, subframe=subframe)
            scene.camera = camera
            for camera_data, original in optics.items():
                if (camera_data.lens, camera_data.shift_x, camera_data.shift_y) != original:
                    camera_data.lens, camera_data.shift_x, camera_data.shift_y = original
            for field, value in zip(fields, raster):
                setattr(render, field, value)
            if native_aspect is not None:
                scene[aspect_key] = native_aspect
            elif aspect_key in scene:
                del scene[aspect_key]
    else:
        frames = _inspect(scene, spec, folder)
    if spec['render_slots']:
        from aha3d.video_input import adaptive_blender

        destination = folder/'render'
        destination.mkdir(exist_ok=True)
        render_spec = dict(spec['settings'], size=spec['render_size'], views=spec['render_views'], percent=100)
        adaptive_blender.render_views(scene, render_spec, destination)
    if deps_before and _dependencies() != deps_before:
        raise ValueError('Scene external dependency changed during preview production')
    write(folder/'geometry.json', dict(frames=frames, dependencies=deps_before))


def _slots(spec, data):
    from aha3d.video_input.adaptive_tools import selected_slots
    if 'slots' in spec:
        return selected_slots(data, spec['slots'])
    # The host writes this compact source/ranked index alongside each controller.
    coverage = spec.get('coverage')
    if not coverage:
        for parent in Path(spec['config']).resolve().parents:
            index = parent/'source_inventory/coverage.json'
            if index.is_file():
                coverage = index
                break
    by_root = {i: [] for i in spec['roots']}
    if coverage:
        for row in read(coverage)['objects']:
            for root in by_root.keys() & set(row['model_root_ids']):
                by_root[root].extend(s for s in row['source_slots'] if type(s) is int and 0 <= s < len(data.frames))
    slots = [v[0] for v in by_root.values() if v] + [s for v in by_root.values() for s in v]
    return selected_slots(data, list(dict.fromkeys(slots or range(len(data.frames))))[:4])


def _validate_png_chunks(stream, size, path):
    signature = stream.read(8)
    if signature != b'\x89PNG\r\n\x1a\n':
        raise ValueError(f'Invalid PNG signature: {path}')
    hasher = sha256(signature)
    snapshot = bytearray(signature)
    while True:
        header = stream.read(8)
        if len(header) != 8:
            raise ValueError(f'Truncated PNG chunk header: {path}')
        length = int.from_bytes(header[:4], 'big')
        chunk_type = header[4:]
        if length + 4 > size - stream.tell():
            raise ValueError(f'Truncated PNG chunk {chunk_type!r}: {path}')
        hasher.update(header)
        snapshot.extend(header)
        expected_crc = zlib.crc32(chunk_type)
        remaining = length
        while remaining:
            count = min(remaining, 64 * 1024)
            data = stream.read(count)
            if len(data) != count:
                raise ValueError(f'Truncated PNG chunk {chunk_type!r}: {path}')
            hasher.update(data)
            snapshot.extend(data)
            expected_crc = zlib.crc32(data, expected_crc)
            remaining -= count
        crc = stream.read(4)
        if crc != expected_crc.to_bytes(4, 'big'):
            raise ValueError(f'Invalid PNG CRC for {chunk_type!r}: {path}')
        hasher.update(crc)
        snapshot.extend(crc)
        if chunk_type == b'IEND':
            if length != 0 or stream.read(1) or len(snapshot) != size:
                raise ValueError(f'Invalid PNG IEND length or trailing data: {path}')
            return hasher.hexdigest(), bytes(snapshot)


def _validate_png(path, size):
    from PIL import Image

    changed = f'Produced PNG changed during raster validation: {path}'
    expected_resolved = str(Path(path).resolve())
    stream = _open_regular_png(path, buffering=0)
    if stream is None:
        raise ValueError(changed)
    first_digest = None
    first_metadata = None
    with stream:
        for _ in range(3):
            stream.seek(0)
            before = os.fstat(stream.fileno())
            before_identity = _file_identity(before)
            if first_metadata is None:
                first_metadata = before_identity
            elif not _same_file_metadata(before_identity, first_metadata):
                raise ValueError(changed)
            digest, snapshot = _validate_png_chunks(stream, before.st_size, path)
            if first_digest is None:
                first_digest = digest
            elif digest != first_digest:
                raise ValueError(changed)
            with Image.open(io.BytesIO(snapshot)) as image:
                if image.size != size:
                    raise ValueError('Geometry render raster differs from requested source camera raster')
                image.load()
            after = os.fstat(stream.fileno())
            after_identity = _file_identity(after)
            if after_identity == before_identity:
                break
            if not _same_file_metadata(after_identity, before_identity):
                raise ValueError(changed)
        else:
            raise ValueError(changed)
    identity = dict(after_identity, sha256=digest, resolved=expected_resolved)
    current, resolved = _png_path_stat(path)
    verified = _verify_png_stat(identity, current, resolved=resolved, path=path)
    if verified is None:
        raise ValueError(changed)
    return dict(identity, ctime_ns=verified.st_ctime_ns)


def _produce(config, binding, spec, folder):
    from aha3d import workbench_runtime
    from aha3d.video_input import adaptive_tools
    from aha3d.video_input.geometry_review import process

    runtime = config['runtime']
    request = folder/'views.json'
    write(request, dict(spec, scene=binding['scene']))
    script = Path(__file__).resolve()
    command = [binding['blender'], '-b', binding['scene'], '-t', str(runtime.get('threads', 4)),
               '--disable-autoexec', '--python-exit-code', '1', '-P', str(script), '--', str(request)]
    env = dict(os.environ, PYTHONPATH=str(script.parents[2]/'src'))
    if binding['device'] != 'gpu' or not spec['render_slots']:
        env['CUDA_VISIBLE_DEVICES'] = ''
    images = {}
    if spec['render_slots']:
        render = folder/'render'
        if binding['device'] == 'gpu':
            config = dict(config, runtime=dict(runtime, workbench_blender=binding['blender']))
        admission = workbench_runtime.run(config, command, render/'blender.log', env=env)
        worker_path = render/'worker.json'
        worker = read(worker_path)
        workbench_runtime.verify(worker, admission)
        adaptive_tools.validate_render_result(binding['settings'], worker)
        if admission is not None:
            write(worker_path, worker)
        render_size = tuple(binding['render_size'])
        for view in spec['render_views']:
            path = render/('slot_%06d.png' % view['slot'])
            identity = _validate_png(path, render_size)
            images[str(view['slot'])] = dict(view=view, path=str(path), file=identity['file'],
                                             identity=identity)
    else:
        process(command, folder/'geometry.log', env=env, timeout=config.get('blender_timeout', 2400))
    geometry = read(folder/'geometry.json')
    return geometry, images


def _manifest(path, binding):
    if path is not None and path.is_file():
        manifest = read(path)
        recorded = manifest['binding']
        dependencies = recorded['dependencies']
        if (recorded == dict(binding, dependencies=dependencies)
                and all(_dependency(raw) == info and info['file'] is not None
                        for raw, info in dependencies.items())):
            return manifest
    return {}


def _copy_verified(source, expected, destination):
    partial = None
    try:
        if not isinstance(expected, dict) or expected.get('ctime_ns') is None:
            return False
        src = _open_regular_png(source)
        if src is None:
            return False
        with src:
            if 'sha256' not in expected and os.fstat(src.fileno()).st_ctime_ns != expected['ctime_ns']:
                return False
            payload, stat = _read_png(src, expected=expected)
            if payload is None:
                return False
            digest = sha256(payload).hexdigest()
            if 'sha256' in expected:
                if expected['sha256'] != digest:
                    return False
            elif stat.st_ctime_ns != expected['ctime_ns']:
                return False
            temp_path = destination.parent/f'.{destination.name}.{uuid4().hex}.tmp'
            fd = os.open(temp_path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o666)
            partial = temp_path
            with os.fdopen(fd, 'w+b') as dst:
                dst.write(payload)
                dst.flush()
                pre = os.fstat(dst.fileno())
                if pre.st_size != len(payload):
                    raise ValueError(f'Destination PNG changed during cache copy: {destination}')
                current, resolved = _png_path_stat(source)
                source_identity = dict(expected, ctime_ns=stat.st_ctime_ns, sha256=digest)
                if not _png_matches(source_identity, current, resolved=resolved, path=source):
                    return False
                os.replace(partial, destination)
                partial = None
                copied, post = _read_png(dst, expected=_file_identity(pre))
                if copied != payload:
                    raise ValueError(f'Destination PNG changed during cache copy: {destination}')
                identity = dict(_file_identity(post), sha256=digest,
                                resolved=str(destination.parent.resolve()/destination.name))
                current, resolved = _png_path_stat(destination)
                verified = _verify_png_stat(identity, current, resolved=resolved, path=destination)
                if verified is None:
                    raise ValueError(f'Destination PNG changed during cache copy: {destination}')
                return dict(identity, ctime_ns=verified.st_ctime_ns)
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
        return False
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)


def _store(cache_dir, binding, cached_renders, cached_bounds, images, bounds, views):
    if images:
        manifest = cache_dir/'renders.json'
        prior = cached_renders or (read(manifest) if manifest.is_file() else {})
        prior_images = prior.get('images', {})
        target = cache_dir/'images'
        target.mkdir(exist_ok=True)
        generation = uuid4().hex
        published = {}
        destinations = []
        try:
            for key, row in images.items():
                path = target/f'{generation}_{key}.png'
                destinations.append(path)
                identity = _copy_verified(row['path'], row['identity'], path)
                if not identity:
                    raise ValueError(f"Produced PNG changed during cache copy: {row['path']}")
                published[key] = dict(row, path=str(path), file=identity['file'], identity=identity)
            existing = prior_images if cached_renders.get('binding') == binding else {}
            updated = existing | published
            write(manifest, dict(binding=binding, images=updated))
        except Exception:
            for path in destinations:
                path.unlink(missing_ok=True)
            raise
        displaced = {Path(row['path']) for row in prior_images.values()} - {Path(row['path']) for row in updated.values()}
        for path in displaced:
            if path.suffix == '.png' and path.parent.resolve().is_relative_to(target):
                path.unlink(missing_ok=True)
    if bounds:
        if cached_bounds.get('binding') != binding:
            cached_bounds = {}
        write(cache_dir/'bounds.json', dict(binding=binding, bounds=cached_bounds.get('bounds', {}) | bounds,
                                           views=cached_bounds.get('views', {}) | {k: views[k] for k in bounds}))


def _prepare_scene(config, binding, roots, views, render_views, folder, xray, baseline, cache_dir):
    if (_dependency(binding['scene']) != binding['scene_file']
            or _dependency(binding['blender']) != binding['blender_file']):
        raise ValueError('Scene or Blender changed during preview')
    cached_renders = _manifest(cache_dir/'renders.json', binding) if cache_dir else {}
    cached_bounds = _manifest(cache_dir/'bounds.json', binding) if cache_dir else {}
    previous = _manifest(Path(baseline), binding) if baseline else {}
    images, bounds, edge_frames = {}, {}, {}
    used_dependencies = []
    for manifest in (cached_renders, previous):
        for key, view in render_views.items():
            row = manifest.get('images', {}).get(key)
            if key in images or not row or row['view'] != view:
                continue
            identity = row.get('identity')
            if not isinstance(identity, dict) or row.get('file') != identity.get('file'):
                continue
            if folder is not None and manifest is cached_renders:
                path = folder/'render'/f"slot_{view['slot']:06d}.png"
                path.parent.mkdir(exist_ok=True)
                identity = _copy_verified(row['path'], identity, path)
                if not identity:
                    continue
                row = dict(row, path=str(path), file=identity['file'], identity=identity)
            else:
                current, resolved = _png_path_stat(row['path'])
                verified = _verify_png_stat(identity, current, resolved=resolved, path=row['path'])
                if verified is None:
                    continue
                if verified.st_ctime_ns != identity.get('ctime_ns'):
                    row = dict(row, identity=dict(identity, ctime_ns=verified.st_ctime_ns))
            images[key] = row
            used_dependencies.append(manifest['binding']['dependencies'])
    for key, view in views.items():
        if cached_bounds.get('views', {}).get(key) == view:
            bounds[key] = cached_bounds['bounds'][key]
            used_dependencies.append(cached_bounds['binding']['dependencies'])
    if previous and (geometry_path := Path(baseline).with_name('geometry.json')).is_file():
        geometry = read(geometry_path)
        deps = previous['binding']['dependencies']
        if (geometry['dependencies'] == deps and 'roots' in geometry
                and set(roots).issubset(geometry['roots'])):
            for key, view in views.items():
                if key not in bounds and geometry['views'].get(key) == view:
                    bounds[key] = geometry['frames'][key]['boxes']
                    used_dependencies.append(deps)

    missing_images = render_views.keys() - images.keys()
    missing_bounds = views.keys() - bounds.keys()
    dependencies = used_dependencies[0] if used_dependencies else {}
    if any(deps != dependencies for deps in used_dependencies):
        raise ValueError('Scene or dependencies changed during preview')
    if missing_images or missing_bounds or xray:
        with (TemporaryDirectory(dir=cache_dir) if folder is None else nullcontext(folder)) as work:
            spec = dict(roots=roots, all_roots=bool(cache_dir), size=binding['raster'], xray=xray,
                        views=[view for k, view in views.items() if xray or k in missing_bounds],
                        bound_slots=[v['slot'] for k, v in views.items() if k in missing_bounds],
                        render_slots=[v['slot'] for k, v in render_views.items() if k in missing_images],
                        render_views=[v for k, v in render_views.items() if k in missing_images],
                        render_size=binding['render_size'], settings=binding['settings'])
            geometry, produced = _produce(config, binding, spec, Path(work))
            dependencies = geometry['dependencies']
            new_bounds = {k: geometry['frames'][k]['boxes'] for k in views if k in missing_bounds}
            edge_frames = geometry['frames'] if xray else {}
            if (_dependency(binding['scene']) != binding['scene_file']
                    or _dependency(binding['blender']) != binding['blender_file']
                    or any(_dependency(raw) != info for raw, info in dependencies.items())
                    or (used_dependencies and used_dependencies[0] != dependencies)):
                raise ValueError('Scene, Blender or dependencies changed during preview')
            if cache_dir:
                full_binding = dict(binding, dependencies=dependencies)
                cancel = cancel_event.get()
                if cancel is not None and cancel.is_set():
                    raise CancelledError()
                _store(cache_dir, full_binding, cached_renders, cached_bounds, produced, new_bounds, views)
            images.update(produced)
            bounds.update(new_bounds)
    if folder is None:
        return

    frames = {}
    for key in views:
        boxes = bounds[key]
        frames[key] = dict(edge_frames.get(key, {}), boxes={r: boxes[r] for r in roots if r in boxes})
    if (_dependency(binding['scene']) != binding['scene_file']
            or _dependency(binding['blender']) != binding['blender_file']
            or any(_dependency(raw) != info for raw, info in dependencies.items())):
        raise ValueError('Scene, Blender or dependencies changed during preview')
    write(folder/'geometry.json', dict(frames=frames, dependencies=dependencies, roots=roots, views=views))
    manifest = folder/'renders.json'
    write(manifest, dict(binding=dict(binding, dependencies=dependencies), images=images))
    return dict(images=images, frames=frames, manifest=str(manifest))


def _scene(config, data, scene, roots, slots, folder, xray, baseline=None):
    from aha3d import workbench_runtime
    from aha3d.video_input import adaptive_tools as atomic

    if folder is not None:
        folder.mkdir()
    scene = Path(scene).resolve()
    settings = atomic.render_settings(config)
    render_size, render_views = atomic.preview_views(data, slots, settings['percent'])
    runtime = config['runtime']
    device = settings['execution_device']
    blender = workbench_runtime.workbench_blender(runtime) if device == 'gpu' else runtime['blender']
    if not os.path.dirname(blender):
        found = shutil.which(blender)
        if found is None:
            raise FileNotFoundError(f'Blender executable {blender!r} not found on PATH')
        blender = found
    resolved_blender = str(Path(blender).resolve())
    binding = dict(scene=str(scene), scene_file=_dependency(scene), raster=list(data.size),
                   render_size=list(render_size), settings=settings, device=device, blender=resolved_blender,
                   blender_file=_dependency(resolved_blender))
    views = {str(v['slot']): v for v in atomic.views(data, slots)}
    render_views = {str(v['slot']): v for v in render_views}
    cache_root = config.get('_preview_cache')
    if not cache_root:
        return _prepare_scene(config, binding, roots, views, render_views, folder, xray, baseline, None)
    cancel = cancel_event.get()
    if cancel is not None and cancel.is_set():
        raise CancelledError()
    cache_dir = Path(cache_root).resolve()/signature(binding)[:24]
    cache_dir.mkdir(parents=True, exist_ok=True)
    with (cache_dir/'cache.lock').open('a') as lock:
        if cancel is None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        else:
            while not cancel.is_set():
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    cancel.wait(.1)
            if cancel.is_set():
                raise CancelledError()
        return _prepare_scene(config, binding, roots, views, render_views, folder, xray, baseline, cache_dir)


def prefetch_candidate(config, data, candidate_path, slots, *, cancel=None):
    """Populate shared renders and all-root bounds for a bound candidate."""
    from aha3d.video_input import adaptive_tools, agent_tools
    from aha3d.video_input.fixed_inputs import diagnostic_inputs

    token = cancel_event.set(cancel)
    try:
        if not config.get('_preview_cache') or not slots:
            return
        record = agent_tools.candidate(candidate_path, data)
        slots = adaptive_tools.selected_slots(data, slots)
        data = diagnostic_inputs(data, config.get('_diagnostic_frames') or Path(config['_preview_cache'])/'source')
        _scene(config, data, record['scene'], [], slots, None, False)
    finally:
        cancel_event.reset(token)


def _crop_rows(entries, data):
    from aha3d.video_input.adaptive_tools import selected_slots

    if not isinstance(entries, list):
        raise ValueError('crops must be a list')
    crops = {}
    w, h = data.size
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError('Each crop requires a slot and bbox_xyxy')
        slot, = selected_slots(data, [entry.get('slot')])
        box = entry.get('bbox_xyxy')
        if (not isinstance(box, list) or len(box) != 4 or any(type(x) is not int for x in box)
                or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)):
            raise ValueError(f'Crop {idx} needs a non-empty integer bbox_xyxy within the {w} x {h} diagnostic raster')
        label = entry.get('id', f'crop_{idx}')
        if not isinstance(label, str):
            raise ValueError('Crop id must be a string')
        crops.setdefault(slot, []).append(dict(kind='crop', id=label, crop_xyxy=box))
    return crops


def _root_row(root, scenes, key):
    boxes = {label: scene['frames'][key]['boxes'] for label, scene in scenes.items()}
    status = {label: ('missing' if root not in b else 'off_screen' if b[root] is None else 'in_frustum')
              for label, b in boxes.items()}
    visible = [b[root] for b in boxes.values() if b.get(root)]
    crop = ([min(b[0] for b in visible), min(b[1] for b in visible),
             max(b[2] for b in visible), max(b[3] for b in visible)] if visible else None)
    return dict(root=root, crop_xyxy=crop, projected_bounds={k: b.get(root) for k, b in boxes.items()}, status=status)


def _decode_photo(stream, changed, expected=None, *, initial_mismatch=None):
    from PIL import Image

    first_pixels = None
    for _ in range(3):
        stream.seek(0)
        before = _file_identity(os.fstat(stream.fileno()))
        if expected is None:
            expected = before
        elif not _same_file_metadata(before, expected):
            if first_pixels is None and initial_mismatch is not None:
                raise ValueError(initial_mismatch)
            raise ValueError(changed)
        with Image.open(stream) as image:
            photo = image.convert('RGB')
        stat = os.fstat(stream.fileno())
        after = _file_identity(stat)
        if before == after and first_pixels is None:
            return photo, stat
        if not _same_file_metadata(before, after):
            raise ValueError(changed)
        pixels = photo.size, photo.tobytes()
        if first_pixels is not None and pixels != first_pixels:
            raise ValueError(changed)
        if before == after:
            return photo, stat
        first_pixels = pixels
    raise ValueError(changed)


def _sheet(data, spec, slots, scenes, crops, out):
    import numpy as np
    from PIL import Image, ImageDraw
    from aha3d.video_input import mesh_xray

    roots = [] if 'preview' in spec else spec.get('roots', [])
    xray = bool(roots) and spec.get('xray')
    labels = ['source', *scenes] + (['source X-ray'] if xray else [])
    width = spec.get('tile_width', 288)
    if type(width) is not int or width < 64:
        raise ValueError('tile_width must be an integer of at least 64 pixels')
    height = round(width * 180 / 288)
    count = len(roots) * len(slots) + sum(map(len, crops.values()))
    sheet = Image.new('RGB', (width * len(labels), 22 + (height + 24) * count), '#202020')
    draw = ImageDraw.Draw(sheet)
    for col, label in enumerate(labels):
        draw.text((col * width + 6, 4), label)
    rows = []
    for slot in slots:
        key = str(slot)
        photo_path = data.frames[slot]['path']
        photo_resolved = str(Path(photo_path).resolve())
        # A buffered seek can reuse bytes from before a ctime-only change.
        photo_stream = _open_regular_png(photo_path, buffering=0)
        if photo_stream is None:
            raise ValueError(f'Cannot read source panel image: {photo_path}')
        changed = f'Source photo changed during decoding: {photo_path}'
        with photo_stream:
            photo, photo_stat = _decode_photo(photo_stream, changed)
        current, resolved = _png_path_stat(photo_path)
        photo_identity = _file_identity(photo_stat)
        if (current is None or resolved != photo_resolved
                or not _same_file_metadata(_file_identity(current), photo_identity)):
            raise ValueError(changed)
        if current.st_ctime_ns != photo_stat.st_ctime_ns:
            expected_raster = (photo.size, photo.tobytes())
            for _ in range(3):
                photo_stream = _open_regular_png(photo_path, buffering=0)
                if photo_stream is None:
                    raise ValueError(changed)
                with photo_stream:
                    redecoded, stat = _decode_photo(photo_stream, changed, photo_identity)
                if (redecoded.size, redecoded.tobytes()) != expected_raster:
                    raise ValueError(changed)
                current, resolved = _png_path_stat(photo_path)
                if current is None or resolved != photo_resolved:
                    raise ValueError(changed)
                current_identity = _file_identity(current)
                decoded_identity = _file_identity(stat)
                if current_identity == decoded_identity:
                    break
                if not _same_file_metadata(current_identity, decoded_identity):
                    raise ValueError(changed)
            else:
                raise ValueError(changed)
        panels = [photo]
        for scene in scenes.values():
            row = scene['images'][key]
            path = row['path']
            identity = row.get('identity')
            before_decode = f'Scene panel image changed before decoding: {path}'
            if not isinstance(identity, dict) or identity.get('ctime_ns') is None:
                raise ValueError(before_decode)
            stream = _open_regular_png(path, buffering=0)
            if stream is None:
                raise ValueError(before_decode)
            changed = f'Scene panel image changed during decoding: {path}'
            with stream:
                initial = os.fstat(stream.fileno())
                if not _same_file_metadata(_file_identity(initial), identity):
                    raise ValueError(before_decode)
                ctime_matches = initial.st_ctime_ns == identity['ctime_ns']
                panel = None
                if ctime_matches:
                    panel, decode_stat = _decode_photo(stream, changed, identity, initial_mismatch=before_decode)
                if panel is None or decode_stat.st_ctime_ns != identity['ctime_ns']:
                    if 'sha256' not in identity:
                        raise ValueError(before_decode)
                    payload, decode_stat = _read_png(stream, expected=identity)
                    if payload is None or sha256(payload).hexdigest() != identity['sha256']:
                        raise ValueError(changed if ctime_matches else before_decode)
                    with Image.open(io.BytesIO(payload)) as image:
                        verified_panel = image.convert('RGB')
                    if panel is not None and (panel.size != verified_panel.size
                                              or panel.tobytes() != verified_panel.tobytes()):
                        raise ValueError(changed)
                    panel = verified_panel
            current, resolved = _png_path_stat(path)
            snapshot = dict(identity, ctime_ns=decode_stat.st_ctime_ns)
            if not _png_matches(snapshot, current, resolved=resolved, path=path):
                raise ValueError(changed)
            panels.append(panel)
        if xray:
            final = scenes[next(reversed(scenes))]['frames'][key]
            with np.load(final['edges']) as archive:
                edges = archive['edges']
        slot_rows = [_root_row(root, scenes, key) for root in roots]
        for row in slot_rows + crops.get(slot, []):
            crop = row['crop_xyxy']
            label = row['root'] if 'root' in row else row['id']
            status = '  '.join(f'{k} {v}' for k, v in row.get('status', {}).items())
            y = 22 + len(rows) * (height + 24)
            draw.text((6, y + 3), f'{label}   slot {slot}   {status}')
            row_panels = panels.copy()
            if crop and xray and 'root' in row:
                overlay = photo
                if any(r['root_id'] == label for r in final['geometry']['edge_ranges']):
                    selected = mesh_xray.root_edges(edges, final['geometry'], label)
                    overlay, _ = mesh_xray.source_composite(photo, selected, data.K(slot), data.pose(slot))
                row_panels.append(overlay)
            if crop:
                crop_w, crop_h = crop[2] - crop[0], crop[3] - crop[1]
                scale = min(width / crop_w, height / crop_h)
                tile_size = max(1, round(crop_w * scale)), max(1, round(crop_h * scale))
                for col, panel in enumerate(row_panels):
                    area = tuple(v * panel.size[i % 2] / data.size[i % 2] for i, v in enumerate(crop))
                    tile = panel.resize(tile_size, Image.Resampling.LANCZOS, box=area)
                    sheet.paste(tile, (width * col + (width - tile.width)//2, y + 22))
            rows.append(dict(row, slot=slot, source_frame=data.frames[slot]['source_frame'],
                             timeline_frame=data.frames[slot]['timeline_frame'], raster=list(data.size)))
    path = out/'comparison.png'
    sheet.save(path)
    result = dict(sheet=str(path), rows=rows, columns=labels)
    if roots:
        result['bounds_evidence'] = 'projected world bounds in the camera frustum'
    return result


def _saved_scenes(renders, data, slots):
    from aha3d.video_input import adaptive_tools as atomic

    scenes = {}
    for side, path in renders.items():
        manifest = read(path)
        binding = manifest['binding']
        if binding['raster'] != list(data.size):
            raise ValueError(f'Saved {side} raster differs from the diagnostic raster')
        _, views = atomic.preview_views(data, slots, binding['settings']['percent'])
        for view in views:
            slot = view['slot']
            img = manifest['images'].get(str(slot))
            if img is None:
                raise ValueError(f'Saved {side} preview is missing slot {slot}')
            if img['view'] != view:
                raise ValueError(f'Saved {side} view differs for slot {slot}')
            current, resolved = _png_path_stat(img['path'])
            observed = _file_identity(current) if current is not None else None
            changed = f'Saved {side} image missing or modified for slot {slot}'
            if observed is None or observed['file'] != img['file']:
                raise ValueError(changed)
            if 'identity' not in img:
                manifest['images'][str(slot)] = dict(img, identity=dict(observed, resolved=resolved))
            else:
                verified = _verify_png_stat(img['identity'], current, resolved=resolved, path=img['path'])
                if verified is None:
                    raise ValueError(changed)
                if verified.st_ctime_ns != img['identity'].get('ctime_ns'):
                    manifest['images'][str(slot)] = dict(img, identity=dict(img['identity'], ctime_ns=verified.st_ctime_ns))
        scenes[side] = manifest
    return scenes


def run(spec, out):
    from aha3d.video_input import agent_tools
    from aha3d.video_input.fixed_inputs import diagnostic_inputs, load_inputs

    placement_feedback = spec.get('placement_feedback', False)
    if type(placement_feedback) is not bool:
        raise ValueError('placement_feedback must be a boolean')
    if placement_feedback and (
            'preview' in spec or 'blend' in spec
            or not all(isinstance(value, str) and value.strip()
                       for value in (spec.get('candidate'), spec.get('script')))):
        raise ValueError('placement_feedback requires a candidate and script '
                         'so before/after object membership is authoritative')

    def _placement_feedback(config, before, after, record, built_candidate_path, roots, out):
        from aha3d.engine.budget import BudgetStop

        try:
            from aha3d.video_input import edit_feedback, inventory_placement

            agent_tools.atomic.blender(config, str(before), out/'placement_before', 'inventory_support')
            agent_tools.atomic.blender(config, str(Path(after).resolve()), out/'placement_after', 'inventory_support')
            before_p = out/'placement_before'/'placement.json'
            after_p = out/'placement_after'/'placement.json'
            before_report, after_report = read(before_p), read(after_p)
            before_ids = [o['id'] for o in record['objects']]
            after_ids = [o['id'] for o in read(built_candidate_path)['objects']]
            before_proj, _ = inventory_placement.project_report(before_ids, before_report)
            after_proj, _ = inventory_placement.project_report(after_ids, after_report)
            # Display roots can omit edited objects, especially in crop-only previews.
            old, new = set(before_ids), set(after_ids)
            changed_ids = sorted(set(roots) | (old ^ new) |
                                 {r for r in old & new if before_proj[r] != after_proj[r]})
            report = edit_feedback.placement_delta_from_reports(
                before_report, after_report, before_ids=before_ids, after_ids=after_ids, changed_ids=changed_ids,
                before_candidate=str(Path(spec['candidate']).resolve()),
                after_candidate=str(Path(built_candidate_path).resolve()),
                before_path=str(before_p), after_path=str(after_p))
            fb_path = out/'edit_feedback.json'
            write(fb_path, report)
            return edit_feedback.compact_feedback(report, report_path=str(fb_path))
        except BudgetStop:
            raise
        except Exception as error:
            lines = str(error).splitlines()
            reason = lines[0][:180] if lines else type(error).__name__
            return dict(status='unavailable', reason=reason)

    roots = spec.get('roots', [])
    if 'preview' in spec:
        if any(k in spec for k in ('candidate', 'scene', 'blend', 'script')) or spec.get('xray'):
            raise ValueError('preview is exclusive with candidate, scene, blend, script and xray=true')
        if not spec.get('crops') or not spec.get('config'):
            raise ValueError('Saved preview requires config and non-empty crops')
    elif bool(spec.get('candidate')) == bool(spec.get('scene')) or not (roots or spec.get('crops') or spec.get('slots')):
        raise ValueError('Supply one candidate or scene and at least one root, crop or slot')
    if ('blend' in spec or 'script' in spec) and ('candidate' not in spec or 'blend' in spec and 'script' in spec):
        raise ValueError('A single blend or script variant requires a parent candidate')
    config = read(spec['config'])
    native = load_inputs(config['frames'], config['cameras'])
    data = diagnostic_inputs(native, config.get('_diagnostic_frames') or out/'source')
    crops = _crop_rows(spec.get('crops', []), data)
    if 'preview' in spec:
        path = Path(spec['preview']).resolve()
        if path.is_dir():
            path = path/'result.json'
        renders = read(path)['renders']
        slots = list(crops)
        scenes = _saved_scenes(renders, data, slots)
        result = _sheet(data, spec, slots, scenes, crops, out)
        return dict(result, native_raster=list(native.size), preview=str(path), renders=renders)
    record = agent_tools.candidate(spec['candidate'], native) if 'candidate' in spec else {}
    before = Path(record['scene'] if record else spec['scene']).resolve()
    after = spec.get('blend')
    if 'script' in spec:
        context_path = Path(spec['authoring_context']).resolve()
        context = read(context_path)
        if (context_path != Path(spec['candidate']).resolve().with_name('context.json')
                and Path(context.get('source_scene', '')).resolve() != before):
            raise ValueError('Authoring context must belong to the parent candidate or an edit of its scene')
        if (Path(context['frames']).resolve(), Path(context['cameras']).resolve()) != (native.frames_path, native.cameras_path):
            raise ValueError('Parent authoring context uses different frozen inputs')
        edit = dict(spec.get('edit', {}), script_path=spec['script'], candidate=spec['candidate'], slots=context['slots'])
        scratch = out/'build'
        scratch.mkdir()
        built = agent_tools.build(config, native, edit, scratch, Path(context['project_root']), previous=record)
        after = read(built['candidate'])['scene']
    selected = _slots(spec, native) if roots or 'slots' in spec else []
    if not roots and not crops and 'slots' in spec:
        crops = _crop_rows([dict(slot=s, bbox_xyxy=[0, 0, *data.size], id=f'slot_{s}') for s in selected], data)
    slots = list(dict.fromkeys([*selected, *crops]))
    scenes = {}
    xray = bool(roots) and spec.get('xray', False)
    label = 'before' if after else 'render'
    scenes[label] = _scene(config, data, before, roots, slots, out/label, xray and not after, spec.get('baseline'))
    if after:
        scenes['after'] = _scene(config, data, Path(after).resolve(), roots, slots, out/'after', xray)
    result = _sheet(data, spec, slots, scenes, crops, out)
    if placement_feedback:
        result['edit_feedback'] = _placement_feedback(config, before, after, record, built['candidate'], roots, out)
    return dict(result, native_raster=list(native.size), renders={label: s['manifest'] for label, s in scenes.items()})


if __name__ == '__main__':
    request = Path(sys.argv[sys.argv.index('--') + 1])
    _inspect_and_render(read(request), request.parent)

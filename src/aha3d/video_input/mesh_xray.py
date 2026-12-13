"""Read-only, calibrated whole-scene feature-edge evidence for video P2.

One background Blender invocation freezes evaluated model feature edges and renders
the available full static reference mesh. Photo overlays project those world edges
with the caller's OpenCV cameras, independent of the saved Blender camera. Orange
edges have no depth test: hidden edges remain visible and do not prove depth fit.
"""
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from aha3d.io import file_record, read, signature, write
from aha3d.preview_size import blender_preview_size, preview_size

HERE = Path(__file__).resolve().parent
ORANGE = (255, 100, 25)


def _clip_raster(segments, size):
    """Liang-Barsky clipping prevents huge near-plane coordinates reaching PIL."""
    start, delta = segments[:, 0], segments[:, 1] - segments[:, 0]
    low, high = np.zeros(len(start)), np.ones(len(start))
    valid = np.isfinite(segments).all(axis=(1, 2))
    for axis, limit in enumerate(np.asarray(size) - 1):
        moving = np.abs(delta[:, axis]) > 1e-12
        valid &= moving | ((start[:, axis] >= 0) & (start[:, axis] <= limit))
        a = np.divide(-start[:, axis], delta[:, axis], out=np.full(len(start), -np.inf), where=moving)
        b = np.divide(limit - start[:, axis], delta[:, axis], out=np.full(len(start), np.inf), where=moving)
        low = np.maximum(low, np.minimum(a, b)); high = np.minimum(high, np.maximum(a, b))
    valid &= low <= high
    result = np.stack([start[valid] + low[valid, None] * delta[valid],
                       start[valid] + high[valid, None] * delta[valid]], axis=1)
    return np.clip(result, 0, np.asarray(size) - 1), np.flatnonzero(valid)


def project_edges(edges, K, c2w, size, near=1e-4):
    """Project and clip world segments at exact OpenCV calibration/raster size."""
    edges, K, c2w = np.asarray(edges, float), np.asarray(K, float), np.asarray(c2w, float)
    if edges.ndim != 3 or edges.shape[1:] != (2, 3) or K.shape != (3, 3) or c2w.shape != (4, 4):
        raise ValueError('Expected N x 2 x 3 edges, 3 x 3 K and 4 x 4 camera-to-world')
    w2c = np.linalg.inv(c2w)
    camera = edges @ w2c[:3, :3].T + w2c[:3, 3]
    valid = np.isfinite(camera).all(axis=(1, 2)) & (camera[:, :, 2] >= near).any(axis=1)
    indices = np.flatnonzero(valid); camera = camera[valid].copy()
    for endpoint in (0, 1):
        behind = camera[:, endpoint, 2] < near
        a, b = camera[behind, endpoint], camera[behind, 1 - endpoint]
        t = (near - a[:, 2]) / (b[:, 2] - a[:, 2])
        camera[behind, endpoint] = a + t[:, None] * (b - a)
    pixels = camera @ K.T
    pixels = pixels[:, :, :2] / pixels[:, :, 2:3]
    pixels, kept = _clip_raster(pixels, size)
    return pixels, indices[kept]


def edge_mask(segments, size, width=2):
    mask = Image.new('L', tuple(map(int, size)), 0)
    draw = ImageDraw.Draw(mask)
    for a, b in np.asarray(segments):
        draw.line((*a, *b), fill=255, width=max(1, int(width)))
    return mask


def preview_photo(photo, K, *, size=None):
    """Prepare RGB and intrinsics on the same raster before projecting any edges."""
    native_size = photo.size
    size = size or preview_size(*native_size)
    k = np.diag([size[0] / native_size[0], size[1] / native_size[1], 1.]) @ K
    if size != native_size:
        photo.draft('RGB', size)
        return photo.convert('RGB').resize(size, Image.Resampling.LANCZOS, reducing_gap=2), k
    return photo.convert('RGB'), k


def _edge_overlay(photo, segments, width):
    mask = edge_mask(segments, photo.size, width)
    return Image.composite(Image.new('RGB', photo.size, ORANGE), photo, mask), mask


def source_composite(photo, edges, K, c2w, width=2):
    """Overlay every projected feature edge, with no reference/model depth test."""
    photo, k = preview_photo(photo, K)
    segments, _ = project_edges(edges, k, c2w, photo.size)
    return _edge_overlay(photo, segments, width)


def root_edges(edges, geometry, identity):
    """Select a complete semantic assembly from the original evaluated edge export."""
    rows = [r for r in geometry['edge_ranges'] if r['root_id'] == identity]
    if not rows:
        raise ValueError('Feature-edge export has no semantic root: ' + identity)
    return np.concatenate([edges[r['start']:r['stop']] for r in rows])


def object_overlays(data, manifest, by_slot, out):
    """Project each root's rear/bottom/hidden edges once, with no depth-mask clipping."""
    out = Path(out)
    with np.load(Path(manifest['manifest']).parent / 'model_edges.npz') as archive:
        edges = archive['edges']
    selected = {identity: root_edges(edges, manifest['geometry'], identity)
                for identities in by_slot.values() for identity in identities}
    result = {}
    for slot, identities in by_slot.items():
        folder = out / ('slot_%06d' % slot)
        folder.mkdir(parents=True, exist_ok=True)
        result[slot] = {}
        with Image.open(data.frames[slot]['path']) as source:
            photo, k = preview_photo(source, data.K(slot), size=blender_preview_size(*data.size))
            pose = data.pose(slot)
            for identity in identities:
                segments, _ = project_edges(selected[identity], k, pose, photo.size)
                overlay, _ = _edge_overlay(photo, segments, 2)
                path = folder / ('feature_xray_%s.png' % identity)
                overlay.save(path)
                result[slot][identity] = str(path)
    return result


def reference_input(config):
    """Bind the optional saved full reference; never manufacture a sparse fallback."""
    path = config.get('reference')
    unavailable = dict(status='unavailable', diagnostic_policy='Model-only diagnostics; no reliable reference supplied')
    if not path:
        unavailable['reason'] = config.get('reference_failure_note', 'No reference configured')
        return unavailable
    path = Path(path).resolve()
    if not path.is_file():
        return dict(unavailable, reason='Configured reference is missing', path=str(path))
    checksum = file_record(path)
    manifest_path = path.with_name('manifest.json')
    if not manifest_path.is_file():
        return dict(unavailable, reason='Reference provenance manifest is missing', path=str(path), file=checksum)
    manifest = read(manifest_path)
    expected = manifest.get('layers_file')
    encoded_record = 'file-record-v1:%s:%s' % (checksum['size'],checksum['mtime_ns'])
    if expected is None and manifest.get('layers_sha256') == encoded_record:
        expected = checksum  # This saved Pi3X record encodes metadata, not a byte digest.
    if expected != checksum:
        return dict(unavailable, reason='Reference file metadata differs from its provenance manifest', path=str(path), file=checksum)
    result = dict(status='available', path=str(path), file=checksum,
                  provenance=str(manifest_path), provenance_file=file_record(manifest_path),
                  diagnostic_policy='Full static source-colored reference mesh, explicit ceiling cut; no independent fit')
    if config.get('reference_review') and Path(config['reference_review']).is_file():
        result['review'] = str(Path(config['reference_review']).resolve())
        result['review_file'] = file_record(config['reference_review'])
    return result


def _font(size=17):
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default()


def _sheet(panels, target, columns=2, cell=640):
    rows = (len(panels) + columns - 1) // columns
    result = Image.new('RGB', (cell * columns, (cell + 65) * rows), (24, 27, 31))
    draw = ImageDraw.Draw(result)
    for index, (label, path) in enumerate(panels):
        x, y = (index % columns) * cell, (index // columns) * (cell + 65)
        with Image.open(path) as image:
            image.thumbnail((cell, cell))
            result.paste(image, (x + (cell - image.width) // 2, y + 65 + (cell - image.height) // 2))
        draw.multiline_text((x + 10, y + 8), label, font=_font(), fill='white', spacing=3)
    result.save(target)


def render_xray(config, data, scene_path, slots, out, *, validate_cameras=False):
    """Return and persist manifest.json for read-only whole-scene X-ray evidence.

    ``data`` is fixed_inputs.Inputs. ``slots`` indexes its frames. Options live in
    ``config['xray']``: edge_angle_degrees (25), line_width (2), diagnostic_size
    (700), optional explicit max_slots budget, timeout (1200). A completed output may be reused only
    with the exact scene/reference/photos/cameras/code binding and intact images.
    """
    scene_path, out = Path(scene_path).resolve(), Path(out).resolve()
    options = dict(edge_angle_degrees=25, line_width=2, diagnostic_size=700,
                   max_slots=None, timeout=1200, max_edges=2_000_000)
    options.update(config.get('xray', {}))
    slots = list(dict.fromkeys(slots))
    if not slots or any(type(s) is not int or not 0 <= s < len(data.frames) for s in slots):
        raise ValueError('X-ray slots must be nonempty available frame indices')
    cap = options['max_slots']
    if cap is not None:
        if type(cap) is not int or cap < 1:
            raise ValueError('Configured max_slots budget must be a positive integer')
        if len(slots) > cap:
            raise ValueError('X-ray request exceeds the explicitly configured max_slots budget')
    reference = reference_input(config)
    # Without a valid reference this producer exports/project edges only; no raster job exists.
    rendering = reference['status'] == 'available'
    execution_device = config.get('workbench_device','cpu') if rendering else 'cpu'
    frames = []
    for slot in slots:
        frame = data.frames[slot]
        photo = Path(frame['path']).resolve(); checksum = file_record(photo)
        if frame.get('file') and frame['file'] != checksum:
            raise ValueError('Source photo hash identity changed: ' + str(photo))
        frames.append(dict(slot=slot, source_frame=frame['source_frame'],
            timeline_frame=frame.get('timeline_frame', frame['source_frame'] + 1),
            photo=str(photo), photo_file=checksum,
            K=np.asarray(data.K(slot), float).tolist(), c2w=np.asarray(data.pose(slot), float).tolist()))
    binding = dict(scene=str(scene_path), scene_file=file_record(scene_path), size_wh=list(data.size),
                   frames=frames, inputs=getattr(data, 'binding', {}), reference=reference,
                   validate_cameras=validate_cameras,
                   options=options, execution_device=execution_device,
                   runtime_binary=((config['runtime'].get('workbench_blender') or config['runtime']['blender']) if execution_device=='gpu' else config['runtime']['blender']),
                   code={p.name: file_record(p) for p in (Path(__file__), HERE / 'mesh_xray_blender.py',
                       HERE.parent / 'workbench_runtime.py')})
    if validate_cameras:
        for name in ('adaptive_blender.py', 'camera.py'):
            binding['code'][name] = file_record(HERE / name)
    if out == scene_path.parent or out in scene_path.parents:
        raise ValueError('Use a distinct evidence output directory')
    out.mkdir(parents=True, exist_ok=True)
    bound = out / 'binding.json'
    if bound.exists():
        if read(bound) != binding:
            raise ValueError('X-ray evidence inputs changed; use a new output directory')
        if (out / 'manifest.json').exists():
            previous = read(out / 'manifest.json')
            if all((out / p).is_file() and file_record(out / p) == h for p, h in previous['artifacts'].items()):
                return previous
            raise ValueError('Persisted X-ray evidence changed or is incomplete; use a new output directory')
    else:
        if any(out.iterdir()):
            raise ValueError('X-ray output directory is not empty and has no input binding')
        write(bound, binding)
    spec = dict(binding=binding, reference=reference, options=options,
                model_frame=frames[0]['timeline_frame'])
    if validate_cameras:
        from .adaptive_tools import views
        spec.update(camera_views=views(data, slots), camera_size=list(data.size))
    write(out / 'request.json', spec)
    from aha3d import workbench_runtime
    log = out / 'extract.log'
    extraction_path = out / 'extraction.json'
    gpu_binding = None
    if not extraction_path.exists():
        if log.exists():
            raise ValueError('Previous X-ray extraction is incomplete; inspect extract.log and use a new output directory')
        env = dict(os.environ, PYTHONPATH=str(HERE.parents[1]))
        if execution_device == 'cpu':
            env['CUDA_VISIBLE_DEVICES'] = ''
        command = [str(config['runtime']['blender']), '-b', '-t', str(config['runtime'].get('threads', 8)),
                   '--disable-autoexec', '--python-exit-code', '1', str(scene_path),
                   '-P', str(HERE / 'mesh_xray_blender.py'), '--', str(out / 'request.json'), str(out)]
        gpu_binding = workbench_runtime.run(dict(config,blender_timeout=options['timeout'],workbench_device=execution_device), command, log, env=env)
    if Path(str(log)+'.exit').read_text().strip() != '0':
        raise ValueError('X-ray worker did not exit successfully')
    extraction = read(extraction_path)
    if execution_device == 'gpu' and gpu_binding is None:
        gpu_binding = read(out / 'gpu_execution.json')
        if not (isinstance(gpu_binding, dict)
                and isinstance(gpu_binding.get('nvml_uuid'), str) and gpu_binding['nvml_uuid'].strip()
                and type(gpu_binding.get('multi_gpu')) is bool
                and 'vulkan_uuid' in gpu_binding
                and (gpu_binding['vulkan_uuid'] is None
                     or (isinstance(gpu_binding['vulkan_uuid'], str) and gpu_binding['vulkan_uuid'].strip()))):
            raise ValueError('GPU execution receipt must be a valid GPU binding object')
    workbench_runtime.verify(extraction, gpu_binding)
    if extraction['binding_signature'] != binding:
        raise ValueError('Extracted model edges are bound to different inputs')
    write(extraction_path, extraction)
    with np.load(out / 'model_edges.npz') as archive:
        edges = archive['edges']
    source_views, artifacts = [], []
    for record in frames:
        stem = 'source_%06d' % record['slot']
        with Image.open(record['photo']) as photo:
            if list(photo.size) != list(data.size):
                raise ValueError('Source photo raster differs from supplied calibration')
            original, k = preview_photo(photo, record['K'])
            segments, _ = project_edges(edges, k, record['c2w'], original.size)
            overlay, mask = _edge_overlay(original, segments, options['line_width'])
            overlay.save(out / (stem + '_xray.png'))
            mask.save(out / (stem + '_edges.png'))
            original.save(out / (stem + '_photo.png'))
        paths = {k: str(out / (stem + suffix)) for k, suffix in
                 [('overlay', '_xray.png'), ('edges', '_edges.png'), ('photo_copy', '_photo.png')]}
        artifacts.extend(Path(p) for p in paths.values())
        source_views.append(dict(record, **paths, size_wh=list(original.size), source_size_wh=list(data.size),
                                 K=k.tolist(), source_K=record['K'],
                                 mode='source_photo_xray_no_depth_test',
                                 projected_edges=len(segments)))
    diagnostics = []
    for view in extraction['diagnostic_views']:
        size, center, extent = view['size'], np.asarray(view['center']), view['extent']
        pixels = (edges - center) @ np.asarray([view['right'], view['down']]).T * (size / extent) + size / 2
        pixels, kept = _clip_raster(pixels, (size, size))
        mask = edge_mask(pixels, (size, size), options['line_width'])
        reference_image = out / view['reference_image'] if view.get('reference_image') else None
        if reference_image:
            with Image.open(reference_image) as image:
                base = image.convert('RGB')
            artifacts.append(reference_image)
        else:
            base = Image.new('RGB', (size, size), (30, 33, 38))
        overlay = Image.composite(Image.new('RGB', base.size, ORANGE), base, mask)
        target = out / (view['name'] + '_xray.png'); overlay.save(target); artifacts.append(target)
        diagnostics.append(dict(view, overlay=str(target), projected_edges=len(kept),
                                reference_image=str(reference_image) if reference_image else None,
                                reference_status=extraction['reference']['status'],
                                mode='reference_mesh_xray_no_depth_test' if reference_image else 'model_only_xray_no_reference'))
    overview = out / 'overview_xray.png'
    first = source_views[0]
    panels = [('Source slot %d: exact full-photo camera\nOrange mesh feature edges; no depth test' % first['slot'], first['overlay'])]
    panels += [(v['name'].title() + (': source-colored static reference mesh' if v['reference_status'] == 'available'
                else ': REFERENCE UNAVAILABLE; model only') + '\nOrange model edges; no depth test', v['overlay']) for v in diagnostics]
    _sheet(panels, overview); artifacts.append(overview)
    photo_sheet = out / 'source_photo_xray.png'
    _sheet([('Source slot %d / frame %d\nOrange mesh feature edges; no depth test' % (v['slot'], v['source_frame']),
             v['overlay']) for v in source_views], photo_sheet)
    artifacts.append(photo_sheet)
    artifacts.extend([out / 'model_edges.npz', out / 'extraction.json'])
    manifest = dict(schema_version=1, manifest=str(out / 'manifest.json'), binding=str(bound),
                    binding_signature=binding, scene=str(scene_path), scene_file=binding['scene_file'],
                    size_wh=list(preview_size(*data.size)), source_size_wh=list(data.size), source_views=source_views, diagnostic_views=diagnostics,
                    reference=extraction['reference'], geometry=extraction['geometry'],
                    overview=str(overview), source_overview=str(photo_sheet),
                    legend='Orange: evaluated generated-mesh feature edges, including hidden edges. No depth test. '
                           'Source views preserve the supplied camera and use K scaled to the displayed raster. Orthographic views share one world frame; '
                           'reference is source-colored geometry, not ground truth. No geometry fitting or offset.',
                    artifacts={p.relative_to(out).as_posix(): file_record(p) for p in artifacts})
    write(out / 'manifest.json', manifest)
    return manifest

"""Program-owned, candidate-bound RGB/Pi3X evidence pages (never scan evaluation).

Public APIs: coarse(config, data, candidate, slots, out, root, before=None) and
objects(config, data, candidate, object_ids, slots, out, root,
        source_boxes=None, before=None, contexts=None, edge_angle_degrees=None).

Explicit requests retain every valid source slot and target. Automatic joint
selection defaults to two jointly visible views; a per-target union is a labeled
fallback. Presentation pages do not limit the requested evidence cohort.
Optional config['panel_receipts'] supplies existing receipt paths. Otherwise only
the exact candidate's known feedback locations are inspected. Original image
paths and crop transforms live in manifest.json; result['images'] contains only
paged collages, so callers can deliver selected pages without raw attachments.
"""
from pathlib import Path
import math
import re
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from aha3d.preview_size import blender_preview_size

from aha3d.io import file_record, file_snapshot, read, write
from aha3d.video_input import agent_tools, depth_review
from aha3d.video_input.adaptive_tools import selected_slots, validate_roi
from . import rendering

LIMITS = [
    'RGB and inferred/native cameras only; depth is predicted Pi3X consistency, not independent GT.',
    'Geometry previews omit source lighting/textures/reflections; displayed base colors are authored material colors, not source appearance. Complete root feature-edge overlays include hidden model features; sampled visibility is auxiliary, not observed hidden geometry.',
    'A residual may hit background behind an object. Neither ranking nor a crop identifies the responsible source object.',
    'Image pages, metadata compatibility and successful operations do not establish source fidelity or acceptance.',
]
XRAY_POLICY = 'object_gpu_depth_id_features_v5_gpu_strokes'
VIEW_POLICY = 'selector_gpu_id_ranking_v2'
FINE_POLICY = 'readable_group_feature_roi_v5'


def _path(path):
    return str(Path(path).resolve())


def _slots(data, slots):
    selected_slots(data, slots)
    return list(slots)


def _record(candidate, data):
    return agent_tools.candidate(_path(candidate), data)


def _no_scans(config):
    if config.get('reference_source') == 'provided_rgbd' or config.get('reference_bundle'):
        raise ValueError('Scope evidence accepts RGB/Pi3X only; scan/reference-bundle inputs belong to evaluation')


def _preview(config):
    return dict(policy=rendering.POLICY, mode=rendering.mode(config), engine='BLENDER_WORKBENCH',
                execution_device=config.get('workbench_device', 'cpu'))


def _render_label(config, when):
    return when + (' geometry base colors' if rendering.mode(config) == 'material' else ' gray clay')


def _edge_angle(config, value):
    value = config.get('xray', {}).get('edge_angle_degrees', 25.) if value is None else value
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 180:
        raise ValueError('edge_angle_degrees must be finite numeric 0..180; 0 requests evaluated wireframe')
    return float(value)


def _image(path, size):
    target = blender_preview_size(*size)
    with Image.open(path) as raw:
        if raw.size not in (tuple(size), target):
            raise ValueError('Evidence raster differs from the calibrated source: ' + str(path))
        raw.draft('RGB', target)
        picture = raw.convert('RGB')
        if picture.size != target:
            picture = picture.resize(target, Image.Resampling.LANCZOS, reducing_gap=2)
    # No EXIF transposition, rotation, camera fitting or appearance adjustment.
    return picture


def _crop(picture, box, native_size):
    """Half-open original-raster box, mapped to this image without changing axes."""
    validate_roi(list(box), native_size)
    sx, sy = picture.width / native_size[0], picture.height / native_size[1]
    mapped = (math.floor(box[0] * sx), math.floor(box[1] * sy),
              math.ceil(box[2] * sx), math.ceil(box[3] * sy))
    return picture.crop(mapped), list(mapped)


def _pad(box, size, fraction):
    dx = max(4, math.ceil((box[2] - box[0]) * fraction))
    dy = max(4, math.ceil((box[3] - box[1]) * fraction))
    return [max(0, box[0] - dx), max(0, box[1] - dy),
            min(size[0], box[2] + dx), min(size[1], box[3] + dy)]


def _union(boxes):
    boxes = [b for b in boxes if b is not None]
    return ([min(b[0] for b in boxes), min(b[1] for b in boxes),
             max(b[2] for b in boxes), max(b[3] for b in boxes)] if boxes else None)


def _placeholder(message, size=(384, 512)):
    image = Image.new('RGB', size, '#e3e5e8')
    draw = ImageDraw.Draw(image)
    words, lines, line = str(message).split(), [], ''
    for word in words:
        if len(line) + len(word) > 42:
            lines.append(line); line = ''
        line += (' ' if line else '') + word
    lines.append(line)
    draw.multiline_text((12, 16), '\n'.join(lines), fill='#26313a', spacing=6)
    return image


def _page(out, pages, title, panels, *, native=False, locator=None, **binding):
    """One bounded row of panels. Native tiles retain their original source coordinates."""
    width = max(im.width for _, im in panels) if native else 384
    height = max(im.height for _, im in panels) if native else 512
    header = 100 if locator else 60
    page_size = (width * len(panels), height + header + 4)
    canvas = Image.new('RGB', page_size, '#f0f2f5')
    draw = ImageDraw.Draw(canvas)
    draw.text((7, 6), title, fill='#152431')
    for column, (label, im) in enumerate(panels):
        label_lines = textwrap.wrap(label, width=max(15, width // 7))
        draw.multiline_text((column * width + 7, 26), '\n'.join(label_lines[:2]), fill='#152431', spacing=2)
        shown = im.copy()
        shown.thumbnail((width, height), Image.Resampling.LANCZOS)
        canvas.paste(shown, (column * width + (width - shown.width) // 2, header))
    if locator:
        source, box = locator
        small = ImageOps.contain(source, (76, 76), Image.Resampling.LANCZOS)
        ratio = [small.width / source.width, small.height / source.height] * 2
        draw_box = [round(value * scale) for value, scale in zip(box, ratio)]
        ImageDraw.Draw(small).rectangle(draw_box, outline='#ffbf00', width=2)
        canvas.paste(small, (canvas.width - 82, 6))
    path = out / ('page_%03d.jpg' % len(pages))
    canvas.save(path, quality=94)
    source_box = binding.get('bbox_xyxy')
    native_pixels = (native and source_box is not None and
                     (source_box[2] - source_box[0], source_box[3] - source_box[1]) == panels[0][1].size and
                     all(im.width <= width and im.height <= height for _, im in panels))
    row = dict(path=str(path), title=title, panel_labels=[label for label, _ in panels],
               native_pixels=native_pixels, **binding)
    pages.append(row)
    return row


def _known_receipts(config, candidate, record):
    supplied = config.get('panel_receipts', [])
    if not isinstance(supplied, list) or any(not isinstance(p, (str, Path)) for p in supplied):
        raise ValueError('panel_receipts must be a list of receipt paths')
    paths = list(supplied)
    paths.extend(record.get('render_receipts', []))
    candidate = Path(candidate)
    if candidate.parent.parent.name == 'operations':
        trial = candidate.parent.parent.parent
        feedback = trial / 'feedback' / candidate.parent.name.split('_', 1)[0]
    elif candidate.parent.name == 'seed':
        trial = candidate.parent.parent
        feedback = trial / 'seed_feedback/attempt_00'
    else:
        trial, feedback = None, None
    if feedback is not None:
        paths.extend(str(feedback / name / 'receipt.json') for name in ('neutral', 'depth', 'coverage'))
    # Only this candidate's indexed feedback, never a scan across operations.
    state = trial / 'agent_state.json' if trial is not None else None
    if state is not None and state.is_file():
        item = read(state).get('feedback', {}).get(_path(candidate), {})
        paths.extend(item.get('receipts', []))
        local = item.get('local') or {}
        if isinstance(local, dict):
            paths.extend(local.get('receipts', []))
    return list(dict.fromkeys(_path(p) for p in paths))


def _pool(config, candidate, record):
    found, rejected = [], []
    pending = list(_known_receipts(config, candidate, record)); visited = set()
    while pending:
        path = pending.pop(0)
        if path in visited:
            continue
        visited.add(path)
        if not Path(path).is_file():
            continue
        try:
            receipt = agent_tools.verify_receipt(path)
            children = receipt.get('result', {}).get('receipts', [])
            if isinstance(children, list):
                pending.extend(_path(p) for p in children if isinstance(p, (str, Path)) and _path(p) not in visited)
            if receipt.get('candidate_id') != record['candidate_id']:
                raise ValueError('different candidate ID')
            request = receipt.get('request', {})
            if _path(request.get('candidate', '')) != _path(candidate):
                raise ValueError('different candidate path')
            if receipt.get('operation') == 'compare_depth' and receipt.get('result', {}).get('source_mode') not in (None, 'pi3x'):
                raise ValueError('non-Pi3X depth is forbidden in source evidence')
            found.append((path, receipt))
        except (OSError, ValueError, KeyError, TypeError) as error:
            rejected.append(dict(receipt=path, reason=str(error)))
    return found, rejected


def _bound(path, receipt):
    """Files used from a cached operation must be in its verified artifact set."""
    path = _path(path)
    artifacts = {_path(p): value for p, value in receipt.get('artifacts', {}).items()}
    if path not in artifacts or file_record(path) != artifacts[path]:
        raise ValueError('Image/sample is not an intact receipt artifact: ' + path)
    return path


def _frame_row(row, receipt, data, slots):
    slot = row.get('slot')
    if type(slot) is not int or slot not in slots or slot not in receipt['request'].get('slots', []):
        return False
    if row.get('source_frame', data.frames[slot]['source_frame']) != data.frames[slot]['source_frame']:
        raise ValueError('Receipt slot/source-frame identity differs')
    return True


def _run(operation, config, data, request, out, root, used):
    receipt = rendering.run(operation, config, data, request, out, root)
    path = str(out / 'receipt.json')
    used.append(path)
    return path, receipt


def _renders(config, data, candidate, slots, out, root, pool, used, allow_partial=False):
    images = {}
    mode = rendering.mode(config)
    for path, receipt in pool:
        request = receipt.get('request', {})
        renderer = receipt.get('result', {}).get('renderer', {})
        if (receipt.get('operation') != 'render_views' or request.get('style', 'clay') != 'clay'
                or not rendering.matches(renderer, config, mode)
                or request.get('percent', 100) != 100
                or renderer.get('engine') != 'BLENDER_WORKBENCH'):
            continue
        added = False
        for row in receipt['result'].get('images', []):
            if _frame_row(row, receipt, data, slots) and row['slot'] not in images:
                image = _bound(row['path'], receipt)
                images[row['slot']] = image; added = True
        if added:
            used.append(path)
    missing = [s for s in slots if s not in images]
    if missing:
        _, receipt = _run('render_views', config, data,
                          dict(candidate=candidate, slots=missing, style='clay', samples=8, percent=100),
                          out, root, used)
        renderer = receipt['result'].get('renderer', {})
        if not rendering.matches(renderer, config, mode) or renderer.get('engine') != 'BLENDER_WORKBENCH':
            raise ValueError('Geometry preview producer returned a different renderer policy/mode/engine')
        for row in receipt['result']['images']:
            if _frame_row(row, receipt, data, missing):
                images[row['slot']] = _bound(row['path'], receipt)
    if set(images) != set(slots) and not allow_partial:
        raise ValueError('Render receipt did not supply every requested exact slot')
    return images


def _depth(config, data, candidate, slots, before, out, root, pool, used):
    entries = {}
    for path, receipt in pool:
        request, result = receipt.get('request', {}), receipt.get('result', {})
        if (receipt.get('operation') != 'compare_depth' or request.get('ranked') is not True
                or request.get('roi_xyxy') is not None
                or (before is not None and (_path(request['before']) if request.get('before') else None) != before)):
            continue
        rows = {r['slot']: r for r in result.get('frames', []) if _frame_row(r, receipt, data, slots)}
        accepted = []
        for slot in slots:
            if slot not in request.get('slots', []) or slot in entries:
                continue
            if slot in rows or slot in result.get('unavailable_slots', []) or result.get('status') == 'unavailable':
                entries[slot] = dict(receipt=receipt, path=path, row=rows.get(slot)); accepted.append(slot)
        if accepted:
            used.append(path)
    missing = [s for s in slots if s not in entries]
    if missing:
        request = dict(candidate=candidate, slots=missing, ranked=True)
        if before:
            request['before'] = before
        path, receipt = _run('compare_depth', config, data, request, out, root, used)
        rows = {r['slot']: r for r in receipt['result'].get('frames', []) if _frame_row(r, receipt, data, missing)}
        for slot in missing:
            entries[slot] = dict(receipt=receipt, path=path, row=rows.get(slot))
    return entries


def _sample(entry, slot, name, data):
    path = Path(entry['path']).parent / name / ('slot_%06d.npz' % slot)
    path = _bound(path, entry['receipt'])
    with np.load(path, allow_pickle=False) as archive:
        sample = {key: archive[key] for key in archive.files}
    if (not np.allclose(sample['K'], data.K(slot), atol=.03)
            or not np.allclose(sample['c2w'], data.pose(slot), atol=2e-4)):
        raise ValueError('Sample camera differs from exact source slot')
    return sample


def _error_image(delta, source):
    valid = np.isfinite(delta) & np.isfinite(source) & (source > 0)
    relative = np.divide(delta, source, where=valid, out=np.zeros_like(delta, dtype=float))
    weight = np.minimum(abs(relative) / .32, 1)[..., None]
    rgb = np.full((*delta.shape, 3), 245., dtype=float)
    tint = np.where((relative > 0)[..., None], (24, 176, 233), (244, 92, 44))
    rgb = rgb * (1 - weight) + tint * weight
    rgb[~valid] = (125, 125, 125)
    return Image.fromarray(rgb.astype('uint8'))


def _depth_pages(config, data, slots, entries, after, out, pages):
    samples, errors, references = {}, {}, {}
    for slot, entry in entries.items():
        if entry['row'] is None:
            continue
        try:
            samples[slot] = _sample(entry, slot, 'after', data)
        except (OSError, ValueError, KeyError) as error:
            errors[slot] = str(error)
    spec = depth_review.source_spec(config)
    if spec.get('mode') not in (None, 'pi3x'):
        raise ValueError('Only predicted Pi3X depth can enter these pages')
    reference_error = None
    if samples and spec['status'] == 'ready':
        try:
            references = depth_review.source_depths(data, spec, samples)
        except (OSError, ValueError, KeyError) as error:
            reference_error = str(error)
    rows = []
    for slot in slots:
        entry, sample = entries[slot], samples.get(slot)
        binding = dict(slot=slot, source_frame=data.frames[slot]['source_frame'], role='predicted_depth_and_coverage')
        visual = [('Source RGB', _image(data.frames[slot]['path'], data.size)),
                  (_render_label(config, 'Current'), _image(after[slot], data.size))]
        if sample is None or entry['row'] is None:
            reason = errors.get(slot) or entry['receipt']['result'].get('reason', 'No per-slot depth/sample exists')
            _page(out, pages, 'Slot %d | depth UNAVAILABLE (no overview substitution)' % slot,
                  visual + [('Signed error UNAVAILABLE', _placeholder(reason)),
                            ('Coverage UNAVAILABLE', _placeholder(reason))], **binding)
            rows.append(dict(**binding, status='unavailable', reason=reason)); continue
        row = dict(**binding, status='available', depth_receipt=entry['path'],
                   saved_depth_before=entry['receipt']['request'].get('before'),
                   depth_display='Exact current after_delta_z/sample only; no before/after change metric displayed')
        panels = list(visual)
        try:
            residual = _bound(entry['row']['residuals'], entry['receipt'])
            with np.load(residual, allow_pickle=False) as archive:
                source = archive['source_z']; delta = archive['after_delta_z']
                joint = archive['joint_valid'].astype(bool)
            if source.shape != sample['depth'].shape or delta.shape != source.shape or joint.shape != source.shape:
                raise ValueError('Residual and sample raster differ')
            model_valid = np.isfinite(sample['depth']) & (sample['depth'] > 0) & (sample['owner'] >= 0)
            ref = references.get(slot)
            source_valid = (ref[1] & np.isfinite(ref[0]) & (ref[0] > 0)) if ref is not None else None
            if source_valid is not None and not np.allclose(source[source_valid], ref[0][source_valid], atol=1e-5):
                source_valid = None
                row['coverage_limit'] = 'Current predicted source differs from the saved residual; no mixed-source no-hit map'
            # Raw source/model Z arrays remain available for computations, but
            # their color maps are intentionally omitted from default evidence.
            panels.append(('Signed error: cyan source-nearer / orange model-nearer; +/-32% saturation',
                           _error_image(delta, source)))
            if source_valid is not None:
                rgb = np.full((*source.shape, 3), 125, dtype='uint8')
                rgb[source_valid & model_valid] = (60, 178, 104)
                rgb[source_valid & ~model_valid] = (255, 40, 180)
                label = 'Coverage: valid+hit green / valid+no-hit magenta'
                row.update(source_valid=int(source_valid.sum()), model_no_hit=int((source_valid & ~model_valid).sum()))
            else:
                rgb = np.full((*source.shape, 3), 125, dtype='uint8'); rgb[joint] = (60, 178, 104)
                label = 'Coverage: joint-valid green; source/no-hit UNAVAILABLE'
                row.setdefault('coverage_limit', reference_error or 'Predicted source-valid mask unavailable')
            panels.append((label, Image.fromarray(rgb)))
            row.update(residual=residual, source_valid_mask_available=source_valid is not None,
                       comparison_valid_count=int(np.isfinite(delta).sum()))
        except (OSError, ValueError, KeyError) as error:
            row.update(status='unavailable', reason=str(error))
            panels = visual + [('Signed error UNAVAILABLE', _placeholder(str(error))),
                               ('Coverage UNAVAILABLE', _placeholder(str(error)))]
        _page(out, pages, 'Slot %d | signed predicted-depth error + coverage (not scan GT)' % slot, panels, **binding)
        rows.append(row)
    return rows


def _xrays(config, data, candidate, per_object_slots, angle, out, root, pool, used):
    images = {}
    metadata = dict(root_kinds={}, root_metadata={})
    pairs = {(identity, slot) for identity, slots in per_object_slots.items() for slot in slots}
    all_slots = sorted({slot for _, slot in pairs})
    def absorb(path, receipt):
        result, request = receipt.get('result', {}), receipt.get('request', {})
        metadata['root_kinds'].update(result.get('root_kinds', {}))
        metadata['root_metadata'].update(result.get('root_metadata', {}))
        added = False
        for row in result.get('target_images', result.get('images', [])):
            pair = (row.get('id'), row.get('slot'))
            if (pair in pairs and pair[0] in request.get('object_ids', [])
                    and _frame_row(row, receipt, data, all_slots) and pair not in images):
                image = _bound(row['path'], receipt) if row.get('path') else None
                images[pair] = dict(path=image, receipt=receipt, receipt_path=path, info=row)
                added = True
        for identity, slots in per_object_slots.items():
            if identity not in request.get('object_ids', []):
                continue
            kind = result.get('root_kinds', {}).get(identity)
            reason = result.get('unavailable', {}).get(identity)
            if kind == 'non_geometric' or reason:
                for slot in slots:
                    pair = (identity, slot)
                    if slot in request.get('slots', []) and pair not in images:
                        images[pair] = dict(path=None, receipt=receipt, receipt_path=path,
                            info=dict(id=identity, slot=slot, root_kind=kind or 'unknown', evidence_valid=False,
                                      unavailable_reason=reason or 'Verified non-geometric root',
                                      visible_samples=0, hidden_samples=0))
                        added = True
        if added:
            used.append(path)
    for path, receipt in pool:
        request = receipt.get('request', {})
        if (receipt.get('operation') != 'inspect_xray' or request.get('mode', 'edges') != 'object'
                or receipt.get('result', {}).get('policy') != XRAY_POLICY
                or receipt.get('result', {}).get('edge_angle_degrees') != angle):
            continue
        absorb(path, receipt)
    groups = {}
    for slot in all_slots:
        missing = tuple(i for i in per_object_slots if (i, slot) in pairs and (i, slot) not in images)
        if missing:
            groups.setdefault(missing, []).append(slot)
    for number, (missing, wanted) in enumerate(groups.items()):
        path, receipt = _run('inspect_xray', config, data,
                             dict(candidate=candidate, object_ids=list(missing), slots=wanted, mode='object',
                                  edge_angle_degrees=angle),
                             out / ('part_%02d' % number), root, used)
        if (receipt.get('result', {}).get('policy') != XRAY_POLICY
                or receipt.get('result', {}).get('edge_angle_degrees') != angle):
            raise ValueError('Object X-ray producer lacks required complete-feature policy ' + XRAY_POLICY)
        absorb(path, receipt)
    for pair in pairs - images.keys():
        images[pair] = dict(path=None, info=dict(id=pair[0], slot=pair[1], evidence_valid=False,
            root_kind='unknown', unavailable_reason='Object X-ray returned no bound feature evidence',
            visible_samples=0, hidden_samples=0), receipt_path=None, receipt=None)
    return images, metadata


def _model_box(item, identity, slot, data):
    """Bounding box of the sampled isolated model, never a source annotation."""
    if item['info'].get('bbox_xyxy') is not None:
        box = item['info']['bbox_xyxy']
        validate_roi(box, data.size)
        return _pad(box, data.size, .08)
    folder = Path(item['receipt_path']).parent / 'xray'
    receipt = item['receipt']
    worker = read(_bound(folder / 'worker.json', receipt))
    index = next(i for i, row in enumerate(worker['roots']) if row['id'] == identity)
    path = _bound(folder / ('slot_%06d.npz' % slot), receipt)
    with np.load(path, allow_pickle=False) as archive:
        if (not np.allclose(archive['K'], data.K(slot), atol=.03)
                or not np.allclose(archive['c2w'], data.pose(slot), atol=2e-4)):
            raise ValueError('Object X-ray sample camera differs from slot')
        mask = archive['isolated_%d' % index].astype(bool)
    y, x = np.nonzero(mask)
    if not len(x):
        return None
    h, w = mask.shape
    box = [math.floor(x.min() * data.size[0] / w), math.floor(y.min() * data.size[1] / h),
           math.ceil((x.max() + 1) * data.size[0] / w), math.ceil((y.max() + 1) * data.size[1] / h)]
    return _pad(box, data.size, .08)


def _boxes(source_boxes, ids, per_object_slots, size):
    if source_boxes is None:
        return {}
    if not isinstance(source_boxes, list):
        raise ValueError('source_boxes must be a list of {id, slot, bbox_xyxy} in the original raster')
    result = {}
    for row in source_boxes:
        if not isinstance(row, dict):
            raise ValueError('Each source box must be an object with id, slot and bbox_xyxy')
        identity = row.get('id', row.get('object_id', ids[0] if len(ids) == 1 else None))
        pair = (identity, row.get('slot'))
        if (pair[0] not in ids or type(pair[1]) is not int
                or pair[1] not in per_object_slots.get(pair[0], []) or pair in result):
            raise ValueError('Source boxes require one unambiguous requested object/slot binding')
        box = row.get('bbox_xyxy')
        validate_roi(box, size)
        if box is None:
            raise ValueError('Source box must be explicit')
        result[pair] = list(box)
    return result


def _begin(config, data, candidate, slots, out, before, extra):
    _no_scans(config)
    candidate, before = _path(candidate), _path(before) if before else None
    record = _record(candidate, data)
    old = _record(before, data) if before else None
    if extra.get('mode') == 'objects':
        if slots:
            selected_slots(data, slots)
        else:
            slots = []
    else:
        slots = _slots(data, slots)
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
    request = dict(candidate=candidate, slots=slots, before=before, preview_renderer=_preview(config), **extra)
    if (out / 'receipt.json').is_file():
        receipt = agent_tools.verify_receipt(out / 'receipt.json')
        if receipt['request'] != request or receipt['candidate_id'] != record['candidate_id']:
            raise ValueError('Evidence output belongs to another request/candidate')
        return candidate, before, record, old, slots, out, request, None, receipt['result']
    if (out / 'manifest.json').exists():
        raise ValueError('Incomplete panel output: preserve it and use a distinct output folder')
    snapshots = agent_tools.candidate_snapshot(candidate, record)
    if old:
        snapshots.update(agent_tools.candidate_snapshot(before, old))
    for slot in slots:
        path = data.frames[slot]['path']
        snapshots[path] = file_snapshot(path)
    return candidate, before, record, old, slots, out, request, snapshots, None


def _finish(out, operation, request, record, old, data, pages, used, rejected, details, snapshots):
    agent_tools.check_snapshots(snapshots)
    input_files = {str(Path(__file__).resolve()): file_record(Path(__file__).resolve())}
    for value, path in [(record, request['candidate'])] + ([(old, request['before'])] if old else []):
        input_files[path] = file_record(path)
        input_files[value['scene']] = value['scene_file']
        input_files[value['camera']] = value['camera_file']
    for slot in request['slots']:
        frame = data.frames[slot]
        metadata = file_record(frame['path'])
        if frame.get('file') and frame['file'] != metadata:
            raise ValueError('Source image changed while preparing evidence')
        input_files[frame['path']] = metadata
    used = list(dict.fromkeys(used))
    manifest = dict(operation=operation, candidate=request['candidate'], candidate_id=record['candidate_id'],
                    before=request.get('before'), before_candidate_id=old['candidate_id'] if old else None,
                    slots=request['slots'], source_frames={str(s): data.frames[s]['source_frame'] for s in request['slots']},
                    size_wh=list(data.size), source_binding=data.binding, object_ids=request.get('object_ids', []),
                    preview_renderer=request['preview_renderer'],
                    pages=pages, receipts=used, reuse_rejections=rejected, details=details,
                    orientation='Original supplied raster axes; no rotation, EXIF transform, warping or camera fitting.',
                    quality_limits=LIMITS)
    write(out / 'manifest.json', manifest)
    result = dict(status='available', images=[p['path'] for p in pages], pages=pages,
                  candidate=request['candidate'], candidate_id=record['candidate_id'], before=request.get('before'),
                  before_candidate_id=old['candidate_id'] if old else None,
                  preview_renderer=request['preview_renderer'],
                  slots=request['slots'], source_frames=manifest['source_frames'], object_ids=request.get('object_ids', []),
                  receipts=used, manifest=str(out / 'manifest.json'), receipt=str(out / 'receipt.json'),
                  quality_limits=LIMITS, reviewed=False)
    if 'object_visibility' in details:
        result.update(object_visibility=details['object_visibility'], multiview_complete=details['multiview_complete'])
        for key in ('per_object_slots', 'selections', 'rankings', 'root_kinds', 'root_metadata', 'xray_policy',
                    'edge_angle_degrees', 'edge_mode', 'ranking_receipt', 'unavailable',
                    'targets', 'target_metadata', 'target_visibility', 'display', 'focus', 'per_target_slots', 'group_selection'):
            result[key] = details.get(key, {})
        result['fine_policy'] = request.get('fine_policy')
        result['status'] = details.get('evidence_status', 'available')
    if 'depth' in details:
        result['depth_by_slot'] = {str(row['slot']): {k: row[k] for k in (
            'status', 'reason', 'source_valid_mask_available', 'source_valid', 'model_no_hit', 'coverage_limit') if k in row}
            for row in details['depth']}
        states = [row['status'] for row in details['depth']]
        result['depth_status'] = 'available' if all(s == 'available' for s in states) else (
            'unavailable' if all(s == 'unavailable' for s in states) else 'partial')
    artifacts = {str(p): file_record(p) for p in out.rglob('*')
                 if p.is_file() and p != out / 'receipt.json' and not re.fullmatch(r'\.nfs[0-9a-fA-F]+', p.name)}
    artifacts.update(input_files)
    # Preserve the exact reused/generated receipt dependency chain on cache reuse.
    for path in used:
        artifacts[path] = file_record(path)
        artifacts.update(read(path).get('artifacts', {}))
    reference = details.get('reference', {})
    for name, metadata in reference.get('files', {}).items():
        artifacts[str(Path(reference['path']) / name)] = metadata
    write(out / 'receipt.json', dict(operation=operation, request=request, candidate_id=record['candidate_id'],
                                     result=result, artifacts=artifacts))
    return result


def coarse(config, data, candidate, slots, out, root, before=None):
    """Full views, source-coordinate tiles and matching per-slot error/coverage."""
    candidate, before, record, old, slots, out, request, snapshots, cached = _begin(
        config, data, candidate, slots, out, before,
        dict(mode='coarse', panel_policy='source_clay_error_coverage_v1'))
    if cached is not None:
        return cached
    pages, used = [], []
    pool, rejected = _pool(config, candidate, record)
    after = _renders(config, data, candidate, slots, out / 'render_after', root, pool, used)
    previous = {}
    if before:
        old_pool, old_rejected = _pool(config, before, old); rejected += old_rejected
        previous = _renders(config, data, before, slots, out / 'render_before', root, old_pool, used)
    depth = _depth(config, data, candidate, slots, before, out / 'depth', root, pool, used)
    details = dict(full_views=[], native_tiles=[], depth=[], reference=depth_review.source_spec(config))
    for slot in slots:
        panels = [('Source RGB', _image(data.frames[slot]['path'], data.size))]
        if before:
            panels.append((_render_label(config, 'Before'), _image(previous[slot], data.size)))
        panels.append((_render_label(config, 'Current'), _image(after[slot], data.size)))
        binding = dict(slot=slot, source_frame=data.frames[slot]['source_frame'])
        _page(out, pages, 'Slot %d / frame %d | complete native-camera view' % (slot, binding['source_frame']),
              panels, role='full_context', **binding)
        details['full_views'].append(dict(**binding, source=data.frames[slot]['path'], after=after[slot], before=previous.get(slot)))
        w, h = data.size
        for y0, y1 in [(0, h // 2), (h // 2, h)]:
            for x0, x1 in [(0, w // 2), (w // 2, w)]:
                box = [x0, y0, x1, y1]
                tiles = [(label, _crop(image, box, data.size)[0]) for label, image in panels]
                _page(out, pages, 'Slot %d | 2x2 source tile %s' % (slot, box), tiles,
                      native=True, role='native_tile', bbox_xyxy=box, **binding)
                details['native_tiles'].append(dict(**binding, bbox_xyxy=box))
    details['depth'] = _depth_pages(config, data, slots, depth, after, out, pages)
    return _finish(out, 'inspect_coarse', request, record, old, data, pages, used, rejected, details, snapshots)


def _valid_plan(data, ids, plan):
    if not isinstance(plan, dict) or set(plan) != set(ids):
        raise ValueError('View selection needs a slot list for every requested object')
    result = {}
    for identity in ids:
        slots = plan[identity]
        if not isinstance(slots, list):
            raise ValueError('Each object needs a source slot list')
        if slots:
            selected_slots(data, slots)
        result[identity] = list(slots)
    return result


def _selection_subset(result, ids, path):
    subset = {key: {i: result.get(key, {}).get(i) for i in ids if i in result.get(key, {})}
              for key in ('selections', 'root_kinds', 'root_metadata', 'unavailable')}
    subset['rankings'] = {}
    for identity in ids:
        rows = result.get('rankings', {}).get(identity, [])
        chosen = subset['selections'].get(identity, [])
        unique = {}
        for row in rows:
            if type(row.get('slot')) is int:
                unique.setdefault(row['slot'], row)
        selected = [unique[slot] for slot in chosen if slot in unique][:2]
        others = [row for slot, row in unique.items() if slot not in chosen][:2]
        subset['rankings'][identity] = selected + others
    return dict(subset, policy=VIEW_POLICY, ranking_receipt=path)


def _selection(config, data, candidate, ids, all_ids, out, root, pool, used):
    """Use the producer's visibility/quality/diversity ranking, never one global pair."""
    for path, receipt in pool:
        request, result = receipt.get('request', {}), receipt.get('result', {})
        if (receipt.get('operation') == 'suggest_views' and result.get('policy') == VIEW_POLICY
                and request.get('targets') is None
                and set(ids).issubset(request.get('object_ids', [])) and request.get('count', 2) == 2
                and (request.get('slots') is None or set(request['slots']) == set(range(len(data.frames))))
                and set(ids).issubset(result.get('selections', {}))):
            used.append(path)
            subset = _selection_subset(result, ids, path)
            return _valid_plan(data, ids, subset['selections']), subset
    path, receipt = _run('suggest_views', config, data, dict(candidate=candidate, object_ids=all_ids, count=2),
                      out / 'suggest', root, used)
    result = receipt['result']
    if result.get('policy') != VIEW_POLICY:
        raise ValueError('View suggestion producer lacks the visibility/diversity policy')
    subset = _selection_subset(result, ids, path)
    return _valid_plan(data, ids, subset['selections']), subset


def _classifications(ids, selection, xray_metadata, xrays):
    kinds, metadata = {}, {}
    for identity in ids:
        candidates = [selection.get('root_kinds', {}).get(identity),
                      xray_metadata.get('root_kinds', {}).get(identity)]
        candidates.extend(item['info'].get('root_kind') for pair, item in xrays.items() if pair[0] == identity)
        known = {value for value in candidates if value in ('geometry', 'non_geometric', 'missing_geometry')}
        if len(known) > 1:
            raise ValueError('Exact-candidate root classifications disagree for ' + identity)
        kinds[identity] = next(iter(known), 'unknown')
        metadata[identity] = xray_metadata.get('root_metadata', {}).get(
            identity, selection.get('root_metadata', {}).get(identity, {}))
    return kinds, metadata



def objects(config, data, candidate, object_ids, slots, out, root, source_boxes=None, before=None,
            contexts=None, edge_angle_degrees=None, targets=None, display='joint', focus=None, include_rgb_errors=True):
    """Default one readable joint card/view; aliases select exact parts, not roots.

    Auto part views use approximate actual selected-geometry first-hit area.
    Subset/faint evidence never qualifies a complete semantic-root review.
    """
    from aha3d.video_input import group_xray
    if (not isinstance(object_ids, list) or not object_ids
            or len(set(object_ids)) != len(object_ids)):
        raise ValueError('Request nonempty distinct stable parent roots')
    if contexts is not None and (not isinstance(contexts, list) or any(c not in ('neighbor', 'full') for c in contexts)):
        raise ValueError('contexts must contain neighbor/full')
    if display not in ('joint', 'single', 'focus'): raise ValueError('display must be joint, single or focus')
    _no_scans(config); candidate = _path(candidate); record = _record(candidate, data)
    selected = group_xray.targets(record, object_ids, targets)
    if display != 'joint':
        focus = focus or (selected[0]['id'] if len(selected) == 1 else None)
        if focus not in {row['id'] for row in selected}: raise ValueError('single/focus requires a target focus')
    angle = _edge_angle(config, edge_angle_degrees); out = Path(out).resolve()
    pool, rejected = _pool(config, candidate, record); used = []; selection = {}
    if slots is not None:
        explicit = _slots(data, slots); plan = {row['id']: explicit for row in selected}
    elif targets is None:
        plan, selection = _selection(config, data, candidate, object_ids,
            [row['id'] for row in record['objects']], out / 'selection', root, pool, used)
    else:
        match = None
        for path, receipt in pool:
            result = receipt.get('result', {})
            if receipt.get('operation') != 'suggest_views' or result.get('policy') != group_xray.RANK_POLICY: continue
            ranking_request = receipt.get('request', {})
            if ranking_request.get('count', 2) != 2: continue
            requested_slots = ranking_request.get('slots')
            if requested_slots is not None and set(requested_slots) != set(range(len(data.frames))): continue
            previous = {row['id']: row for row in result.get('targets', [])}
            if all(previous.get(row['id']) == row for row in selected): match = (path, receipt); break
        if match is None:
            match = _run('suggest_views', config, data,
                dict(candidate=candidate, object_ids=object_ids, targets=selected, count=2),
                out / 'selection', root, used)
        else: used.append(match[0])
        path, receipt = match; result = receipt['result']
        plan = {row['id']: list(result['selections'].get(row['id'], [])) for row in selected}
        selection = dict(selections=plan, target_metadata={row['id']: result.get('target_metadata', {}).get(row['id'], {}) for row in selected},
            root_kinds=result.get('root_kinds', {}), root_metadata=result.get('root_metadata', {}),
            rankings={row['id']: result.get('rankings', {}).get(row['id'], []) for row in selected},
            unavailable={row['id']: result.get('unavailable', {}).get(row['id']) for row in selected if row['id'] in result.get('unavailable', {})}, ranking_receipt=path)
    if slots is None and display == 'joint':
        full_rankings = selection.get('rankings', {})
        if selection.get('ranking_receipt'):
            full_rankings = read(selection['ranking_receipt'])['result'].get('rankings', full_rankings)
        plan, selection['group_selection'] = group_xray.shared_plan(data, plan, full_rankings)
        # Keep chosen views plus top few only; full tables remain on disk.
        compact = {}
        for identity in plan:
            rows = full_rankings.get(identity, [])
            chosen_rows = [row for row in rows if row['slot'] in plan[identity]]
            others = [row for row in rows if row['slot'] not in plan[identity]]
            compact[identity] = [dict(row, selected=row['slot'] in plan[identity]) for row in (chosen_rows + others)[:4]]
        selection['rankings'] = compact
    if slots is None and display != 'joint':
        wanted = plan[focus]; plan = {row['id']: wanted for row in selected}
    union = sorted({slot for values in plan.values() for slot in values})
    for values in plan.values():
        if values: selected_slots(data, values)
    candidate, before, record, old, _, out, request, snapshots, cached = _begin(config, data, candidate, union, out, before,
        dict(mode='objects', object_ids=object_ids, targets=selected, per_target_slots=plan,
             selection_input=dict(slots=slots), source_boxes=source_boxes, contexts=contexts or [],
             display=display, focus=focus, edge_angle_degrees=angle, fine_policy=FINE_POLICY,
             xray_policy=XRAY_POLICY, display_style=group_xray.STYLE, **({} if include_rgb_errors else {'include_rgb_errors':False})))
    if cached is not None: return cached
    # Explicit source extents join model extents, preventing model-only tight crops.
    if source_boxes is not None and not isinstance(source_boxes, list):
        raise ValueError('source_boxes must be a list of {id,slot,bbox_xyxy}')
    roi_by_slot = {}
    target_ids = {row['id'] for row in selected}
    for row in source_boxes or []:
        if row.get('id') not in target_ids | set(object_ids) or row.get('slot') not in union:
            raise ValueError('Source box needs a selected target/root and selected slot')
        validate_roi(row.get('bbox_xyxy'), data.size)
        if row.get('bbox_xyxy') is None: raise ValueError('Source box needs native bbox_xyxy')
        slot = row['slot']; roi_by_slot[slot] = _union([roi_by_slot.get(slot), row['bbox_xyxy']])
    roi_boxes = [dict(slot=slot, bbox_xyxy=box) for slot, box in sorted(roi_by_slot.items())]
    after = _renders(config, data, candidate, union, out / 'render_after', root, pool, used, allow_partial=True) if union else {}
    previous = {}
    if before and union:
        old_pool, old_rejected = _pool(config, before, old); rejected += old_rejected
        previous = _renders(config, data, before, union, out / 'render_before', root, old_pool, used, allow_partial=True)
    xresult = {}; xreceipt = None
    if union:
        xrequest = dict(candidate=candidate, object_ids=object_ids, targets=selected, slots=union,
            per_target_slots=plan, mode='object', display=display, focus=focus,
            edge_angle_degrees=angle, roi_boxes=roi_boxes, display_width=576)
        if not include_rgb_errors: xrequest['include_rgb_errors'] = False
        match = next(((path, receipt) for path, receipt in pool if receipt.get('operation') == 'inspect_xray'
            and receipt.get('request') == xrequest and receipt.get('result', {}).get('policy') == XRAY_POLICY
            and receipt.get('result', {}).get('display_style') == group_xray.STYLE), None)
        if match is None: match = _run('inspect_xray', config, data, xrequest, out / 'xray_after', root, used)
        else: used.append(match[0])
        xreceipt, value = match; xresult = value['result']
    metadata = xresult.get('target_metadata', selection.get('target_metadata', {}))
    kinds = xresult.get('root_kinds', selection.get('root_kinds', {}))
    roots = xresult.get('root_metadata', selection.get('root_metadata', {}))
    details = dict(objects=[], object_visibility={identity: {} for identity in object_ids},
        targets=selected, target_metadata=metadata, target_visibility={}, display=display, focus=focus,
        per_target_slots=plan, per_object_slots={identity: [] for identity in object_ids},
        selections=plan, rankings=selection.get('rankings', {}), ranking_receipt=selection.get('ranking_receipt'),
        group_selection=selection.get('group_selection', dict(mode='explicit_shared_slots' if slots is not None else display)),
        root_kinds=kinds, root_metadata=roots, xray_policy=XRAY_POLICY, edge_angle_degrees=angle,
        edge_mode=xresult.get('edge_mode', 'full_evaluated_wireframe' if angle == 0 else 'boundary_and_crease_edges'), unavailable=[])
    pages = []
    for target in selected:
        identity = target['id']; full = 'root_ids' not in target and target.get('object_names') is None
        details['target_visibility'][identity] = {}
        if not plan[identity]: details['unavailable'].append(dict(id=identity, reason=selection.get('unavailable', {}).get(identity, 'No useful selected geometry views')))
        if full and (display == 'joint' or identity == focus): details['per_object_slots'][target['root_id']] = plan[identity]
        for slot in plan[identity]:
            raw = xresult.get('target_visibility', {}).get(identity, {}).get(str(slot), {})
            coverage = dict(raw, xray_evidence_valid=raw.get('evidence_valid') is True,
                            evidence_valid=False, page_available=False, full_root=full)
            details['target_visibility'][identity][str(slot)] = coverage
            if full and (display == 'joint' or identity == focus): details['object_visibility'][target['root_id']][str(slot)] = coverage
    for evidence in xresult.get('images', []):
        slot = evidence['slot']; reason = None
        if slot not in after: reason = 'Exact current Workbench image unavailable'
        elif before and slot not in previous: reason = 'Exact before Workbench image unavailable'
        if reason:
            details['unavailable'].append(dict(slot=slot, target_ids=evidence['target_ids'], reason=reason)); continue
        path = out / ('page_%03d.jpg' % len(pages))
        try:
            page = group_xray.card(data.frames[slot]['path'], after[slot], evidence, path,
                '%s / slot %d / source frame %s' % (' + '.join(evidence['target_ids']), slot,
                                                  data.frames[slot]['source_frame']), previous.get(slot))
        except (OSError, ValueError) as error:
            details['unavailable'].append(dict(slot=slot, target_ids=evidence['target_ids'], reason=str(error))); continue
        page.update(slot=slot, source_frame=data.frames[slot]['source_frame'],
            object_ids=list(dict.fromkeys(root_id for target in selected if target['id'] in evidence['target_ids']
                for root_id in group_xray.member_roots(target))), display=display)
        pages.append(page)
        for identity in evidence['target_ids']:
            coverage = details['target_visibility'][identity][str(slot)]
            coverage.update(evidence_valid=coverage['xray_evidence_valid'], page_available=True)
            details['objects'].append(dict(id=identity, slot=slot, source=data.frames[slot]['path'], after=after[slot], before=previous.get(slot), bbox_xyxy=evidence['bbox_xyxy'], xray_receipt=xreceipt, page=str(path)))
    if 'full' in (contexts or []) or 'neighbor' in (contexts or []):
        for slot in union:
            if slot not in after or (before and slot not in previous): continue
            columns = [('Source RGB', _image(data.frames[slot]['path'], data.size))]
            if before: columns.append((_render_label(config, 'Before'), _image(previous[slot], data.size)))
            columns.append((_render_label(config, 'Current'), _image(after[slot], data.size)))
            _page(out, pages, 'Frame%d / requested context' % slot, columns, role='full_context', slot=slot, object_ids=object_ids)
    geometric = [identity for identity in object_ids if kinds.get(identity) != 'non_geometric']
    details['multiview_complete'] = bool(geometric) and all(sum(v.get('evidence_valid') is True and v.get('page_available') is True and v.get('visible_samples', 0) > 0 for v in details['object_visibility'][identity].values()) >= 2 for identity in geometric)
    details['evidence_status'] = 'partial' if pages and details['unavailable'] else 'available' if pages else 'metadata_only' if all(kinds.get(identity) == 'non_geometric' for identity in object_ids) else 'unavailable'
    return _finish(out, 'inspect_objects', request, record, old, data, pages, used, rejected, details, snapshots)

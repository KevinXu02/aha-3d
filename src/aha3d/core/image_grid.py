"""Shared contact-sheet grids, identical-coordinate region crops, and image telemetry."""
import json
import math
import os
from pathlib import Path

from aha3d.io import file_record, read, signature, write
from aha3d.preview_size import blender_preview_size, preview_size


def _grid(tiles, columns, cell, out, quality=88):
    from PIL import Image, ImageDraw
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new('RGB', (columns * cell[0], rows * (cell[1] + 22)), (30, 32, 36))
    draw = ImageDraw.Draw(sheet)
    for index, (label, path) in enumerate(tiles):
        x, y = index % columns * cell[0], index // columns * (cell[1] + 22)
        with Image.open(path) as image:
            image.thumbnail(cell)
            image = image.convert('RGB')
            sheet.paste(image, (x + (cell[0] - image.width) // 2, y + 22))
        draw.text((x + 6, y + 5), label, fill='white')
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=quality)
    return str(out)


def scaled_box(box, source_size, target_size):
    """Map inclusive/exclusive pixel bounds to the same region on a resized raster."""
    sw, sh = source_size
    tw, th = target_size
    return (math.floor(box[0] * tw / sw), math.floor(box[1] * th / sh),
            math.ceil(box[2] * tw / sw), math.ceil(box[3] * th / sh))


def crop_regions(reference, render, regions, out):
    from PIL import Image
    source, prediction = Image.open(reference).convert('RGB'), Image.open(render).convert('RGB')
    width, height = source.size
    if source.size != prediction.size:
        if prediction.size not in (preview_size(width, height), blender_preview_size(width, height)):
            raise ValueError('Source and render must have matching full-image or preview rasters')
        source = source.resize(prediction.size, Image.Resampling.LANCZOS, reducing_gap=2)
    out = Path(out)
    ids, entries = set(), []
    for item in regions:
        name = item['id']
        if not isinstance(name, str) or not name or Path(name).name != name or name in ('.', '..') or name in ids:
            raise ValueError('Region IDs must be distinct safe filenames')
        ids.add(name)
        box = item['bbox_xyxy']
        if (len(box) != 4 or any(type(v) is not int for v in box) or
                not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)):
            raise ValueError('Region bounds must be integer full-image pixel coordinates')
        entries.append(dict(id=name, bbox_xyxy=box))
    out.mkdir(parents=True, exist_ok=False)
    for item in entries:
        name, box = item['id'], item['bbox_xyxy']
        if source.size != (width, height):
            box = scaled_box(box, (width, height), source.size)
        a, b = source.crop(box), prediction.crop(box)
        a.save(out / (name + '_source.png'))
        b.save(out / (name + '_render.png'))
        panel = Image.new('RGB', (a.width * 2, a.height))
        panel.paste(a, (0, 0))
        panel.paste(b, (a.width, 0))
        panel.save(out / (name + '_comparison.png'))
    receipt = dict(schema_version=1, reference_file=file_record(reference), render_file=file_record(render),
                   image_size_wh=[width, height], crop_raster_wh=list(source.size), regions=entries,
                   policy='Identical source/render pixel bounds; no independent recentering or resizing')
    write(out / 'regions.json', receipt)
    return receipt


def image_tool_evidence(events, images):
    """Non-blocking native-output telemetry, not per-file viewing or acceptance proof."""
    records = {}
    for event in events:
        payload = event.get('payload', event)
        if (payload.get('type') not in ('custom_tool_call_output', 'function_call_output')
                or payload.get('isError') or payload.get('is_error')):
            continue
        output = payload.get('output')
        if not isinstance(output, list):
            continue
        count = sum(isinstance(block, dict) and block.get('type') in ('input_image', 'image')
                    for block in output)
        if count:
            identity = payload.get('call_id')
            records[identity] = dict(call_id=identity, image_outputs=count)
    return list(records.values())


def _session_image_telemetry(path, thread, images, started_at, *, attached=False):
    from datetime import datetime
    result = dict(session=str(path) if path else None, thread_id=thread,
                  phase_started_at=started_at, requested_images=list(map(str, images)), calls=[],
                  status='unavailable', inspection_verified=False, formal_acceptance=False,
                  note='Image-output telemetry only; no per-file inspection or visual-quality assertion')
    if path is None:
        result['reason'] = 'No model session available'
        return result
    try:
        start = datetime.fromisoformat(started_at.replace('Z', '+00:00'))

        def events():
            with Path(path).open() as stream:
                for line in stream:
                    try:
                        event = json.loads(line)
                        stamp = event.get('timestamp')
                        if stamp and datetime.fromisoformat(stamp.replace('Z', '+00:00')) < start:
                            continue
                    except (ValueError, TypeError, AttributeError):
                        continue
                    yield event

        calls = []
        attached_images = 0
        for event in events():
            calls.extend(image_tool_evidence([event], images))
            payload = event.get('payload') or {}
            if attached and payload.get('type') == 'message' and payload.get('role') == 'user':
                attached_images += sum(isinstance(b, dict) and b.get('type') == 'input_image'
                                       for b in payload.get('content') or [])
        result.update(status='recorded', calls=list({r['call_id']: r for r in calls}.values()),
                      attached_image_blocks=attached_images)
    except (OSError, ValueError, TypeError, AttributeError) as error:
        result['reason'] = str(error)
    return result


def session_image_evidence(thread, images, started_at):
    home = Path(os.environ.get('CODEX_HOME', str(Path.home() / '.codex')))
    paths = list((home / 'sessions').glob('*/*/*/*' + str(thread) + '*.jsonl')) if thread else []
    path = paths[0] if len(paths) == 1 else None
    return _session_image_telemetry(path, thread, images, started_at)


def _crops(case, inventory, render, out):
    from PIL import Image, ImageDraw, ImageOps

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    selected = out / 'selected_attempt.json'
    inputs = dict(source_file=file_record(case['source_image']), render_file=file_record(render),
                  inventory_sha256=signature(inventory))
    if selected.exists():
        saved = read(selected)
        if saved['inputs'] != inputs:
            raise ValueError('Crop inputs changed; use a distinct evidence directory')
        for path, expected in saved['files'].items():
            if file_record(path) != expected:
                raise ValueError('Crop evidence changed: ' + path)
        return saved['images']
    attempt = out / f"attempt_{len(list(out.glob('attempt_*'))) + 1:02d}"
    regions, roots, omitted = [], {}, []
    for name, obj in inventory['objects'].items():
        bounds = obj.get('projected_bounds')
        if obj.get('type') not in {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'}:
            continue
        root = obj.get('root') or name
        if not bounds:
            omitted.append(dict(subject=name, reason='No projected vertices inside camera view'))
            continue
        if root not in roots:
            roots[root] = list(bounds)
        else:
            old = roots[root]
            roots[root] = [min(old[0], bounds[0]), min(old[1], bounds[1]),
                           max(old[2], bounds[2]), max(old[3], bounds[3])]
    w, h = case['width'], case['height']
    for index, (root, b) in enumerate(sorted(roots.items())):
        box = [max(0, int(b[0] * w)), max(0, int((1 - b[3]) * h)),
               min(w, int(b[2] * w) + 1), min(h, int((1 - b[1]) * h) + 1)]
        if box[2] - box[0] < 20 or box[3] - box[1] < 20:
            omitted.append(dict(subject=root, reason='Projected region below 20 pixels; inspect full image', bbox_xyxy=box))
            continue
        if (box[2] - box[0]) * (box[3] - box[1]) > .85 * w * h:
            omitted.append(dict(subject=root, reason='Region covers almost full image; full image attached', bbox_xyxy=box))
            continue
        regions.append(dict(id=f'object_{index:03d}', bbox_xyxy=box, subject=root))
    if not regions:
        regions = [dict(id=f'grid_{x}_{y}', subject=f'grid_{x}_{y}',
                        bbox_xyxy=[x * w // 3, y * h // 3, (x + 1) * w // 3, (y + 1) * h // 3])
                   for y in range(3) for x in range(3)]
    crop_regions(case['source_image'], render, regions, attempt)
    sheets = []
    for start in range(0, len(regions), 8):
        group = regions[start:start + 8]
        rows = (len(group) + 1) // 2
        width, height = 2000, 600 * rows
        cell_w, cell_h = width // 2, height // rows
        sheet = Image.new('RGB', (width, height), (30, 30, 30))
        draw = ImageDraw.Draw(sheet)
        for i, region in enumerate(group):
            with Image.open(attempt / (region['id'] + '_comparison.png')) as panel:
                thumbnail = ImageOps.contain(panel, (cell_w - 6, cell_h - 22))
                x, y = (i % 2) * cell_w, (i // 2) * cell_h
                sheet.paste(thumbnail, (x + (cell_w - thumbnail.width) // 2, y + 20))
                draw.text((x + 8, y + 8), region['subject'] + ' | source left / render right', fill='white')
        path = attempt / f'contact_sheet_{start // 8:02d}.png'
        sheet.save(path)
        sheets.append(dict(path=str(path), subjects=[r['subject'] for r in group],
                           comparison_crops=[str(attempt / (r['id'] + '_comparison.png')) for r in group]))
    write(out / 'subjects.json', regions)
    write(out / 'omitted.json', omitted)
    write(out / 'contact_sheets.json', sheets)
    files = {str(p): file_record(p) for p in attempt.rglob('*') if p.is_file()}
    files.update({str(out / name): file_record(out / name)
                  for name in ('subjects.json', 'omitted.json', 'contact_sheets.json')})
    images = [item['path'] for item in sheets]
    write(selected, dict(inputs=inputs, files=files, images=images))
    return images

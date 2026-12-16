"""Bounded, resumable attachments for controller-owned geometry decisions.

The input evidence receipt remains the authority for scene/camera binding. Preview
JPEGs never replace source RGB, object crops or lossless depth residual artifacts.
Every declared object belongs to at least one acknowledged page, including objects
whose source agreement is explicitly unknown. No missing file is silently skipped.
"""
import json
from pathlib import Path

from aha3d.engine.evidence import MAX_BYTES, MAX_IMAGES, MAX_PIXELS, describe, display, pages
from aha3d.io import file_record, read, write

VERSION = 1


def _rows(evidence):
    rows = evidence.get('objects')
    if not isinstance(rows, list) or not rows:
        raise ValueError('Paged review requires the complete declared object table')
    ids = [row.get('id') for row in rows]
    if any(not isinstance(identity, str) or not identity for identity in ids) or len(set(ids)) != len(ids):
        raise ValueError('Paged review requires unique stable object IDs')
    for row in rows:
        if not row.get('row') and row.get('status') != 'not_visible':
            raise ValueError('Object evidence row missing without explicit not_visible status: ' + row['id'])
    return rows


def _overviews(evidence):
    """Use the saved originals, excluding dense four-object compatibility cards."""
    roles = evidence.get('image_roles', {})
    prepared = evidence.get('images', [])
    originals = evidence.get('full_size_images') or prepared
    if evidence.get('full_size_images') and len(originals) != len(prepared):
        raise ValueError('Geometry evidence image/original mapping is incomplete')
    found = []
    for index, path in enumerate(originals):
        role = roles.get(str(path), roles.get(str(prepared[index]), Path(path).name))
        if role.lower().startswith('object card') or Path(path).stem.startswith('objects_'):
            continue
        found.append((str(path), role))
    for item in evidence.get('repair_view_images', []):
        label = 'Required repair recheck' if item.get('recheck') else 'Ranked source / clay'
        found.append((item['path'], '%s / slot %d / source frame %d' %
                      (label, item['slot'], item['source_frame'])))
    seen = {str(Path(path).resolve()) for path, _ in found}
    for source in evidence.get('source_images', []):
        path = str(Path(source['path']).resolve())
        if path in seen:
            continue
        found.append((path, 'Full source view / slot %s / source frame %s' %
                      (source['slot'], source['source_frame'])))
        seen.add(path)
    # A brief room/depth introduction precedes detail and object pages. The
    # evaluated camera cohort is unchanged; no nearby source frames are substituted.
    def order(item):
        role = item[1].lower()
        if role.startswith(('required repair recheck', 'ranked source / clay')): return -1
        if 'source photo | neutral' in role: return 0
        if role.startswith('feature-edge x-ray'): return .5
        if 'depth overview' in role: return 1
        if 'neutral plan' in role: return 2
        if 'ranked depth' in role: return 3
        if role.startswith('full source view'): return 5
        return 4
    return sorted(found, key=order)


def _tiles(path, out, prefix, max_bytes, *, overlay):
    """Attach a complete bounded overview, splitting only for a smaller byte budget."""
    from PIL import Image

    path = Path(path).resolve()
    records = []
    with Image.open(path) as source:
        width, height = source.size

        def save(box):
            target = out / ('%s_%03d.jpg' % (prefix, len(records)+1))
            preview = display(source.crop(box), target, overlay=overlay)
            info = describe(preview)
            if info['bytes'] > max_bytes:
                x0, y0, x1, y1 = box
                if x1-x0 <= 1 and y1-y0 <= 1:
                    raise ValueError('Image cannot fit the attachment byte budget: ' + str(path))
                if x1-x0 >= y1-y0:
                    middle = (x0+x1)//2
                    save((x0, y0, middle, y1))
                    save((middle, y0, x1, y1))
                else:
                    middle = (y0+y1)//2
                    save((x0, y0, x1, middle))
                    save((x0, middle, x1, y1))
                return
            records.append(dict(path=preview, source=str(path), source_size=[width, height],
                                box_xyxy=list(box), size=[info['width'], info['height']], file=file_record(preview)))

        save((0, 0, width, height))
    return records


def native_record(path):
    from PIL import Image
    path = Path(path).resolve()
    with Image.open(path) as source:
        width, height = source.size
    return dict(path=str(path), source=str(path), source_size=[width, height],
                box_xyxy=[0, 0, width, height], size=[width, height], file=file_record(path))


def source_pages(items, out):
    records = []
    for i, (slot, path) in enumerate(items):
        row = native_record(path)
        target = Path(out)/f'source_{i}.jpg'
        preview = str(target.resolve()) if target.exists() else display(path, target)
        info = describe(preview)
        records.append(dict(row, slot=slot, path=preview, size=[info['width'],info['height']]))
    yield from pages(records)


def with_view_requests(ask, name, prompt, schema, images, *, out, count, shown, deliver, validate,
                       initial_slots=None, supplied=None):
    """Offer bounded pages on ordinary decisions. Never require a read acknowledgement."""
    from aha3d.engine.decision import INTEGER, array, strict_object
    from .fixed_selection import request_views
    from copy import deepcopy

    schema = strict_object({**schema['properties'], 'request_slots': array(INTEGER)})
    seen = set(shown)
    items = list(zip(initial_slots or [None]*len(images), images, strict=True))
    transforms = {}
    description = ''
    step = 0
    while True:
        call = name if not step else f'{name}_more_{step:03d}'
        folder = Path(out)/call
        page = next(source_pages(items, folder), [])
        write(folder/'page.json', page)
        slots = [slot for r in page for slot in (r['slot'] if isinstance(r['slot'], list) else [r['slot']])
                 if slot is not None]
        seen.update(slots)
        transforms.update({r['slot']:r for r in page if isinstance(r['slot'], int)})
        remaining = [s for s,_ in items[len(page):] if s is not None]
        detail = description if isinstance(description, str) else description(slots)
        labels = [dict(image=i+1, slot=r['slot'], preview=r['size'], native=r['source_size'])
                  for i,r in enumerate(page)]
        text = (prompt if not step else 'Continue the same decision.')+'\n'+detail
        text += ('\nImages '+json.dumps(labels)+'. Available additional slots '+json.dumps(remaining)
                 +f'. Request any slots 0..{count-1} via request_slots, or [] to decide. Seen '+json.dumps(sorted(seen))
                 +'. Use displayed preview pixels for photo_boxes on shown slot photos and native pixels for other slots.')
        def checked(value):
            if request_views(value.get('request_slots', []), count):
                return value
            result = deepcopy(value)
            for obj in result.get('objects', []):
                for box in obj.get('photo_boxes', []):
                    row = transforms.get(box['slot'])
                    if row:
                        coords = box['bbox_xyxy']
                        if len(coords) != 4 or any(not 0 <= v <= limit for v, limit in zip(coords, row['size']*2)):
                            raise ValueError(f"{obj['id']} slot {box['slot']}: bbox_xyxy needs four pixels inside preview {row['size']}")
                        box['bbox_xyxy'] = [round(v*a/b) for v,a,b in zip(coords, row['source_size']*2, row['size']*2)]
            return validate(result)
        answer = ask(call, text, schema, images=[r['path'] for r in page], validate=checked)
        if supplied is not None:
            supplied.update(slots)
        requested = request_views(answer.get('request_slots', []), count)
        if not requested:
            return answer
        items, description = deliver(requested)
        step += 1


def _object_text(row):
    brief = {k: row[k] for k in ('id', 'slot', 'source_frame', 'status', 'mask', 'mask_box_origin') if k in row}
    import json
    return json.dumps(brief, separators=(',', ':'))


OVERVIEW_TEXT = (
    'Review this room/depth page before object detail pages. Cameras and source RGB are unchanged. '
    'Source | neutral generated mesh shows shape and placement. Plan/side are inspection cutaways. '
    'Depth: cyan means source nearer; orange means mesh nearer. Check silhouettes and other views; '
    'residuals can span several objects and do not alone prove an error. Approximate authored colors '
    'are recognition aids, not fitted materials. Record scene findings, missing inventory objects and uncertainty. '
    'Acknowledge this exact page_id; findings must cover exactly its object_ids (empty for overview pages).')
OBJECT_TEXT = (
    'Review EVERY listed stable ID. Pixel boxes refer to the original source raster. Left: source photo with '
    'MAGENTA generated-mesh silhouette; hatching marks hidden mesh (per-object X-ray). GREEN is an automatic '
    'photo mask and may be wrong. Centre: source | full-scene clay | isolated clay at identical crop bounds. '
    'Isolated clay cannot prove visibility. A right top panel, when present, uses source-only reference geometry. '
    'Model-only plan/side cannot prove source depth fit. Explicit not_visible rows require an unknown finding, '
    'not invented source agreement. Cite slot/source frame and evidence. Return this exact page_id and exactly '
    'one finding {id,views,finding} per object_id; keep room-wide issues in scene_findings.')
FEATURE_TEXT = (
    'Inspect the orange model feature edges projected onto the calibrated source photo. '
    'Rear, bottom and occluded edges are included without a depth test. Compare the edge arrangement '
    'and supporting surfaces across source views. Use source RGB and available signed depth to interpret '
    'pose and shape. Record object-specific defects with their stable IDs when known, missing objects '
    'and uncertainty in scene_findings. Return this page_id and findings for exactly its object_ids.')
OBJECT_FEATURE_TEXT = OBJECT_TEXT.replace(
    'MAGENTA generated-mesh silhouette; hatching marks hidden mesh (per-object X-ray).',
    'ORANGE evaluated feature edges of this object, including rear, bottom and occluded edges, '
    'with no depth test (per-object feature-edge X-ray).')


def prepare_pages(evidence, out, *, max_images=MAX_IMAGES, max_bytes=MAX_BYTES,
                  max_objects=MAX_IMAGES, enforce_limits=True):
    """Return page dicts and persist ``out/manifest.json`` for exact resumability.

    Each page has page_id, role, object_ids, images, text, image_records,
    raw_bytes, image_files and acknowledgement. The manifest additionally records
    required_page_ids, complete object_pages coverage and original file metadata.
    Optional evidence.source_images rows {slot, source_frame, path} add bounded views of
    source photos for inventory review, deduplicated by resolved source path.
    Bounds apply to preview pixels and encoded file bytes before base64. A changed input,
    bound or prepared file invalidates resume explicitly; use a distinct output.
    """
    if enforce_limits and (not 1 <= max_images <= MAX_IMAGES or not 0 < max_bytes <= MAX_BYTES
            or not 1 <= max_objects <= MAX_IMAGES):
        raise ValueError(f'Expected 1-{MAX_IMAGES} images/objects and at most {MAX_BYTES} encoded bytes')
    out = Path(out).resolve()
    rows = _rows(evidence)
    overviews = _overviews(evidence)
    sources = [path for path, _ in overviews] + [row['row'] for row in rows if row.get('row')]
    # stat/read errors are intentional: incomplete evidence cannot become a keep.
    source_files = {str(path): file_record(path) for path in sources}
    binding = dict(version=VERSION, code_file=file_record(__file__), scene=evidence.get('scene'), scene_file=evidence.get('scene_file'),
                   xray_policy=evidence.get('xray_policy', 'per_object'),
                   objects=[{k: row[k] for k in ('id', 'slot', 'source_frame', 'status', 'mask',
                            'mask_box_origin', 'row') if k in row} for row in rows],
                   overviews=[list(item) for item in overviews], source_files=source_files,
                   max_images=max_images, max_bytes=max_bytes, max_objects=max_objects,
                   enforce_limits=enforce_limits)
    receipt = out / 'manifest.json'
    if receipt.exists():
        manifest = read(receipt)
        if manifest.get('binding') != binding:
            raise ValueError('Paged geometry-review inputs/options changed; use a new page output')
        for page in manifest['pages']:
            for path, expected in page['image_files'].items():
                if file_record(path) != expected:
                    raise ValueError('Saved geometry-review page image changed: ' + path)
        return manifest['pages']
    out.mkdir(parents=True, exist_ok=True)
    image_out = out / 'images'; image_out.mkdir(exist_ok=True)
    pages = []
    current = None

    def append(role, identity, row, record=None, image_role=None):
        nonlocal current
        size = record['file']['size'] if record else 0
        pixels = record['size'][0] * record['size'][1] if record else 0
        new_object = identity is not None and (current is None or identity not in current['object_ids'])
        if (current is None or current['role'] != role or
            (enforce_limits and record and (len(current['images']) >= max_images
                or current['raw_bytes'] + size > max_bytes or current['pixels'] + pixels > MAX_PIXELS)) or
            (enforce_limits and new_object and len(current['object_ids']) >= max_objects)):
            current = dict(page_id='geometry_%03d' % (len(pages)+1), role=role, object_ids=[], images=[],
                           image_records=[], pixels=0, raw_bytes=0, object_rows=[], image_files={})
            pages.append(current)
        if identity is not None and identity not in current['object_ids']:
            current['object_ids'].append(identity)
            current['object_rows'].append(_object_text(row))
        if record:
            record = dict(record, role=image_role)
            current['images'].append(record['path'])
            current['image_records'].append(record)
            current['image_files'][record['path']] = record['file']
            current['raw_bytes'] += size
            current['pixels'] += pixels

    for index, (path, role) in enumerate(overviews):
        overlay = any(label in role.lower() for label in ('x-ray', 'contour', 'section'))
        for record in (_tiles(path, image_out, 'overview_%03d' % index, max_bytes, overlay=overlay)
                       if enforce_limits else [native_record(path)]):
            kind = 'feature_xray' if role.lower().startswith('feature-edge x-ray') else 'room_depth'
            append(kind, None, None, record, role)
    for index, row in enumerate(rows):
        if row.get('row'):
            for record in (_tiles(row['row'], image_out, 'object_%03d' % index, max_bytes, overlay=True)
                           if enforce_limits else [native_record(row['row'])]):
                append('objects', row['id'], row, record, 'Object %s / source-clay-Xray row' % row['id'])
        else:
            append('objects', row['id'], row)
    object_pages = {row['id']: [] for row in rows}
    for page in pages:
        image_map = ['Image %d: %s; original pixel box %s of %s' %
                     (i+1, r['role'], r['box_xyxy'], r['source_size']) for i, r in enumerate(page['image_records'])]
        text = {'objects': OBJECT_TEXT, 'feature_xray': FEATURE_TEXT}.get(page['role'], OVERVIEW_TEXT)
        if page['role'] == 'objects' and evidence.get('xray_policy') == 'feature_edges':
            text = OBJECT_FEATURE_TEXT
        page['text'] = ('PAGE %s\n' % page['page_id'] + text +
                        '\n' + '\n'.join(page.pop('object_rows') + image_map))
        page['acknowledgement'] = dict(page_id=page['page_id'], object_ids=page['object_ids'], required=True)
        for identity in page['object_ids']:
            object_pages[identity].append(page['page_id'])
    write(receipt, dict(schema_version=VERSION, binding=binding, pages=pages,
                        required_page_ids=[p['page_id'] for p in pages], object_pages=object_pages,
                        original_files=source_files, limits=dict(mode='enforced' if enforce_limits else 'log_only', max_images=max_images, max_objects=max_objects,
                            max_pixels=MAX_PIXELS, max_bytes=max_bytes),
                        policy='Every page and every listed object must be acknowledged before a consolidated decision'))
    return pages


def validate_page_response(page, value):
    """A keep/repair decision cannot substitute for a page acknowledgement."""
    from aha3d.video_input.geometry_review import validate_findings
    if not isinstance(value, dict) or value.get('page_id') != page['page_id']:
        raise ValueError('Review response must acknowledge exact page_id ' + page['page_id'])
    validate_findings(value, page['object_ids'])
    for field in ('scene_findings', 'limitations'):
        if not isinstance(value.get(field), list) or any(not isinstance(s, str) or not s.strip() for s in value[field]):
            raise ValueError('Page response requires %s as a list of nonempty strings' % field)
    return value


def validate_acknowledgements(pages, acknowledgements):
    """Require every expected page exactly once, with complete per-page findings."""
    values = list(acknowledgements.values()) if isinstance(acknowledgements, dict) else list(acknowledgements)
    expected = [page['page_id'] for page in pages]
    ids = [value.get('page_id') if isinstance(value, dict) else None for value in values]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError('Acknowledge every geometry review page exactly once; missing=%s extra=%s' %
                         (sorted(set(expected)-set(ids)), sorted(set(ids)-set(expected), key=str)))
    by_id = {value['page_id']: value for value in values}
    for page in pages:
        validate_page_response(page, by_id[page['page_id']])
    return [by_id[identity] for identity in expected]

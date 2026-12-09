"""Bounded, resumable attachments for controller-owned geometry decisions.

The input evidence receipt remains the authority for scene/camera binding. Preview
JPEGs never replace source RGB, object crops or lossless depth residual artifacts.
Every declared object belongs to at least one acknowledged page, including objects
whose source agreement is explicitly unknown. No missing file is silently skipped.
"""
from io import BytesIO
import json
from pathlib import Path

from aha3d.io import file_record, read, write

MAX_IMAGES = 4
MAX_OBJECT_IMAGES = 8
MAX_BYTES = 6_000_000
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


def _tiles(path, out, prefix, max_bytes):
    """Attach a complete bounded overview, splitting only for a smaller byte budget."""
    from PIL import Image

    path = Path(path).resolve()
    records = []
    with Image.open(path) as source:
        width, height = source.size
        record = dict(path=str(path), source=str(path), source_size=[width, height],
                      box_xyxy=[0, 0, width, height], size=[width, height], file=file_record(path))
        if (source.format in ('JPEG', 'PNG') and source.mode in ('RGB', 'RGBA', 'L')
                and record['file']['size'] <= max_bytes):
            return [record]

        def save(box):
            panel = source.crop(box).convert('RGB')
            stream = BytesIO()
            panel.save(stream, format='JPEG', quality=92, subsampling=0)
            payload = stream.getvalue()
            x0, y0, x1, y1 = box
            if len(payload) > max_bytes:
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
            target = out / ('%s_%03d.jpg' % (prefix, len(records)+1))
            target.write_bytes(payload)
            records.append(dict(record, path=str(target), box_xyxy=list(box),
                                size=list(panel.size), file=file_record(target)))

        save((0, 0, width, height))
    return records


def native_record(path):
    from PIL import Image
    path = Path(path).resolve()
    with Image.open(path) as source:
        width, height = source.size
    return dict(path=str(path), source=str(path), source_size=[width, height],
                box_xyxy=[0, 0, width, height], size=[width, height], file=file_record(path))


def source_pages(items, out, *, enforce_limits=True):
    """Pack labeled source photos and overviews with their original coordinate bounds."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if not enforce_limits:
        page = [dict(native_record(path), slot=slot) for slot, path in items]
        if page:
            yield page
        return
    page, size = [], 0
    for i, (slot, path) in enumerate(items):
        for record in _tiles(path, out, 'source_%03d' % i, MAX_BYTES):
            n = record['file']['size']
            if len(page) == MAX_IMAGES or size + n > MAX_BYTES:
                yield page
                page, size = [], 0
            page.append(dict(record, slot=slot))
            size += n
    if page:
        yield page


def with_view_requests(ask, name, prompt, schema, images, *, out, count, shown, deliver, validate,
                       initial_limit=MAX_IMAGES, enforce_limits=True):
    """Allow any unseen source slot and page its evidence in the same decision thread."""
    from aha3d.engine.decision import BOOLEAN, INTEGER, array, strict_object
    from aha3d.video_input.fixed_selection import request_views

    schema = strict_object({**schema['properties'], 'request_slots': array(INTEGER)})
    seen = set(shown)

    def send(items, description, label):
        if not items:
            raise ValueError('Requested source evidence was not produced')
        for i, page in enumerate(source_pages(items, Path(out) / label)):
            attachments = [record['path'] for record in page]
            labels = [dict(slot=r['slot'], image=Path(r['source']).name, pixel_box=r['box_xyxy'])
                      for r in page]
            detail = description if isinstance(description, str) else description(
                list(dict.fromkeys(row['slot'] for row in page if row['slot'] is not None)))

            def acknowledge(value):
                if value.get('inspected') is not True:
                    raise ValueError('Inspect the requested view page before continuing')
                return value

            received = ask(f'{label}_{i:03d}',
                           'Inspect and acknowledge this requested evidence page. '
                           + detail + '\n' + json.dumps(labels, separators=(',', ':')),
                           strict_object(dict(inspected=BOOLEAN)), images=attachments, validate=acknowledge)
            acknowledge(received)

    if enforce_limits and (len(images) > initial_limit or sum(
            Path(p).stat().st_size for p in images) > MAX_BYTES):
        send([(None, path) for path in images], '', f'{name}_initial')
        images = []
    step = 0
    detail = ''
    while True:
        def checked(value):
            requested = request_views(value.get('request_slots', []), count)
            return value if requested else validate(value)

        call = name if not step else f'{name}_more_{step:03d}'
        instructions = (
            f'\nIf more evidence is needed, put any source slots (including previously viewed slots) from 0 through {count - 1} in '
            'request_slots. Requested views are delivered in pages before your decision. '
            'Use request_slots=[] to submit the final decision. '
            'Slots already supplied in this decision: ' + json.dumps(sorted(seen)))
        text = prompt if not step else ('Continue the same decision using the acknowledged views.' if enforce_limits
                                        else 'Continue the same decision using these newly attached views.\n' + detail)
        answer = ask(call, text + instructions, schema, images=images, validate=checked)
        requested = request_views(answer.get('request_slots', []), count)
        if not requested:
            return validate(answer)
        items, description = deliver(requested)
        step += 1
        if enforce_limits:
            send(items, description, f'{name}_views_{step:03d}')
            images = []
        else:
            records = [dict(native_record(path), slot=slot) for slot, path in items]
            images = [record['path'] for record in records]
            detail = description if isinstance(description, str) else description(requested)
            detail += '\n' + json.dumps([dict(image=i+1, slot=r['slot'], pixel_box=r['box_xyxy'])
                                         for i, r in enumerate(records)], separators=(',', ':'))
        seen.update(requested)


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


def prepare_pages(evidence, out, *, max_images=MAX_OBJECT_IMAGES, max_bytes=MAX_BYTES,
                  max_objects=MAX_OBJECT_IMAGES, enforce_limits=True):
    """Return page dicts and persist ``out/manifest.json`` for exact resumability.

    Each page has page_id, role, object_ids, images, text, image_records,
    raw_bytes, image_files and acknowledgement. The manifest additionally records
    required_page_ids, complete object_pages coverage and original file metadata.
    Optional evidence.source_images rows {slot, source_frame, path} add bounded views of
    source photos for inventory review, deduplicated by resolved source path.
    Bounds apply to encoded file bytes before base64 (at most 8 MB after base64
    at the default 6 MB raw limit), never to decoded RGBA memory. A changed input,
    bound or prepared file invalidates resume explicitly; use a distinct output.
    """
    if enforce_limits and (not 1 <= max_images <= MAX_OBJECT_IMAGES or not 0 < max_bytes <= MAX_BYTES
            or not 1 <= max_objects <= MAX_OBJECT_IMAGES):
        raise ValueError('Object pages require 1-8 images/objects and at most 6,000,000 raw bytes')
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
        image_limit = max_images if role == 'objects' else min(max_images, MAX_IMAGES)
        new_object = identity is not None and (current is None or identity not in current['object_ids'])
        if (current is None or current['role'] != role or
            (enforce_limits and record and (len(current['images']) >= image_limit or current['raw_bytes']+size > max_bytes)) or
            (enforce_limits and new_object and len(current['object_ids']) >= max_objects)):
            current = dict(page_id='geometry_%03d' % (len(pages)+1), role=role, object_ids=[], images=[],
                           image_records=[], raw_bytes=0, object_rows=[], image_files={})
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

    for index, (path, role) in enumerate(overviews):
        for record in (_tiles(path, image_out, 'overview_%03d' % index, max_bytes) if enforce_limits else [native_record(path)]):
            kind = 'feature_xray' if role.lower().startswith('feature-edge x-ray') else 'room_depth'
            append(kind, None, None, record, role)
    for index, row in enumerate(rows):
        if row.get('row'):
            for record in (_tiles(row['row'], image_out, 'object_%03d' % index, max_bytes) if enforce_limits else [native_record(row['row'])]):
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
                            room_max_images=min(max_images, MAX_IMAGES), max_bytes=max_bytes),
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

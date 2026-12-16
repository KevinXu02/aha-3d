"""Small observations with explicit queries into revision-bound object evidence."""
from pathlib import Path

from PIL import Image, ImageDraw
from aha3d.preview_size import preview_size

from aha3d.io import read
from . import evidence_display

POLICY = 'progressive_object_evidence_v1'


def summary(result, limit=5):
    """Return scalars and actionable references, never meshes, matrices or full reports."""
    comparison = result.get('image_errors', {})
    before = {v['slot']: v for v in comparison.get('before', {}).get('frames', [])}
    rows = []
    for after in comparison.get('after', {}).get('frames', []):
        slot = after['slot']; a = after.get('roi', after.get('full', {}))
        b = before.get(slot, {}); b = b.get('roi', b.get('full', {}))
        row = dict(slot=slot, mse=a.get('mse'), psnr_db=a.get('psnr_db'))
        if b:
            row.update(before_mse=b.get('mse'), before_psnr_db=b.get('psnr_db'))
            if isinstance(a.get('mse'), (float, int)) and isinstance(b.get('mse'), (float, int)):
                row['mse_delta'] = a['mse'] - b['mse']
                row['regressed'] = row['mse_delta'] > 0
        rows.append(row)
    depths = result.get('signed_depth', [])
    if isinstance(depths, dict): depths = [depths]
    depth = [dict(status=d.get('status'), reason=d.get('reason'), slots=d.get('requested_slots'),
                  coverage=d.get('coverage'), losses=d.get('losses')) for d in depths]
    return dict(status=result.get('evidence_status', result.get('status', 'available')), slots=result.get('slots', []), comparison_role=result.get('comparison_role'),
                rgb=rows[:limit], rgb_count=len(rows), depth=depth[:limit], depth_count=len(depth),
                regressed_slots=[r['slot'] for r in rows if r.get('regressed')],
                unavailable=result.get('unavailable', []),
                interpretation='ROI/background reference errors under fixed inferred cameras, not final-light scores or automatic acceptance. Missing diagnostics remain unavailable.')


def _full_card(source, model, xray, before, path):
    columns = [('Source RGB', source)]
    if before: columns.append(('Before', before))
    columns += [('Current', model), ('Model X-ray', xray)]
    column_width = 432
    tiles = []
    for label, item in columns:
        with Image.open(item) as photo:
            photo.thumbnail((column_width - 12, 560), Image.Resampling.LANCZOS)
            tile = photo.convert('RGB')
        tiles.append((label, tile))
    h = max(tile.height for _, tile in tiles)
    sheet = Image.new('RGB', (column_width*len(tiles), h+30), '#edf1f5')
    draw = ImageDraw.Draw(sheet)
    for i, (label, tile) in enumerate(tiles):
        draw.text((column_width*i+6, 6), label, fill='black'); sheet.paste(tile, (column_width*i+6, 28))
    sheet.save(path)


def object_records(result):
    """Panel results expose native image references through manifest.details."""
    if result.get('objects'):
        return result['objects']
    if not result.get('manifest'):
        return []
    manifest = read(result['manifest'])
    for key in ('candidate', 'candidate_id'):
        if result.get(key) is not None and manifest.get(key) != result[key]:
            raise ValueError('Object panel manifest belongs to another ' + key)
    return manifest.get('details', {}).get('objects', [])


def prepare(result, data, request, out):
    """Save an evidence catalog; only the requested presentation enters context."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    catalog = []; recipes = []
    def add(kind, mode, slot, path):
        if not path: return
        key = '%s:%s:%s' % (kind, mode, slot)
        if any(v['id'] == key for v in catalog): return
        catalog.append(dict(id=key, kind=kind, view_mode=mode, slot=slot, path=str(path)))
    for page in result.get('pages', []):
        if page.get('role') == 'object_group_roi':
            add('comparison', 'zoom', page['slot'], page['path'])
    for row in object_records(result):
        slot = row['slot']; source = data.frames[slot]['path']
        add('source', 'full', slot, source)
        crop = out/('source_zoom_%06d.png' % slot)
        with Image.open(source) as photo:
            box = tuple(row['bbox_xyxy'])
            size = preview_size(box[2] - box[0], box[3] - box[1])
            photo.resize(size, Image.Resampling.LANCZOS, box=box).save(crop)
        add('source', 'zoom', slot, crop)
        receipt = read(row['xray_receipt'])
        group=request.get('diagnostic_group_id')
        native = next((v for v in receipt['result'].get('target_images', [])
                       if v['slot'] == slot and (
                           v.get('id') == group and group is not None and
                           set(v.get('root_ids') or []) == set(request['object_ids']) or
                           group is None and v.get('full_root') and v.get('id') == request['object_ids'][0])), None)
        if native:
            add('xray', 'full', slot, native['path'])
            full = out/('comparison_full_%06d.jpg' % slot)
            _full_card(source, row['after'], native['path'], row.get('before'), full)
            add('comparison', 'full', slot, full)
            recipe = dict(slot=slot, source=source, after=row['after'], before=row.get('before'),
                          xray=native['path'], bbox_xyxy=row['bbox_xyxy'])
            recipes.append(recipe)
        for item in receipt['result'].get('images', []):
            if item['slot'] == slot: add('xray', 'zoom', slot, item['path'])
    for recipe in recipes:
        replacements = evidence_display.zoom(recipe, evidence_display.DEFAULT_CONTEXT_SCALE,
                                             out/('context_%06d' % recipe['slot']),
                                             compact=recipe['source'] in request.get('seen_sources', ()))
        ids = {r['id'] for r in replacements}
        catalog = [r for r in catalog if r['id'] not in ids] + replacements
    depths = result.get('signed_depth', [])
    for value in depths if isinstance(depths, list) else []:
        for item in value.get('roi_images', []): add('depth', 'zoom', item['slot'], item['path'])
        slots = value.get('requested_slots', [])
        if len(slots) == 1:
            add('depth', 'full', slots[0], value.get('panels', {}).get('after', {}).get('image'))
    mode = request.get('view_mode', 'summary')
    if mode not in ('summary', 'full', 'zoom'): raise ValueError('view_mode must be summary, full or zoom')
    selected = [r for r in catalog if r['kind'] == 'comparison' and r['view_mode'] == mode]
    result.update(delivery_policy=POLICY, evidence_catalog=catalog, zoom_recipes=recipes,
                  images=[r['path'] for r in selected], view_evidence=selected,
                  feedback_summary=summary(result))
    return result


def icp_errors(value, request):
    """ICP previews keep after errors under proposals, unlike saved-edit packets."""
    offset = request.get('offset', 0); limit = request.get('limit', 5)
    if type(offset) is not int or offset < 0 or type(limit) is not int or limit < 1:
        raise ValueError('ICP preview pages need offset>=0 and positive limit')
    before = value.get('before', {})
    rows = value.get('proposals', [])
    previews = []
    for row in rows[offset:offset+limit]:
        previews.append(dict(proposal_id=row.get('proposal_id'), root_id=row.get('root_id'),
            status=row.get('status'), reason=row.get('reason'),
            errors=summary(dict(image_errors=dict(before=before, after=row.get('after', {})))),
            aggregate_delta=row.get('delta_after_minus_before', {}).get('aggregate')))
    return dict(status=value.get('status', 'unavailable'), reason=value.get('reason'),
        before=summary(dict(image_errors=dict(after=before))), previews=previews,
        next_offset=offset+limit if offset+limit<len(rows) else None,
        interpretation='Independent saved-copy ICP previews; not a formal pose application.')


def object_icp_hint(value, request):
    """Never present another edited root's historical proposal as this object's hint."""
    identity = value['request']['object_ids'][0]
    current = value['request'].get('candidate')
    hint = value['result'].get('icp_hint', {})
    targets = hint.get('targets')
    reason = 'No ICP hint attached to this object packet'
    if hint and targets is None and hint.get('receipt'):
        # Legacy packets attached the parent's last hint indiscriminately. Read
        # its real request mapping, not proposal presence (excluded fits are valid).
        from . import agent_tools
        saved = agent_tools.verify_receipt(hint['receipt'])
        targets = list(saved.get('request', {}).get('targets', {}).values()) if saved.get('operation') == 'propose_pose_fit' else []
    if identity not in (targets or []):
        if hint: reason = 'Parent ICP attempt targets different roots; it is not evidence for this object'
        return dict(status='unavailable', object_id=identity, candidate=current, reason=reason,
            next_action=dict(candidate=current, object_id=identity,
                instruction='Inspect current object contacts and source context, then request propose_pose_fit with targets mapping to this root (or the exact joint edit target set).'))
    proposal = hint.get('result', {})
    errors = dict(proposal.get('image_errors', {}))
    errors['proposals'] = [r for r in errors.get('proposals', []) if r.get('root_id') == identity]
    return dict(status='available', object_id=identity, receipt=hint.get('receipt'), candidate=hint.get('candidate'),
        current_candidate=current, interpretation=hint.get('interpretation'),
        admissions=[r for r in proposal.get('admissions', []) if r.get('id') == identity],
        proposals=[{k:v for k,v in p.items() if k in ('id','proposal_id','transform','translation','rotation_deg','before','after','reason')}
                   for p in proposal.get('proposals', []) if p.get('id') == identity],
        image_errors=icp_errors(errors, request))


def query(value, request, out=None):
    result = value['result']
    if 'context_scale' in request:
        evidence_display.context_scale(request['context_scale'])
        if ('images' not in request.get('fields', []) or request.get('view_mode', 'zoom') != 'zoom'
                or 'depth' in request.get('kinds', ['comparison'])):
            raise ValueError('context_scale applies to zoom comparison/source/X-ray images; depth retains its fixed metric ROI')
    if value['operation'] == 'run_object_feedback':
        if request.get('fields', ['summary']) != ['summary']:
            raise ValueError('Query bundle summary first, then query a child object receipt for images/metrics')
        offset = request.get('offset', 0); limit = request.get('limit', 5)
        if type(offset) is not int or offset < 0 or type(limit) is not int or limit < 1:
            raise ValueError('Feedback pages need offset>=0 and positive limit')
        rows = result.get('feedback', [])[offset:offset+limit]
        return dict(origin_evidence_receipt=request['evidence_receipt'], feedback=rows,
                    feedback_receipts=[r['receipt'] for r in rows], images=[],
                    next_offset=offset+limit if offset+limit<len(result.get('feedback', [])) else None)
    fields = request.get('fields', ['summary'])
    if not isinstance(fields, list) or not fields or set(fields) - {'summary', 'images', 'metrics', 'transforms', 'icp', 'catalog'}:
        raise ValueError('Query fields: summary, images, metrics, transforms, icp, catalog')
    output = dict(origin_evidence_receipt=request['evidence_receipt'], images=[], view_evidence=[])
    if 'summary' in fields: output['summary'] = summary(result)
    if 'metrics' in fields:
        # Text pages are view-bounded too; full reports remain on disk.
        slots = request.get('slots', result.get('slots', []))
        if (not isinstance(slots, list) or not slots or any(type(s) is not int for s in slots)
                or len(set(slots)) != len(slots) or set(slots) - set(result.get('slots', []))):
            raise ValueError('Choose distinct produced evidence slots')
        output['image_errors'] = {phase: dict(status=data.get('status'), frames=[r for r in data.get('frames', []) if r['slot'] in slots])
                                  for phase, data in result.get('image_errors', {}).items() if phase in ('before', 'after')}
        output['signed_depth'] = [r for r in result.get('signed_depth', [])
                                  if isinstance(r, dict) and set(r.get('requested_slots', [])) & set(slots)]
    if 'transforms' in fields:
        offset = request.get('offset', 0); limit = request.get('limit', 12)
        if type(offset) is not int or offset < 0 or type(limit) is not int or limit < 1:
            raise ValueError('Transform pages need offset>=0 and positive limit')
        identity = value['request']['object_ids'][0]
        output['transforms'] = {}
        for phase, roots in result.get('transforms', {}).items():
            meshes = roots.get(identity, {}); keys = sorted(meshes)
            output['transforms'][phase] = dict(root=identity, meshes={k:meshes[k] for k in keys[offset:offset+limit]},
                next_offset=offset+limit if offset+limit<len(keys) else None)
    if 'icp' in fields:
        output['icp_hint'] = object_icp_hint(value, request)
    catalog = result.get('evidence_catalog', [])
    if 'catalog' in fields:
        offset = request.get('offset', 0); limit = request.get('limit', 10)
        if type(offset) is not int or offset < 0 or type(limit) is not int or limit < 1:
            raise ValueError('Catalog query needs offset >=0 and positive limit')
        output['catalog'] = catalog[offset:offset+limit]
        output['next_offset'] = offset+limit if offset+limit < len(catalog) else None
    if 'images' in fields:
        mode = request.get('view_mode', 'zoom'); kinds = request.get('kinds', ['comparison'])
        slots = request.get('slots', result.get('slots', []))
        if mode not in ('full', 'zoom') or set(kinds) - {'comparison', 'source', 'xray', 'depth'}:
            raise ValueError('Choose full/zoom and comparison/source/xray/depth images')
        if not isinstance(slots, list) or not slots or len(set(slots)) != len(slots) or set(slots) - set(result.get('slots', [])):
            raise ValueError('Choose distinct produced evidence slots')
        if 'context_scale' in request:
            if out is None: raise ValueError('Context zoom requires a distinct query output directory')
            recipes = result.get('zoom_recipes')
            if recipes is None:
                # Historical packets already contain native paths in the panel manifest.
                recipes = []
                for row in object_records(result):
                    native = next((r for r in read(row['xray_receipt'])['result'].get('target_images', [])
                                   if r['slot'] == row['slot'] and r.get('full_root')
                                   and r.get('id') == value['request']['object_ids'][0]), None)
                    source = row.get('source') or next((r['path'] for r in catalog
                        if r['slot'] == row['slot'] and r['kind'] == 'source' and r['view_mode'] == 'full'), None)
                    if native and source:
                        recipes.append(dict(slot=row['slot'], source=source, after=row['after'],
                            before=row.get('before'), xray=native['path'], bbox_xyxy=row['bbox_xyxy']))
            if set(slots) - {r['slot'] for r in recipes}:
                raise ValueError('Native zoom evidence unavailable; inspect_objects again for these slots')
            replacements = [item for recipe in recipes if recipe['slot'] in slots
                for item in evidence_display.zoom(recipe, request['context_scale'], Path(out)/('slot_%06d' % recipe['slot']))]
            ids = {r['id'] for r in replacements}
            catalog = [r for r in catalog if r['id'] not in ids] + replacements
        selected = [r for r in catalog if r['slot'] in slots and r['view_mode'] == mode and r['kind'] in kinds]
        offset, limit = request.get('offset', 0), request.get('limit', 8)
        if type(offset) is not int or offset < 0 or type(limit) is not int or limit < 1:
            raise ValueError('Image pages need offset>=0 and positive limit')
        page = selected[offset:offset+limit]
        output.update(image_count=len(selected), image_offset=offset,
            next_image_offset=offset+limit if offset+limit<len(selected) else None)
        output['images'] = [r['path'] for r in page]
        output['view_evidence'] = [r for r in page if r['kind'] == 'comparison']
        output['unavailable_images'] = [dict(slot=s, kind=k, view_mode=mode) for s in slots for k in kinds
                                       if not any(r['slot'] == s and r['kind'] == k for r in selected)]
    return output


def observation(receipt, path):
    result = receipt['result']
    if receipt['operation'] == 'run_object_feedback':
        rows = result.get('feedback', [])[:5]
        return dict(receipt=path, operation=receipt['operation'],
            result=dict(status=result['status'], feedback=rows, feedback_receipts=[r['receipt'] for r in rows],
                        failures=result.get('failures', []), total_objects=len(result.get('feedback', [])),
                        remaining_objects=result.get('remaining_objects', []), completed_objects=result.get('completed_objects'),
                        required_objects=result.get('required_objects'),
                        instruction=result.get('instruction')),
            query=dict(operation='query_object_evidence', candidate=receipt['request']['candidate'],
                       evidence_receipt=path, fields=['summary'], offset=5, limit=5))
    if result.get('delivery_policy') != POLICY: return dict(receipt=path, operation=receipt['operation'], result=result)
    return dict(receipt=path, operation=receipt['operation'], result=result['feedback_summary'],
                query=dict(operation='query_object_evidence', candidate=receipt['request']['candidate'],
                           evidence_receipt=path, fields=['images'], view_mode='zoom', kinds=['comparison'],
                           slots=result.get('slots', [])[:5]),
                available_fields=['summary','images','metrics','transforms','icp','catalog'])


def matched(row, out):
    """Plain RGB crops share a frozen raster and ROI across revisions."""
    from aha3d.engine.evidence import display
    rgb = row['producers']['rgb']
    old = {f['slot']: f for f in rgb.get('before', {}).get('frames', [])}
    for frame in rgb['after'].get('frames', []):
        slot = frame['slot']
        paths = [('Source', frame['source'])]
        if slot in old:
            paths.append(('Before', old[slot]['render']))
        paths.append(('Current', frame['render']))
        image = Image.new('RGB', (420*len(paths), 400), '#161b22')
        for j, (label, path) in enumerate(paths):
            with Image.open(path) as src:
                tile = src.crop(frame['roi']['bbox_xyxy'])
            tile.thumbnail((416, 368), Image.Resampling.LANCZOS)
            image.paste(tile, (j*420+(420-tile.width)//2, 30+(368-tile.height)//2))
            ImageDraw.Draw(image).text((j*420+8, 6), f'{label}  /  slot {slot}', fill='white')
        path = display(image, out/f'{slot}.jpg')
        row['images'].append(path)
        row['evidence_catalog'].append(dict(id=f'render:{slot}', kind='render', view_mode='zoom',
                                             slot=slot, path=path))

"""Compact repair routing from existing full-frame predicted-depth evidence."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from aha3d.io import file_record, read
from . import agent_tools, depth_review, evidence_display

POLICY = 'repair_depth_priorities_v1'
LIMIT = 'Predicted-depth regions in inspected views, not GT or object blame. Render hits are model surfaces; missing depth is not agreement.'


def _bound(path, artifacts):
    if path not in artifacts or file_record(path) != artifacts[path]:
        raise ValueError('Depth priority evidence missing or changed: ' + str(path))
    return path


def _full_frame(path, value, candidate, record, data, *, coverage):
    request, result = value['request'], value['result']
    if value['operation'] != 'compare_depth': return None
    if (request.get('candidate') != candidate or value.get('candidate_id') != record['candidate_id']):
        if coverage: return None
        raise ValueError('Depth priority source belongs to another candidate')
    if request.get('ranked', coverage) is not True or request.get('roi_xyxy') is not None: return None
    if result.get('source_mode') not in (None, 'pi3x'):
        if coverage: return None
        raise ValueError('Repair priorities require predicted depth, not scan GT')
    if coverage and result.get('source_mode') is None and (result.get('panels') or result.get('status') != 'unavailable'):
        return None
    slots = {}
    panel = result.get('panels', {}).get('after', {})
    frames = {}
    if panel.get('regions'):
        frames = {row['slot']: row for row in read(_bound(panel['regions'], value['artifacts']))['frames']}
    grids = {row['slot']: row['grid_wh'] for row in result.get('frames', [])}
    residuals = {row['slot']: row.get('residuals') for row in result.get('frames', [])}
    for slot in request['slots']:
        info = frames.get(slot)
        if info and (info['source_frame'] != data.frames[slot]['source_frame'] or slot not in grids):
            raise ValueError('Depth priority source frame/grid differs')
        slots[slot] = dict(info=info, grid_wh=grids.get(slot), receipt=path,
            residual=residuals.get(slot),
            reason=result.get('reason', 'No valid source/model depth in this view'))
    return slots, value['artifacts']


def _route_slot(observation, editable):
    info = observation['info']
    available = bool(info and info['valid_coverage'])
    source = observation['receipt']
    roots = {}
    for order, region in enumerate(info['regions'] if available else ()):
        score = depth_review.region_score(info, region)
        for identity in editable.intersection(region['render_hits']):
            if identity in roots and roots[identity]['score'] >= score:
                continue
            roots[identity] = dict(slot=info['slot'], source_frame=info['source_frame'],
                direction=region['direction'], bbox_xyxy=region['bbox_xyxy'],
                grid_wh=observation['grid_wh'], score=score, order=order,
                relative_p50=region['relative_p50'], evidence_receipt=source)
    return dict(receipt=source, available=available, roots=roots)


def _route_table(path, value, record, editable):
    # The receipt shows only a preview. Rank the full table by hit share and
    # capped MAE so a few extreme first hits cannot dominate the room.
    table = read(value['result']['details'])
    total = table['pooled']['rays']
    glazing = {o['id'] for o in record['objects'] if o.get('semantic_class', '').lower().strip('/').split('/')[-1]
               in ('window', 'glass', 'glazing', 'window_glass', 'glass_pane')}
    roots = {}
    for order, row in enumerate(table['rows']):
        i = row['root']
        if i not in editable or i in glazing or row['rays'] < max(400, .001*total):
            continue
        if row.get('projected_only') or not row['best_slots']:
            continue
        signed, mae = row['p50_signed_mm'], row['mae_mm']
        if abs(signed) < 40 and mae < 60:
            continue
        roots[i] = dict(rays=row['rays'], mae_mm=mae, p50_signed_mm=signed, p90_mm=row['p90_mm'],
                        best_slots=row['best_slots'], slot=row['best_slots'][0], order=order,
                        score=row['rays']/total * min(mae, 200)/1000, evidence_receipt=path)
    return dict(stride=table['stride'], roots=roots)


def ingest(state, path, value, data):
    """Register each depth receipt at its first position in the host ledger."""
    from .refinement_workflow import shell_ids

    candidate = value.get('request', {}).get('candidate')
    if value['operation'] not in ('inspect_coarse', 'compare_depth') or not candidate:
        return
    record = read(candidate)
    editable = {obj['id'] for obj in record['objects']} - set(shell_ids(record))
    entry = state.get('depth_routing', {}).get(candidate, {})
    pending_sources, pending_slots, table = [], {}, None
    nested = value['operation'] == 'inspect_coarse'
    sources = value['result']['receipts'] if nested else [path]
    for source in sources:
        if source in entry.get('sources', []) or source in pending_sources:
            continue
        if nested:
            _bound(source, value['artifacts'])
        receipt = agent_tools.verify_receipt(source)
        if receipt['result'].get('room_table'):
            if (receipt['request']['candidate'] == candidate and receipt['candidate_id'] == record['candidate_id']
                    and receipt['result']['status'] == 'ok'):
                table = _route_table(source, receipt, record, editable)
                pending_sources.append(source)
            continue
        observation = _full_frame(source, receipt, candidate, record, data, coverage=True)
        if observation is None:
            continue
        slots, _ = observation
        pending_sources.append(source)
        pending_slots.update((str(slot), _route_slot(frame, editable)) for slot, frame in slots.items())
    if pending_sources:
        index = state.setdefault('depth_routing', {})
        entry = index.setdefault(candidate, dict(sources=[], slots={}))
        entry['sources'].extend(pending_sources)
        entry['slots'].update(pending_slots)
        if table is not None:
            entry['room_table'] = table


def routed(state, candidate):
    entry = state.get('depth_routing', {}).get(candidate, {})
    roots = {}
    for observation in entry.get('slots', {}).values():
        for identity, row in observation['roots'].items():
            if identity not in roots or rank_key(row) < rank_key(roots[identity]):
                roots[identity] = row
    roots.update(entry.get('room_table', {}).get('roots', {}))
    return roots


def rank_key(row):
    return (-row['score'], row['slot'], row['order'])


def build(candidate, record, data, paths):
    """Aggregate full-frame evidence, newest per slot, using the existing ranker."""
    slots, sources, artifacts = {}, [], {}
    for path in dict.fromkeys(paths):
        observation = _full_frame(path, agent_tools.verify_receipt(path), candidate, record, data, coverage=False)
        if observation is None:
            continue
        frames, bound = observation
        slots.update(frames)
        sources.append(path)
        artifacts.update(bound)
        artifacts[path] = file_record(path)
    valid = {s:r for s,r in slots.items() if r['info']}
    ranked = depth_review.rank_regions([(r['info'], None, None) for r in valid.values()],
        {s:dict(c2w=data.pose(s)) for s in valid}, record['objects'])
    rows = []
    for i, region in enumerate(ranked):
        slot = region['slot']; source = slots[slot]; gw,gh = source['grid_wh']
        box = region['bbox_xyxy']
        native = [v*data.size[axis%2]/(gw if axis%2 == 0 else gh) for axis,v in enumerate(box)]
        photo=data.frames[slot].get('path')
        if photo:
            artifacts[photo]=data.frames[slot].get('file', file_record(photo))
            _bound(photo,artifacts)
        if source['residual']: _bound(source['residual'], artifacts)
        rows.append(dict(region, priority_id='depth_%d' % (i+1), rank=i+1,
            valid_coverage=source['info']['valid_coverage'], grid_wh=[gw,gh],
            bbox_raster='depth_sample_grid', native_bbox_xyxy=native,
            evidence_receipt=source['receipt'], source=photo, residual=source['residual']))
    missing = [dict(slot=s, reason=r['reason']) for s,r in slots.items() if not r['info']]
    return dict(policy=POLICY, status='partial' if valid and missing else 'available' if valid else 'unavailable',
        candidate=candidate, ranked=rows, sources=sources, inspected_slots=sorted(slots),
        valid_slots=sorted(valid), total_source_views=len(data.frames), unavailable=missing,
        scope='Accumulated full-frame depth for this exact candidate; only inspected slots, no per-object ROI ranking mixed in.',
        limitations=LIMIT, artifacts=artifacts)


def brief(result, offset=0, limit=5, rows=None):
    rows = result['ranked'][offset:offset+limit] if rows is None else rows
    return dict(status=result['status'], inspected_views=len(result['inspected_slots']),
        valid_views=len(result['valid_slots']), total_source_views=result['total_source_views'],
        unavailable_views=len(result['unavailable']), total_priorities=len(result['ranked']),
        top=[dict(id=r['priority_id'], frame=r['source_frame'], slot=r['slot'],
            model_hits=r['render_hits'][:2],
            issue='model_behind_source' if r['direction']=='S' else 'model_in_front_of_source',
            score=round(r['score'],6), relative_error_p50=round(r['relative_p50'],3)) for r in rows],
        next_offset=offset+limit if offset+limit<len(result['ranked']) else None)


def _priority_sheet(out, selected, rows):
    """Fit layout to actual image widths instead of reserving wide empty cells."""
    residuals={info['slot']:full for info,full,_ in rows}
    cards=[]
    try: font=ImageFont.truetype('DejaVuSans.ttf',13)
    except OSError: font=ImageFont.load_default(size=13)
    for row in selected:
        signed=Image.fromarray(residuals[row['slot']])
        scale = min(224/signed.width, 192/signed.height, 1)
        panel_size = max(1, round(signed.width*scale)), max(1, round(signed.height*scale))
        with Image.open(row['source']) as raw:
            raw.draft('RGB', panel_size)
            source=raw.resize(panel_size, Image.Resampling.LANCZOS, reducing_gap=2).convert('RGB')
        panels=[]
        for im in (source,signed):
            shown=im.resize(panel_size, Image.Resampling.NEAREST)
            evidence_display.outline(shown,row['bbox_xyxy'],signed.size)
            panels.append(shown)
        width=sum(im.width for im in panels)+24
        card=Image.new('RGB',(width, max(im.height for im in panels)+66),'#edf1f5')
        draw=ImageDraw.Draw(card)
        draw.text((6,4),'%s | frame %s | %s P50 %.0f%%' % (row['priority_id'],row['source_frame'],row['direction'],row['relative_p50']*100),font=font,fill='#182936')
        hits=', '.join(row['render_hits'][:2])
        draw.text((6,23),hits[:max(10,width//8)],font=font,fill='#182936')
        x=6
        for label,im in zip(('Source RGB','Signed depth'),panels):
            draw.text((x,43),label,font=font,fill='#182936');card.paste(im,(x,62));x+=im.width+12
        cards.append(card)
    columns=min(2,len(cards)); width=max(c.width for c in cards);height=max(c.height for c in cards)
    page=Image.new('RGB',(columns*width,30+((len(cards)+columns-1)//columns)*height),'#edf1f5')
    ImageDraw.Draw(page).text((6,5),'S: source nearer | R: model nearer',font=font,fill='#182936')
    for i,card in enumerate(cards):page.paste(card,((i%columns)*width,30+(i//columns)*height))
    path=Path(out)/'priorities.jpg';page.save(path,quality=90)
    return str(path)


def query(value, request, out=None):
    result = value['result']['depth_priorities']
    fields = request.get('fields', ['summary'])
    if not isinstance(fields,list) or not fields or set(fields)-{'summary','details','images','coarse_catalog','coarse_images'}:
        raise ValueError('Priority fields: summary, details, images, coarse_catalog, coarse_images')
    offset, limit = request.get('offset',0), request.get('limit',1 if 'images' in fields else 5)
    if type(offset) is not int or offset<0 or type(limit) is not int or limit<1:
        raise ValueError('Priority pages require offset>=0 and positive limit')
    selected = result['ranked'][offset:offset+limit]
    if request.get('priority_ids') is not None:
        ids=request['priority_ids']; by_id={r['priority_id']:r for r in result['ranked']}
        if not isinstance(ids,list) or not ids or len(set(ids))!=len(ids) or any(i not in by_id for i in ids):
            raise ValueError('Select nonempty distinct priority IDs from this receipt')
        selected=[by_id[i] for i in ids]
    output = dict(images=[], scope=result['scope'], limitations=LIMIT)
    if 'summary' in fields:
        output['summary']=brief(result,offset,limit,selected)
        output['inspected_slots']=result['inspected_slots']
        output['unavailable']=result['unavailable'][offset:offset+limit]
    if 'details' in fields: output['priorities']=[{k:v for k,v in r.items() if k not in ('source','residual','mask_bits')} for r in selected]
    if 'images' in fields:
        if out is None: raise ValueError('Priority images require a distinct query output directory')
        from aha3d.video_input.geometry_support.panels import _error_image
        rows, shown, missing = [], [], []
        for r in selected:
            if not r.get('source') or not r.get('residual'):
                missing.append(dict(id=r['priority_id'], reason='Saved native source/residual unavailable')); continue
            for key in ('source','residual'): _bound(r[key], value['artifacts'])
            with np.load(r['residual'],allow_pickle=False) as archive:
                z,delta=archive['source_z'],archive['after_delta_z']
                if list(z.shape[::-1]) != r['grid_wh'] or delta.shape != z.shape:
                    raise ValueError('Saved residual grid differs from priority coordinates')
                signed=np.asarray(_error_image(delta,z))
            rows.append((dict(slot=r['slot']),signed,None))
            shown.append(r)
        if shown:
            out=Path(out);out.mkdir(parents=True,exist_ok=True)
            output['images']=[]
            for start in range(0,len(shown),2):
                page=out/('page_%02d' % (start//2));page.mkdir(exist_ok=True)
                output['images'].append(_priority_sheet(page,shown[start:start+2],rows))
        output['shown_priorities']=[r['priority_id'] for r in shown]
        output['unavailable_images']=missing
        output['image_scope']='Only requested priority regions, highlighted on saved source RGB and signed depth residuals.'
    pages = value['result'].get('pages', [])
    if 'coarse_catalog' in fields:
        output['coarse_pages']=[dict(page_id=i, slot=p.get('slot'), role=p.get('role'), title=p.get('title','')[:120])
                               for i,p in enumerate(pages) if offset<=i<offset+limit]
        output['next_page_offset']=offset+limit if offset+limit<len(pages) else None
    if 'coarse_images' in fields:
        ids=request.get('page_ids')
        if (not isinstance(ids,list) or not ids or any(type(i) is not int or not 0<=i<len(pages) for i in ids)
                or len(set(ids))!=len(ids)):
            raise ValueError('Select nonempty distinct valid coarse page_ids; query coarse_catalog first')
        output['images'] += [_bound(pages[i]['path'],value['artifacts']) for i in ids]
        output['shown_pages']=ids
    output['next_offset']=offset+limit if request.get('priority_ids') is None and offset+limit<len(result['ranked']) else None
    if 'summary' in output: output['summary']['next_offset']=output['next_offset']
    return output

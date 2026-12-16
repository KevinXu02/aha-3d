"""Compact, revision-bound comparisons for roots actually changed by an edit."""


def summarize(row):
    if 'rows' in row:
        view = next(iter(row.get('metrics', {}).get('rgb', [])), {})
        return dict(id=row['id'], view=view, card=None, rows=row['rows'])
    xray = row['producers'].get('xray', {})
    slots = set(xray.get('available_slots', []))
    metrics = row.get('metrics', {})
    if metrics.get('rgb_count',0) > len(metrics.get('rgb',[])) or metrics.get('depth_count',0) > len(metrics.get('depth',[])):
        from .refinement_feedback import summary
        producers = row['producers']
        metrics = summary(dict(image_errors=producers['rgb'],
            signed_depth=[d['result'] for d in producers['signed_depth'] if 'result' in d]),limit=None)
    depths = {slot: depth for depth in metrics.get('depth', []) for slot in depth.get('slots') or []}
    view = {}
    rgb_by_slot = {r['slot']:r for r in metrics.get('rgb', [])}
    chosen = row.get('slots', [])
    object_slot = next((s for s in chosen if s in slots), None)
    context_slot = next((s for s in chosen if rgb_by_slot.get(s,{}).get('mse_delta') is not None or
                         (depths.get(s,{}).get('losses') or {}).get('before')), None)
    slot = object_slot if object_slot is not None else context_slot
    if slot is not None:
        rgb = rgb_by_slot.get(slot, {})
        losses = depths.get(slot, {}).get('losses') or {}
        view = dict(slot=slot)
        region = row.get('metric_roi_scopes', {}).get(slot)
        if region: view['roi_scope'] = region
        if rgb.get('mse_delta') is not None:
            view['rgb_mse'] = [rgb['before_mse'], rgb['mse']]
        for key in ('mae', 'signed_bias'):
            pair = [(losses.get(side) or {}).get(key) for side in ('before', 'after')]
            if None not in pair:
                view['depth_'+key] = pair

    card = next((v['path'] for v in row.get('evidence_catalog', []) if
                 v['kind']=='comparison' and v['view_mode']=='zoom' and v['slot']==view.get('slot')), None)
    if object_slot is None:
        view['xray']='not_requested' if xray.get('status') == 'not_requested' else 'unavailable'
        if context_slot is not None:
            view['metric_scope']='context ROI only'
    return dict(id=row['id'],view=view,card=card if object_slot is not None else None,
                no_object_xray=sorted(set(row.get('slots', []))-slots))


def comparisons(rows, changed, report=None):
    """List each actual root once, independently of its measured errors."""
    objects = {r['id']:r for r in rows if r.get('level','object')=='object'}
    report = report or {}
    changes = []
    for identity in sorted(set(changed)):
        row = objects.get(identity)
        item = summarize(row) if row else dict(id=identity, view={}, card=None)
        if identity in report.get('removed_ids', []):
            item['edit'] = 'removed'
        elif identity in report.get('added_ids', []):
            item['edit'] = 'added'
        bounds = report.get('world_aabbs', {}).get(identity, {})
        if bounds.get('before') and bounds.get('after'):
            sizes = [[round(hi-lo,3) for lo,hi in zip(*bounds[side])] for side in ('before','after')]
            if sizes[0] != sizes[1]:
                item['world_bbox_size_xyz'] = sizes
        changes.append(item)
    return changes


def attachments(changes):
    """Spread four preview images across the list; every available card stays queryable."""
    cards=list(dict.fromkeys(r['card'] for r in changes if r.get('card')))
    return cards if len(cards)<=4 else [cards[round(i*(len(cards)-1)/3)] for i in range(4)]


def brief(changes, images):
    rows=[]
    for change in changes:
        row={k:v for k,v in change.items() if k not in ('card','paired_xray','view')}
        for key,value in change['view'].items():
            row[key]=[round(v,5) for v in value] if isinstance(value,list) else value
        if 'slot' not in row:
            row.setdefault('xray','unavailable')
        if change.get('card') in images:
            row['image']=1+images.index(change['card'])
            row['image_kind']='before_after_xray' if change.get('paired_xray') else 'source_render_xray'
        rows.append(row)
    return rows


def _native_xray(row, slot):
    """Locate the native feature/visibility samples and their exact source raster."""
    from pathlib import Path
    import numpy as np
    from aha3d.io import read

    recipe = next((r for r in row.get('zoom_recipes', []) if r['slot'] == slot), None)
    if not recipe:
        return None
    receipt = read(Path(recipe['xray']).parent/'receipt.json')
    if receipt['request']['candidate'] != row['candidate']:
        return None
    target = next((t for t in receipt['result']['target_images']
                   if t['path'] == recipe['xray'] and t['id'] == row['id'] and t['slot'] == slot
                   and t.get('full_root') and t.get('native_camera_validated')), None)
    if not target:
        return None
    grid = next((v for v in receipt['result']['images'] if v.get('slot') == slot
                 and v.get('raster') == 'shared_roi_display' and row['id'] in v.get('evidence_targets', [])), None)
    if not grid:
        return None
    size = tuple(grid['shown_size'])
    if receipt['result'].get('xray_renderer'):
        # The GPU has already drawn the visible features and hidden lines.
        binding = read(receipt['result']['binding'])
        camera = next((v for v in binding['views'] if v['slot'] == slot), None)
        if camera is None:
            return None
        item = dict(source=recipe['source'], box=tuple(grid['bbox_xyxy']), size=size,
                    K=camera['K'], pose=camera['c2w'])
        if grid.get('target_ids') == [row['id']] and not grid.get('faint_outline_targets'):
            return dict(item, tile=grid['path'])
        return dict(item, native_image=target['path'], render_box=grid['render_box_xyxy'])
    with np.load(target['data']) as data:
        if data['silhouette'].shape[::-1] != size or data['visible_silhouette'].shape[::-1] != size:
            return None
        return dict(source=recipe['source'], box=tuple(grid['bbox_xyxy']), size=size,
                    samples=target['data'], K=data['K'], pose=data['c2w'])


def _paired_xray(first, last, identity, slot, path):
    from PIL import Image, ImageDraw
    from . import group_xray

    with Image.open(first['source']) as source:
        photo = source.convert('RGB')
    a,b = first['box'],last['box']
    crop = (min(a[0],b[0]), min(a[1],b[1]), max(a[2],b[2]), max(a[3],b[3]))
    base = photo.crop(crop)
    base.thumbnail((540, 680), Image.Resampling.LANCZOS)
    sx,sy = base.width/(crop[2]-crop[0]),base.height/(crop[3]-crop[1])
    card = Image.new('RGB',(2*base.width+4,base.height+44),'#17212b')
    draw = ImageDraw.Draw(card)
    for i, (label, item) in enumerate((('Before', first), ('After', last))):
        x,y,right,bottom = item['box']
        box = (round((x-crop[0])*sx),round((y-crop[1])*sy),
               round((right-crop[0])*sx),round((bottom-crop[1])*sy))
        w,h = box[2]-box[0],box[3]-box[1]
        if min(w,h) < 1:
            raise ValueError('Target is subpixel in paired crop')
        if 'tile' in item:
            with Image.open(item['tile']) as image:
                tile = image.convert('RGB')
        elif 'native_image' in item:
            with Image.open(item['native_image']) as image:
                tile = image.crop(item['render_box'])
        else:
            native = photo.crop(item['box']).resize(item['size'], Image.Resampling.LANCZOS)
            scale = 1.65/min(w/item['size'][0], h/item['size'][1])
            tile = group_xray.overlay(native,{identity:{'data':item['samples']}},[identity],[],stroke_scale=scale)
        panel = base.copy()
        panel.paste(tile.resize((w,h),Image.Resampling.LANCZOS),box[:2])
        left = i*(base.width+4)
        card.paste(panel,(left,44))
        draw.text((left+6,4),f'{label} | {identity} | slot {slot}', fill='white')
        draw.text((left+6,23),'Solid: visible   Dashed: hidden   Bold: contour',fill='white')
    card.save(path,quality=93)


def overlay_cards(changes, rows, history, before, directory):
    """Pair available native X-rays only; a cache miss keeps the normal comparison card."""
    from pathlib import Path
    import numpy as np
    from aha3d.io import read

    current = {r['id']: r for r in rows}
    waiting = {r['id']: r for r in changes if r.get('card')}
    for batch in reversed(history):
        if not waiting:
            break
        if batch['candidate'] != before:
            continue
        try:
            previous = read(batch['result'])
        except (OSError, ValueError):
            continue
        if previous.get('candidate') != before:
            continue
        for old in previous['objects']:
            identity = old['id']
            if identity not in waiting or old.get('level') != 'object':
                continue
            change = waiting[identity]
            slot = change['view']['slot']
            try:
                first = _native_xray(old,slot)
                last = _native_xray(current[identity],slot)
                if not first or not last or first['source'] != last['source'] or not all(
                    np.array_equal(first[k],last[k]) for k in ('K','pose')):
                    continue
                path=Path(directory)/('changed_%d.jpg'%changes.index(change))
                _paired_xray(first,last,identity,slot,path)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            change['paired_xray'] = True
            change['card'] = str(path)
            waiting.pop(identity)

"""Bound, compact display copies; original camera and image evidence stays intact."""
from pathlib import Path
from PIL import Image, ImageDraw
from aha3d.io import file_record


def fresh_images(thread, images):
    """Deduplicate only proven successful deliveries in this exact persisted thread."""
    sent = {}
    for call in thread.state.get('calls', []):
        if call.get('status') != 'validated' or call.get('session_id', thread.thread_id) != thread.thread_id:
            continue
        for row in call.get('images', []): sent[str(Path(row['path']).resolve())] = row.get('file')
    fresh, seen = [], set()
    for path in images:
        key = str(Path(path).resolve())
        if key in seen: continue
        seen.add(key)
        if key in sent:
            if sent[key] != file_record(key):
                raise ValueError('Previously delivered image changed within the same thread: ' + key)
        else: fresh.append(str(path))
    return fresh


def render_pairs(result, data, out, *, max_side=512):
    """One labeled source/render pair per exact slot; never substitute for originals."""
    if type(max_side) is not int or not 256 <= max_side <= 1600:
        raise ValueError('render_pair_max_side must be an integer in 256..1600')
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for view in result['images']:
        slot = view['slot']; original = data.frames[slot]
        if view.get('source_frame', original['source_frame']) != original['source_frame']:
            raise ValueError('Render pair source frame differs from requested slot')
        with Image.open(original['path']) as source, Image.open(view['path']) as render:
            scale = min(1., max_side / max(source.size), render.width / source.width,
                        render.height / source.height)
            target = (max(1, round(source.width * scale)), max(1, round(source.height * scale)))
            panels = []
            for image in (source, render):
                image.draft('RGB', target)
                panels.append(image.resize(target, Image.Resampling.LANCZOS, reducing_gap=2).convert('RGB'))
        h = max(im.height for im in panels)
        pair = Image.new('RGB', (sum(im.width for im in panels), h+28), '#202020')
        draw = ImageDraw.Draw(pair); x=0
        for label, panel in zip(('SOURCE', 'SAVED GEOMETRY'), panels):
            draw.text((x+5,6), '%s | slot %s / frame %s' % (label, slot, original['source_frame']), fill='white')
            pair.paste(panel,(x,28));x+=panel.width
        path = out/('slot_%06d.jpg' % slot);pair.save(path,quality=92)
        rows.append(dict(slot=slot,source_frame=original['source_frame'],path=str(path),
                         source=original['path'],render=view['path'],display_size_wh=list(pair.size)))
    return rows


def compact(observation):
    """Strip repeated calibration from model observations only, never from receipts."""
    if not isinstance(observation, dict): return observation
    operation = observation.get('operation')
    if operation not in ('render_views', 'read_source_view'): return observation
    def trim(value):
        if isinstance(value, list): return [trim(v) for v in value]
        if isinstance(value, dict): return {k:trim(v) for k,v in value.items() if k not in ('K','c2w','c2w_blender','world_to_camera')}
        return value
    value = trim(observation)
    result = value.get('result', {})
    if operation == 'render_views' and result.get('display_mode') == 'pairs':
        result['original_image_count'] = len(result.pop('images', [])) + len(result.pop('source_images', []))
        result['display_images'] = [{k:row[k] for k in ('slot','source_frame','path')} for row in result['display_images']]
        result['original_images_receipt'] = observation.get('receipt')
    value['calibration_receipt'] = observation.get('receipt')
    value['calibration_note'] = 'Exact original camera matrices retained in the bound receipt; conventions unchanged.'
    return value


def material_packet(packet):
    """Offer source choices and coordinate semantics without backend camera/array dumps."""
    value = dict(packet)
    keys = ('root','source_root','slot','source_frame','photo','crop_xyxy','crop_size_wh','photo_size_wh','mask_status','bbox_xyxy','quality')
    value['source_views'] = [{k:v[k] for k in keys if k in v} for v in packet['source_views']]
    return value

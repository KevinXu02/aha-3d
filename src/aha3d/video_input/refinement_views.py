"""Reusable all-source object view ranking, exposed as small source-image pages."""
from pathlib import Path

from PIL import Image, ImageDraw

from aha3d.oss_config import geometry_feedback
from aha3d.io import file_record, read, write
from . import agent_tools, evidence_display

POLICY = 'object_view_proposals_v2'


def _sheet(data, rows, out, context_scale=evidence_display.DEFAULT_CONTEXT_SCALE):
    """Render compact six-view pages without dropping explicitly requested rows."""
    context_scale = evidence_display.context_scale(context_scale)
    images = []
    for offset in range(0, len(rows), 6):
        page = rows[offset:offset+6]
        columns = min(3, len(page))
        width, height = 400, 360
        sheet = Image.new('RGB', (columns*width, ((len(page)+columns-1)//columns)*height), '#18212a')
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(page):
            x, y = (i % columns)*width, (i//columns)*height
            with Image.open(data.frames[row['slot']]['path']) as source:
                native_size = source.size
                source.thumbnail((width-12, height-86))
                photo = source.convert('RGB')
            box = row.get('bbox_xyxy')
            if box:
                crop = evidence_display.context_box(box, native_size, context_scale)
                evidence_display.outline(photo, crop, native_size)
                row.update(context_scale=context_scale, preview_bbox_xyxy=crop)
            sheet.paste(photo, (x+(width-photo.width)//2, y+6))
            draw.text((x+8,y+height-74), 'Rank %d | slot %d | frame %s' % (row['rank'], row['slot'], row['source_frame']), fill='white')
            draw.text((x+8,y+height-56), 'Yellow: context %.2gx (width/height)' % context_scale, fill='#ffdf00')
            draw.text((x+8,y+height-38), 'Visible samples %d | clipped %s' % (row['visible_samples'], row['clipped']), fill='white')
            draw.text((x+8,y+height-20), 'Score %.3g | %s' % (row['score'], 'model-visible' if row['visible_samples'] else 'no sampled visibility'), fill='white')
        path = Path(out)/('source_candidates_%03d.jpg' % (offset//6))
        sheet.save(path, quality=90); images.append(str(path))
    return images


def proposal_order(result, identity, count):
    """Keep complementary recommendations and offer an unclipped context alternative."""
    ranked = result.get('rankings', {}).get(identity, [])
    by_slot = {row['slot']: row for row in ranked}
    chosen = list(dict.fromkeys(slot for slot in result.get('selections', {}).get(identity, [])
        if slot in by_slot and by_slot[slot]['visible_samples'] > 0))[:count]
    for row in ranked:
        if len(chosen) >= count: break
        if row['visible_samples'] > 0 and row['slot'] not in chosen: chosen.append(row['slot'])
    def clipped(row):
        return bool(row.get('touches_raster_boundary', row.get('clipped', False)))
    alternative = next((row['slot'] for row in ranked if row['visible_samples'] > 0 and not clipped(row)), None)
    promoted = None
    if chosen and alternative is not None and all(clipped(by_slot[slot]) for slot in chosen):
        # Keep the highest-priority complementary views; replace only the final recommendation.
        if len(chosen) >= count: chosen[-1] = alternative
        else: chosen.append(alternative)
        promoted = alternative
    raw_ranks = {row['slot']: rank for rank,row in enumerate(ranked, start=1)}
    order = chosen + [row['slot'] for row in ranked if row['slot'] not in chosen]
    rows = []
    recommended = set(result.get('selections', {}).get(identity, []))
    for slot in order:
        row = by_slot[slot]
        if slot == promoted:
            reason = 'Best-ranked useful unclipped view: full-object context alternative to clipped close-ups'
        elif slot in chosen and slot in recommended:
            reason = 'Complementary tool recommendation: ' + row.get('selection_reason', 'visible area and camera diversity')
        elif row['visible_samples'] > 0:
            reason = 'Visible-area, clipping and source-quality ranking; available for agent selection'
        else:
            reason = 'No sampled visible surface; inspect source identity before requesting a card'
        rows.append(dict(row, raw_rank=raw_ranks[slot], proposal_reason=reason,
            recommended=slot in chosen))
    return rows


def propose(config, data, request, out, root, *, shared_ranking=None):
    """Rank once; subsequent pages reuse exact candidate/source-bound ranking."""
    allowed = {'candidate', 'object_ids', 'offset', 'limit', 'ranking_receipt', 'context_scale'}
    context_scale = evidence_display.context_scale(request.get('context_scale', evidence_display.DEFAULT_CONTEXT_SCALE))
    count = geometry_feedback(config)['view_candidates_per_object']
    ids, offset, limit = request.get('object_ids'), request.get('offset', 0), request.get('limit', count)
    if (set(request)-allowed or not isinstance(ids, list) or len(ids) != 1
            or not isinstance(ids[0], str)):
        raise ValueError('View proposals require candidate and exactly one complete object root')
    if type(offset) is not int or offset < 0 or type(limit) is not int or limit < 1:
        raise ValueError('View proposal pagination requires offset>=0 and positive limit')
    candidate = request['candidate']; record = agent_tools.candidate(candidate, data)
    if ids[0] not in {row['id'] for row in record['objects']}:
        raise ValueError('View proposals require an existing complete root')
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    reused = request.get('ranking_receipt')
    if reused:
        ranking_path = str(Path(reused).resolve()); ranking = read(ranking_path)
        if (ranking.get('policy') != POLICY or ranking.get('candidate') != candidate
                or ranking.get('candidate_id') != record['candidate_id']
                or ranking.get('source') != data.binding or ranking.get('object_ids') != ids):
            raise ValueError('Ranking receipt belongs to another candidate, source or root')
        for path, expected in ranking['artifacts'].items():
            if file_record(path) != expected:
                raise ValueError('View ranking evidence changed: ' + path)
        raw = agent_tools.verify_receipt(ranking['suggest_receipt'])
    else:
        if shared_ranking is None:
            raw = agent_tools.run('suggest_views', config, data,
                dict(candidate=candidate, object_ids=ids, slots=list(range(len(data.frames))), count=count),
                out/'ranking', root)
            suggest_receipt = str(out/'ranking/receipt.json')
        else:
            suggest_receipt = str(shared_ranking)
            raw = agent_tools.verify_receipt(suggest_receipt)
        ranking_path = str((out/'ranking_receipt.json').resolve())
        paths = [candidate, record['scene'], record['camera'], data.frames_path, data.cameras_path,
                 suggest_receipt, __file__, evidence_display.__file__, *[frame['path'] for frame in data.frames]]
        ranking = dict(policy=POLICY, candidate=candidate, candidate_id=record['candidate_id'],
            source=data.binding, object_ids=ids, suggest_receipt=suggest_receipt,
            artifacts={str(p):file_record(p) for p in paths})
        write(ranking_path, ranking)
    if (raw['operation'] != 'suggest_views' or raw['candidate_id'] != record['candidate_id']
            or raw['request'].get('candidate') != candidate
            or not set(ids).issubset(raw['request'].get('object_ids', []))
            or raw['request'].get('count') != count or raw['request'].get('targets') is not None
            or raw['request'].get('slots') != list(range(len(data.frames)))):
        raise ValueError('View ranking must cover this exact root and all source slots')
    result = raw['result']; all_rows = proposal_order(result, ids[0], count)
    # UI order preserves complementary views and an unclipped alternative; raw scores/ranks remain explicit.
    rows = []
    for rank, row in enumerate(all_rows[offset:offset+limit], start=offset+1):
        clipped = row.get('touches_raster_boundary', row.get('clipped', False))
        rows.append(dict(row, rank=rank, source_frame=data.frames[row['slot']]['source_frame'],
            clipped=bool(clipped), reason=row['proposal_reason']))
    images = _sheet(data, rows, out, context_scale)
    next_offset = offset+limit if offset+limit < len(all_rows) else None
    dependencies = dict(ranking['artifacts'], **raw.get('artifacts', {}))
    dependencies[ranking_path] = file_record(ranking_path)
    return dict(policy=POLICY, status='available' if rows else 'no_more_views', object_ids=ids,
        images=images, view_candidates=rows, ranking_receipt=ranking_path,
        total_views=len(all_rows), actionable_views=sum(row['visible_samples'] > 0 for row in all_rows),
        offset=offset, next_offset=next_offset, context_scale=context_scale,
        query=dict(candidate=candidate, object_ids=ids, ranking_receipt=ranking_path,
                   offset=next_offset if next_offset is not None else offset, limit=limit, context_scale=context_scale),
        artifacts=dependencies, unavailable=result.get('unavailable', {}).get(ids[0]),
        interpretation='Candidate views only. Choose any useful combination of source slots; scores do not establish source fidelity. Full ranking is saved and later pages do not rerender visibility.')

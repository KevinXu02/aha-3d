"""Candidate-bound evidence and persistent concerns for geometry refinement."""
from pathlib import Path
import copy
import json

import numpy as np

from aha3d.io import file_record, read, write
from aha3d.video_input import agent_tools, depth_review
from aha3d.video_input.fixed_selection import select_views
from .artifacts import files as artifact_files

VARIANTS = ('shell_only', 'ranked_global', 'ranked_object')
USER_CONCERNS = {
    'user_walls': 'Source-supported walls, corners, floor and ceiling must form the correct room.',
    'user_objects': 'Source-visible furniture must have recognizable complete shape and correct scale/placement.',
}


def initial_state():
    return dict(candidates=[], receipts=[], delivered_receipts={}, pending=[], next_turn=0,
                observation=None, feedback={}, last_review=None, no_progress=0,
                repeated_errors=0, last_error=None, convergence_requested=False,
                concerns={key: dict(id=key, text=text, severity='blocking', origin='user',
                                   status='open', resolved_on=None, history=[])
                          for key, text in USER_CONCERNS.items()})


def merge_objects(previous, updates=None, remove_ids=(), shell_ids=()):
    """Incremental declarations must not discard untouched semantic roots."""
    objects = {row['id']: dict(row) for row in previous}
    if len(objects) != len(previous):
        raise ValueError('Previous declarations contain duplicate IDs')
    updates = [] if updates is None else updates
    if not isinstance(updates, list) or len({row['id'] for row in updates}) != len(updates):
        raise ValueError('Object updates must have distinct stable IDs')
    if len(set(remove_ids)) != len(remove_ids) or set(remove_ids) - objects.keys():
        raise ValueError('Remove only distinct existing roots')
    if set(remove_ids) & set(shell_ids):
        raise ValueError('Cannot remove the common fitted shell; request reopen_shell')
    if set(remove_ids) & {row['id'] for row in updates}:
        raise ValueError('Do not remove and update the same root')
    for identity in remove_ids:
        del objects[identity]
    for row in updates:
        if row['id'] in shell_ids and row['id'] in objects and row['semantic_class'] != objects[row['id']]['semantic_class']:
            raise ValueError('Cannot change a structural semantic class')
        objects[row['id']] = row
    return agent_tools.validate_objects(list(objects.values()))


def coverage_slots(data, config):
    return list(select_views(data, min(len(data.frames), int(config.get('study_coverage_views', 6)))))


def receipt(out, operation, request, record, result):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    value = dict(operation=operation, request=request,
                 candidate_id=record['candidate_id'] if record else None, result=result,
                 artifacts={str(p): file_record(p) for p in artifact_files(out) if p.name != 'receipt.json'})
    write(out / 'receipt.json', value)
    return str(out / 'receipt.json')


def received(state, path, candidate_id=None, operations=None):
    if path not in state['delivered_receipts']:
        raise ValueError('Evidence has not been delivered: ' + path)
    value = agent_tools.verify_receipt(path)
    if candidate_id is not None and value['candidate_id'] != candidate_id:
        raise ValueError('Evidence belongs to a stale candidate')
    if operations and value['operation'] not in operations:
        raise ValueError('Wrong evidence operation: ' + value['operation'])
    expected = agent_tools.images(value)
    if any(p not in state['delivered_receipts'][path]['images'] for p in expected):
        raise ValueError('Receipt images were not delivered')
    return value


def missing_coverage(data, config, depth_folder, candidate, out):
    """Expose source-valid/model-no-hit rays separately from unchanged depth losses."""
    from PIL import Image, ImageDraw
    from aha3d.video_input.adaptive_tools import read_samples
    report = read(Path(depth_folder) / 'depth_report.json')
    if not (Path(depth_folder) / 'after').is_dir() or depth_review.source_spec(config)['status'] != 'ready':
        return dict(status='unavailable', reason=report.get('reason', 'depth unavailable'))
    slots = report['requested_slots']
    samples = read_samples(Path(depth_folder) / 'after', data, slots)
    references = depth_review.source_depths(data, depth_review.source_spec(config), samples)
    rows = []
    for slot, (source, good) in references.items():
        sample = samples[slot]
        valid = good & np.isfinite(source) & (source > 0)
        no_hit = valid & ((sample['owner'] < 0) | ~np.isfinite(sample['depth']) | (sample['depth'] <= 0))
        rows.append(dict(slot=slot, source_valid=int(valid.sum()), model_no_hit=int(no_hit.sum()),
                         source_valid_no_hit_fraction=float(no_hit.sum() / max(1, valid.sum()))))
    selected = sorted(rows, key=lambda r: (-r['model_no_hit'], r['slot']))[:4]
    images = []
    for row in selected:
        if not row['model_no_hit']:
            continue
        slot = row['slot']; source, good = references[slot]; sample = samples[slot]
        valid = good & np.isfinite(source) & (source > 0)
        mask = valid & ((sample['owner'] < 0) | ~np.isfinite(sample['depth']) | (sample['depth'] <= 0))
        with Image.open(data.frames[slot]['path']) as photo:
            photo.thumbnail((640, 480), Image.Resampling.LANCZOS)
            photo = photo.convert('RGB')
            mask = np.asarray(Image.fromarray(mask).resize(photo.size, Image.Resampling.NEAREST))
            pixels = np.asarray(photo).copy()
            pixels[mask] = pixels[mask] * .25 + np.array([255, 40, 180]) * .75
            sheet = Image.new('RGB', (photo.width * 2, photo.height + 28), 'white')
            sheet.paste(photo, (0, 28)); sheet.paste(Image.fromarray(pixels), (photo.width, 28))
            ImageDraw.Draw(sheet).text((5, 5), f'Slot {slot}: source | valid source / no model hit (not an automatic missing-wall finding)', fill='black')
            path = Path(out) / f'no_hit_{slot:06d}.png'; sheet.save(path)
        images.append(str(path))
    return dict(status='available', frames=rows, images=images,
                interpretation='Coverage diagnostic only; openings, unknown exterior and reference failures require RGB adjudication.')


def automatic(config, data, candidate, before, out, root, coverage, executor=agent_tools.run):
    """Mandatory ranking then neutral coverage, with explicit program-owned receipts."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    record = agent_tools.candidate(candidate, data)
    slots = depth_review.candidate_slots(data.frames, coverage)
    request = dict(candidate=candidate, slots=slots, ranked=True)
    if before:
        request['before'] = before
    depth = executor('compare_depth', config, data, request, out / 'depth', root)
    paths = [str(out / 'depth/receipt.json')]
    regions = depth['result'].get('panels', {}).get('after', {}).get('ranked_regions', [])
    render_slots = list(dict.fromkeys([*coverage, *(r['slot'] for r in regions)]))
    executor('render_views', config, data, dict(candidate=candidate, slots=render_slots, style='clay'),
             out / 'neutral', root)
    paths.append(str(out / 'neutral/receipt.json'))
    gap_out = out / 'coverage'; gap_out.mkdir(exist_ok=True)
    gaps = missing_coverage(data, config, out / 'depth', candidate, gap_out)
    paths.append(receipt(gap_out, 'coverage_diagnostic', dict(candidate=candidate), record, gaps))
    return dict(candidate=candidate, candidate_id=record['candidate_id'], receipts=paths,
                coverage_slots=coverage, render_slots=render_slots, reviewed=False,
                depth_status=depth['result']['status'], local=None)


def summary(value):
    """Keep arrays and manifests on disk; retain actionable regions and scalar coverage."""
    result = copy.deepcopy(value['result'])
    if value['operation'] == 'compare_depth':
        result.pop('frames', None)
        for panel in result.get('panels', {}).values():
            panel.pop('frames', None)
    return dict(operation=value['operation'], candidate_id=value['candidate_id'], result=result)


def apply_review(state, review, data, variant, coverage):
    staged = copy.deepcopy(state)
    _apply_review(staged, review, data, variant, coverage)
    state.clear()
    state.update(staged)


def _apply_review(state, review, data, variant, coverage):
    if review is None:
        return
    schema = ('arguments.review requires candidate (saved candidate path string, not candidate_id), '
        'decision (one of continue, complete, unresolved), progress (JSON boolean), '
        'evidence_receipts (nonempty list of delivered receipt path strings). '
        'concerns must be a list of objects [{id: string, status: open|resolved|uncertain, reason: nonempty string}], '
        'not a mapping keyed by concern ID; [] means no finding updates. '
        'status/complete aliases do not replace required review fields. Choose judgments from actual evidence; no judgment is supplied by this format guidance.')
    if (not isinstance(review, dict) or not isinstance(review.get('candidate'), str) or not review['candidate']
            or review.get('decision') not in ('continue', 'complete', 'unresolved')
            or type(review.get('progress')) is not bool):
        raise ValueError(schema)
    evidence = review.get('evidence_receipts', [])
    if not isinstance(evidence, list) or not evidence or any(not isinstance(p, str) or not p for p in evidence):
        raise ValueError(schema)
    updates = review.get('concerns', [])
    if (not isinstance(updates, list) or any(not isinstance(row, dict)
            or not isinstance(row.get('id'), str) or not row['id']
            or row.get('status') not in ('open', 'resolved', 'uncertain')
            or not isinstance(row.get('reason'), str) or not row['reason'].strip() for row in updates)):
        raise ValueError(schema)
    path = review['candidate']
    if path not in state['candidates']:
        raise ValueError('Review selects an unknown candidate')
    record = agent_tools.candidate(path, data); identity = record['candidate_id']
    values = [received(state, p, identity) for p in evidence]
    slots = set()
    for value in values:
        if value['operation'] == 'render_views' and value['request'].get('style', 'clay') == 'clay':
            slots.update(value['request']['slots'])
    if not set(coverage).issubset(slots):
        raise ValueError('Review needs neutral renders covering every fixed source slot')
    if variant != 'shell_only':
        feedback = state['feedback'].get(path)
        if not feedback or not set(feedback['receipts']).issubset(evidence):
            raise ValueError('Review requires all mandatory feedback for this exact candidate')
        if feedback.get('local'):
            checks = review.get('local_checks', {})
            if set(checks) != {'shape', 'placement', 'neighbors', 'source_alignment'} or any(
                    v not in ('supported', 'issue', 'uncertain') for v in checks.values()):
                raise ValueError('review.local_checks must contain exactly shape, placement, neighbors, source_alignment. Each value must be one literal string: supported, issue, or uncertain; no prose suffix and no nested status/verdict object. Put evidence-based explanations in review.concerns[].reason. Choose each judgment from the actual candidate evidence; this format correction does not supply or relax any quality judgment.')
            if any(v != 'supported' for v in checks.values()) and review.get('decision') == 'complete':
                raise ValueError('Local defects/uncertainty remain; repair or return partial')
        feedback['reviewed'] = True
    updates = review.get('concerns', [])
    if len({row['id'] for row in updates}) != len(updates):
        raise ValueError('Review concern IDs must be distinct')
    for update in updates:
        key = update['id']; status = update['status']
        if status not in ('open', 'resolved', 'uncertain') or not update.get('reason'):
            raise ValueError('Every concern update needs a status and evidence-based reason')
        existing = state['concerns'].get(key)
        if existing is None:
            if status == 'resolved':
                raise ValueError('Cannot introduce an already resolved concern')
            existing = dict(id=key, text=update.get('text', update['reason']), severity=update.get('severity', 'blocking'),
                            origin='review', history=[])
            state['concerns'][key] = existing
        if existing['severity'] not in ('blocking', 'limitation'):
            raise ValueError('Concern severity must be blocking or limitation')
        if existing['origin'] == 'user' and status == 'uncertain':
            raise ValueError('Original user quality constraints cannot be demoted to uncertain limitations')
        existing.update(status=status, resolved_on=identity if status == 'resolved' else None)
        existing['history'].append(dict(candidate_id=identity, status=status, reason=update['reason'], evidence=evidence))
    if state.get('last_review') != identity:
        state['no_progress'] = 0 if review.get('progress', False) else state['no_progress'] + 1
    state['last_review'] = identity
    state.setdefault('reviews', {})[path] = dict(review, candidate_id=identity)


def validate_finish(state, request, data, variant, coverage):
    candidate = request['candidate']; record = agent_tools.candidate(candidate, data)
    review = state.get('reviews', {}).get(candidate)
    if not review or review.get('decision') != 'complete':
        raise ValueError('Finish needs a complete review of the exact candidate')
    unresolved = [key for key, row in state['concerns'].items() if row['severity'] == 'blocking'
                  and (row['status'] != 'resolved' or row['resolved_on'] != record['candidate_id'])]
    if unresolved:
        raise ValueError('Blocking concerns are unresolved for this candidate: ' + ', '.join(unresolved))
    # Revalidate current receipt files as well as delivery records.
    for path in review['evidence_receipts']:
        received(state, path, record['candidate_id'])
    if variant != 'shell_only':
        item = state['feedback'].get(candidate)
        if not item or not item['reviewed']:
            raise ValueError('Mandatory feedback is absent or stale')
    return dict(record, candidate=candidate, status='completed_G', accepted=False,
                review_complete=True, review_slots=coverage, render_receipts=review['evidence_receipts'],
                limitations=request.get('limitations', []), source_fidelity='Model review complete; formal acceptance pending')


def local_request(request, previous, state, data, shell_ids):
    scope = request.get('edit_scope')
    if not isinstance(scope, dict):
        raise ValueError('ranked_object edits require edit_scope with targets, neighbors, source_boxes and measurements')
    targets, neighbors = scope.get('targets', []), scope.get('neighbors', [])
    additions = [row['id'] for row in request.get('objects', []) if row['id'] not in {o['id'] for o in previous['objects']}]
    known = {row['id'] for row in previous['objects']} | set(additions)
    ids = targets + neighbors
    if not targets or len(set(ids)) != len(ids) or set(ids) - known or set(ids) & set(shell_ids):
        raise ValueError('Use distinct existing/new furniture targets and immediate neighbors; shell changes require reopen_shell')
    if set(additions) - set(targets):
        raise ValueError('Every new root must be an explicit edit target')
    if not scope.get('reason') or (neighbors and not scope.get('neighbor_reason')):
        raise ValueError('Explain the local defect and why declared neighbors must change')
    boxes = scope.get('source_boxes', [])
    if not boxes:
        raise ValueError('Local edits require native-raster source_boxes')
    from aha3d.video_input.adaptive_tools import selected_slots, validate_roi
    selected_slots(data, list(dict.fromkeys(row['slot'] for row in boxes)))
    for row in boxes:
        if row.get('bbox_xyxy') is None:
            raise ValueError('Local source boxes must be nonempty native-raster boxes')
        validate_roi(row['bbox_xyxy'], data.size)
    measured = scope.get('measurements', [])
    if not measured:
        raise ValueError('Request source measurements before local editing (read_context or ROI compare_depth)')
    for path in measured:
        value = received(state, path, operations=('read_context', 'compare_depth', 'propose_pose_fit'))
        if value['operation'] != 'read_context' and value['candidate_id'] != previous['candidate_id']:
            raise ValueError('Local measurement belongs to a stale candidate')
        if value['operation'] == 'compare_depth' and not value['request'].get('roi_xyxy'):
            raise ValueError('Global residual ranking is not a local source measurement; request an ROI')
        if value['operation'] == 'compare_depth':
            a = value['request']['roi_xyxy']
            if not any(row['slot'] in value['request']['slots'] and
                       min(a[2], row['bbox_xyxy'][2]) > max(a[0], row['bbox_xyxy'][0]) and
                       min(a[3], row['bbox_xyxy'][3]) > max(a[1], row['bbox_xyxy'][1]) for row in boxes):
                raise ValueError('Local depth measurement does not overlap the requested source region')
        if value['operation'] == 'read_context':
            if 'points' not in value['request'].get('fields', []):
                raise ValueError('Local source context must include measured points, not RGB alone')
            mapping = scope.get('source_to_root', {})
            source_id = value['request']['source_id']
            if (not isinstance(mapping, dict) or mapping.get(source_id) not in ids
                    or value['result'].get('id') != source_id):
                raise ValueError('Source measurement ID must explicitly map to a local target or neighbor')
            if len(set(mapping.values())) != len(mapping) or set(mapping.values()) - set(ids):
                raise ValueError('Use an unambiguous source_to_root map within the local edit group')
            measured_slots = {row['slot'] for row in value['result'].get('data_files', [])
                              if row.get('field') == 'points'}
            delivered_slots = {row['slot'] for row in value['result'].get('views', [])}
            if not measured_slots.intersection(delivered_slots, {row['slot'] for row in boxes}):
                raise ValueError('Source point measurement has no delivered view overlapping source_boxes')
        if value['operation'] == 'propose_pose_fit':
            mapping = value['request'].get('targets', {})
            if not set(mapping.values()).intersection(ids):
                raise ValueError('Pose measurement concerns an unrelated object')
            if not set(value['request'].get('slots', [])).intersection(row['slot'] for row in boxes):
                raise ValueError('Pose measurement views do not overlap source_boxes')
    request['allowed_modified_ids'] = ids
    return scope


def local_panels(data, before_receipt, after_receipt, scope, out):
    """Matched source / before / after crops retain native source boxes and slots."""
    from PIL import Image, ImageDraw, ImageOps
    def paths(value):
        return {row['slot']: row['path'] for row in value['result']['images']}
    before, after = paths(before_receipt), paths(after_receipt)
    out = Path(out); out.mkdir(parents=True, exist_ok=True); images = []
    for i, row in enumerate(scope['source_boxes']):
        slot = row['slot']; box = row['bbox_xyxy']
        panels = []
        for path in (data.frames[slot]['path'], before[slot], after[slot]):
            with Image.open(path) as picture:
                scale = np.asarray(picture.size * 2) / np.asarray(data.size * 2)
                crop = picture.crop(tuple(np.round(np.asarray(box) * scale).astype(int)))
                panels.append(ImageOps.contain(crop, (360, 300)))
        sheet = Image.new('RGB', (1080, 330), 'white')
        ImageDraw.Draw(sheet).text((5, 5), f'Slot {slot}, source box {box}: source | before clay | after clay', fill='black')
        for j, panel in enumerate(panels): sheet.paste(panel, (j * 360, 30))
        path = out / f'local_{i:03d}.png'; sheet.save(path); images.append(str(path))
    return dict(images=images, scope=scope,
                interpretation='Inspect complete views too: crop fit does not establish neighbor consistency or object completeness.')

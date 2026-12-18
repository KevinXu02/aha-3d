"""One-call diagnostic packets, usable by the controller or native agent scripts.

Independent producers persist partial results. Missing depth/X-ray is a diagnostic,
never an edit gate. RGB metrics use plain renders, never the overlays.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context
from math import floor, ceil
from pathlib import Path
import threading
import numpy as np
from aha3d.oss_config import geometry_feedback
from aha3d.io import read, write, file_record
from aha3d.engine.budget import BudgetStop
from . import agent_tools, image_errors, refinement_views, refinement_feedback, diagnostic_schedule, diagnostic_choice
from .bounds_projection import project_box
from .fixed_inputs import diagnostic_inputs, diagnostic_scale, scale_box
from aha3d.video_input.geometry_support import panels


def pixel_box(box):
    left, top, right, bottom = (round(value, 10) for value in box)
    box = [floor(left), floor(top), ceil(right), ceil(bottom)]
    return box if box[2]>box[0] and box[3]>box[1] else None


def _frozen_rois(unit, baseline):
    if unit['id'] in baseline:return baseline[unit['id']]
    if not any(i in baseline for i in unit['object_ids']):return None
    by_slot={}
    for member in unit['object_ids']:
        for roi in baseline.get(member,[]):
            box=roi['bbox_xyxy'];old=by_slot.get(roi['slot'],box)
            by_slot[roi['slot']]=[min(old[0],box[0]),min(old[1],box[1]),max(old[2],box[2]),max(old[3],box[3])]
    return [dict(slot=s,bbox_xyxy=b) for s,b in sorted(by_slot.items())]


def _static(review, config, data, candidate, before, units, out, root, *, slots, baseline,
            options, modes, concern, object_boxes, view_mode, inventory):
    from . import diagnostic_batch
    from .adaptive_tools import selected_slots
    from .quick_review import SIGN
    view_count = geometry_feedback(config)['diagnostic_views_per_object']
    source_slots = {}
    for key, entry in inventory.items():
        if entry.get('status') != 'excluded':
            for member in entry.get('model_root_ids', [key]):
                source_slots.setdefault(member, []).extend(entry.get('source_slots', []))
    rows, signed, plans = [], [], []
    for n, unit in enumerate(units):
        identity, members = unit['id'], unit['object_ids']
        settings = options.get(identity, {})
        requested = settings.get('modalities', modes)
        chosen = settings.get('slots', slots)
        explicit = chosen is not None
        cohort = _frozen_rois(unit, baseline)
        frozen = {v['slot']: v['bbox_xyxy'] for v in cohort or []}
        zone = np.array(unit['bbox'], float) if 'bbox' in unit else None
        bounds = zone if zone is not None else review._bounds(members)
        automatic = not explicit and cohort is None
        tiny = automatic and bounds is not None and np.linalg.norm(np.subtract(bounds[1], bounds[0])) < .25
        count = min(view_count, 2) if tiny else view_count
        if explicit:
            selected_slots(data, chosen)
        elif cohort is not None:
            chosen = list(frozen)
        elif bounds is not None:
            s = review.s
            recorded = dict.fromkeys(i for member in members for i in source_slots.get(member, ())
                                     if type(i) is int and 0 <= i < len(data.frames))
            visible = [i for i in recorded if project_box(bounds, s.inverse[i], s.k[i], s.size)]
            ranked = [r['slot'] for r in s.best_views(bounds, k=2*count, pad=.15)]
            chosen = list(dict.fromkeys(visible + ranked))
        else:
            chosen = []
        if tiny:
            chosen = chosen[:count]
        boxes, proposals = {}, []
        for i in chosen:
            box = review._box(i, bounds)
            for member in members:
                source = (object_boxes or {}).get(str(i), {}).get(member)
                if source:
                    a, b, c, d = pixel_box(source)
                    box = [min(a,box[0]), min(b,box[1]), max(c,box[2]), max(d,box[3])]
            boxes[i] = frozen.get(i, review.full if view_mode == 'full' else box)
            if len(members) == 1:
                proposals.append(dict(slot=i, bbox_xyxy=box, proposal_reason='Projected bounds only'))
        row = dict(id=identity, object_ids=members, member_count=len(members), level=unit['level'],
            candidate=candidate, before=before, requested_modalities=requested, images=[],
            details=str(out/f'unit_{n}.json'), evidence_catalog=[], view_proposals=proposals,
            producers=dict(xray=dict(status='not_requested'), signed_depth=[]),
            diagnostic_scope='individual root' if len(members)==1 else 'context only')
        rows.append(row)
        visual = 'xray' in requested
        if automatic and not visual:
            boxes = dict(list(boxes.items())[:count])
        plans.append((row, boxes, zone, automatic, chosen, explicit, cohort, count))
    for row, boxes, zone, automatic, chosen, explicit, cohort, count in plans:
        requested, members = row['requested_modalities'], row['object_ids']
        visual = 'xray' in requested
        if visual or 'signed_depth' in requested:
            try:
                result = review._query(boxes, members, zone=zone,
                    k=count if automatic and visual else None, visual=visual)
                row['review'] = result['details']
                info = read(result['details'])
                boxes = {int(i): box for i, box in info['boxes'].items()}
                if visual:
                    available = [im['slot'] for im in info['images'] if im.get('visible')]
                    row['producers']['xray'] = dict(status='available' if available else 'unavailable',
                        available_slots=available, notes=result['notes'])
                    for im in info['images']:
                        kind, slot = im['role'], im.get('slot')
                        row['evidence_catalog'].append(dict(id=f'{kind}:{slot}', kind=kind, slot=slot,
                            view_mode=view_mode, path=im['path']))
                    row['images'].extend(im['path'] for im in result['images'])
                if 'signed_depth' in requested:
                    measurements = [r for r in info['rows'] if r['rays'] and (not members or r['root'] in members)]
                    for measurement in measurements:
                        if measurement['rays'] < 25:
                            measurement['low_ray_support'] = True
                    row['rows'] = measurements
                    signed.extend(measurements)
                    row['producers']['signed_depth'] = [dict(status='available' if measurements else 'unavailable',
                        details=result['details'])]
            except BudgetStop:
                raise
            except Exception as error:
                failure = dict(status='unavailable', reason=str(error))
                if visual:
                    row['producers']['xray'] = failure
                if 'signed_depth' in requested:
                    row['producers']['signed_depth'] = [failure]
        row.update(slots=list(boxes), source_metric_rois=[dict(slot=i,bbox_xyxy=b) for i,b in boxes.items()],
                   view_selection=dict(mode='explicit' if explicit else 'frozen_baseline' if cohort is not None else 'automatic',
                                       actual_count=len(boxes), desired_count=count if automatic else len(chosen)))

    rgb_slots = list(dict.fromkeys(i for r in rows if 'rgb' in r['requested_modalities'] for i in r['slots']))
    batch = None
    if rgb_slots:
        preview = diagnostic_inputs(data, config.get('_diagnostic_frames') or out/'frames')
        config = diagnostic_batch.prepare(dict(config, _diagnostic_cache={}), preview, candidate, before,
            rgb_slots, out/'shared', root, panels=False, producer_slots={'rgb':rgb_slots})
        batch = str(out/'shared/batch.json')
    for n, row in enumerate(rows):
        if 'rgb' in row['requested_modalities'] and row['slots']:
            rgb = row['producers']['rgb'] = {}
            for label, path in [('after', candidate), ('before', before)]:
                if path:
                    record = agent_tools._legacy(agent_tools.candidate(path, data))
                    rgb[label] = image_errors.reference(image_errors.render, config, data, record, row['slots'],
                        out/f'{n}_{label}', row['source_metric_rois'])
            if before and all(r['status']=='available' for r in rgb.values()):
                rgb['difference'] = image_errors.difference(rgb['before'], rgb['after'])
            refinement_feedback.matched(row, out/f'rgb_{n}')
        row['metrics'] = refinement_feedback.summary(dict(slots=row['slots'], image_errors=row['producers'].get('rgb', {})))
        row['metrics']['unavailable'] = [r.get('reason') or r.get('notes') or 'No measured hits'
            for r in [row['producers']['xray'], *row['producers']['signed_depth'],
                      *row['producers'].get('rgb', {}).values()] if r.get('status') == 'unavailable']
        if row['metrics']['unavailable']:
            row['metrics']['status'] = 'partial' if row['images'] or row.get('rows') else 'unavailable'
        row['metrics']['rows'] = row.get('rows', [])
        write(row['details'], row)
    result = dict(candidate=candidate, before=before, concern=concern, objects=rows, batch=batch,
                  rows=signed, sign=SIGN, images=list(dict.fromkeys(p for row in rows for p in row['images'])))
    write(out/'result.json', result)
    return result


def produce(config, data, candidate, targets, out, root, *, before=None, slots=None,
            concern='geometry', context_scale=1.5, view_mode='zoom', baseline=None, units=None, object_boxes=None,
            modalities=None, per_object=None, inventory=None):
    from .adaptive_tools import room_review
    out = Path(out)
    modes = modalities or (['rgb'] if concern in ('appearance','omission','missing') else list(diagnostic_choice.DEFAULT))
    record = agent_tools.candidate(candidate, data)
    prior = agent_tools.candidate(before, data) if before else None
    review = room_review(config, data, record, out.parent/'review', prior)
    if review and all(side.meta['static'] for side in review.sides):
        out.mkdir(parents=True, exist_ok=False)
        review.out = out.resolve()
        if units is None:
            units = [dict(id=i, object_ids=[i], level='object') for i in targets]
        return _static(review, config, data, candidate, before, units, out, root, slots=slots,
            baseline=baseline or {}, options=per_object or {}, modes=modes, concern=concern,
            object_boxes=object_boxes, view_mode=view_mode, inventory=inventory or {})
    context = nullcontext()
    if config.get('workbench_device', 'cpu') == 'gpu' and config.get('_diagnostic_worker') is None:
        from . import diagnostic_worker
        config = dict(config)
        context = diagnostic_worker.start(config, Path(out).with_name(Path(out).name + '_gpu_worker'))
    with context:
        return _produce(config, data, candidate, targets, out, root, before=before, slots=slots,
            concern=concern, context_scale=context_scale, view_mode=view_mode, baseline=baseline, units=units,
            object_boxes=object_boxes, modalities=modes if review else modalities, per_object=per_object)


def _produce(config, data, candidate, targets, out, root, *, before, slots, concern, context_scale,
             view_mode, baseline, units, object_boxes, modalities, per_object):
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    # Diagnostic photos and ROIs below use the bounded preview raster; incoming
    # change-report projections are in source pixels.
    scale = diagnostic_scale(data.size)[1]
    data = diagnostic_inputs(data, config.get('_diagnostic_frames') or out/'frames')
    to_source = tuple(1 / factor for factor in scale)
    # Scope shared arrays and full-frame scalars to this immutable diagnostic call.
    config = dict(config, _diagnostic_cache={})
    from .adaptive_tools import selected_slots
    limits = geometry_feedback(config)
    candidates = limits['view_candidates_per_object']
    view_count = limits['diagnostic_views_per_object']
    options = per_object or {}
    diagnostic_choice.selection(dict(object_ids=targets, per_object=options, **({'modalities':modalities} if modalities is not None else {})))
    if slots is not None:
        selected_slots(data, slots)
    for settings in options.values():
        if 'slots' in settings: selected_slots(data, settings['slots'])
    default_modes = modalities or (['signed_depth','rgb'] if concern == 'appearance' else list(diagnostic_choice.MODALITIES))
    record = agent_tools.candidate(candidate, data)
    known = {o['id'] for o in record['objects']}
    rows, images = [], []
    baseline = baseline or {}
    units = units if units is not None else [dict(id=i,object_ids=[i],level='object') for i in targets]
    singletons = list(dict.fromkeys(unit['object_ids'][0] for unit in units
        if len(unit['object_ids']) == 1 and unit['object_ids'][0] in known and _frozen_rois(unit, baseline) is None and options.get(unit['id'],{}).get('slots',slots) is None))
    shared_ranking = None
    if singletons:
        try:
            agent_tools.run('suggest_views', config, data,
                dict(candidate=candidate, object_ids=singletons, slots=list(range(len(data.frames))), count=candidates),
                out/'shared_ranking', root)
            shared_ranking = str(out/'shared_ranking/receipt.json')
        except BudgetStop: raise
        except Exception: pass
    # Resolve views first, so all units reuse one full-scene RGB/depth batch.
    # Dense units rank one union selector rather than each member separately.
    for index, unit in enumerate(units):
        identity, members = unit['id'], unit['object_ids']
        work = out/str(index); work.mkdir()
        row = dict(id=identity, object_ids=members, level=unit['level'], member_count=len(members),
            candidate=candidate, before=before, producers={}, images=[],
            diagnostic_scope='group context; individual members unverified' if len(members)>1 else 'individual root')
        rows.append(row)
        frozen = _frozen_rois(unit, baseline)
        settings = options.get(identity, {})
        row['requested_modalities'] = settings.get('modalities', default_modes)
        chosen = settings.get('slots',slots)
        explicit = chosen is not None
        if frozen is not None and explicit:
            frozen = [roi for roi in frozen if roi['slot'] in chosen]
        frozen_present = bool(frozen) if explicit else frozen is not None
        if (frozen_present or explicit) and len(members)==1:
            # Metric ROIs may be full-frame/group crops: only per-root child
            # projections can prompt source segmentation without a new ranking pass.
            row['view_proposals']=[dict(slot=slot,bbox_xyxy=box,
                proposal_reason='Model projection; source identity remains unverified') for slot in (chosen if explicit else [r['slot'] for r in frozen])
                if (raw_box:=(object_boxes or {}).get(str(slot),{}).get(members[0]))
                and (box:=pixel_box(raw_box))]
        if chosen is None and not frozen_present:
            try:
                if len(members) == 1:
                    proposal = refinement_views.propose(config, data, dict(candidate=candidate, object_ids=members),
                        work/'views', root, shared_ranking=shared_ranking)
                    ranked = proposal.get('view_candidates', [])
                    chosen = list(dict.fromkeys(r['slot'] for r in ranked if r.get('visible_samples',0)>0))[:view_count]
                else:
                    value = agent_tools.run('suggest_views', config, data,
                        dict(candidate=candidate, object_ids=members, targets=[dict(id=identity,root_ids=members)],
                             slots=list(range(len(data.frames))), count=view_count), work/'views', root)
                    ranked = value['result'].get('rankings',{}).get(identity,[])
                    chosen = value['result'].get('selections',{}).get(identity,[])
                # SAM prompts use the original photograph, including when ranking used a smaller raster.
                row['view_proposals'] = [dict(view, **{key: pixel_box(scale_box(view[key], to_source))
                    for key in ('bbox_xyxy', 'preview_bbox_xyxy') if view.get(key)}) for view in ranked[:candidates]]
            except Exception as error:
                if isinstance(error,BudgetStop):raise
                row['producers']['views'] = dict(status='unavailable', reason=str(error))
        chosen = [r['slot'] for r in frozen] if frozen_present and not explicit else list(chosen or [])
        row.update(slots=chosen, frozen_rois=frozen,frozen_present=frozen_present,
            view_selection=dict(mode='explicit' if explicit else 'frozen_baseline' if frozen_present else 'automatic',
                actual_count=len(chosen),desired_count=view_count if not explicit and not frozen_present else len(chosen),
                limitation=f'Fewer than {view_count} sampled-visible source views available; no substitute views added'
                    if not explicit and not frozen_present and len(chosen)<view_count else None))
    from . import diagnostic_batch
    union_slots = list(dict.fromkeys(slot for row in rows for slot in row['slots']))
    xray_rows = [r for r in rows if 'xray' in r['requested_modalities'] and set(r['object_ids']) <= known and r['slots']]
    xray_targets = [dict(id=r['id'],root_id=r['object_ids'][0]) if len(r['object_ids'])==1 else
                    dict(id=r['id'],root_ids=sorted(r['object_ids'])) for r in xray_rows]
    producer_slots = {kind:list(dict.fromkeys(slot for r in rows if modality in r['requested_modalities'] for slot in r['slots']))
                      for kind,modality in [('rgb','rgb'),('depth','signed_depth')]}
    producer_slots['panel'] = list(dict.fromkeys(slot for r in xray_rows for slot in r['slots']))
    shared_config = diagnostic_batch.prepare(config, data, candidate, before, union_slots,
        out/'shared', root, panels=bool(xray_rows), xray_targets=xray_targets,
        per_target_slots={r['id']:r['slots'] for r in xray_rows},producer_slots=producer_slots) if union_slots else config

    def _can_parallel_tail():
        if len(rows) <= 1 or not union_slots:
            return False
        batch = shared_config.get('_diagnostic_batch')
        if not batch or batch.get('unavailable_candidates'):
            return False
        records = batch.get('records', [])
        expected_records = 2 if before else 1
        if len(records) != expected_records:
            return False
        need_depth = any('signed_depth' in r['requested_modalities'] and r['slots'] for r in rows)
        need_rgb = any('rgb' in r['requested_modalities'] and r['slots'] for r in rows)
        for rec in records:
            failures = rec.get('failures', {})
            if need_depth and ('depth' not in rec or 'depth' in failures):
                return False
            if need_rgb and ('rgb' not in rec or 'rgb' in failures):
                return False
        return True

    def _finish_row(row, work, members, chosen, frozen, frozen_present, modes, raw_packet, xray_error, stop_event, tail_config, strict_batch):
        if stop_event is not None and stop_event.is_set():
            return
        identity = row['id']
        packet = None
        if set(members) <= known and 'xray' in modes:
            if xray_error is not None:
                row['producers']['xray'] = dict(status='unavailable', reason=str(xray_error))
            else:
                try:
                    packet = refinement_feedback.prepare(dict(raw_packet, signed_depth=[], image_errors={}), data,
                        dict(candidate=candidate, object_ids=members, view_mode=view_mode,
                            seen_sources=config.get('_worker_seen_sources', ()) if view_mode == 'zoom' else (),
                            **(dict(diagnostic_group_id=identity) if len(members)>1 else {})), work/'display')
                    if view_mode=='zoom' and context_scale!=1.5:
                        from .evidence_display import zoom
                        replacements=[]
                        for recipe in packet.get('zoom_recipes',[]):
                            replacements+=zoom(recipe,context_scale,work/('zoom_'+str(recipe['slot'])))
                        replaced = {v['id'] for v in replacements}
                        packet['evidence_catalog'] = replacements + [v for v in packet['evidence_catalog'] if v['id'] not in replaced]
                        packet['images']=[r['path'] for r in replacements if r['kind']=='comparison']
                    available_slots = {v['slot'] for v in packet['evidence_catalog'] if v['kind']=='comparison'}
                    status = ('unavailable' if not available_slots or packet.get('status') in ('unavailable','metadata_only') else 'partial'
                        if set(chosen)-available_slots or packet.get('status')=='partial' else 'available')
                    if status == 'unavailable': available_slots = set()
                    row['producers']['xray'] = dict(status=status, catalog=packet['evidence_catalog'],
                        available_slots=sorted(available_slots), unavailable_slots=sorted(set(chosen)-available_slots),
                        reason=packet.get('unavailable') or ('No usable object X-ray cards' if not available_slots else None))
                    # Default visual evidence is actually attached, not hidden behind a path.
                    if status != 'unavailable':
                        row['images'] += packet.get('images', [])[:1]
                    row['evidence_catalog'] = packet['evidence_catalog']
                    row['zoom_recipes']=packet.get('zoom_recipes',[])
                except Exception as error:
                    if isinstance(error,BudgetStop):
                        if stop_event is not None: stop_event.set()
                        raise
                    row['producers']['xray'] = dict(status='unavailable', reason=str(error))
        else:
            row['producers']['xray'] = dict(status='not_applicable', reason='Missing root') if 'xray' in modes else dict(status='not_requested')
        boxes = {r['slot']:r['bbox_xyxy'] for r in (packet or {}).get('pages', [])
                 if r.get('bbox_xyxy') and r.get('role') != 'full_context'}
        # Session baselines remain in source pixels across edits and resumes.
        frozen_by_slot = {r['slot']:r['bbox_xyxy'] for r in frozen or []}
        source_rois, rois = [], []
        regions = {}
        proposals = {v['slot']:v['bbox_xyxy'] for v in row.get('view_proposals',[]) if v.get('bbox_xyxy')}
        for slot in chosen:
            if slot in frozen_by_slot:
                source_box = frozen_by_slot[slot]
                box = pixel_box(scale_box(source_box, scale))
                regions[slot] = 'frozen_full_frame_context' if box == [0, 0, *data.size] else 'frozen'
            elif slot not in boxes and slot in proposals and (modalities is not None or per_object):
                source_box = proposals[slot]
                box = pixel_box(scale_box(source_box, scale))
                regions[slot] = 'projected_object'
            else:
                regions[slot] = 'xray_card' if slot in boxes else 'full_frame_context'
                box = boxes.get(slot, [0, 0, *data.size])
                source_box = scale_box(box, to_source)
            rois.append(dict(slot=slot,bbox_xyxy=box))
            source_rois.append(dict(slot=slot,bbox_xyxy=source_box))
        row.update(slots=chosen, metric_rois=rois, source_metric_rois=source_rois, metric_roi_scopes=regions,
                   roi_kind='frozen_baseline' if len(frozen_by_slot)==len(chosen) else
                            'mixed_frozen_and_selected' if frozen_present else 'object_or_group_or_full_frame')
        def _has_batch_entry(path, slot_list, kind):
            rec = agent_tools._legacy(agent_tools.candidate(path, data))
            entry = diagnostic_batch._entry(tail_config, data, rec, slot_list)
            return entry is not None and kind in entry
        depths=[]
        for roi in rois if 'signed_depth' in modes else []:
            if stop_event is not None and stop_event.is_set():
                return
            try:
                if strict_batch:
                    sides = [candidate] + ([before] if before else [])
                    if not all(_has_batch_entry(p, [roi['slot']], 'depth') for p in sides):
                        raise ValueError('Shared depth batch entry missing for parallel tail')
                args=dict(candidate=candidate, slots=[roi['slot']], roi_xyxy=roi['bbox_xyxy'], ranked=False)
                if before: args['before']=before
                receipt=agent_tools.run('compare_depth', tail_config, data, args, work/('depth_%s'%roi['slot']), root)
                depths.append(dict(status='unavailable' if receipt['result'].get('status')=='unavailable' else 'available',
                                   receipt=str(work/('depth_%s'%roi['slot'])/'receipt.json'), result=receipt['result']))
                for item in receipt['result'].get('roi_images',[]):
                    path=item['path'] if isinstance(item,dict) else item
                    row.setdefault('evidence_catalog',[]).append(dict(id='depth:'+str(roi['slot']),kind='depth',view_mode='zoom',slot=roi['slot'],path=path))
            except Exception as error:
                if isinstance(error,BudgetStop):
                    if stop_event is not None: stop_event.set()
                    raise
                depths.append(dict(status='unavailable', slot=roi['slot'], reason=str(error)))
        row['producers']['signed_depth']=depths
        rgb = {}
        rgb_sides = [('after',candidate), *([('before',before)] if before else [])] if 'rgb' in modes else []
        for label, path in rgb_sides:
            if stop_event is not None and stop_event.is_set():
                return
            try:
                if strict_batch and not _has_batch_entry(path, chosen, 'rgb'):
                    raise ValueError('Shared RGB batch entry missing for parallel tail')
                rgb[label]=image_errors.render(tail_config,data,agent_tools._legacy(agent_tools.candidate(path,data)),chosen,work/('rgb_'+label),rois)
            except BudgetStop:
                if stop_event is not None: stop_event.set()
                raise
            except Exception as error: rgb[label]=dict(status='unavailable',reason=str(error))
        if before and rgb_sides and all(rgb[k].get('status') != 'unavailable' for k in ('before','after')):
            try: rgb['delta']=image_errors.difference(rgb['before'],rgb['after'])
            except Exception as error: rgb['delta']=dict(status='unavailable',reason=str(error))
        row['producers']['rgb']=rgb if rgb_sides else dict(after=dict(status='not_requested'))
        row['metrics']=refinement_feedback.summary(dict(signed_depth=[r['result'] for r in depths if 'result' in r],image_errors=rgb))
        if not row['images'] and rgb_sides:
            # Reuse plain RGB producer images for every requested slot. These are
            # labeled source/render context, never X-ray or unseen visual evidence.
            rendered = {v['slot']:v for v in rgb.get('after',{}).get('frames',[]) if v.get('render')}
            catalog = row.setdefault('evidence_catalog',[])
            missing = []
            for slot in chosen:
                if slot not in rendered:
                    missing.append(dict(slot=slot,reason='Plain render unavailable: '+str(rgb.get('after',{}).get('reason','no frame output'))))
                    continue
                for kind,path in [('source',data.frames[slot]['path']),('render',rendered[slot]['render'])]:
                    item=dict(id=kind+':full:'+str(slot),kind=kind,view_mode='full',slot=slot,path=path)
                    if not any(v.get('id')==item['id'] for v in catalog):catalog.append(item)
            fallback=[v for v in catalog if v['kind'] in ('source','render') and v['view_mode']=='full']
            row['images']=[v['path'] for v in fallback[:2]]
            row['producers']['render']=dict(status='partial' if missing and fallback else 'available' if fallback else 'unavailable',
                unavailable_slots=missing, available_slots=sorted(rendered))
        if modalities is not None or per_object or config.get('_coverage_post_edit'):
            if 'signed_depth' in modes:
                row['images'] += [v['path'] for v in row.get('evidence_catalog',[]) if v['kind']=='depth']
            if 'rgb' in modes:
                catalog = row.setdefault('evidence_catalog', [])
                for frame in rgb.get('after', {}).get('frames', []):
                    if not frame.get('render'): continue
                    slot = frame['slot']
                    source = data.frames[slot]['path']
                    row['images'].extend([source, frame['render']])
                    for kind,path in [('source',source),('render',frame['render'])]:
                        identity = kind + ':full:' + str(slot)
                        if not any(v.get('id') == identity and v['path'] == path for v in catalog):
                            catalog.append(dict(id=identity,kind=kind,view_mode='full',slot=slot,path=path))
            if 'xray' in modes:
                row['images'] += [v['path'] for v in row.get('evidence_catalog',[]) if v['kind']=='comparison' and v['view_mode']==view_mode]
            row['images'] = list(dict.fromkeys(row['images']))
        write(work/'result.json',row)
        row['details']=str(work/'result.json')

    parallel_tail = _can_parallel_tail()
    stop_event = threading.Event() if parallel_tail else None
    tail_config = dict(shared_config, _diagnostic_worker=None) if parallel_tail else shared_config
    futures = []
    caller_error = None
    pool_ctx = ThreadPoolExecutor(max_workers=min(len(rows), 4)) if parallel_tail else nullcontext()
    with pool_ctx as executor:
        try:
            for index, row in enumerate(rows):
                if stop_event is not None and stop_event.is_set():
                    break
                identity, members, chosen, frozen = row['id'], row['object_ids'], row['slots'], row.pop('frozen_rois')
                frozen_present = row.pop('frozen_present')
                work = out/str(index)
                modes = row['requested_modalities']
                if not chosen:
                    row['producers'].update(xray=dict(status='unavailable', reason='No selected visible source views'),
                        signed_depth=[],rgb=dict(after=dict(status='unavailable',reason='No selected visible source views')))
                    if 'xray' not in modes: row['producers']['xray'] = dict(status='not_requested')
                    if 'rgb' not in modes: row['producers']['rgb'] = dict(after=dict(status='not_requested'))
                    row.update(metrics={},metric_rois=[])
                    write(work/'result.json',row);row['details']=str(work/'result.json')
                    continue
                # Keep panels.objects() (and any GPU worker RPCs) on the caller thread so worker
                # borrowing and retirement stay single-threaded, then overlap CPU post-processing.
                raw_packet = None
                xray_error = None
                if set(members) <= known and 'xray' in modes:
                    try:
                        union = dict(targets=[dict(id=identity,root_ids=members)]) if len(members)>1 else {}
                        if 'rgb' not in modes: union['include_rgb_errors'] = False
                        raw_packet = panels.objects(shared_config, data, candidate, members, chosen, work/'cards', root,
                                                    before=before, contexts=['neighbor'],**union)
                    except BudgetStop:
                        if stop_event is not None: stop_event.set()
                        raise
                    except Exception as error:
                        xray_error = error
                if executor is not None:
                    futures.append(executor.submit(copy_context().run, _finish_row, row, work, members, chosen,
                                                   frozen, frozen_present, modes, raw_packet, xray_error,
                                                   stop_event, tail_config, True))
                else:
                    _finish_row(row, work, members, chosen, frozen, frozen_present, modes, raw_packet, xray_error,
                                None, tail_config, False)
        except Exception as error:
            caller_error = error
            if isinstance(error, BudgetStop) and stop_event is not None:
                stop_event.set()
        errors = [caller_error] if caller_error is not None else []
        for future in futures:
            try:
                future.result()
            except Exception as error:
                errors.append(error)
        if errors:
            budget_error = next((e for e in errors if isinstance(e, BudgetStop)), None)
            raise (budget_error if budget_error is not None else errors[0])
    images = [path for row in rows for path in row['images']]
    if modalities is not None or per_object:
        images = list(dict.fromkeys(images))
    else:
        images = images[:geometry_feedback(config)['auto_image_limit']]
    result=dict(candidate=candidate,before=before,concern=concern,objects=rows,images=images,
                batch=str(out/'shared/batch.json') if union_slots else None,
                interpretation='Workbench RGB and predicted depth diagnostics; not official-light scores or acceptance')
    write(out/'result.json',result)
    return result


def compact(result):
    return dict(candidate=result['candidate'], before=result.get('before'),
        **{k:result[k] for k in ('changes','selected_evidence','rows','sign') if k in result},
        objects=[dict(id=r['id'],requested_modalities=r.get('requested_modalities'),view_selection=r.get('view_selection'),level=r.get('level','object'),member_count=r.get('member_count',1),
                      diagnostic_scope=r.get('diagnostic_scope','individual root'),metrics=r.get('metrics'),details=r['details'],
                      xray=r['producers'].get('xray',{}).get('status'),
                      signed_depth=[d['status'] for d in r['producers'].get('signed_depth',[])],
                      view_proposals=[{k:v for k,v in p.items() if k in ('slot','score','rank')} for p in r.get('view_proposals',[])])
                 for r in result['objects']],
        images=result.get('images',[]), instruction='Inspect the attached key evidence; query saved details or choose other views as useful. Missing modalities do not block repair.')


def merge_rois(existing, additional):
    """Keep the first frozen source rectangle for each object and camera, adding newly selected slots."""
    merged = {identity:list(rows) for identity,rows in existing.items()}
    for identity, rows in additional.items():
        if not rows: continue
        known = {r['slot'] for r in merged.get(identity, [])}
        merged.setdefault(identity, []).extend(r for r in rows if r['slot'] not in known)
    return merged


CANDIDATE_VISUALS = {'depth_map', 'comparison', 'change_xray', 'render', 'depth', 'xray'}


def preview_images(result, request, image_limit):
    """Index one representative per unit, preferring changed and comparison cards."""
    changes = {r['id']: r for r in result.get('changes', [])}
    previews = []
    for row in result['objects']:
        change = changes.get(row['id'], {})
        catalog = row.get('evidence_catalog', [])
        mode = request.get('view_mode', 'zoom')
        view = next((v for v in catalog if v['kind'] == 'comparison' and v['view_mode'] == mode
                     and v['slot'] in row['producers']['xray'].get('available_slots', [])), None)
        custom_zoom = mode == 'zoom' and request.get('context_scale', 1.5) != 1.5
        if change.get('card') and not custom_zoom and (change.get('paired_xray') or mode == 'zoom'):
            view = dict(path=change['card'], slot=change['view']['slot'],
                        kind='change_xray' if change.get('paired_xray') else 'comparison')
        if not view:
            view = next((v for v in catalog if v['kind'] in ('render', 'depth', 'xray')
                         and v['path'] in row.get('images', [])), None)
        previews.append((row, view))

    ranked = sorted((v for _, v in previews if v),
                    key=lambda v: (v['kind'] != 'change_xray', v['kind'] != 'comparison'))
    images = list(dict.fromkeys(v['path'] for v in ranked))[:image_limit]
    indices = {path: n for n, path in enumerate(images, 1)}
    selected = []
    for row, view in previews:
        item = dict(id=row['id'], slots=row.get('slots', []), modalities=row.get('requested_modalities', []),
                    xray=row['producers'].get('xray', {}).get('status'))
        if view and view['path'] in indices:
            item.update(image=indices[view['path']], image_kind=view['kind'], slot=view['slot'])
        selected.append(item)
    result.update(images=images, selected_evidence=selected)


def run(config,data,state,request,out,root, *, changed=None):
    from . import change_feedback
    from . import refinement_session as session
    request = diagnostic_choice.selection(request)
    s=session.initialize(state); candidate=request['candidate']
    record=agent_tools.candidate(candidate,data)
    object_ids = request.get('object_ids')
    selective = bool(request.get('modalities') or request.get('per_object'))
    projections = {i:{} for i in object_ids or [r['id'] for r in record['objects']]} if selective else None
    plan,plan_path=diagnostic_schedule.plan(config,data,state,candidate,record,Path(out)/'schedule',
        **({'root_projections':projections} if selective else {}))
    if request.get('scope') == 'full':
        if object_ids or request.get('group_ids'):
            raise ValueError('Full scope selects all roots; omit object_ids and group_ids')
        object_ids = [r['id'] for r in record['objects']]
    granularity = 'object' if object_ids else request.get('granularity', 'overview')
    if request.get('scope') == 'full' and not changed and config.get('runtime', {}).get('blender'):
        units = [dict(id='room', level='context', object_ids=object_ids)]
    elif 'bbox' in request:
        units = [dict(id='zone', level='context', object_ids=[], bbox=request['bbox'])]
    else:
        units=diagnostic_schedule.select(plan,object_ids,request.get('group_ids'),granularity)
    if changed:
        # Changed members always receive individual diagnostics. Neighbors can still use groups.
        changed_ids = set(changed)
        direct = diagnostic_schedule.select(plan, sorted(changed_ids), granularity='object')
        units = direct + [u for u in units if set(u['object_ids']) - changed_ids]
    write(plan_path,plan)  # Includes explicitly requested missing-root context units.
    targets=list(dict.fromkeys(i for unit in units for i in unit['object_ids']))
    parent=request.get('before'); baseline=request.get('baseline_rois')
    parent_batch=s['evidence'].get(parent,{}).get('batch')
    report=s['revisions'].get(candidate,{}).get('change_report',{})
    change_report=report.get('report')
    boxes=read(change_report).get('projected_bboxes',{}).get('after',{}) if change_report else None
    if projections:
        boxes = dict(boxes or {})
        for identity, by_slot in projections.items():
            for slot, box in by_slot.items():
                boxes.setdefault(str(slot), {}).setdefault(identity, box)
    world_aabbs = report.get('world_aabbs', {})
    if world_aabbs and (baseline or request.get('slots')):
        boxes = {slot: dict(entries) for slot, entries in (boxes or {}).items()}
        margin = report.get('projection_margin_px', 2.0)
        wanted = {}
        for identity, rois in (baseline or {}).items():
            wanted.setdefault(identity, set()).update(roi['slot'] for roi in rois)
        if request.get('slots'):
            for identity in targets:
                wanted.setdefault(identity, set()).update(request['slots'])
        for identity, wanted_slots in wanted.items():
            aabb = world_aabbs.get(identity, {}).get('after')
            if not aabb:
                continue
            for slot in wanted_slots:
                slot_key = str(slot)
                if identity in boxes.get(slot_key, {}):
                    continue
                p = project_box((aabb[0], aabb[1]), np.linalg.inv(data.pose(slot)), data.K(slot), data.size, margin)
                if p:
                    boxes.setdefault(slot_key, {})[identity] = p.bbox_xyxy
    if config.get('_coverage_post_edit') and parent:
        delivery = state.get('coverage_source_delivery', {}).get('decisions', {})
        config = dict(config, _worker_seen_sources=delivery.get('images', []))
    result=produce(dict(config,_diagnostic_parent_batch=parent_batch),data,candidate,targets,Path(out)/'diagnostics',root,before=parent,
        inventory=state.get('source_inventory', {}).get('objects', {}),
        slots=request.get('slots'),concern=request.get('concern','geometry'),
        context_scale=request.get('context_scale',1.5),view_mode=request.get('view_mode','zoom'),baseline=baseline,units=units,object_boxes=boxes,
        **{k:request[k] for k in ('modalities','per_object') if k in request})
    if changed is not None:
        revision = s['revisions'].get(candidate,{})
        report = revision.get('change_report') if revision.get('parent') == parent else None
        changes = change_feedback.comparisons(result['objects'], changed, report)
        if 'rows' not in result:
            change_feedback.overlay_cards(changes, result['objects'], s.get('evidence_history', []), parent, Path(out))
        result['changes'] = changes
    if 'rows' not in result:
        preview_images(result, request, geometry_feedback(config)['auto_image_limit'])
    completed=state.setdefault('diagnostic_completed_units',{}).setdefault(record['candidate_id'],[])
    expanded=state.setdefault('diagnostic_expanded_units',{}).setdefault(record['candidate_id'],[])
    next_units=[]
    for row in result['objects']:
        if row.get('level') == 'context':
            continue
        generated=bool(row.get('images')) or any(d.get('status')=='available' for d in row['producers'].get('signed_depth',[]))
        all_modes = set(row.get('requested_modalities', diagnostic_choice.MODALITIES)) >= set(diagnostic_choice.DEFAULT)
        view_complete = row.get('view_selection', {}).get('mode') != 'explicit' or len(row.get('slots', [])) == len(data.frames)
        if generated and all_modes and view_complete and row['id'] not in completed:completed.append(row['id'])
        unit=plan['units'][row['id']]
        if unit['support_gap_count'] or unit.get('anomaly_count') or row.get('metrics',{}).get('regressed_slots'):
            for child in unit['children']:
                if child not in expanded:expanded.append(child)
                next_units.append(child)
    result['requested_checks'] = request.get('requested_checks', request.get('checks', []))
    result['requested_bundle'] = list(dict.fromkeys(m for row in result['objects'] for m in row.get('requested_modalities', [])))
    result['diagnostic_schedule']=dict(plan=plan_path,queue_count=len(plan['queue']),
        inspected_units=[u['id'] for u in units],expanded_units=next_units,
        granularity=granularity,
        interpretation='Group evidence does not accept individual members. Read plan/units for membership and queue; diagnose group_ids with granularity local/object to expand.')
    write(Path(out)/'diagnostics/result.json',result)
    from . import receipt_dependencies
    artifacts = receipt_dependencies.diagnostics(result, plan_path, Path(out), data)
    artifacts.update(plan.get('source_artifacts',{}))
    receipt=dict(operation='diagnose',candidate_id=agent_tools.candidate(candidate,data)['candidate_id'],request=request,
                 result=dict(compact(result),diagnostic_schedule=result['diagnostic_schedule'],requested_checks=result['requested_checks'],requested_bundle=result['requested_bundle']),artifacts=artifacts)
    write(Path(out)/'receipt.json',receipt)
    old=s['evidence'].get(candidate,{})
    # Group context belongs to the group. Never freeze it as a member's own ROI.
    rois = {r['id']: r.get('source_metric_rois', []) for r in result['objects']}
    s.setdefault('evidence_history',[]).append(dict(candidate=candidate,receipt=str(Path(out)/'receipt.json'),result=str(Path(out)/'diagnostics/result.json')))
    s['evidence'][candidate]=dict(status='computed_with_availability',result=str(Path(out)/'diagnostics/result.json'),
        batch=result.get('batch'),
        receipt=str(Path(out)/'receipt.json'),baseline_rois=merge_rois(old.get('baseline_rois',{}),rois),
        generated_images=result['images'],delivered_images=[],targets=list(dict.fromkeys(old.get('targets',[])+targets)))
    # Refreshing views of this immutable candidate must not erase other diagnostics.
    for key in ('placement','icp'):
        if key in old:s['evidence'][candidate][key]=old[key]
    if s['active_episode'] is not None:
        episode = s['episodes'][s['active_episode']]
        episode['baseline_rois'] = merge_rois(episode.get('baseline_rois',{}), s['evidence'][candidate]['baseline_rois'])
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('config','candidate','out'):parser.add_argument('--'+k,required=True)
    parser.add_argument('--targets',nargs='+',required=True);parser.add_argument('--before')
    args=parser.parse_args();config=read(args.config)
    from .fixed_inputs import load_inputs
    data=load_inputs(config['frames'],config['cameras'])
    result=produce(config,data,args.candidate,args.targets,args.out,config['project_root'],before=args.before)
    import json
    print(json.dumps(compact(result)))

if __name__=='__main__': main()


def query(value,request,out):
    """Adapt default packets to the same progressive evidence query API."""
    rows=value['result'].get('objects',[])
    wanted=request.get('object_ids',[r['id'] for r in rows])
    fields=request.get('fields',['summary'])
    output=dict(objects=[],images=[])
    if 'icp' in fields or 'transforms' in fields:
        summary=value['result'].get('icp',{})
        detail=read(summary['details']) if summary.get('details') else summary
        icp_rows=detail.get('objects',[])
        if request.get('object_ids'):icp_rows=[r for r in icp_rows if r['id'] in request['object_ids']]
        offset,limit=request.get('offset',0),request.get('limit',5)
        if type(offset) is not int or offset<0 or type(limit) is not int or limit<1:
            raise ValueError('ICP pages need offset>=0 and positive limit')
        selected=icp_rows[offset:offset+limit]
        output['icp']=dict(status=summary.get('status','not_requested'),objects=selected,
            details=summary.get('details'),object_count=len(icp_rows),offset=offset,
            next_offset=offset+limit if offset+limit<len(icp_rows) else None,automatic_application=False)
        if 'transforms' in fields:
            ids={r['id'] for r in selected}
            output['icp']['transforms']=[dict(target=f['target'],fit_receipt=f['fit_receipt'],
                proposals=[{k:p[k] for k in ('proposal_id','transform','constraint','selectable') if k in p}
                           for p in f['result'].get('proposals',[])]) for f in detail.get('fits',[]) if f['target'] in ids]
    image_rows=[]
    for compact_row in rows:
        r=read(compact_row['details'])
        if r['id'] not in wanted and not set(r.get('object_ids',[])).intersection(wanted):continue
        item=dict(id=r['id'],level=r.get('level','object'),member_count=r.get('member_count',1),
            diagnostic_scope=r.get('diagnostic_scope','individual root'))
        if 'requested_modalities' in r:
            item.update(requested_modalities=r['requested_modalities'], slots=r['slots'], metric_roi_scopes=r.get('metric_roi_scopes',{}))
        if 'members' in fields:item['object_ids']=r.get('object_ids',[r['id']])
        if 'summary' in fields:
            statuses={k:(v.get('status') if isinstance(v,dict) else [x.get('status') for x in v]) for k,v in r['producers'].items()}
            rgb = r['producers'].get('rgb', {})
            statuses['rgb'] = {k:v.get('status') for k,v in rgb.items() if k in ('before','after')}
            if 'signed_depth' not in r.get('requested_modalities', diagnostic_choice.MODALITIES):
                statuses['signed_depth'] = 'not_requested'
            item.update(metrics=r.get('metrics'),producers=statuses)
        if 'metrics' in fields:
            item['metrics']=r['metrics'] if 'rows' in r.get('metrics', {}) else refinement_feedback.summary(dict(
                signed_depth=[d['result'] for d in r['producers'].get('signed_depth',[]) if 'result' in d],
                image_errors=r['producers'].get('rgb',{})), limit=None)
        catalog=r.get('evidence_catalog',[])
        paired=next((c for c in value['result'].get('changes',[]) if c['id']==r['id'] and c.get('paired_xray')),None)
        if paired:
            slot=paired['view']['slot']
            catalog=[*catalog,dict(kind='change_xray',view_mode='zoom',slot=slot,path=paired['card'],
                                   id='change_xray:zoom:'+str(slot))]
        if 'context_scale' in request:
            from .evidence_display import zoom
            replacements=[x for recipe in r.get('zoom_recipes',[]) for x in zoom(recipe,request['context_scale'],Path(out)/r['id']/str(recipe['slot']))]
            keys={x['id'] for x in replacements}
            catalog=[x for x in catalog if x['id'] not in keys]+replacements
        if 'catalog' in fields:item['catalog']=catalog
        if 'images' in fields:
            fallback=r['producers'].get('xray',{}).get('status') in ('unavailable','not_applicable','not_requested')
            modes=r.get('requested_modalities') or []
            if fallback and modes and ('xray' not in modes or value.get('request',{}).get('modalities') or value.get('request',{}).get('per_object')):
                default_kinds = (['source','render'] if 'rgb' in modes else []) + (['depth'] if 'signed_depth' in modes else [])
                mode=request.get('view_mode')
            else:
                default_kinds=['source','render'] if fallback else ['comparison']
                mode=request.get('view_mode','full' if fallback else 'zoom')
            if 'rows' in r.get('metrics', {}):
                default_kinds, mode = ['xray', 'depth_map', 'render'], request.get('view_mode')
            kinds=request.get('kinds',default_kinds)
            images = [x for x in catalog if x['kind'] in kinds and (mode is None or x.get('view_mode') == mode)
                      and x.get('slot') in request.get('slots', r['slots'])]
            image_rows.extend(dict(object_id=r['id'],path=x['path'],kind=x['kind'],slot=x.get('slot')) for x in images)
            item['image_status']='available' if images else 'unavailable'
        output['objects'].append(item)
    if 'images' in fields:
        offset, limit=request.get('offset',0),request.get('limit',8)
        if type(offset) is not int or offset<0 or type(limit) is not int or limit<1:
            raise ValueError('Image pages need offset>=0 and positive limit')
        page=image_rows[offset:offset+limit]
        output.update(images=[r['path'] for r in page],view_evidence=page,
            image_count=len(image_rows),image_offset=offset,
            next_image_offset=offset+limit if offset+limit<len(image_rows) else None)
    return output


def review(state,data,request):
    from . import refinement_workflow as workflow
    ledger=state['object_audit'][request['candidate']]['objects']
    reviewed=[];updates={}
    for row in request.get('objects',[]):
        if row['id'] not in ledger:raise ValueError('Review an existing root')
        if not str(row.get('reason','')).strip():raise ValueError('Explain the evidence interpretation')
        checks=row.get('checks',{})
        if not isinstance(checks, dict) or set(checks)!= {'shape','placement','neighbors','source_alignment'} or set(checks.values())-{'supported','issue','uncertain'}:
            raise ValueError('Record shape, placement, neighbors and source_alignment judgments')
        paths=row.get('evidence_receipts',[]);visual=False
        if not paths:raise ValueError('Reference actual evidence used for this judgment')
        for path in paths:
            value=workflow.received(state,path,request['candidate'],data,('diagnose',))
            ids=value['request'].get('object_ids') or [r['id'] for r in value['result'].get('objects',[])]
            if row['id'] not in ids:raise ValueError('Evidence belongs to another object')
            delivered=state.get('delivered_receipts',{}).get(path,{}).get('images',[])
            actual=next((r for r in value['result']['objects'] if r['id']==row['id'] and r.get('member_count',1)==1),None)
            if actual is None:
                raise ValueError('Group evidence does not review an individual root; diagnose granularity:object for this ID')
            visual |= any(v['kind'] in CANDIDATE_VISUALS and v['path'] in delivered
                          for v in read(actual['details']).get('evidence_catalog', []))
            visual |= any(item['id']==row['id'] and item.get('card') in delivered
                          for item in value['result'].get('changes',[]))
            for query_path,delivery in state.get('delivered_receipts',{}).items():
                query_value=read(query_path)
                if query_value.get('result',{}).get('origin_evidence_receipt')==path:
                    visual |= any(v.get('object_id')==row['id'] and v['kind'] in CANDIDATE_VISUALS and v['path'] in delivery.get('images',[]) for v in query_value['result'].get('view_evidence',[]))
        verdict='issue' if 'issue' in checks.values() else 'uncertain' if 'uncertain' in checks.values() else 'supported'
        updates[row['id']]=dict(status=verdict,reason=row['reason'],checks=checks,evidence_receipts=paths,
            reviewed_on=request['candidate'],review_mode='visual' if visual else 'summary',formal_acceptance=False)
        if 'placement' in ledger[row['id']]:
            updates[row['id']]['placement'] = ledger[row['id']]['placement']
        reviewed.append(row['id'])
    ledger.update(updates)
    return dict(reviewed=reviewed,accepted=False,images=[])

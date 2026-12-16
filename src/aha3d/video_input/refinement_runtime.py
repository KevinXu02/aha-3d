"""Host integration for autonomous revisions and recoverable diagnostic hooks."""
from collections import Counter, defaultdict
from . import change_feedback, diagnostic_choice, edit_feedback
from .bounds_projection import project
from pathlib import Path
from aha3d.oss_config import geometry_feedback
from aha3d.io import read, write, file_record
from aha3d.engine.budget import BudgetStop
from . import refinement_session as session, refinement_diagnostics as diagnostics, agent_tools, repair_priorities



def restore_depth(state, data):
    if 'depth_routing' not in state and not state.get('coverage_assignment'):
        rebuilt = {'depth_routing': {}}
        for path in state['receipts']:
            if state['receipt_files'].get(path) != file_record(path):
                raise ValueError('Host receipt missing or changed: ' + path)
            repair_priorities.ingest(rebuilt, path, read(path), data)
        state['depth_routing'] = rebuilt['depth_routing']


def register_receipt(state, path, receipt, data):
    record = file_record(path)
    if receipt['operation'] in ('inspect_coarse', 'compare_depth') and not state.get('coverage_assignment'):
        rebuilt = state.copy()
        restore_depth(rebuilt, data)
        repair_priorities.ingest(rebuilt, path, receipt, data)
        state['depth_routing'] = rebuilt['depth_routing']
    if path not in state['receipts']:
        state['receipts'].append(path)
    state['receipt_files'][path] = record


def boundary_depth(config, data, state, candidate, out, root):
    restore_depth(state, data)
    index = state['depth_routing']
    revisions = session.initialize(state)['revisions']
    ancestor = candidate
    while ancestor and ancestor not in index:
        ancestor = revisions[ancestor]['parent']
    if ancestor != candidate and (ancestor or config.get('reference') or config.get('pi3x')):
        source = index.get(ancestor, {})
        if source and 'room_table' not in source:
            request = dict(candidate=candidate, slots=sorted(map(int, source['slots'])), ranked=True)
        else:
            request = dict(candidate=candidate, stride=source.get('room_table', {}).get('stride', 2))
        folder = out.with_name(out.name + '_boundary_depth')
        receipt = agent_tools.run('compare_depth', config, data, request, folder, root)
        path = str(folder/'receipt.json')
        register_receipt(state, path, receipt, data)
    if candidate not in state.get('coverage_queues', {}):
        from . import coverage_queue
        coverage_queue.refresh(state, candidate, read(candidate))


def remember(state,receipt,path):
    path=str(path)
    candidate = receipt['result'].get('candidate') or receipt.get('request', {}).get('candidate')
    if receipt['operation'] in (*session.MUTATIONS, 'retry_candidate_verification',
                                'begin_refinement', 'end_refinement', 'diagnostic_choice', 'diagnose'):
        placement = state.get('object_audit', {}).get(candidate, {}).get('placement')
        if placement:
            # The remainder reaches the agent once through workflow context deltas.
            receipt['result']['placement'] = {k: v for k, v in placement.items() if k != 'remaining'}
            if placement['report']:
                receipt['artifacts'][placement['report']] = file_record(placement['report'])
    write(path,receipt)
    if path not in state['receipts']: state['receipts'].append(path)
    state['receipt_files'][path]=file_record(path)
    state['pending_receipt']=path
    result = receipt['result']
    if receipt['operation'] == 'check_placement':
        result = dict(placement_brief(result), **{k: result[k] for k in ('physics_proposals', 'detail_status') if k in result})
    elif receipt['operation'] == 'review_coarse':
        result = dict(finding_count=len(result.get('findings', [])))
    feedback = {}
    if receipt['operation'] == 'diagnose':
        feedback = result
    elif receipt['operation'] in ('end_refinement','retry_candidate_verification'):
        feedback = result.get('feedback', {})
    if isinstance(feedback, dict) and 'changes' in feedback and 'sign' not in feedback:
        # Keep the full metrics and every object on disk, including context-only views.
        origin = path if feedback is result else result['child_receipts'][0]
        result = dict(candidate=feedback['candidate'],
            changed_objects=change_feedback.brief(feedback['changes'],feedback.get('images',[])),
            instruction='Pairs are before/after on the same ROI including neighbors. '
            'Query this receipt and object_ids for metrics or images (kinds: comparison or change_xray).')
        path = origin
        if feedback.get('status')=='unavailable':
            result['diagnostic_issue']=str(feedback.get('reason','Evidence unavailable'))[:200]
            result['instruction']='Retry diagnose on this candidate to request evidence.'
        else:
            result['instruction'] += ' For unavailable X-rays query full source/render or metrics.'
        if 'icp' in feedback:
            icp=feedback['icp']
            result['icp']={k:icp[k] for k in ('status','object_count','automatic_application') if k in icp}
            result['icp']['objects']=[{k:r[k] for k in ('id','status') if k in r} for r in icp.get('objects',[])]
        if 'placement' in receipt['result']: result['placement']=receipt['result']['placement']
    outer = receipt['result']
    metadata = outer.get('feedback') or (outer.get('diagnostics') or {}).get('result') or outer
    result = dict(result)
    for key in ('rows','sign','impact_scope', 'diagnostic_decision', 'requested_bundle', 'requested_checks', 'check_scope', 'selected_evidence', 'changed_objects', 'evidence_receipt', 'edit_feedback'):
        if key in metadata: result[key] = metadata[key]
        elif key in outer: result[key] = outer[key]
    child = metadata.get('diagnostics', {}).get('result', {})
    for key in ('rows', 'sign', 'changed_objects'):
        if key in child:
            result[key] = child[key]
    state['observation']=dict(receipt=path,operation=receipt['operation'],result=result)


def diagnose(config,data,state,request,out,root, *, changed=None):
    try:
        receipt=diagnostics.run(config,data,state,request,out,root, **({'changed':changed} if changed is not None else {}))
    except BudgetStop:raise
    except Exception as error:
        # A producer outage cannot freeze otherwise valid editing.
        failure = dict(status='unavailable',reason=str(error),images=[])
        if changed is not None:
            candidate = request['candidate']
            failure.update(candidate=candidate,before=request.get('before'),changes=change_feedback.comparisons([],changed))
        receipt=dict(operation='diagnose',request=request,result=failure,artifacts={})
        session.initialize(state)['evidence'][request['candidate']]=dict(status='unavailable',reason=str(error),targets=request.get('object_ids',[]))
    remember(state,receipt,Path(out)/'receipt.json')
    return receipt


def selected_diagnostics(config, data, state, candidate, parent, request, out, root, *, phase, field='diagnostic_decision', persist=True):
    """Offer a cheap scope and execute only an explicit local selection."""
    out = Path(out)
    choice = diagnostic_choice.validate(request.get(field), slot_count=len(data.frames) if data is not None else None)
    brief, artifacts = diagnostic_choice.impact(state, data, candidate, parent, request, out)
    if phase == 'after_edit':
        brief['instruction'] = ('For post-edit diagnostics, select surviving changed roots and neighbors with an affected contact, support or visible occlusion. '
                                'Proximity and projected overlap alone are search hints. Use diagnose with the selected object_ids and modalities, expand to any requested roots, or skip.')
    decision = diagnostic_choice.record(state, candidate, phase, choice, out)
    result = dict(candidate=candidate, before=parent, impact_scope=brief, diagnostic_decision=decision,
                  status='not_requested' if choice is None else choice['decision'], images=[])
    decision_path = str(out/'diagnostic_decision.json')
    artifacts[decision_path] = file_record(decision_path)
    if choice and choice['decision'] == 'trigger':
        diagnostic_choice.scope_review(state, choice['object_ids'], choice['checks'], candidate)
        diagnostic_request = dict(candidate=candidate, before=parent, object_ids=choice['object_ids'],
            scope='requested', baseline_rois=request.get('baseline_rois'), requested_checks=choice['checks'])
        for key in ('slots', 'context_scale', 'view_mode', 'modalities', 'per_object'):
            if key in choice: diagnostic_request[key] = choice[key]
        selected_changed = [i for i in brief['actual_changed'] if i in choice['object_ids']]
        child = diagnose(config, data, state, diagnostic_request, out/'selected', root,
            **({'changed':selected_changed} if selected_changed else {}))
        path = str(out/'selected/receipt.json')
        result.update(diagnostics=state['observation'], evidence_receipt=path, child_receipts=[path], images=agent_tools.images(child),
                      requested_bundle=child['result'].get('requested_bundle', list(diagnostic_choice.DEFAULT)),
                      check_scope='Checks describe the review questions. Requested modalities and actual producer status are recorded per root.')
        artifacts[path] = file_record(path)
        pose_ids, pose_slots = diagnostic_choice.pose_selection(choice)
        if pose_ids:
            proposal = pose_feedback(config, data, state, parent, candidate, pose_ids, out/'icp', root, **({'slots_by_root':pose_slots} if pose_slots else {}))
            result['icp'] = dict(proposal, objects=proposal.get('objects', [])[:8])
            child['result']['icp'] = result['icp']
            if proposal.get('details'):
                child['artifacts'][proposal['details']] = file_record(proposal['details'])
                artifacts[proposal['details']] = file_record(proposal['details'])
            remember(state, child, path)
            result['diagnostics'] = state['observation']
            artifacts[path] = file_record(path)
        for key in ('rows','sign','changed_objects','selected_evidence'):
            if key in state['observation']['result']: result[key] = state['observation']['result'][key]
    receipt = dict(operation='diagnostic_choice', request=dict(candidate=candidate, before=parent, phase=phase),
                   candidate_id=read(candidate)['candidate_id'], result=result, artifacts=artifacts)
    if persist:
        remember(state, receipt, out/'receipt.json')
    return receipt


def pose_feedback(config, data, state, parent, candidate, targets, out, root, *, slots_by_root=None):
    from . import refinement_pose
    try:
        return refinement_pose.after_edit(config, data, state, parent, candidate,
            dict(edit_scope=dict(targets=targets), slots_by_root=slots_by_root or {}), out, root)
    except BudgetStop: raise
    except Exception as error:
        return dict(status='unavailable', candidate=candidate, reason=str(error), automatic_application=False)


def before_edit(config,data,state,request,out,root):
    parent = request.get('candidate')
    if not parent: return False
    choice = diagnostic_choice.validate(request.get('baseline_diagnostics'))
    if not choice or choice['decision'] == 'skip':
        diagnostic_choice.record(state, parent, 'before_edit', choice, out)
        freeze_rois(state, parent)
        return False
    key = diagnostic_choice.reuse_key(parent, choice)
    prior = state.setdefault('baseline_diagnostic_choices', {}).get(key)
    if prior and prior in state.get('delivered_receipts', {}):
        receipt = agent_tools.verify_receipt(prior)
        if set(agent_tools.images(receipt)).issubset(state['delivered_receipts'][prior]['images']):
            diagnostic_choice.scope_review(state, choice['object_ids'], choice['checks'], parent)
            freeze_rois(state, parent)
            return False
        state['pending_receipt'] = prior
        state['observation'] = dict(operation=receipt['operation'], receipt=prior, result=receipt['result'])
        return True
    selected_diagnostics(config, data, state, parent, None, request, out, root,
        phase='before_edit', field='baseline_diagnostics')
    state['baseline_diagnostic_choices'][key] = str(Path(out)/'receipt.json')
    state['observation']['result']['instruction'] = 'Inspect the chosen baseline evidence, then reissue the edit. This exact delivered baseline choice will be reused for the same immutable candidate.'
    freeze_rois(state, parent)
    return True


def comparison_rois(config, state, parent, candidate, data):
    """Keep frozen comparisons and rank new ones by the in-frame footprint across all source views."""
    s=session.initialize(state)
    baseline=dict(s['evidence'].get(parent,{}).get('baseline_rois',{}))
    if s['active_episode'] is not None:
        baseline=diagnostics.merge_rois(s['episodes'][s['active_episode']].get('baseline_rois',{}),baseline)
    revision = s['revisions'].get(candidate, {})
    report = revision.get('change_report', {})
    if report.get('world_aabbs'):
        bounds = {}
        for identity in revision['affected_ids']:
            if identity in baseline:
                continue
            side = 'after' if identity in report.get('added_ids', []) else 'before'
            box = report['world_aabbs'].get(identity, {}).get(side)
            if box:
                bounds[identity] = dict(min=box[0], max=box[1])
        for identity, views in project(data, bounds, margin=report['projection_margin_px']).items():
            views.sort(key=lambda v: (v['near_clipped'], -v['projected_fraction']))
            rows = [dict(slot=v['slot'], bbox_xyxy=box) for v in views if (box := diagnostics.pixel_box(v['bbox_xyxy']))]
            if rows:
                baseline[identity] = rows[:geometry_feedback(config)['diagnostic_views_per_object']]
    return baseline


def after_edit(config, data, state, parent, candidate, request, out, root):
    out = Path(out)
    choice = request.get('diagnostic_decision') or {}
    baseline = comparison_rois(config, state, parent, candidate, data) if choice.get('decision') == 'trigger' else {}
    receipt = selected_diagnostics(config, data, state, candidate, parent,
        dict(request, baseline_rois=baseline), out, root, phase='after_edit', persist=False)
    freeze_rois(state, candidate)
    revision = session.initialize(state)['revisions'].get(candidate, {})
    change_report = revision.get('change_report') or {}
    affected_ids = revision.get('affected_ids') or []
    fb_path = out / 'edit_feedback.json'
    try:
        fb = edit_feedback.build_feedback(state, parent, candidate, request, change_report, receipt,
                                          affected_ids=affected_ids)
        write(fb_path, fb)
        receipt['artifacts'][str(fb_path)] = file_record(fb_path)
        receipt['result']['edit_feedback'] = edit_feedback.compact_feedback(fb, report_path=str(fb_path), max_total_items=sum(fb['summary'].values()))
    except BudgetStop:
        raise
    except Exception as error:
        receipt['artifacts'].pop(str(fb_path), None)
        receipt['result']['edit_feedback'] = dict(status='unavailable', reason=edit_feedback._short_error(error))
    remember(state, receipt, out / 'receipt.json')
    return receipt


def verify_integrity(config,data,state,candidate,parent,request,out,root):
    session.register(state,candidate,parent,status='unknown')
    session.initialize(state)['revisions'][candidate]['request']=request
    try:
        return session.verify(config,data,state,candidate,parent,request,out,root)
    except ValueError as error:
        session.register(state,candidate,parent,status='invalid',reason=str(error));raise
    except Exception as error:
        session.register(state,candidate,parent,status='unknown',reason=str(error));raise


def refresh_verified_support(config,state,candidate,parent,request,out,report):
    # The geometry diff may omit a metadata-only update to a declared support or role.
    scope = request.get('edit_scope', {})
    changed = set(report['changed_ids']).union(scope.get('targets', []), scope.get('reclassify', []), scope.get('remove', []))
    refresh_support(config, state, read(candidate), Path(out)/'support', parent, sorted(changed), retry=True, candidate=candidate)


def verify(config,data,state,candidate,parent,request,out,root):
    report = verify_integrity(config,data,state,candidate,parent,request,out,root)
    refresh_verified_support(config,state,candidate,parent,request,out,report)
    return report


def refresh_support(config, state, record, out, parent=None, changed=(), *, retry=False, candidate=None):
    """Keep one support report per immutable candidate, including copied seeds."""
    reports = state.setdefault('inventory_support', {})
    identity = record['candidate_id']
    cached = reports.get(identity)
    ledger = state.get('object_audit', {}).get(candidate, {})
    placement = ledger.get('placement', {})
    if cached and cached['status'] == 'available':
        if candidate is None:
            return
        if (placement.get('status') == 'available' and not parent
                and (not retry or Path(placement['report']).is_file())):
            return
        out = Path(cached['report']).parent
    elif cached and not retry:
        return
    try:
        prior = reports.get(read(parent)['candidate_id'], {}).get('report') if parent else None
        if prior and not Path(prior).is_file():
            prior = None
        # A resumed verification can encounter an incomplete worker directory.
        out = Path(out)
        path = out/'support.json'
        if not path.is_file() or candidate and not (out/'placement.json').is_file():
            if out.exists():
                from tempfile import mkdtemp
                out = Path(mkdtemp(dir=out))/'worker'
                path = out/'support.json'
            out.parent.mkdir(parents=True, exist_ok=True)
            agent_tools.atomic.blender(config, record['scene'], out, 'inventory_support',
                                      previous=prior, changed=changed)
        rows = read(path)
        gaps = {i: dict(target=r['target'], gap_mm=round(1000*r['gap_m'], 2),
                        priority='high' if r['gap_m'] > .010 else 'normal')
                for i, r in rows.items() if r['status'] == 'gap'}
        reports[identity] = dict(status='available', report=str(path), gaps=gaps)
        if candidate:
            from . import inventory_placement
            placement_path = out/'placement.json'
            inventory_placement.attach(state, candidate, record, str(placement_path), read(placement_path), changed,
                                      parent=parent)
    except BudgetStop:
        raise
    except Exception as error:
        reports[identity] = dict(status='unavailable', reason=str(error))
        if candidate:
            from . import inventory_placement
            inventory_placement.attach(state, candidate, record, None, {}, changed, str(error))



def placement_brief(result):
    """Agent-facing examples; full issues, meshes and physics rows stay in the report."""
    issues = result.get('issues', [])
    priority = {'error': 0, 'warning': 1, 'unverified': 2}
    examples = []
    seen = set()
    scoped = 'selected_objects' in result
    selected = result.get('selected_issues', []) if scoped else issues
    for row in sorted(selected,
                      key=lambda r: priority.get(r.get('severity'), 3)):
        ids = row.get('objects', [])
        key = (row.get('code'), tuple(ids[:2]))
        if key in seen:
            continue
        seen.add(key)
        examples.append(dict(code=row.get('code'), objects=[i[:64] for i in ids[:2]],
                             message=row.get('message', '')[:100]))
        if len(examples) == 8:
            break
    brief = dict(status=result['status'], issue_count=len(issues),
                counts=dict(Counter(r.get('severity') for r in issues)),
                top_issues=examples, report=result['report'])
    if scoped:
        brief['selected_issue_count'] = len(selected) if 'selected_issues' in result else None
        brief['selected_object_count'] = len(result.get('selected_objects', []))
        brief['selected_ids'] = [o['id'][:64] for o in result.get('selected_objects', [])[:3]]
    return brief


def placement_feedback(config,data,state,candidate,out,root):
    """Static endpoint diagnostics; failures and warnings never reject edits."""
    out=Path(out)
    request=dict(candidate=candidate,options=dict(physics='off'))
    try:
        receipt=agent_tools.run('check_placement',config,data,request,out,root)
        result=receipt['result']
        value = dict(placement_brief(result), candidate=candidate, receipt=str(out/'receipt.json'))
        path=str(out/'receipt.json')
        if path not in state['receipts']:state['receipts'].append(path)
        state['receipt_files'][path]=file_record(path)
    except BudgetStop:raise
    except Exception as error:
        write(out/'error.json', dict(reason=str(error)))
        value=dict(status='unavailable',candidate=candidate,reason=str(error).splitlines()[0][:140] if str(error) else type(error).__name__,
                   details=str(out/'error.json'),issue_count=None)
    write(out/'summary.json',value)
    session.initialize(state)['evidence'].setdefault(candidate,{})['placement']=value
    return value


def run(operation,config,data,state,request,out,root, *, checkpoint=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    candidate=request.get('candidate')
    choice = diagnostic_choice.validate(request.get('diagnostic_decision'))
    if operation=='diagnose':
        request = diagnostic_choice.selection(request, slot_count=len(data.frames) if data is not None else None)
        selectors = [key for key in ('object_ids', 'group_ids', 'bbox') if key in request]
        full = request.get('scope') == 'full'
        if request.get('scope', 'requested') not in ('requested', 'full') or len(selectors) + int(full) != 1:
            raise ValueError('Choose exactly one of object_ids, group_ids, bbox or scope:full')
        if selectors and selectors[0] != "bbox":
            ids = request[selectors[0]]
            if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or not i for i in ids) or len(ids) != len(set(ids)):
                raise ValueError('Diagnostic selectors require distinct nonempty IDs')
        if type(request.get('pose', False)) is not bool or request.get('pose') and not request.get('object_ids'):
            raise ValueError('pose:true needs explicit object_ids')
        checks=request.get('checks', [])
        if not isinstance(checks,list) or any(c not in diagnostic_choice.CHECKS for c in checks):
            raise ValueError('diagnose checks must name ledger dimensions')
        diagnostic_choice.scope_review(state, request.get('object_ids', []), checks, candidate)
        if not request.get('before') and request.get('object_ids'):
            parent = session.initialize(state)['revisions'].get(candidate, {}).get('parent')
            if parent:
                request = dict(request, before=parent)
        revision = session.initialize(state)['revisions'].get(candidate, {})
        if request.get('before') and revision.get('parent') == request['before'] and request.get('object_ids'):
            saved = revision.get('change_report') or {}
            actual = saved.get('changed_ids', [])
            request = dict(request, baseline_rois=comparison_rois(config, state, request['before'], candidate, data))
            actual = [i for i in actual if i in request['object_ids']]
        else:
            actual = []
        result = diagnose(config,data,state,request,out,root, **({'changed':actual} if actual else {}))
        item = dict(candidate=candidate, phase='explicit', decision='trigger',
            event=len(state.setdefault('diagnostic_choices', []))+1,
            object_ids=request.get('object_ids', []), group_ids=request.get('group_ids', []), scope=request.get('scope', 'requested'),
            checks=request.get('checks', []), reason=request.get('reason', 'Explicit diagnose operation'), review_performed=False,
            receipt=str(out/'receipt.json'))
        for key in ('modalities','per_object','slots'):
            if key in request: item[key] = request[key]
        write(out/'diagnostic_decision.json',item)
        state['diagnostic_choices'].append(dict(item,path=str(out/'diagnostic_decision.json')))
        result['result']['diagnostic_decision'] = item
        result['artifacts'][str(out/'diagnostic_decision.json')] = file_record(out/'diagnostic_decision.json')
        pose_ids, pose_slots = diagnostic_choice.pose_selection(request)
        if pose_ids:
            proposal = pose_feedback(config, data, state, request.get('before'), candidate, pose_ids, out/'icp', root, **({'slots_by_root':pose_slots} if pose_slots else {}))
            result['result']['icp'] = dict(proposal,objects=proposal.get('objects', [])[:8])
            if proposal.get('details'): result['artifacts'][proposal['details']] = file_record(proposal['details'])
        remember(state,result,out/'receipt.json')
        return result
    if operation=='adopt_scene':
        atomic_request = {k:v for k,v in request.items() if k not in ('diagnostic_decision','baseline_diagnostics')}
        result=agent_tools.adopt(config,data,atomic_request,out,root)
    elif operation=='begin_refinement':
        result=session.begin(config,state,candidate,request.get('reason',''),
            refresh_depth=lambda c: boundary_depth(config, data, state, c, out, root))
        refresh_support(config, state, agent_tools.candidate(candidate, data), out/'support',
                        retry=True, candidate=candidate)
        diagnostic_choice.attach_review_scope(state,candidate)
        receipt = selected_diagnostics(config,data,state,candidate,None,
            dict(request,edit_scope=dict(targets=request.get('object_ids') or [])),out/'initial_diagnostics',root,phase=operation)
        freeze_rois(state,candidate)
        result=dict(result,diagnostics=state['observation'],child_receipts=[state['pending_receipt']],images=agent_tools.images(receipt))
    elif operation=='select_candidate':
        agent_tools.candidate(candidate,data)
        result=session.select(state,candidate,request.get('reason',''))
    elif operation in ('end_refinement','abort_refinement'):
        s=session.initialize(state)
        active=s['episodes'][s['active_episode']] if s['active_episode'] is not None else None
        reviewed = candidate or state.get('active_candidate') or session.selected(state)
        if active is None:
            if request.get('diagnostic_decision'):
                raise ValueError('An endpoint diagnostic decision needs an active episode')
            result = session.close(state, candidate if operation == 'end_refinement' else None, request.get('reason',''))
            receipt = dict(operation=operation,request=request,result=result,artifacts={})
            write(out/'receipt.json',receipt)
            return receipt
        if operation == 'end_refinement':
            session.require_valid(state,candidate)
            agent_tools.candidate(candidate,data)
            session.select(state,candidate,request.get('reason',''))
        if choice and choice['decision'] == 'trigger':
            active['endpoint_feedback'] = 'pending'
        if operation == 'end_refinement' or (choice and choice['decision'] == 'trigger'):
            if checkpoint: checkpoint()
        prior = active.get('endpoint_receipt')
        replay = None
        if not (choice and choice['decision'] == 'trigger') and prior and prior['candidate'] == reviewed:
            prior_receipt = agent_tools.verify_receipt(prior['path'])
            shown = state.get('delivered_receipts', {}).get(prior['path'], {}).get('images', [])
            if not set(agent_tools.images(prior_receipt)).issubset(shown):
                replay = prior_receipt
        if replay is not None:
            receipt = replay
            state['pending_receipt'] = prior['path']
        else:
            receipt = selected_diagnostics(config,data,state,reviewed,active['baseline'],
                dict(request,baseline_rois=active.get('baseline_rois',{})),out/'endpoint',root,phase=operation)
        if replay is not None or (choice and choice['decision'] == 'trigger'):
            active['endpoint_receipt'] = dict(candidate=reviewed,path=state['pending_receipt'])
            active['endpoint_feedback'] = 'computed'
            result = dict(status='diagnostics_before_closure', candidate=reviewed,
                instruction='Inspect the requested evidence, then reissue closure without a trigger.')
        else:
            if not prior or prior['candidate'] != reviewed:
                active['endpoint_feedback'] = 'skipped' if choice else 'not_requested'
            result=session.close(state,candidate if operation=='end_refinement' else None,request.get('reason',''),
                                 'selected' if operation=='end_refinement' else 'aborted')
            result['placement'] = s['evidence'].get(session.selected(state),{}).get('placement',dict(status='not_requested'))
        result.update(feedback=receipt['result'],child_receipts=[state['pending_receipt']],images=agent_tools.images(receipt))
    elif operation=='retry_candidate_verification':
        r=session.initialize(state)['revisions'][candidate]
        args=dict(r.get('request',{}))
        args.pop('baseline_diagnostics',None)
        args['diagnostic_decision']=request.get('diagnostic_decision')
        if request.get('edit_scope') is not None:args['edit_scope']=request['edit_scope']
        parent=r.get('parent')
        result=verify(config,data,state,candidate,parent,args,out/'verification',root)
        # Initial verification may fail after the scene was saved. Its successful
        # retry must resume the same post-edit feedback path, including optional
        # ICP; the outer controller only invokes that path for mutation actions.
        if parent:
            after_edit(config,data,state,parent,candidate,args,out/'automatic_feedback',root)
            feedback_path=state['pending_receipt']
            feedback=read(feedback_path)
            result.update(feedback=feedback['result'],child_receipts=[feedback_path],
                          images=agent_tools.images(feedback))
        if (rows := r.get('coverage_dispatch')) and not r.get('dispatch_applied'):
            from . import coverage_dispatch
            result['dispatch'] = coverage_dispatch.apply(state, candidate, read(candidate), rows)
    else:raise ValueError('Unknown autonomous operation')
    receipt=dict(operation=operation,request=request,result=result,artifacts={})
    write(out/'receipt.json',receipt)
    return receipt


def freeze_rois(state,candidate):
    s=session.initialize(state)
    if s['active_episode'] is None:return
    episode=s['episodes'][s['active_episode']]
    # Numeric comparison still renders the immutable episode baseline. Added target
    # regions may be proposed later, but are frozen once, never replaced at endpoint.
    episode['baseline_rois'] = diagnostics.merge_rois(episode.get('baseline_rois',{}),
        s['evidence'].get(candidate,{}).get('baseline_rois',{}))


def delivered_images(declared, attached):
    """Credit receipt paths in the order their files reached the reviewer."""
    paths = defaultdict(list)
    for path in declared:
        paths[Path(path).resolve()].append(path)
    return [path for image in attached for path in paths.pop(Path(image).resolve(), ())]


def delivered(state,path,images):
    receipt=read(path)
    if receipt['operation'] == 'render_views':
        state['delivered_receipts'][path]['render_candidate'] = receipt['request']['candidate']
    for child in receipt.get('result',{}).get('child_receipts',[]):
        if child not in state['receipts'] or state['receipt_files'][child]!=file_record(child):
            raise ValueError('Forwarded evidence receipt changed')
        forwarded=delivered_images(agent_tools.images(read(child)), images)
        forwarded=list(dict.fromkeys(state['delivered_receipts'].get(child,{}).get('images',[])+forwarded))
        state['delivered_receipts'][child]=dict(turn=state['next_turn'],images=forwarded,via=path)
        delivered(state,child,forwarded)
    for ev in session.initialize(state)['evidence'].values():
        if ev.get('receipt')==path:ev['delivered_images']=images

"""One evidence API for autonomous scene refinement; no procedural permission gates."""
from collections import Counter
from pathlib import Path
import copy
from aha3d.io import read,write,file_record
from . import agent_tools,refinement_session as session,refinement_diagnostics as diagnostics
from . import coverage_queue,refinement_views,repair_priorities,refinement_basis,shell_fit
from aha3d.video_input.geometry_support import audit
from aha3d.video_input.geometry_support import feedback

POLICY=session.POLICY
OPERATIONS=('inspect_basis','inspect_coarse','review_coarse','propose_object_views',
            'query_object_evidence','review_objects','query_repair_priorities')
PROMPT=session.PROMPT
REAUDIT = ('All editable roots are open again. Recheck every zone, starting with unresolved, deferred, '
           'placement and depth warnings. Look for missing objects and details, and compare silhouettes '
           'and structural corners in calibrated X-rays. Use concurrent workers where available or regroup freely.')


def initialize(state):
    session.initialize(state)
    state.setdefault('receipt_files',{})
    state.setdefault('receipts',[])
    state.setdefault('object_audit',{})
    state.setdefault('concerns',{})
    state.setdefault('depth_priorities',{})


def prompt_policy(config):return POLICY

def prompt(config):return PROMPT


def shell_ids(record):
    return [o['id'] for o in record['objects'] if shell_fit.kind(o.get('semantic_class',''))]


def summary(config, data, state, findings=None):
    initialize(state)
    current = state.get('active_candidate')
    base = dict(session=session.summary(state), candidate=current,
                evidence=state['refinement_session']['evidence'].get(current, {}).get('status', 'not_computed'))
    if state.get('coverage_assignment'):
        return base
    parallel = config.get('coverage_mode') == 'parallel'
    audit = state['object_audit'].get(current, {})
    queue = state.get('coverage_queues', {}).get(current)
    placement = audit.get('placement')
    if placement:
        placement = {k: placement[k] for k in ('status', 'counts', 'report', 'since_parent') if k in placement}
    if findings is None:
        findings = quality_findings(state, current)
    base['configured_rounds'] = config.get('max_refinement_rounds')
    return dict(base, coverage=coverage_queue.packet(queue, audit.get('objects', {}), parallel=parallel) if queue else None,
                placement=placement, repair_priorities=state['depth_priorities'].get(current),
                finding_counts=dict(Counter(row['status'] for row in findings)))


def received(state,path,candidate,data,operations):
    if path not in state.get('receipts',[]) or state['receipt_files'].get(path)!=file_record(path):
        raise ValueError('Use an unchanged receipt from this run')
    value=agent_tools.verify_receipt(path)
    record=agent_tools.candidate(candidate,data)
    if value['operation'] not in operations or value.get('candidate_id')!=record['candidate_id'] or value['request'].get('candidate')!=candidate:
        raise ValueError('Evidence belongs to another operation or revision')
    if path not in state.get('delivered_receipts',{}):raise ValueError('Evidence has not been delivered')
    return value


def validate(state,operation,request,data):
    if operation=='create_scene' and state['candidates']:
        raise ValueError('Edit or adopt a saved scene to preserve lineage')
    if operation not in ('edit_scene','adopt_scene','apply_pose_fit','finish'):return
    candidate=request.get('candidate')
    if candidate not in state['candidates']:raise ValueError('Select an owned candidate')
    session.require_valid(state,candidate)
    record=agent_tools.candidate(candidate,data)
    if operation=='finish':return
    session.validate_scope(record,request,shell_ids(record))
    if operation=='apply_pose_fit':
        fit=agent_tools.verify_receipt(request['fit_receipt'])
        if fit['operation']!='propose_pose_fit' or fit['candidate_id']!=record['candidate_id']:
            raise ValueError('Apply an exact proposal for this candidate')
        proposals={p['proposal_id']:p for p in fit['result']['proposals']}
        chosen=request.get('proposal_ids',[])
        if not chosen or len(set(chosen))!=len(chosen) or set(chosen)-proposals.keys():raise ValueError('Select distinct valid proposals')
        if {proposals[i]['id'] for i in chosen}!=set(request['edit_scope']['targets']):raise ValueError('Applied proposal targets differ from scope')


def working_up(state,candidate,data):
    record=agent_tools.candidate(candidate,data)
    layout=record.get('authoring_frame')
    if record.get('shell_layout'):layout=shell_fit.load(record['shell_layout'])
    if not layout:return None
    import numpy as np
    return np.asarray((layout.get('structural_frame') or {}).get('world_from_parts',np.eye(4)))[:3,2].tolist()


def run(operation,config,data,state,request,out,root,*,checkpoint=None):
    initialize(state);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    candidate=request['candidate'];record=agent_tools.candidate(candidate,data)
    if candidate not in state['candidates']:raise ValueError('Select an owned candidate')
    ledger=audit.ensure(state,candidate,record,shell_ids(record))
    for obj in record['objects']:ledger['objects'].setdefault(obj['id'],dict(status='pending'))
    dependencies={}
    if operation=='propose_object_views':
        result=refinement_views.propose(config,data,request,out/'views',root)
        dependencies.update(result.pop('artifacts',{}))
    elif operation=='inspect_basis':
        result=refinement_basis.inspect(config,data,candidate,out/'basis',root)
        result['interpretation']='Source/predicted basis diagnostics, not gravity truth or edit permission'
    elif operation=='inspect_coarse':
        result=audit.run(operation,config,data,state,request,out/'coarse',root,[],shell_ids(record),minimum_useful_views=1)
        pages=[p for p in result.get('pages',[]) if p.get('role')=='full_context']
        result['images']=[p['path'] for p in pages]
        priorities=repair_priorities.build(candidate,record,data,result.get('receipts',[]))
        dependencies.update(priorities.pop('artifacts',{}))
        result['depth_priorities']=priorities
        state['depth_priorities'][candidate]=dict(summary=repair_priorities.brief(priorities),receipt=str(out/'receipt.json'))
    elif operation=='query_repair_priorities':
        value=received(state,request['evidence_receipt'],candidate,data,('inspect_coarse',))
        result=repair_priorities.query(value,request,out/'priority_images')
        dependencies.update(value['artifacts'])
    elif operation=='query_object_evidence':
        value=received(state,request['evidence_receipt'],candidate,data,('diagnose',))
        result=diagnostics.query(value,request,out/'images')
        result['origin_evidence_receipt']=request['evidence_receipt']
        dependencies.update(value['artifacts'])
    elif operation=='review_objects':
        result=diagnostics.review(state,data,request)
    elif operation=='review_coarse':
        concerns=copy.deepcopy(state['concerns'])
        for path in request.get('evidence_receipts',[]):received(state,path,candidate,data,('inspect_coarse','diagnose','render_views'))
        for finding in request.get('findings',[]):
            if not isinstance(finding, dict) or not isinstance(finding.get('id'), str) or not finding['id'].strip():
                raise ValueError('Each finding needs a nonempty string id')
            ids = finding.get('object_ids', [])
            if not isinstance(ids, list) or any(not isinstance(i, str) for i in ids):
                raise ValueError('Finding object_ids must list root IDs')
            concerns[finding['id']] = dict(finding, status='open', observed_on=candidate)
        for finding in request.get('resolved_findings',[]):
            if not isinstance(finding, dict) or not finding.get('reason') or finding.get('id') not in concerns:
                raise ValueError('Each resolved finding needs an existing finding id and a reason')
            concerns[finding['id']].update(status='resolved',resolved_on=candidate,resolution=finding['reason'])
        state['concerns']=concerns
        result=dict(findings=quality_findings(state,candidate),accepted=False,images=[])
    else:raise ValueError('Unknown evidence operation')
    from . import receipt_dependencies
    dependencies.update(receipt_dependencies.candidate_files(candidate))
    paths = [*result.get('images', [])]
    if operation == 'inspect_basis':
        paths.append(out/'basis/receipt.json')
        dependencies.update(read(paths[-1])['artifacts'])
    if operation == 'inspect_coarse':
        paths.extend([result['receipt'], result['manifest'], *result['receipts']])
        paths.extend(page['path'] for page in result['pages'])
    if operation == 'query_object_evidence':
        paths.extend(image['path'] for row in result['objects'] for image in row.get('catalog', []))
    if result.get('images'):
        from aha3d.engine.evidence import display
        # Reuse requested JPEG cards as encoded. Chroma lost in an earlier encode cannot be restored.
        previews = {p:display(p, out/f'preview_{i}.jpg', overlay=Path(p).suffix.lower()=='.png')
                    for i,p in enumerate(result['images'])}
        result['images'] = list(previews.values())
        for image in result.get('view_evidence', []):
            image['path'] = previews[image['path']]
        paths.extend(previews.values())
    dependencies.update(receipt_dependencies.records(paths))
    if request.get('evidence_receipt'):dependencies[request['evidence_receipt']]=file_record(request['evidence_receipt'])
    receipt=dict(operation=operation,request=request,candidate_id=record['candidate_id'],result=result,artifacts=dependencies)
    write(out/'receipt.json',receipt)
    return receipt


def quality_findings(state,candidate):
    queue = state.get('coverage_queues', {}).get(candidate, {})
    audit = state.get('object_audit', {}).get(candidate, {})
    closed = {i for group in queue.get('groups', [])[:queue.get('cursor', 0)] for i in group}
    closed.intersection_update(queue.get('dispositions', {}))
    closed.difference_update(queue.get('needs_decision', []))
    skip_pending = closed.union(queue.get('excluded_shell_ids', []))
    # A disposition closes coverage only. Keep explicit issues and uncertainty even on closed roots.
    rows = [dict(kind='object', id=i, status=r.get('status', 'uncertain'),
                 reason=r.get('reason', 'Not reviewed on this revision'))
            for i, r in audit.get('objects', {}).items()
            if r.get('status') != 'supported' and not (r.get('status') == 'pending' and i in skip_pending)]
    placement = audit.get('placement', {})
    for code, count in placement.get('counts', {}).items():
        if not count:
            continue
        rows.append(dict(kind='placement', id=code, status='unresolved', count=count,
                         examples=placement['top_issues'][code][:3], report=placement['report']))
    rows += [dict(kind='concern',id=i,status='open',reason=r.get('reason') or r.get('text','Unresolved finding'))
             for i,r in state.get('concerns',{}).items() if r.get('status')!='resolved' or r.get('resolved_on')!=candidate]
    return rows + coverage_queue.findings(queue)


def finding_summary(findings):
    """Counts and a few IDs per kind/status; full reasons live in the candidate audit and queue."""
    groups = {}
    for row in findings:
        key = (row['kind'], row['status'])
        group = groups.setdefault(key, dict(kind=key[0] + '_summary', id=key[1], status=key[1], count=0, examples=[]))
        group['count'] += 1
        if len(group['examples']) < 3:
            group['examples'].append(row['id'])
    return list(groups.values())


def recovery(state,operation,request):
    return [dict(operation='diagnose',candidate=state.get('active_candidate')),
            dict(operation='select_candidate',candidate=session.selected(state),reason='Return to valid revision'),
            dict(operation='retry_candidate_verification',candidate=session.initialize(state)['working'])]

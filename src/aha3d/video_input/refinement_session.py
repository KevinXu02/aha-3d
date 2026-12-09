"""Revision selection and high-level repair episodes, independent of evidence success.

Only host-verified revisions can be selected. Evidence availability never grants or
revokes edit permission. One refinement round is one high-level repair episode.
"""
import copy
from pathlib import Path
import time

POLICY = 'autonomous_episodes_v1'
OPERATIONS = ('begin_refinement', 'end_refinement', 'select_candidate', 'abort_refinement',
              'adopt_scene', 'diagnose', 'retry_candidate_verification')
MUTATIONS = ('create_scene', 'edit_scene', 'apply_pose_fit', 'adopt_scene')

PROMPT = '''AUTONOMOUS REFINEMENT. This replaces previous mandatory per-object workflow,
read-ACK, whole-root ICP prerequisites and one-save/one-round rules for new episode budgets.
Use native scripts freely within the authorized resources. Submit build(ctx) via script_path,
or adopt_scene {candidate,scene,edit_scope,objects?} for an already saved scene copy.
Saved experiments are not selected results. The host checks each submitted revision.
edit_scope: {targets:[existing roots],neighbors?:[],add?:[new IDs],remove?:[IDs],
reclassify?:[IDs],components?:{root:[names]},structural?:true}.
Declare structural intent to revise walls/floor; no gravity/fit-confidence quota.
A repair episode permits multiple edits, diagnostics, retries and rollbacks.
begin_refinement {candidate,reason}; end_refinement {candidate,reason};
abort_refinement {reason}; select_candidate {candidate,reason} restores any valid saved revision.
The first edit opens an episode automatically. end/abort records the episode, including failures.
On the initial geometry run, complete all configured refinement episodes, including empty rounds.
Each episode may include multiple mutation attempts. Real time/token/cost budgets apply throughout.
diagnose {candidate,object_ids?:[roots],group_ids?:[diagnostic group IDs],
granularity?:"overview"|"local"|"object",concern?:"geometry"|"contact"|"missing"|"appearance",
slots?:[prepared slots],context_scale?:number,view_mode?:"full"|"zoom"} returns compact evidence.
Dense repeated roots default to one shelf/row union diagnostic; expand local groups and then
objects when suspicious. Furniture/supports and volume lead normal scheduling, followed by
desktop equipment then small objects; severe/coherent support or collision defects override.
Group evidence never accepts all members. Read diagnostic_schedule.plan for the complete queue.
Selected geometry diagnostics return source/render/object X-ray plus signed-depth and RGB summaries. Missing
objects use source/render regions. Use query_object_evidence for details; source/render alone
cannot resolve all depth/occlusion ambiguities. ICP is optional advice for authored changes;
apply_pose_fit must reference an exact current proposal. No automatic pose application.
After editing, read impact_scope to see changed roots and nearby objects. Request diagnostics
for exact object_ids, or skip them. The host runs ICP only when you request pose:true.
For evidence before an edit, use baseline_diagnostics and inspect the images before resubmitting.
Unaffected judgments retain their original provenance; images/proposals remain bound to
their actual revisions. Unavailable evidence is reported,
never zero or permission denied. Continue correcting, change views, or roll back when appropriate.
retry_candidate_verification {candidate,edit_scope?} retries failed host checks with a fresh attempt.
Unknown verification is different from an invalid candidate. Neither replaces the selected scene.
Finish uses the exact selected render, records evidence gaps/remaining issues and never implies
formal visual acceptance. Do not change frozen input cameras or evaluation alignment.
'''


def initialize(state):
    session = state.setdefault('refinement_session', dict(policy=POLICY, revisions={}, episodes=[], active_episode=None,
        working=None, selected=None, last_valid=None, attempts=[], evidence={}))
    return session


def register(state, candidate, parent=None, status='unknown', reason=None):
    s = initialize(state)
    r = s['revisions'].setdefault(candidate, dict(parent=parent, integrity=status, reason=reason))
    r.update(integrity=status, reason=reason)
    if parent is not None: r['parent'] = parent
    s['working'] = candidate
    if status == 'valid':
        s['last_valid'] = candidate
        state['active_candidate'] = candidate
        if s['selected'] is None: s['selected'] = candidate
    else:
        state['active_candidate'] = s['selected'] or s['last_valid']
    return r


def require_valid(state, candidate):
    row = initialize(state)['revisions'].get(candidate, {})
    if row.get('integrity') != 'valid':
        raise ValueError('Candidate integrity is %s; retry verification or select a valid revision' % row.get('integrity', 'unknown'))
    return row


def selected(state):
    s = initialize(state)
    return next((p for p in (s['selected'], s['last_valid'])
                 if p and s['revisions'].get(p, {}).get('integrity') == 'valid'), None)


def select(state, candidate, reason):
    require_valid(state, candidate)
    if not isinstance(reason, str) or not reason.strip(): raise ValueError('Explain candidate selection')
    s = initialize(state)
    s.update(selected=candidate, working=candidate)
    state['active_candidate'] = candidate
    return dict(candidate=candidate, integrity='valid', reason=reason, accepted=False)


def begin(config, state, candidate, reason, *, refresh_depth=None):
    from . import coverage_dispatch
    require_valid(state, candidate)
    s = initialize(state)
    if s['active_episode'] is not None: return s['episodes'][s['active_episode']]
    limit = config.get('max_refinement_rounds')
    if limit is not None and len(s['episodes']) >= limit: raise ValueError('Authorized episode budget exhausted')
    if not isinstance(reason, str) or not reason.strip(): raise ValueError('Describe the repair purpose')
    row = dict(id=len(s['episodes']), baseline=candidate, reason=reason, status='active',
               started_at=time.time(), attempts=[], revisions=[], targets=[],
               baseline_rois=copy.deepcopy(s['evidence'].get(candidate,{}).get('baseline_rois',{})))
    queue = state.get('coverage_queues', {}).get(candidate)
    exhausted = queue is not None and queue['cursor'] == len(queue['groups'])
    if (s['episodes'] or exhausted) and not config.get('_material_return') and not state.get('coverage_assignment'):
        if s['episodes'] and refresh_depth:
            refresh_depth(candidate)
        if candidate in state.get('coverage_queues', {}):
            previous = coverage_dispatch.reopen(state, candidate, row)
            if previous is not None:
                row['pre_reopen_queue'] = previous
    row['coverage_cursor'] = state.get('coverage_queues', {}).get(candidate, {}).get('cursor', 0)
    s['episodes'].append(row); s['active_episode'] = row['id']
    return row


def attempt(config, state, operation, request, *, refresh_depth=None):
    s = initialize(state)
    parent = request.get('candidate')
    row = dict(operation=operation, parent=parent, status='started', started_at=time.time())
    s['attempts'].append(row)
    if parent:
        episode = begin(config, state, parent, request.get('instructions') or request.get('reason') or operation,
                        refresh_depth=refresh_depth)
        episode['attempts'].append(len(s['attempts']) - 1)
        episode['targets'] = sorted(set(episode['targets']) | set(request.get('edit_scope', {}).get('targets', [])) |
                                    set(request.get('edit_scope', {}).get('add', [])) | set(request.get('edit_scope', {}).get('remove', [])) | set(request.get('edit_scope', {}).get('reclassify', [])))
    return row


def close(state, candidate=None, reason='', status='selected'):
    s = initialize(state)
    if candidate: select(state, candidate, reason)
    if s['active_episode'] is None: return dict(status='no_active_episode')
    row = s['episodes'][s['active_episode']]
    if status == 'aborted':
        select(state, row['baseline'], reason)
        if 'pre_reopen_queue' in row:
            state.setdefault('coverage_queues', {})[row['baseline']] = row.pop('pre_reopen_queue')
    else:
        row.pop('pre_reopen_queue', None)
    row.update(status=status, selected=selected(state), reason_closed=reason, ended_at=time.time())
    s['active_episode'] = None
    return copy.deepcopy(row)


def summary(state):
    s = initialize(state)
    return dict(policy=POLICY, working=s['working'], selected=s['selected'], last_valid=s['last_valid'],
        active_episode=s['active_episode'], episodes_started=len(s['episodes']),
        episodes_completed=completed_rounds(state, s['selected']),
        episodes_closed=sum(e['status'] != 'active' for e in s['episodes']), attempts=len(s['attempts']),
        revisions=len(s['revisions']))


def completed_rounds(state, candidate):
    return len(completed_episode_ids(state, candidate))


def completed_episode_ids(state, candidate):
    s = initialize(state)
    lineage = []
    while candidate:
        lineage.append(candidate)
        candidate = s['revisions'][candidate]['parent']
    completed = []
    for episode in s['episodes']:
        selected = episode.get('selected')
        if episode['status'] == 'selected' and selected in lineage:
            completed.append(episode['id'])
        # A saved descendant cannot inherit later reviews performed on its ancestors.
        for revision in (*episode['revisions'], selected):
            if revision in lineage:
                del lineage[lineage.index(revision) + 1:]
    return completed


def handoff(state, candidate):
    s = initialize(state); require_valid(state, candidate)
    return dict(candidate=candidate, integrity='valid', accepted=False, policy=POLICY,
                evidence=s['evidence'].get(candidate, {}), accounting=summary(state))


def validate_scope(record, request, structural_ids, *, allow_empty=False):
    scope = request.get('edit_scope')
    if not isinstance(scope, dict): raise ValueError('Declare edit_scope for submitted changes')
    known = {o['id'] for o in record['objects']}
    for key in ('targets', 'neighbors', 'add', 'remove', 'reclassify'):
        values = scope.get(key, [])
        if not isinstance(values, list) or any(not isinstance(v, str) or not v for v in values) or len(set(values)) != len(values):
            raise ValueError('Scope %s requires distinct IDs' % key)
        if key == 'add':
            if set(values) & known: raise ValueError('New IDs already exist')
        elif set(values) - known: raise ValueError('Unknown scope IDs: ' + key)
    if set(scope.get('remove', [])) & set(scope.get('reclassify', [])):
        raise ValueError('A removed root cannot also be reclassified')
    changed = set().union(*(set(scope.get(k, [])) for k in ('targets', 'remove', 'reclassify')))
    if not allow_empty and not changed and not scope.get('add'): raise ValueError('Declare at least one change')
    if changed & set(structural_ids) and scope.get('structural') is not True:
        raise ValueError('Declare structural:true for a wall/floor repair')
    components = scope.get('components', {})
    if not isinstance(components, dict) or set(components) - set(scope.get('targets', [])):
        raise ValueError('Component selectors must belong to target roots')
    return scope


def verify(config, data, state, candidate, parent, request, out, root):
    from . import agent_tools, refinement_workflow as workflow
    from aha3d.video_input.geometry_support import changes
    record = agent_tools.candidate(candidate, data)
    if parent:
        previous = agent_tools.candidate(parent, data)
        dispatch = initialize(state)['revisions'].get(candidate, {}).get('coverage_dispatch')
        scope = validate_scope(previous, request, workflow.shell_ids(previous), allow_empty=bool(dispatch))
        assignment = state.get('coverage_assignment')
        if assignment and (scope.get('structural') or scope.get('add') or scope.get('remove')):
            raise ValueError('A coverage worker cannot submit structural edits or add/remove roots')
        protected = [] if scope.get('structural') else workflow.shell_ids(previous)
        report = changes.compare(config, data, parent, candidate, Path(out), root, protected)
        allowed = set().union(*(set(scope.get(k, [])) for k in ('targets', 'add', 'remove', 'reclassify')))
        undeclared_shell = set(report['changed_ids']).intersection(workflow.shell_ids(previous)) - allowed
        if undeclared_shell:
            raise ValueError('Declare changed structural roots: ' + str(sorted(undeclared_shell)))
        old = {r['id']: r for r in previous['objects']}; new = {r['id']: r for r in record['objects']}
        if set(new)-set(old) != set(scope.get('add', [])) or set(old)-set(new) != set(scope.get('remove', [])):
            raise ValueError('Added/removed root declarations differ from scope')
        altered = {i for i in old.keys() & new.keys() if old[i] != new[i]}
        if dispatch:
            merged_ids = {i for row in dispatch if row['status'] == 'closed' for i in row['ids']}
            if (altered | set(report['changed_ids'])) - merged_ids:
                raise ValueError('Coverage merge changed a root outside successful assignments')
        if assignment and (altered | set(report['changed_ids'])) - set(assignment):
            raise ValueError('Coverage edit changed roots outside its assignment')
        structural = set(workflow.shell_ids(previous)) | set(workflow.shell_ids(record))
        if (set(report['changed_ids']) | altered | (new.keys()-old.keys())) & structural and scope.get('structural') is not True:
            raise ValueError('Declare structural:true for changed structural roots')
        if (altered & structural) - set(scope.get('reclassify', [])):
            raise ValueError('Declare structural root reclassification')
        # Reuse the existing sampled change/neighbor report, with its stated limits.
        from aha3d.video_input.geometry_support import audit
        ledger=audit.ensure(state, candidate, record, workflow.shell_ids(record))
        affected = altered | set(report['changed_ids']) | set(report.get('affected_neighbors', []))
        for key in ('targets', 'neighbors', 'add', 'remove', 'reclassify'):
            affected.update(scope.get(key, []))
        prior = state.get('object_audit', {}).get(parent, {}).get('objects', {})
        # Projected neighbors stay review scope; only roots whose geometry changed lose their review.
        reset = altered | set(report['changed_ids']) | (new.keys() - old.keys())
        for obj in record['objects']:
            identity = obj['id']
            if ledger['objects'].get(identity,{}).get('reviewed_on') == candidate:continue
            if identity not in reset and identity in prior:
                ledger['objects'][identity] = dict(copy.deepcopy(prior[identity]), inherited_from=parent)
            else:
                ledger['objects'][identity] = dict(status='pending')
        initialize(state)['evidence'][candidate] = dict(parent=parent, status='not_computed',
            changed=report['changed_ids'], affected=report.get('affected_neighbors', []),
            inherited_evidence='historical_only')
    else:
        report = dict(changed_ids=[o['id'] for o in record['objects']])
    register(state, candidate, parent, 'valid')
    s = initialize(state)
    s['revisions'][candidate].update(change_report=report,
        affected_ids=sorted(affected) if parent else report['changed_ids'])
    if s['active_episode'] is not None:
        e = s['episodes'][s['active_episode']]
        e['targets'] = sorted(set(e['targets']) | set(report['changed_ids']))
        if candidate not in e['revisions']: e['revisions'].append(candidate)
    return report

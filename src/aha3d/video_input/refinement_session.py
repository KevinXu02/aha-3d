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

PROMPT = '''A refinement episode permits multiple edits, diagnostics and rollback. The first edit opens one.
Use begin_refinement or end_refinement {candidate,reason}, abort_refinement {reason}, select_candidate
{candidate,reason} or retry_candidate_verification {candidate}. Only verified revisions can be selected.
Edits require edit_scope {targets,neighbors?,add?,remove?,reclassify?,components?,structural?}.
A baseline_diagnostics trigger returns evidence before editing. Reissue the edit after inspection.
A closure trigger leaves the episode open. Reissue without a trigger to close.'''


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


def reaudit_episode(state):
    """Workers and material returns skip queue snapshots even in later rounds."""
    s = initialize(state)
    active = s['active_episode']
    if active is not None and active >= 1 and 'queue_snapshots' in s['episodes'][active]:
        return s['episodes'][active]


def snapshot_queue(episode, candidate, queue):
    """None records that the candidate had no queue before this episode."""
    snapshots = episode.setdefault('queue_snapshots', {})
    if candidate not in snapshots:
        snapshots[candidate] = copy.deepcopy(queue)


def ensure_reopened(state, candidate):
    from . import coverage_dispatch
    episode = reaudit_episode(state)
    queue = state.get('coverage_queues', {}).get(candidate)
    if episode is not None and queue is not None:
        coverage_dispatch.reopen(state, candidate, episode)


def select(state, candidate, reason):
    require_valid(state, candidate)
    if not isinstance(reason, str) or not reason.strip(): raise ValueError('Explain candidate selection')
    ensure_reopened(state, candidate)
    s = initialize(state)
    s.update(selected=candidate, working=candidate)
    state['active_candidate'] = candidate
    return dict(candidate=candidate, integrity='valid', reason=reason, accepted=False)


def begin(config, state, candidate, reason, *, refresh_depth=None):
    from . import coverage_dispatch
    require_valid(state, candidate)
    s = initialize(state)
    if s['active_episode'] is not None:
        ensure_reopened(state, candidate)
        return s['episodes'][s['active_episode']]
    limit = config.get('max_refinement_rounds')
    if limit is not None and len(s['episodes']) >= limit: raise ValueError('Authorized episode budget exhausted')
    if not isinstance(reason, str) or not reason.strip(): raise ValueError('Describe the repair purpose')
    row = dict(id=len(s['episodes']), baseline=candidate, reason=reason, status='active',
               started_at=time.time(), attempts=[], revisions=[], targets=[],
               baseline_rois=copy.deepcopy(s['evidence'].get(candidate,{}).get('baseline_rois',{})))
    queue = state.get('coverage_queues', {}).get(candidate)
    exhausted = queue is not None and queue['cursor'] == len(queue['groups'])
    if (s['episodes'] or exhausted) and not config.get('_material_return') and not state.get('coverage_assignment'):
        if s['episodes']:
            snapshot_queue(row, candidate, queue)
            if refresh_depth:
                refresh_depth(candidate)
        if candidate in state.get('coverage_queues', {}):
            coverage_dispatch.reopen(state, candidate, row)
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
    snapshots = row.pop('queue_snapshots', {})
    if status == 'aborted':
        select(state, row['baseline'], reason)
        for path, queue in snapshots.items():
            if queue is None:
                state.get('coverage_queues', {}).pop(path, None)
            else:
                state['coverage_queues'][path] = queue
    elif snapshots.get(row['baseline']) is not None:
        row['prior_dispositions'] = snapshots[row['baseline']]['dispositions']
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
        if assignment and (scope.get('structural') or scope.get('remove')):
            raise ValueError('A coverage worker cannot submit structural edits or remove roots')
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
        if assignment and (altered | set(report['changed_ids'])) - set(assignment) - set(scope.get('add', [])):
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

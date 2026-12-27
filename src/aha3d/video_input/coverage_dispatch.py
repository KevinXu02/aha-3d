"""One isolated geometry controller per assigned group."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, CancelledError, ThreadPoolExecutor, wait
from copy import deepcopy
import fcntl
from itertools import combinations
from pathlib import Path
import os
import runpy
import shutil
import subprocess
import sys
from threading import Event, Lock, Thread
import uuid

from aha3d.engine.budget import BudgetStop, TokenBudgetStop
from aha3d.engine.decision import AuthenticationRequired, PendingDecision, PermissionDenied, RESUMABLE_STOPS
from aha3d.io import read, write
from aha3d.oss_config import DEFAULT_PARALLEL_WORKERS
from aha3d.owned_process import _communicate, _stop, cancel_event, interruptible_signals
from aha3d.runtime import try_file_locks
from . import authoring_handoff, coverage_queue
from . import refinement_session as session, repair_priorities, source_inventory


def _parent_diagnostics(refinement, parent, ids):
    # Historical images remain native read-only references, outside the child's receipt ledger.
    index = {}
    history = list(refinement.get('evidence_history', []))
    current = refinement.get('evidence', {}).get(parent, {})
    if current.get('result') and (not history or history[-1]['result'] != current['result']):
        history.append(dict(candidate=parent, result=current['result']))
    for evidence in reversed(history):
        if len(index) == len(ids):
            break
        result = read(evidence['result'])
        for row in result['objects']:
            for i in set(row.get('object_ids', [row['id']])).intersection(ids):
                index.setdefault(i, dict(candidate=evidence['candidate'], unit=row['id'], slots=row['slots'],
                                         details=row['details'], image=row['images'][0] if row['images'] else None))
    return index


def seed(host, parent, ids, instructions=()):
    host_q = host['coverage_queues'][parent]
    q = deepcopy(host_q)
    q.update(groups=[ids], cursor=0, last_closed_episode=None, closed_episodes={},
             dispositions={}, needs_decision=list(ids), working_parent=parent)
    round_number = len(host['refinement_session']['episodes'])
    brief = (f'Round {round_number} re-audit. Recheck every assigned root, including prior acceptances. '
             'Start with unresolved issues, missing details and X-ray offsets.' if round_number >= 2 else
             'Round 1. Align positions, footprints and heights before closing.')
    brief += (' For major furniture, doors, appliances and edits, match calibrated quick_review X-rays to source photos '
              'within ~3–5 px across complementary views. Check silhouettes, structural corners, drawer/panel gaps, '
              'profiles, legs, rims and orientation. Fix or flag visible offsets >5 px. Workbench pairs alone can hide shifts. '
              'Check the paired signed depth error map for gradients from depth or rotation errors and white-rimmed '
              'patches (>= +80 mm) that may indicate missing foreground. '
              'Add clearly missing nonstructural objects visible in your assigned zone using edit_scope.add and add_objects. '
              'Include source_slots and a short observation on each added declaration when available.')
    state = dict(control_policy=session.POLICY, decision_prefix='action_' + uuid.uuid4().hex[:12],
                 candidates=[parent], delivered_receipts={}, receipts=[], next_turn=0, findings=[],
                 pending_receipt=None, observation=None, repairs=0, coverage_assignment=ids,
                 parent_instructions=[brief, *instructions], coverage_queues={parent: q}, source_inventory=deepcopy(host['source_inventory']),
                 object_audit={parent: deepcopy(host['object_audit'].get(parent, {}))},
                 inventory_support=deepcopy(host.get('inventory_support', {})))
    audit = state['object_audit'][parent]
    rows = audit.get('objects', {})
    state['parent_findings'] = {i: {k: rows[i][k] for k in ('status', 'reason') if k in rows[i]}
                                for i in ids if i in rows and rows[i].get('status') != 'pending'}
    depths = repair_priorities.routed(host, parent)
    for i in ids:
        if round_number >= 2 and i in host_q['dispositions']:
            state['parent_findings'].setdefault(i, {})['prior_dispositions'] = host_q['dispositions'][i]
        if i in host_q.get('priorities', {}):
            state['parent_findings'].setdefault(i, {})['priority'] = host_q['priorities'][i]
        if i in depths:
            state['parent_findings'].setdefault(i, {})['depth_priorities'] = [
                dict(depths[i], finding='Model surface in a signed depth residual region')]
        deferred = [dict(issue=d['issue'], reason=d['reason']) for d in host_q['dispositions'].get(i, {}).values()
                    if d['status'] == 'deferred']
        if deferred:
            state['parent_findings'].setdefault(i, {})['deferred'] = deferred
    audit['objects'] = {i: dict(status='pending', placement=row.get('placement', {})) for i, row in rows.items()}
    record = read(parent)
    s = host['refinement_session']
    if projection := host.get('inventory_views', {}).get(record['candidate_id']):
        state['inventory_views'] = {record['candidate_id']: projection}
    state['assignment_scripts'] = authoring_handoff.scripts_for_assignment(s['revisions'], parent, ids)
    state['parent_diagnostics'] = _parent_diagnostics(s, parent, ids)
    session.register(state, parent, status='valid')
    session.begin({}, state, parent, 'Review assigned coverage group')
    return state


SEVERE_PENETRATION_M = 0.02


def groups(config, request, queue):
    start = queue['cursor']
    remaining = [(index, ids) for index, ids in enumerate(queue['groups'][start:], start) if ids]
    if not remaining:
        raise ValueError('Coverage queue is exhausted')
    count = request.get('groups')
    if 'groups' in request and (type(count) is not int or count < 1):
        raise ValueError('groups must be a positive integer')
    return remaining[:count]


class PendingChild(PendingDecision):
    def __init__(self, message):
        RuntimeError.__init__(self, message)


def saved_result(out):
    for name in ('geometry_result.json', 'geometry_partial.json'):
        if (out/name).exists():
            result = read(out/name)
            if result.get('worker_terminal'):
                if result.get('resource_stop') in RESUMABLE_STOPS:
                    thread = out / 'decisions/thread.json'
                    calls = read(thread)['calls'] if thread.is_file() else []
                    if calls and calls[-1]['status'] == 'retry_authorized':
                        # Retire the old stop under the dispatch lock before the retry can itself be interrupted.
                        (out / name).rename(out / f'{name}.retry-{uuid.uuid4().hex}')
                        return None
                return result
    return None


def _raise_stop(result):
    """Propagate terminal stops even when replaying a previously saved worker result."""
    reason = result.get('resource_stop')
    if reason == 'cancelled':
        raise CancelledError()
    for error in (PermissionDenied, AuthenticationRequired, TokenBudgetStop, BudgetStop):
        if reason == error.resource_stop:
            raise error(result.get('stop_reason') or reason)


def _startup_failure(out, result, parent):
    thread_path = out / 'decisions' / 'thread.json'
    if (not result or result.get('candidate') not in (None, parent)
            or not (out / 'geometry_partial.json').is_file() or not thread_path.is_file()):
        return None
    thread = read(thread_path)
    calls = thread['calls']
    if thread.get('transport') == 'acp':
        attempts = [attempt for call in calls for attempt in call['attempts']]
        if not thread['thread'] and attempts and all(a.get('startup_failed') for a in attempts):
            return thread
        return None
    if thread['thread'] or any(a.get('completed') or a.get('turn_id') for call in calls for a in call['attempts']):
        return None
    # Geometry can turn a DecisionError into a partial without setting worker_failed.
    errors = [result.get('stop_reason', ''), *(p.get('error', '') for call in calls for p in call.get('payloads', []))]
    if any(marker in error for error in errors if isinstance(error, str) and error for marker in (
            'codex app-server exited', 'codex app-server closed its',
            'codex app-server did not answer initialize', 'codex app-server did not answer thread/start',
            'No locks available (os error 37)')):
        return thread
    return None


def _reset_startup_failure(out, retry_path, retry):
    thread_path = out / 'decisions' / 'thread.json'
    for name in retry['reset_calls']:
        attempt_dir = thread_path.parent / name
        if attempt_dir.is_dir():
            shutil.rmtree(attempt_dir)
    thread_path.unlink(missing_ok=True)
    write(out / 'agent_state.json', retry['initial_state'], compact=True)
    (out / 'geometry_partial.json').unlink(missing_ok=True)
    write(retry_path, dict(startup_retries=retry['startup_retries']))


def _prefetch_parent(config, host, parent, batch, cancel):
    from . import coverage_conversation, fixed_inputs, reconstruction_scripts

    data = fixed_inputs.load_inputs(config['frames'], config['cameras'])
    record = read(parent)
    assigned = {i for _, ids in batch for i in ids}
    diagnostics = _parent_diagnostics(host['refinement_session'], parent, assigned)
    slots = []
    for _, ids in batch:
        state = dict(host, coverage_assignment=ids, parent_diagnostics=diagnostics)
        _, selected = coverage_conversation.assignment_source_slots(config, state, data, record)
        slots.extend(selected)
    if slots and not cancel.is_set():
        counts = Counter(slots)
        ordered_slots = sorted(dict.fromkeys(slots), key=lambda slot: -counts[slot])
        preview = runpy.run_path(str(reconstruction_scripts.BUILTINS/'preview_compare.py'))
        preview['prefetch_candidate'](config, data, parent, ordered_slots, cancel=cancel)


def dispatch(config, host, parent, batch, folder, root, instructions=()):
    if not batch:
        return []
    config = dict(config, max_refinement_rounds=1, coverage_mode='agent')
    code = Path(__file__).resolve().parents[3]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(code/'src'), str(code), os.environ.get('PYTHONPATH', '')]))
    if config.get('_preview_cache'):
        env['AHA3D_PREVIEW_CACHE'] = str(config['_preview_cache'])

    parent_cancel = cancel_event.get()
    if parent_cancel and parent_cancel.is_set():
        raise CancelledError()
    cancel = Event()
    jobs_lock = Lock()
    jobs = [None] * len(batch)

    def cancel_queued():
        with jobs_lock:
            cancel.set()
            for job in jobs:
                if job is not None:
                    job.cancel()

    def worker(item):
        if cancel.is_set():
            raise CancelledError()
        index, ids = item
        out = folder / f'group_{index}'
        try:
            with try_file_locks([(out / '.dispatch.lock', fcntl.LOCK_EX)]) as locks:
                if locks is None:
                    return None  # A surviving child owns this group. Retry outside the pool.
                return run_group(index, ids, out, locks[0].fileno())
        except (PermissionDenied, AuthenticationRequired):
            cancel_queued()
            raise
        except (OSError, ValueError, KeyError) as error:
            return dict(index=index, ids=ids, directory=str(out), status='failed', reason=str(error), usage={})
        except BaseException:
            cancel_queued()
            raise

    def run_group(index, ids, out, ownership):
        # Serialize admission with cancel_queued(). Admitted groups run concurrently.
        with jobs_lock:
            if cancel.is_set():
                raise CancelledError()
        row = dict(index=index, ids=ids, directory=str(out))
        if (out/'.agent.lock').exists():
            raise PendingChild(f'Coverage child lock at {out}; inspect its owner before resume')
        state_path = out / 'agent_state.json'
        if not state_path.exists():
            state = seed(host, parent, ids, instructions)
            source_inventory.persist(state, out)
            write(state_path, state, compact=True)
        retry_path = out / 'startup_retry.json'
        retry = read(retry_path) if retry_path.exists() else dict(startup_retries=0)
        if 'reset_calls' in retry:
            _reset_startup_failure(out, retry_path, retry)
        result = saved_result(out)
        while True:
            if result:
                _raise_stop(result)
            startup_failure = _startup_failure(out, result, parent)
            if startup_failure is not None and retry['startup_retries'] == 0:
                if 'initial_state' not in retry:
                    retry['initial_state'] = seed(host, parent, ids, instructions)
                retry.update(startup_retries=1,
                             reset_calls=[Path(call['directory']).name for call in startup_failure['calls']])
                # Commit the reset intent before changing any worker state.
                write(retry_path, retry, compact=True)
                _reset_startup_failure(out, retry_path, retry)
                with (out/'worker.log').open('a') as log:
                    log.write('\nRetrying coverage worker after agent startup failure.\n')
                if cancel.wait(3):
                    raise CancelledError()
                result = None
            if result is not None:
                break
            if not retry_path.exists():
                retry['initial_state'] = read(state_path)
                write(retry_path, retry, compact=True)
            config_path = out/'worker_config.json'
            # Choose effort once. Geometry freezes the config in binding.json before opening the thread.
            if not config_path.exists():
                units = host.get('coverage_queues', {}).get(parent, {}).get('furniture_units', ())
                furniture = {i for unit in units for i in unit}
                worker_config = dict(config, **config.get('workers', {}))
                if config.get('workers'):
                    # The worker starts with a verified parent and its own conversation.
                    worker_config['geometry_agent_mode'] = 'separate'
                worker_config.pop('_preview_cache', None)  # A resumed wave borrows the current coordinator's cache.
                if furniture.isdisjoint(ids):
                    small_effort = worker_config.get('small_object_reasoning_effort')
                    if small_effort is not None:
                        worker_config['reasoning_effort'] = small_effort
                    elif worker_config.get('reasoning_effort', 'high') in ('high', 'xhigh'):
                        worker_config['reasoning_effort'] = 'medium'
                write(config_path, worker_config)
            with (out/'worker.log').open('a') as log:
                # The child retains ownership if its dispatcher dies before .agent.lock is created.
                command = [config['runtime']['python'], '-m', __name__, str(out), str(root)]
                with subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT,
                                      pass_fds=(ownership,), start_new_session=True) as proc:
                    try:
                        _communicate(proc, None, None, cancel)
                    except BaseException:
                        _stop(proc, grace=5)
                        raise
            if proc.returncode == 130:
                raise CancelledError()
            if proc.returncode == 75 or (out/'.agent.lock').exists():
                raise PendingChild(f'Resume coverage child at {out}; see worker.log')
            result = saved_result(out)
            if result is None:
                return dict(row, status='failed', reason=f'Worker exit {proc.returncode}; see worker.log', usage={})
        queue = result.get('coverage_queue', {})
        if (result.get('coverage_group_closed') and not result.get('stop_reason') and not result.get('worker_failed')
                and result.get('handoff', {}).get('integrity') == 'valid'
                and result['handoff']['accounting']['episodes_completed'] == 1
                and queue.get('cursor') == 1 and all(queue['dispositions'].get(i) for i in ids)):
            assigned = queue['groups'][0]
            return dict(row, ids=assigned, status='closed', candidate=result['candidate'], usage=result['usage'],
                        dispositions={i: queue['dispositions'][i] for i in assigned})
        return dict(row, status='failed' if result.get('worker_failed') or startup_failure else 'open',
                    reason=result.get('stop_reason', 'Group was not closed'),
                    usage=result.get('usage', {}))

    def submit(positions):
        for position in positions:
            with jobs_lock:
                if cancel.is_set():
                    break
                job = pool.submit(worker, batch[position])
                jobs[position] = job
                pending[job] = position

    def log_prefetch_failure(error):
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with (folder/'preview_prefetch.log').open('a') as log:
                log.write(f'{type(error).__name__}: {error}\n')
        except OSError:
            pass  # The wave can still report its own worker results.

    def prefetch():
        token = cancel_event.set(cancel)
        try:
            _prefetch_parent(config, host, parent, batch, cancel)
        except CancelledError:
            pass
        except Exception as error:
            log_prefetch_failure(error)
        finally:
            cancel_event.reset(token)

    workers = min(config.get('parallel_workers', DEFAULT_PARALLEL_WORKERS), len(batch))
    with interruptible_signals(), ThreadPoolExecutor(max_workers=workers) as pool:
        prefetch_thread = None
        try:
            if config.get('_preview_cache'):
                thread = Thread(target=prefetch, name='preview-prefetch', daemon=True)
                try:
                    thread.start()
                    prefetch_thread = thread
                except RuntimeError as error:
                    log_prefetch_failure(error)
            pending = {}
            deferred = []
            submit(sorted(range(len(batch)), key=lambda position: -len(batch[position][1])))
            while pending:
                if parent_cancel and parent_cancel.is_set():
                    raise CancelledError()
                done, _ = wait(pending, timeout=0.1 if parent_cancel else None, return_when=FIRST_COMPLETED)
                # Fatal workers signal cancellation before publishing their exception.
                if cancel.is_set():
                    break
                for job in done:
                    position = pending.pop(job)
                    if job.result() is None:
                        deferred.append(position)
                if deferred and len(pending) < workers and not cancel.wait(0.1):
                    submit(deferred)
                    deferred.clear()

            # Resolve failures in batch order, independently of completion order.
            rows = []
            cancellation = None
            for job in jobs:
                if job is None:
                    continue
                try:
                    rows.append(job.result())
                except CancelledError as error:
                    # A cancelled slot can precede the fatal worker in batch order.
                    cancellation = error
            if cancellation is not None:
                raise cancellation
            return rows
        finally:
            cancel_queued()
            if prefetch_thread is not None:
                prefetch_thread.join()


def _closed_rows(rows, shell):
    # Assigned roots are disjoint, but workers can discover the same new ID.
    claimed = set(shell)
    for row in rows:
        if row['status'] != 'closed':
            continue
        ids = [i for i in row['ids'] if i not in claimed]
        if ids:
            claimed.update(ids)
            yield dict(row, ids=ids)


def merge_request(parent, rows, data):
    from . import agent_tools, refinement_workflow as workflow
    record = agent_tools.candidate(parent, data)
    declarations = {obj['id']: obj for obj in record['objects']}
    replacements = []
    targets = []
    additions = []
    for row in _closed_rows(rows, workflow.shell_ids(record)):
        ids = row['ids']
        targets.extend(i for i in ids if i in declarations)
        if row['candidate'] != parent:
            child = agent_tools.candidate(row['candidate'], data)
            for obj in child['objects']:
                if obj['id'] not in ids:
                    continue
                if obj['id'] in declarations:
                    declarations[obj['id']] = obj
                else:
                    additions.append(obj)
            replacements.append((child['scene'], ids))
    scope = dict(targets=targets)
    if additions:
        scope['add'] = [obj['id'] for obj in additions]
    return dict(candidate=parent, scene=record['scene'], objects=[*declarations.values(), *additions],
                edit_scope=scope), replacements


def summarize(rows):
    summary = []
    for row in rows:
        item = {k: v for k, v in row.items() if k not in ('dispositions', 'usage')}
        counts = Counter(d['status'] for issues in row.get('dispositions', {}).values() for d in issues.values())
        summary.append(dict(item, dispositions=dict(counts)))
    return summary


def round_target_sets(state, candidate):
    """Return the pending editable roots and the roots requiring review each round."""
    q = state['coverage_queues'][candidate]
    editable = q['effort'].keys()
    pending = {i for group in q['groups'][q['cursor']:] for i in group}
    issues = {i for i, row in state.get('object_audit', {}).get(candidate, {}).get('objects', {}).items()
              if row.get('status') == 'issue'}
    for identity, finding in state.get('concerns', {}).items():
        if finding.get('status') != 'resolved' or finding.get('resolved_on') != candidate:
            issues.update(finding.get('object_ids') or [identity])
    deferred = {i for i, decisions in q['dispositions'].items() if any(d['status'] == 'deferred' for d in decisions.values())}
    contact, deep = set(), set()
    for code, a, b, depth in q['measurements']:
        if code in ('penetration', 'surface_overlap'):
            contact.update((a, b))
        if code == 'penetration' and depth is not None and abs(depth) >= SEVERE_PENETRATION_M:
            deep.update((a, b))
    return editable & pending, editable & (issues | deep | (deferred & contact))


def boundary_roots(state, candidate, units, persistent):
    entry = state.get('depth_routing', {}).get(candidate, {})
    depths = repair_priorities.routed(state, candidate)
    required = set(persistent)
    scored = []
    usable = 'room_table' in entry or any(slot['available'] for slot in entry.get('slots', {}).values())
    for unit in units:
        if not usable:
            required.update(unit)
            continue
        hits = [i for i in unit if i in depths]
        if persistent.intersection(unit):
            required.update(hits)
        elif hits:
            scored.append((-max(depths[i]['score'] for i in hits), hits))
    for _, hits in sorted(scored)[:4]:
        required.update(hits)
    return required


def reopen(state, candidate, episode):
    """Reopen the whole scene once per later episode. Keep endpoint obligations separate."""
    q = state['coverage_queues'][candidate]
    if q.get('reopened_episode') == episode['id']:
        return
    record = read(candidate)
    cursor = q['cursor']
    tail = q['groups'][cursor:]
    pending, persistent = round_target_sets(state, candidate)
    depths = repair_priorities.routed(state, candidate)
    if episode['id'] >= 1:
        required = boundary_roots(state, candidate, q['furniture_units'], persistent)
        # One hop only. Include a target's support, not every prop resting on that support.
        partners = {q['support'][i][2] for i in required}
        for code, a, b, _ in q['measurements']:
            if code == 'penetration' and (a in required or b in required):
                partners.update((a, b))
        required.update(partners.intersection(coverage_queue.cluster_context(q, required)))
        if candidate == episode['baseline']:
            episode['required_roots'] = sorted(required)
        session.snapshot_queue(episode, candidate, q)
        ids = set(q['effort'])
        q.update(cursor=0, working_parent=candidate, last_closed_episode=None,
                 reopened_episode=episode['id'], required_roots=sorted(required),
                 reopened=sorted(ids), needs_decision=sorted(ids),
                 parallel_reaudit='parallel_workers' in state, unreviewed=sorted(pending | (ids - q['dispositions'].keys())))
        q['priorities'] = coverage_queue.priorities(state, q, depths)
        boxes = coverage_queue._bounds(record, session.require_valid(state, candidate))
        q['groups'] = coverage_queue.draft(ids, q, boxes, depths=depths)
        coverage_queue.remap_seams(q)
        return
    if 'parallel_workers' in state:
        coverage_queue.expand_units(persistent, q['clusters'])
    ids = persistent - pending
    if not ids:
        ordered = coverage_queue.order_groups(tail, q, depths)
        if ordered == tail:
            return None
        session.snapshot_queue(episode, candidate, q)
        q['groups'][cursor:] = ordered
        coverage_queue.remap_seams(q)
        return

    session.snapshot_queue(episode, candidate, q)
    boxes = coverage_queue._bounds(record, session.require_valid(state, candidate))
    groups = coverage_queue.draft(ids | pending, q, boxes, depths=depths)
    q['groups'] = [[i for i in g if i not in ids] for g in q['groups'][:cursor]] + groups
    q['needs_decision'] = sorted(set(q['needs_decision']) | ids)
    q['reopened'] = sorted(set(q.get('reopened', [])) | ids)
    coverage_queue.remap_seams(q)


def _merge_additions(state, record, closed, report, measurements):
    """Report possible duplicates and transfer evidence only for adopted additions."""
    added = set(report['added_ids'])
    owners = {i: row for row in closed for i in row['ids']}
    added.intersection_update(owners)
    entries = state['source_inventory']['objects']
    mapped = {i for key, entry in entries.items() for i in entry.get('model_root_ids', [key])}
    observations = []
    for obj in record['objects']:
        i = obj['id']
        if i not in added or i in mapped or i in entries:
            continue
        decisions = owners[i]['dispositions'][i].values()
        note = obj.get('observation') or next((d['reason'] for d in decisions if d.get('reason')), '')
        row = {k: obj[k] for k in ('id', 'name', 'semantic_class') if k in obj}
        if source_inventory.valid_slots(obj.get('source_slots')):
            row['source_slots'] = obj['source_slots']
        if isinstance(obj.get('region'), str):
            row['region'] = obj['region']
        observations.append(dict(row, observation=note, status='observed' if obj.get('observation') else 'uncertain'))
    if observations:
        source_inventory.update(state, dict(upsert=observations))
    # A new root can also duplicate an existing root assigned to a sibling.
    pairs = {(a, b) for code, a, b, _ in measurements if code == 'penetration'
             and (a in added or b in added) and a in owners and b in owners}
    boxes = {i: report['world_aabbs'][i]['after'] for i in added if report['world_aabbs'][i]['after']}
    for a, b in combinations(sorted(boxes), 2):
        (lo, hi), (low, high) = boxes[a], boxes[b]
        if all(max(x, y) < min(u, v) for x, y, u, v in zip(lo, low, hi, high)):
            pairs.add((a, b))
    overlaps = [dict(endpoints=[a, b], groups=[owners[a]['index'], owners[b]['index']])
                for a, b in sorted(pairs) if owners[a]['index'] != owners[b]['index']]
    return dict(added_ids=sorted(added), possible_duplicates=overlaps)


def apply(state, candidate, record, rows):
    from .refinement_workflow import shell_ids
    revision = session.require_valid(state, candidate)
    basis = read(revision['dispatch_plan'])['queue']
    state.setdefault('coverage_queues', {}).setdefault(revision['parent'], basis)
    closed = list(_closed_rows(rows, shell_ids(record)))
    owner_baselines = {}
    for row in closed:
        terminal = read(Path(row['directory']) / 'agent_state.json')['coverage_queues'][row['candidate']]
        baseline = dict(ids=set(row['ids']), support=terminal['support'],
                        measurements={(code, a, b): depth for code, a, b, depth in terminal['measurements']})
        owner_baselines.update(dict.fromkeys(baseline['ids'], baseline))
    q, reopened = coverage_queue.refresh_with_owners(state, candidate, record, dispatch_basis=basis,
                                                    owner_baselines=owner_baselines)
    additions = _merge_additions(state, record, closed, revision['change_report'], q['measurements'])
    prefix = [[i for i in group if i not in reopened] for group in q['groups'][:q['cursor']]]
    retained = {i for group in prefix for i in group}
    prefix.extend([i for i in row['ids'] if i not in retained and i not in reopened]
                  for row in closed if not retained.issuperset(row['ids']))

    needs_decision = (set(q['needs_decision']) - owner_baselines.keys()) | reopened
    pending = {i for group in q['groups'][q['cursor']:] for i in group if i not in owner_baselines} | reopened
    open_groups = [row['ids'] for row in rows if row['status'] != 'closed']
    q['groups'] = prefix + coverage_queue.draft(
        pending, q, coverage_queue._bounds(record, revision), open_groups=open_groups,
        depths=repair_priorities.routed(state, candidate))
    q['cursor'] = len(prefix)
    if closed:
        q['last_closed_episode'] = session.initialize(state)['active_episode']
        q['closed_episodes'].update(dict.fromkeys(owner_baselines.keys() - reopened, q['last_closed_episode']))
    parent_decisions = state['coverage_queues'][revision['parent']]['dispositions']
    for row in closed:
        for i in row['ids']:
            decisions = row['dispositions'][i]
            q['dispositions'].setdefault(i, {}).update(
                (issue, dict(d, candidate=candidate)) for issue, d in decisions.items()
                if parent_decisions.get(i, {}).get(issue) == basis['dispositions'].get(i, {}).get(issue))
    q['needs_decision'] = sorted(needs_decision)
    q['reopened'] = sorted(set(q.get('reopened', [])) | reopened)
    coverage_queue.remap_seams(q)
    revision['dispatch_applied'] = True
    q['working_parent'] = candidate
    session.select(state, candidate, 'Retain verified coverage merge')
    return dict(status='coverage_dispatched', candidate=candidate, groups=summarize(rows), seams=q['seams'],
                cursor=q['cursor'], assigned=coverage_queue.current(q), **additions)


if __name__ == '__main__':
    from . import agent_geometry
    out = Path(sys.argv[1])
    try:
        with interruptible_signals():
            agent_geometry.run(read(out/'worker_config.json'), out, Path(sys.argv[2]))
    except (CancelledError, KeyboardInterrupt):
        sys.exit(130)
    except PendingDecision as error:
        print(error, flush=True)
        sys.exit(75)

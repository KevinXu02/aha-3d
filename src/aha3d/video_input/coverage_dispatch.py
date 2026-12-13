"""One isolated geometry controller per assigned group."""
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, CancelledError, ThreadPoolExecutor, wait
from copy import deepcopy
import fcntl
from pathlib import Path
import os
import runpy
import shutil
import subprocess
import sys
from threading import Event, Lock, Thread
import time
import uuid

from aha3d.engine.decision import PendingDecision
from aha3d.io import read, write
from aha3d.owned_process import cancel_event
from aha3d.runtime import try_file_locks
from . import authoring_handoff, coverage_queue, diagnostic_schedule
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
    state = dict(control_policy=session.POLICY, decision_prefix='action_' + uuid.uuid4().hex[:12],
                 candidates=[parent], delivered_receipts={}, receipts=[], next_turn=0, findings=[],
                 pending_receipt=None, observation=None, repairs=0, coverage_assignment=ids,
                 parent_instructions=list(instructions), coverage_queues={parent: q}, source_inventory=deepcopy(host['source_inventory']),
                 object_audit={parent: deepcopy(host['object_audit'].get(parent, {}))},
                 inventory_support=deepcopy(host.get('inventory_support', {})))
    audit = state['object_audit'][parent]
    rows = audit.get('objects', {})
    state['parent_findings'] = {i: {k: rows[i][k] for k in ('status', 'reason') if k in rows[i]}
                                for i in ids if i in rows and rows[i].get('status') != 'pending'}
    depths = repair_priorities.routed(host, parent)
    for i in ids:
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


WORKERS = 12
SEVERE_PENETRATION_M = 0.02


def groups(config, request, queue):
    start = queue['cursor']
    furniture = {i for unit in queue['furniture_units'] for i in unit}
    remaining = [(index, ids) for index, ids in enumerate(queue['groups'][start:], start) if ids]
    if not remaining:
        raise ValueError('Coverage queue is exhausted')
    count = request.get('groups')
    if 'groups' in request and (type(count) is not int or count < 1):
        raise ValueError('groups must be a positive integer')
    clutter = furniture.isdisjoint(remaining[0][1])
    # A batch shares one parent. Stop at the first phase change even after a repartition.
    batch = []
    for index, ids in remaining[:count]:
        if furniture.isdisjoint(ids) != clutter:
            break
        batch.append((index, ids))
    return batch


class PendingChild(PendingDecision):
    def __init__(self, message):
        RuntimeError.__init__(self, message)


def saved_result(out):
    for name in ('geometry_result.json', 'geometry_partial.json'):
        if (out/name).exists():
            result = read(out/name)
            if result.get('worker_terminal'):
                return result
    return None


def _startup_failure(out, result, parent):
    thread_path = out / 'decisions' / 'thread.json'
    if (not result or result.get('candidate') not in (None, parent)
            or not (out / 'geometry_partial.json').is_file() or not thread_path.is_file()):
        return None
    thread = read(thread_path)
    calls = thread['calls']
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

    cancel = Event()
    stop_launching = Event()
    jobs_lock = Lock()
    jobs = [None] * len(batch)

    def cancel_queued():
        with jobs_lock:
            stop_launching.set()
            cancel.set()
            for job in jobs:
                if job is not None:
                    job.cancel()

    def worker(item):
        if stop_launching.is_set():
            raise CancelledError()
        index, ids = item
        out = folder / f'group_{index}'
        try:
            with try_file_locks([(out / '.dispatch.lock', fcntl.LOCK_EX)]) as locks:
                if locks is None:
                    return None  # A surviving child owns this group. Retry outside the pool.
                return run_group(index, ids, out, locks[0].fileno())
        except (OSError, ValueError, KeyError) as error:
            return dict(index=index, ids=ids, directory=str(out), status='failed', reason=str(error), usage={})
        except BaseException:
            cancel_queued()
            raise

    def run_group(index, ids, out, ownership):
        # Serialize admission with cancel_queued(). Admitted groups run concurrently.
        with jobs_lock:
            if stop_launching.is_set():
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
                    log.write('\nRetrying coverage worker after app-server startup failure.\n')
                time.sleep(3)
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
                worker_config = dict(config)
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
                proc = subprocess.run([config['runtime']['python'], '-m', __name__, str(out), str(root)],
                                      cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=(ownership,))
            if proc.returncode == 75 or (out/'.agent.lock').exists():
                raise PendingChild(f'Resume coverage child at {out}; see worker.log')
            result = saved_result(out)
            if result is None:
                return dict(row, status='failed', reason=f'Worker exit {proc.returncode}; see worker.log', usage={})
        queue = result.get('coverage_queue', {})
        if (result.get('coverage_group_closed') and not result.get('stop_reason')
                and result['handoff']['accounting']['episodes_completed'] == 1
                and queue.get('cursor') == 1 and all(queue['dispositions'].get(i) for i in ids)):
            return dict(row, status='closed', candidate=result['candidate'], usage=result['usage'],
                        dispositions={i: queue['dispositions'][i] for i in ids})
        return dict(row, status='failed' if result.get('worker_failed') or startup_failure else 'open',
                    reason=result.get('stop_reason', 'Group was not closed'),
                    usage=result.get('usage', {}))

    def submit(positions):
        for position in positions:
            with jobs_lock:
                if stop_launching.is_set():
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

    workers = min(WORKERS, len(batch))
    with ThreadPoolExecutor(max_workers=workers) as pool:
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
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                # Fatal workers signal cancellation before publishing their exception.
                if stop_launching.is_set():
                    break
                for job in done:
                    position = pending.pop(job)
                    if job.result() is None:
                        deferred.append(position)
                if deferred and len(pending) < workers and not stop_launching.wait(0.1):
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


def merge_request(parent, rows, data):
    from . import agent_tools, refinement_workflow as workflow
    record = agent_tools.candidate(parent, data)
    declarations = {obj['id']: obj for obj in record['objects']}
    structural = set(workflow.shell_ids(record))
    replacements = []
    targets = []
    for row in rows:
        if row['status'] != 'closed':
            continue
        ids = [i for i in row['ids'] if i not in structural]
        targets.extend(ids)
        if row['candidate'] != parent and ids:
            child = agent_tools.candidate(row['candidate'], data)
            declarations.update((obj['id'], obj) for obj in child['objects'] if obj['id'] in ids)
            replacements.append((child['scene'], ids))
    return dict(candidate=parent, scene=record['scene'], objects=list(declarations.values()),
                edit_scope=dict(targets=targets)), replacements


def summarize(rows):
    summary = []
    for row in rows:
        item = {k: v for k, v in row.items() if k not in ('dispositions', 'usage')}
        counts = Counter(d['status'] for issues in row.get('dispositions', {}).values() for d in issues.values())
        summary.append(dict(item, dispositions=dict(counts)))
    return summary


def _pack_repairs(ids, links, open_rows, tail, furniture_units=(), *, centers=None, penetrations=frozenset(),
                  depths=None, kinds=None):
    """Pack larger components first, breaking ties by refreshed queue order."""
    neighbors = defaultdict(set)
    for a, b in links:
        neighbors[a].add(b)
        neighbors[b].add(a)

    # A partial assignment stays together, including when one of its roots needs a furniture repair.
    pending = set(ids).union(*open_rows, *tail)
    furniture = {i for unit in furniture_units for i in unit} & pending
    focused = []
    if furniture:
        for unit in [*furniture_units, *open_rows]:
            members = [i for i in unit if i in pending]
            for a, b in zip(members, members[1:]):
                neighbors[a].add(b)
                neighbors[b].add(a)
        units = [unit for unit in coverage_queue.connected_components(pending, neighbors, key=str)
                 if furniture.intersection(unit)]
        focused = [piece for unit in coverage_queue._pack_furniture(units, centers or {}, penetrations, furniture_units, kinds)
                   for piece in coverage_queue.split_large(unit)]
        assigned = {i for unit in focused for i in unit}
        ids = [i for i in ids if i not in assigned]
        open_rows = [g for g in open_rows if assigned.isdisjoint(g)]
        tail = [[i for i in group if i not in assigned] for group in tail]
        tail = [g for g in tail if g]

    order = {root: n for n, root in enumerate(ids)}
    components = [piece for unit in coverage_queue.connected_components(ids, neighbors, key=order.__getitem__)
                  for piece in coverage_queue.split_large(unit)]
    packed = []
    for unit in sorted(components, key=len, reverse=True):
        for group in packed:
            if len(group) + len(unit) <= coverage_queue.GROUP_SIZE:
                group.extend(unit)
                break
        else:
            packed.append(unit)

    open_rows = [piece for group in open_rows for piece in coverage_queue.split_large(group)]
    compact = []
    for group in (piece for row in tail for piece in coverage_queue.split_large(row)):
        host = next((g for g in compact if len(g) + len(group) <= coverage_queue.GROUP_SIZE), None)
        if host is None:
            compact.append(group)
        else:
            host.extend(group)
    tail = compact

    # Fit a small remainder into the first open group with room, or schedule
    # it last so full assignments run first.
    if packed and len(packed[-1]) <= coverage_queue.GROUP_SIZE // 2:
        remainder = packed.pop()
        for group in (*open_rows, *tail):
            if len(group) + len(remainder) <= coverage_queue.GROUP_SIZE:
                group[:0] = remainder
                break
        else:
            tail.append(remainder)
    return coverage_queue.order_groups(focused + open_rows + packed + tail, furniture_units, penetrations, depths or {})


def round_target_sets(state, candidate, record):
    """Return the pending editable roots and the roots requiring review each round."""
    from . import refinement_workflow as workflow
    q = state['coverage_queues'][candidate]
    editable = {o['id'] for o in record['objects']} - set(workflow.shell_ids(record))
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
    slots = state.get('depth_routing', {}).get(candidate, {}).get('slots', {})
    depths = repair_priorities.routed(state, candidate)
    required = set(persistent)
    scored = []
    usable = any(slot['available'] for slot in slots.values())
    for unit in units:
        if persistent.intersection(unit) or not usable:
            required.update(unit)
        elif hits := [depths[i]['score'] for i in unit if i in depths]:
            scored.append((-max(hits), sorted(unit)))
    for _, unit in sorted(scored)[:4]:
        required.update(unit)
    return required


def reopen(state, candidate, episode):
    """Draft the next episode from its open tail and current revision's repair targets."""
    q = state['coverage_queues'][candidate]
    record = read(candidate)
    cursor = q['cursor']
    tail = q['groups'][cursor:]
    pending = {i for group in tail for i in group}
    _, persistent = round_target_sets(state, candidate, record)
    required = persistent
    if episode.get('id') != 0:
        required = boundary_roots(state, candidate, q['furniture_units'], persistent)
        episode['required_roots'] = sorted(required)
    ids = required - pending
    depths = repair_priorities.routed(state, candidate)
    objects = {o['id']: o for o in record['objects']}
    rows = state.get('object_audit', {}).get(candidate, {}).get('objects', {})
    pairs = {(code, a, b): depth for code, a, b, depth in q['measurements']}
    if not ids:
        penetrations = coverage_queue.penetration_roots(objects, rows, pairs)
        ordered = coverage_queue.order_groups(tail, q['furniture_units'], penetrations, depths)
        if ordered == tail:
            return None
        previous_q = deepcopy(q)
        q['groups'][cursor:] = ordered
        coverage_queue.remap_seams(q)
        return previous_q

    previous_q = deepcopy(q)
    centers = coverage_queue._centers(record, session.require_valid(state, candidate))
    preferred = {i: n for n, group in enumerate(tail) for i in group}
    groups = coverage_queue._draft(ids | pending, objects, rows, centers, pairs, preferred, furniture=q['furniture_units'], depths=depths)
    q['groups'] = [[i for i in g if i not in ids] for g in q['groups'][:cursor]] + groups
    q['needs_decision'] = sorted(set(q['needs_decision']) | ids)
    q['reopened'] = sorted(set(q.get('reopened', [])) | ids)
    coverage_queue.remap_seams(q)
    return previous_q


def apply(state, candidate, record, rows):
    from . import refinement_workflow as workflow
    revision = session.require_valid(state, candidate)
    basis = read(revision['dispatch_plan'])['queue']
    state.setdefault('coverage_queues', {}).setdefault(revision['parent'], basis)
    closed = [row for row in rows if row['status'] == 'closed']
    owner_baselines = {}
    for row in closed:
        terminal = read(Path(row['directory']) / 'agent_state.json')['coverage_queues'][row['candidate']]
        baseline = dict(ids=set(row['ids']), support=terminal['support'],
                        measurements={(code, a, b): depth for code, a, b, depth in terminal['measurements']})
        owner_baselines.update(dict.fromkeys(baseline['ids'], baseline))
    q, reopened = coverage_queue.refresh_with_owners(state, candidate, record, dispatch_basis=basis,
                                                    owner_baselines=owner_baselines)
    prefix = [[i for i in group if i not in reopened] for group in q['groups'][:q['cursor']]]
    retained = {i for group in prefix for i in group}
    prefix.extend([i for i in row['ids'] if i not in retained and i not in reopened]
                  for row in closed if not retained.issuperset(row['ids']))

    shell = set(workflow.shell_ids(record))
    needs_decision = (set(q['needs_decision']) - owner_baselines.keys()) | reopened
    links = [(a, b) for code, a, b, _ in q['measurements']
             if code == 'penetration' and a in needs_decision and b in needs_decision
             and a not in shell and b not in shell]
    repair_ids = reopened.union(i for edge in links for i in edge)
    open_rows = []
    for row in rows:
        if row['status'] != 'closed':
            ids = [i for i in row['ids'] if i not in retained]
            if not ids:
                continue
            if repair_ids.isdisjoint(ids):
                open_rows.append(ids)
            else:
                # Keep a failed/partial assignment together with its repair.
                repair_ids.update(ids)
                links.extend(zip(ids, ids[1:]))
    dispatched = {i for row in rows for i in row['ids']}
    tail = [[i for i in group if i not in dispatched and i not in repair_ids]
            for group in q['groups'][q['cursor']:]]
    repairs = [i for group in q['groups'] for i in group if i in repair_ids]
    objects = {o['id']: o for o in record['objects']}
    kinds = {i: diagnostic_schedule.kind(obj) for i, obj in objects.items()}
    audit = state.get('object_audit', {}).get(candidate, {}).get('objects', {})
    pairs = [(code, a, b) for code, a, b, _ in q['measurements']]
    penetrations = coverage_queue.penetration_roots(objects, audit, pairs)
    q['groups'] = prefix + _pack_repairs(repairs, links, open_rows, [g for g in tail if g], q['furniture_units'],
                                         centers=coverage_queue._centers(record, revision),
                                         penetrations=penetrations, depths=repair_priorities.routed(state, candidate),
                                         kinds=kinds)
    q['cursor'] = len(prefix)
    if closed:
        q['last_closed_episode'] = session.initialize(state)['active_episode']
        q['closed_episodes'].update(dict.fromkeys(owner_baselines.keys() - reopened, q['last_closed_episode']))
    parent_decisions = state['coverage_queues'][revision['parent']]['dispositions']
    for row in closed:
        for i, decisions in row['dispositions'].items():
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
                cursor=q['cursor'], assigned=coverage_queue.current(q))


if __name__ == '__main__':
    from . import agent_geometry
    out = Path(sys.argv[1])
    try:
        agent_geometry.run(read(out/'worker_config.json'), out, Path(sys.argv[2]))
    except PendingDecision as error:
        print(error, flush=True)
        sys.exit(75)

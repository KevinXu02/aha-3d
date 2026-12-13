"""Keyframe-view work while the video appearance controller waits for an agent decision.

The fixed controller waits for every agent decision in fixed_appearance.Stage.ask, the single hook point
(`decision_wait`). Meanwhile independent CPU and GPU workers on the job loop (aha3d.jobs, shared with the texture
lanes and keyframe views) each run the first ready producer in their queue:

- every wait: bake the original view and inventory the texture-only keyframes on the CPU;
- a lighting review: render the planned regions of the lighting guesses, newest fit first;
- a lighting selection: finish inventories and regions for the winner while the texture apply runs;
- a texture review: prepare the stage input's remaining regional comparisons.

The main flow claims each view and reuses its bake, inventory and regional receipts. Prefetch writes
producer outputs and fixed/prefetch.json. Only the main flow registers state and reports.

Exclusion. Tasks only enter views without `state.json`. view_state() claims a view before it makes its state
(`claim`): queued tasks of the view are cancelled, running tasks are awaited, and no task enters the view
afterwards. Every process a task starts is killed JOB_TIMEOUT after its start (300 s,
about ten times a keyframe-view job; owned_process.time_limit, its process-group kill); waiting for a GPU job place
held by other rooms does not count. GPU jobs keep the lock files
(run_gpu_blender); a task starts only while a job place of this room's GPU is available, and a speculative one
requires both an idle GPU and a free render lock.

Stop rule. An answer cancels queued tasks and lets running tasks finish in the background. A lighting
selection queues its follow-up behind running work in each lane. A claim waits for tasks of its view.
Stage close or an ordinary API error waits for both lanes. After MAX_FAILURES consecutive task failures
(two by default), prefetching is disabled for the rest of the run. A successful task resets the failure count.

Not prefetched: score rows. A task could score one finished candidate render per view through the unchanged
evaluate_crop_packet (its packet from metric_cache.packet_paths, regions from the baseline's metric_inventory),
whose `views/sNN/metrics/by_candidate` rows the compare then reuses; it would be queued in follow_up() after the
render tasks, once the streaming scorer of R1 settles how scorer processes take the GPU. Joint-fit passes are
not guessed: their cache is keyed by name, so a wrong guess would block the main flow.
"""
import asyncio
import atexit
import collections
import os
from pathlib import Path
import sys
import threading
import time
import weakref

from aha3d import jobs
from aha3d.io import now, read, write
from aha3d.owned_process import time_limit
from aha3d.runtime import GpuBusyError

JOB_TIMEOUT = 300.
MAX_FAILURES = 2
POLL = 2.

_LIVE = weakref.WeakSet()
_LIVE_LOCK = threading.Lock()


def claim(key):
    """The main flow takes over KEY (a keyframe-view directory) from every live prefetcher."""
    with _LIVE_LOCK:
        live = list(_LIVE)
    for prefetch in live:
        prefetch.claim(key)


def note_region_use(path, slot, name, used):
    """Record whether the main flow used the prefetched receipt on its first request."""
    async def note(live):
        for worker in live:
            row = worker._rows.get('s%02d/regions_%s' % (slot, name))
            if row and row.get('output') == str(path) and row.get('adopted') is None:
                row['adopted'] = used
    with _LIVE_LOCK:
        live = list(_LIVE)
    if live:
        jobs.run(note(live))


class Task:
    """One producer call: IDENTITY names its outputs, KEY the view it writes into. READY() is checked right
    before it starts. True starts it, False skips it, None defers it until a wake or poll.
    FUTURE (on the job loop) is set when the task is planned."""

    def __init__(self, identity, key, produce, *, lane='gpu', ready=None, speculative=False, info=None):
        self.lane = lane
        self.identity, self.key, self.produce, self.ready = identity, str(key), produce, ready
        self.speculative, self.info, self.future = speculative, dict(info or {}), None


class Prefetch:
    """One worker per lane on the job loop (aha3d.jobs), with one future per identity across lanes.
    State changes only on the loop. The main flow's calls (plan, claim, get, stop) run there with jobs.run."""

    def __init__(self, record=None, *, timeout=JOB_TIMEOUT, poll=None, adopted=None, max_failures=MAX_FAILURES):
        self.record = Path(record) if record else None
        self.timeout, self.adopted = float(timeout), adopted
        self.poll = POLL if poll is None else poll
        self.max_failures = max(1, int(max_failures))
        self._consecutive_failures = 0
        self._queue = {'cpu': [], 'gpu': []}
        self._tasks = {}
        self._taking = collections.Counter()
        self._claimed = set()
        self._running = {}
        self._follow_after_spec = {}
        self._stopped = False
        self._wake = {lane: asyncio.Event() for lane in self._queue}
        self._workers = {}
        self._worker = None  # Shared join future, resolved when the last lane exits.
        self.disabled = None
        earlier = read(self.record) if self.record and self.record.exists() else {}
        self._rows = earlier.get('tasks', {})
        for row in self._rows.values():
            if row.get('status') in ('queued', 'running'):
                # A stopped run leaves no receipt for unfinished work; the main flow redoes it.
                row.update(status='abandoned', reason='the run stopped before this task finished')
        self._sessions = earlier.get('sessions', []) + [dict(pid=os.getpid(), started_at=now())]
        with _LIVE_LOCK:
            _LIVE.add(self)

    # ---------- main flow

    def plan(self, tasks, label):
        """Replace both queues by TASKS in lane order. A task produced or running keeps its future."""
        jobs.run(self._plan(list(tasks), label))

    def claim(self, key):
        """Hand KEY to the main flow: its queued tasks are cancelled, running tasks are awaited
        (each process is killed after the job timeout) and no task of KEY starts afterwards."""
        jobs.run(self._claim(str(key)))

    def get(self, identity, produce):
        """A finished result is used; a running task is awaited; a task not started is cancelled. Without a result
        (not started, failed, or killed late by the job timeout) PRODUCE() makes it in the main flow."""
        found = jobs.run(self._take(identity))
        if found is not None:
            return found[0]
        try:
            return produce()
        finally:
            jobs.run(self._finish_take(identity))

    def stop(self, join=True):
        """No new task starts; queued tasks are cancelled; JOIN waits for both workers."""
        jobs.run(self._stop(join))

    def close(self, join=True):
        self.stop(join)
        with _LIVE_LOCK:
            _LIVE.discard(self)

    def alive(self):
        return bool(self._workers)

    # ---------- on the job loop

    def _enqueue(self, task, label, position):
        task.future = asyncio.get_running_loop().create_future()
        self._tasks[task.identity] = task
        lane = task.lane
        self._queue[lane].insert(position, task)
        if not self._workers:
            self._worker = asyncio.get_running_loop().create_future()
        if lane not in self._workers:
            self._workers[lane] = asyncio.create_task(self._work(lane))
        self._rows[task.identity] = dict(task.info, key=task.key, speculative=task.speculative, wait=label,
                                         status='queued', queued_at=now())

    def _cancel_queued(self, reason):
        self._follow_after_spec.clear()
        for queue in self._queue.values():
            for task in queue:
                if task.future.cancel():
                    self._row(task, status='cancelled', reason=reason)
            queue.clear()
        self._poke()

    async def _plan(self, tasks, label):
        if self.disabled:
            return
        self._cancel_queued('replaced by the queue of ' + label)
        self._stopped = False
        for task in tasks:
            if task.key in self._claimed or task.identity in self._taking:
                continue
            position = len(self._queue[task.lane])
            old = self._tasks.get(task.identity)
            if old is not None and not old.future.cancelled():
                if old is self._running.get(old.lane) and old.speculative and not task.speculative:
                    # Reserve its place in this plan only if the running guess skips.
                    self._follow_after_spec[old.identity] = (task, label, position)
                continue
            self._enqueue(task, label, position)
        self._save()

    async def _claim(self, key):
        self._claimed.add(key)
        running = []
        for task in self._tasks.values():
            if task.key != key or task.future.done():
                continue
            self._follow_after_spec.pop(task.identity, None)
            if self._cancel(task):
                self._row(task, status='cancelled', reason='the main flow reached this view first')
            else:
                running.append(task.future)
        self._poke()
        if running:
            await asyncio.wait(running)  # failed or killed: the main flow produces it

    async def _take(self, identity):
        """On a miss, leave the identity reserved until get() finishes producing it."""
        self._taking[identity] += 1
        try:
            self._follow_after_spec.pop(identity, None)
            task = self._tasks.get(identity)
            if task is None:
                return None
            if self._cancel(task):
                self._row(task, status='cancelled', reason='requested by the main flow before it started')
                return None
            await asyncio.wait([task.future])
            if task.future.cancelled() or task.future.exception() is not None:
                return None
            self._row(task, adopted=True)
            result = task.future.result()
        except BaseException:
            await self._finish_take(identity)
            raise
        await self._finish_take(identity)
        return (result,)

    async def _finish_take(self, identity):
        self._taking[identity] -= 1
        if not self._taking[identity]:
            del self._taking[identity]

    async def _stop(self, join):
        self._stopped = True
        self._cancel_queued('the answer arrived')
        if join and self._worker is not None:
            await asyncio.wait([self._worker])
        self._save(adoption=join)

    async def _disable(self, reason):
        self.disabled = self.disabled or reason[:1000]
        self._save()

    def _cancel(self, task):
        """Cancel TASK unless it is running or done; whether it was cancelled now."""
        if task is self._running.get(task.lane) or not task.future.cancel():
            return False
        self._poke()
        return True

    def _pending(self, identity):
        task = self._tasks.get(identity)
        return task is not None and not task.future.done()

    def _poke(self):
        for wake in self._wake.values():
            wake.set()

    def _halted(self, task):
        return self._stopped or self.disabled or task.key in self._claimed or task.future.cancelled()

    def _fail(self, task, exc, started=None):
        self._consecutive_failures += 1
        seconds = time.monotonic() - started if started is not None else 0.
        self._row(task, status='failed', error=str(exc)[:2000], finished_at=now(), seconds=round(seconds, 3))
        task.future.set_exception(exc)
        task.future.exception()  # retrieved: the main flow produces it
        if self._consecutive_failures >= self.max_failures:
            self.disabled = '%s: %s: %s' % (task.identity, type(exc).__name__, str(exc)[:500])
            self._cancel_queued('prefetch disabled after consecutive failures')

    def _next_ready(self, queue):
        """Leave waiting tasks in place. Scan without yielding so a replan cannot change their futures."""
        for task in queue.copy():
            if self._halted(task):
                queue.remove(task)
                if self._cancel(task):
                    self._row(task, status='cancelled', reason='stopped before it started')
                continue
            try:
                verdict = True if task.ready is None else task.ready()
            except Exception as exc:
                queue.remove(task)
                self._fail(task, exc)
                self._poke()
                self._save_progress()
                if self.disabled:
                    break
                continue
            if verdict is None:
                continue
            queue.remove(task)
            if verdict:
                return task
            self._cancel(task)
            self._row(task, status='skipped', reason='outputs exist, view has state or baseline is missing')
        return None

    async def _work(self, lane):
        queue, wake = self._queue[lane], self._wake[lane]
        try:
            while queue:
                wake.clear()
                task = self._next_ready(queue)
                if task is None:
                    if not queue:
                        break
                    try:
                        await asyncio.wait_for(wake.wait(), self.poll)
                    except TimeoutError:
                        pass
                    continue
                started = None
                try:
                    self._running[lane] = task
                    self._row(task, status='running', started_at=now())
                    self._save()
                    started = time.monotonic()
                    result = await jobs.blocking(self._produce, task)
                except Exception as exc:
                    if task.speculative and isinstance(exc, GpuBusyError):
                        self._row(task, status='skipped', reason=str(exc), finished_at=now())
                        task.future.cancel()
                        follow = self._follow_after_spec.get(task.identity)
                        if follow is not None:
                            self._enqueue(*follow)
                        continue
                    self._fail(task, exc, started)
                else:
                    self._consecutive_failures = 0
                    seconds = time.monotonic() - started
                    self._row(task, status='done', finished_at=now(), seconds=round(seconds, 3),
                              output=None if result is None else str(result))
                    task.future.set_result(result)
                finally:
                    self._running[lane] = None
                    if not task.future.done():
                        task.future.cancel()
                    self._follow_after_spec.pop(task.identity, None)
                    self._poke()
                    self._save_progress()
        finally:
            del self._workers[lane]
            if not self._workers:
                self._worker.set_result(None)
                self._worker = None
            self._save_progress()

    def _produce(self, task):
        token = time_limit.set(self.timeout)
        try:
            return task.produce()
        finally:
            time_limit.reset(token)

    # ---------- record

    def _row(self, task, **fields):
        self._rows.setdefault(task.identity, dict(task.info, key=task.key, speculative=task.speculative)).update(fields)

    def _save_progress(self):
        try:
            self._save()
        except Exception:
            pass  # A record write during cleanup must not strand the rest of the queue.

    def _save(self, adoption=False):
        if self.record is None:
            return
        if adoption and self.adopted is not None:
            for row in self._rows.values():
                try:
                    row['adopted'] = self.adopted(row)
                except Exception as exc:  # telemetry only
                    row['adopted'] = None
                    row['adoption_error'] = str(exc)[:500]
        rows = self._rows.values()
        done = [r for r in rows if r.get('status') == 'done']
        summary = dict(tasks=len(self._rows), done=len(done),
                       adopted=sum(1 for r in done if r.get('adopted')),
                       speculative_done=sum(1 for r in done if r.get('speculative')),
                       speculative_adopted=sum(1 for r in done if r.get('speculative') and r.get('adopted')),
                       seconds_done=round(sum(r.get('seconds', 0) for r in done), 1),
                       seconds_adopted=round(sum(r.get('seconds', 0) for r in done if r.get('adopted')), 1),
                       **{status: sum(1 for r in rows if r.get('status') == status)
                          for status in ('cancelled', 'skipped', 'failed', 'abandoned')},
                       disabled=self.disabled)
        write(self.record, dict(schema_version=1, summary=summary, sessions=self._sessions, tasks=self._rows))


@atexit.register
def _close_all():
    # The job loop and its step threads are daemons: an interpreter exit never waits for the queue, and the
    # processes its tasks own die with this process.
    with _LIVE_LOCK:
        live = list(_LIVE)
    for prefetch in live:
        prefetch.stop(join=False)


# ---------- the controller hook

def decision_wait(stage, name, ask):
    """ASK() (the decision call of STAGE.ask) with keyframe-view prefetch during the wait."""
    if _answered(stage.thread, name):
        return ask()
    prefetch = _prefetcher(stage)
    try:
        prefetch.plan(view_tasks(stage, name), name)
    except Exception as exc:  # prefetch never changes the decision
        _disable(prefetch, 'planning %s: %s: %s' % (name, type(exc).__name__, exc))
    try:
        answer = ask()
    except BaseException as exc:
        # An interrupted run does not wait; its owned processes die with it.
        prefetch.stop(join=isinstance(exc, Exception))
        raise
    prefetch.stop(join=False)
    try:
        follow = follow_up(stage, name, answer)
        if follow:
            prefetch.plan(follow, name + ' answer')
    except Exception as exc:
        _disable(prefetch, 'follow-up of %s: %s: %s' % (name, type(exc).__name__, exc))
    return answer


def close(stage):
    """End STAGE's prefetch: wait for both workers, unless the run is being interrupted."""
    prefetch = getattr(stage, '_prefetch', None)
    if prefetch is not None:
        error = sys.exc_info()[1]
        prefetch.close(join=error is None or isinstance(error, Exception))


def _prefetcher(stage):
    prefetch = getattr(stage, '_prefetch', None)
    if prefetch is None:
        prefetch = Prefetch(Path(stage.work) / 'fixed' / 'prefetch.json', timeout=JOB_TIMEOUT, adopted=adopted)
        stage._prefetch = prefetch
    return prefetch


def _disable(prefetch, reason):
    prefetch.stop(join=False)
    jobs.run(prefetch._disable(reason))


def _answered(thread, name):
    """A validated decision returns without a wait (a resumed run)."""
    calls = (getattr(thread, 'state', None) or {}).get('calls', [])
    return any(call.get('name') == name and call.get('status') == 'validated' for call in calls)


def _view(config, slot):
    from aha3d.video_input import appearance as backend
    return backend._work(config) / 'views' / ('s%02d' % slot)


def _baseline(stage, state, slot, speculative):
    from aha3d.video_input import appearance as backend
    work = _view(stage.config, slot)
    def ready():
        return not ((work / 'state.json').exists() or (work / 'backend' / 'baseline').exists())
    if not ready():
        return None
    root, config = stage.root, stage.config
    return Task('s%02d/baseline' % slot, work, lambda: backend.prefetch_view(root, config, state, slot, render=False),
                lane='cpu', ready=ready, speculative=speculative, info=dict(kind='baseline', slot=slot, name='original'))


def _regions(stage, state, slot, name, speculative):
    from aha3d.video_input import appearance as backend
    root, config = stage.root, stage.config
    if speculative:
        config = dict(config, _cuda_require_idle=True)
    work = _view(config, slot)
    receipt = work / 'regions' / name / 'regions.json'
    authored = state['candidates'][name]['provenance'].get('authored_view')
    if authored and slot == authored['slot'] and authored['candidate']['item'].get('render'):
        return None
    def finished():
        return (work / 'state.json').exists() or receipt.exists()
    if finished():
        return None
    def ready():
        if finished():
            return False
        identity = 's%02d/baseline' % slot
        if stage._prefetch._pending(identity):
            return None
        baseline = stage._prefetch._tasks.get(identity)
        if baseline is not None and not baseline.future.cancelled() and baseline.future.exception() is not None:
            return False
        if not (work / 'backend' / 'baseline' / 'selected.json').exists():
            return False
        return gpu_ready(config, speculative)
    return Task('s%02d/regions_%s' % (slot, name), work, lambda: backend.prefetch_regions(root, config, state, slot, name),
                lane='gpu', ready=ready, speculative=speculative,
                info=dict(kind='regions', slot=slot, name=name, master_file=state['candidates'][name]['scene_file']))


def lighting_guesses(state):
    """The lighting review's possible winners, most likely first: the newest fit (it won 17 of 25 recorded
    reviews), the incumbent (the rest), then the other selectable candidates."""
    from aha3d.video_input import appearance as backend
    incumbent = backend.lighting_incumbent(state)
    allowed = backend.fitted_lighting(state) or [incumbent]
    newest = 'lighting_%d_fit' % state['agent']['applied'].get('lighting', 0)
    order = [newest, incumbent, *sorted(allowed, reverse=True)]
    return [n for n in dict.fromkeys(order) if n in allowed and n in state['candidates']]


def view_tasks(stage, name):
    """The queue of decision NAME's wait: certain work first, then guesses, most likely first."""
    from aha3d.video_input import appearance as backend
    config, state = stage.config, stage.state()
    plan = backend._plan(config)
    slots = [s for s in backend.texture_views(plan) if s not in backend.lighting_views(plan)]
    review = name.startswith('d_texture_review_')
    tasks = [_baseline(stage, state, slot, review) for slot in slots]
    if name.startswith('d_lighting_review_'):
        for guess in lighting_guesses(state):
            tasks += [_regions(stage, state, slot, guess, True) for slot in slots]
    elif review:
        try:
            start = backend.image_agent.stage_input(state, 'texture')
        except backend.AgentError:
            start = None
        if start in state['candidates']:
            tasks += [_regions(stage, state, slot, start, True) for slot in slots]
    return [task for task in tasks if task is not None]


def follow_up(stage, name, answer):
    """Certain work an answer fixes: the selected lighting winner's texture-keyframe views (and the original
    views left over), rendered while the main flow selects and applies the first texture proposal."""
    if not name.startswith('d_lighting_review_') or not isinstance(answer, dict) or answer.get('action') != 'select':
        return []
    config, state = stage.config, stage.state()
    winner = answer.get('select_id')
    if winner not in state['candidates']:
        return []
    from aha3d.video_input import appearance as backend
    plan = backend._plan(config)
    slots = [s for s in backend.texture_views(plan) if s not in backend.lighting_views(plan)]
    tasks = [_baseline(stage, state, slot, False) for slot in slots]
    tasks += [_regions(stage, state, slot, winner, False) for slot in slots]
    return [task for task in tasks if task is not None]


def adopted(row):
    """Whether the main flow's view state uses the output of task ROW: True, False (it made its own), or None
    (the view or the candidate is not in a state yet)."""
    if row.get('status') != 'done' or not row.get('output'):
        return None
    path = Path(row['key']) / 'state.json'
    if not path.exists():
        return None
    output = Path(row['output'])
    if row.get('kind') == 'baseline':
        return (read(path).get('baseline') or {}).get('inventory_full') == str(output / 'inventory.json')
    if row.get('kind') == 'regions' and row.get('adopted'):
        return (output == path.parent / 'regions' / row['name'] / 'regions.json' and output.is_file()
                and read(output).get('master_file') == row['master_file'])
    return row.get('adopted')


# ---------- GPU admission

def gpu_ready(config, speculative):
    """True when a GPU can admit the job, or when an idle GPU is available for speculative work.
    Always true on a CPU-only runtime: its jobs wait for a CPU job place (run_gpu_blender)."""
    from aha3d.runtime import (
        _workbench_idle, cuda_admission_modes, cuda_job_locks, gpu_choices, gpu_render_lock, try_file_locks,
    )
    gpus = gpu_choices(config['runtime'])
    lock = config.get('gpu_lock')
    if speculative and not lock:
        return not gpus
    modes = cuda_admission_modes(gpus)
    if not lock or not modes:
        return True
    gpus = list(modes)
    if '{gpu}' not in str(lock):
        gpus = gpus[:1]
    places = int(config.get('gpu_job_places', config['runtime'].get('gpu_job_places', 3)))
    for gpu in gpus:
        base = Path(gpu_render_lock(lock, gpu))
        exclusive = speculative or modes[gpu] != 'Default'
        candidates = (None,) if exclusive or places <= 1 else range(places)
        for place in candidates:
            with try_file_locks(cuda_job_locks(base, exclusive=exclusive, place=place)) as streams:
                if streams is not None and (not speculative or _workbench_idle(lock, gpu)):
                    return True
    return None

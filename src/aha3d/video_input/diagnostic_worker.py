"""One admitted Blender process for a complete diagnostic production call."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import json
import os
from pathlib import Path
import signal
import socket
import tempfile
import threading
import time

from aha3d import workbench_runtime
from aha3d.io import read, write
from aha3d.owned_process import cancel_event, interruptible_signals


@contextmanager
def socket_address(path):
    """Address a filesystem socket even when the Linux temporary directory has a long path."""
    if len(os.fsencode(path)) < 108:
        yield path
        return
    path = Path(path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        yield f'/proc/self/fd/{directory}/{path.name}'
    finally:
        os.close(directory)


class DiagnosticWorker:
    """Synchronous local RPC; the launcher owns one process-lifetime Vulkan place."""
    def __init__(self, config, out, *, env=None, borrowed=False, cancel=None):
        if config.get('workbench_device', 'gpu') != 'gpu':
            raise ValueError('The shared diagnostic worker requires GPU Workbench')
        self._created_at = time.monotonic()
        self._admitted_at = None
        self._ready_at = None
        self.config = dict(config)
        self._queue_timeout = self.config.get('diagnostic_worker_queue_timeout', self.config.get('blender_timeout', 2400))
        self._queue_deadline = self._created_at + self._queue_timeout
        self._cancel = cancel if cancel is not None else threading.Event()
        self.config['_diagnostic_cancel'] = self._cancel
        self.out = Path(out).resolve()
        self.out.mkdir(parents=True, exist_ok=False)
        self.log = self.out / 'blender.log'
        self._local = tempfile.TemporaryDirectory(prefix='aha3d-diagnostic-')
        self.scratch = Path(self._local.name)
        self.socket_path = str(self.scratch / 'worker.sock')
        self._ready_path = self.scratch / 'ready.json'
        self._failure_path = self.scratch / 'startup_failure.json'
        self.config['_workbench_session'] = self._session = dict(directory=str(self.out / 'gpu'))
        self.env = dict(os.environ if env is None else env)
        root = Path(__file__).resolve().parents[3]
        self.env['PYTHONPATH'] = os.pathsep.join([str(root / 'src'), str(root), self.env.get('PYTHONPATH', '')])
        self._done = threading.Event()
        self._error = None
        self._connection = None
        self._stream = None
        self._sequence = 0
        self._rpc_lock = threading.RLock()
        self._state = threading.Condition()
        self.retiring = False
        self._borrowers = [threading.current_thread()]  # Startup belongs to the first borrow.
        self._closing = False
        self._closed = False
        self.ready = None
        runtime = self.config['runtime']
        self.command = [str(runtime['blender']), '-b', '-t', str(runtime.get('threads', 4)),
                        '--disable-autoexec', '--python-exit-code', '1', '--python',
                        str(Path(__file__).with_name('diagnostic_worker_blender.py')),
                        '--', str(self.out / 'startup.json')]
        self._thread = threading.Thread(target=self._launch, name='diagnostic-blender', daemon=True)
        self._thread.start()
        try:
            self._connect()
        except BaseException:
            self.close(abort=True)
            raise
        if not borrowed and self._release():
            self.close(report_error=False)

    @property
    def binding(self):
        return self._session.get('binding')

    def _write_startup(self, _gpu, compute_mode):
        now = time.monotonic()
        if self._cancel.is_set() or now >= self._queue_deadline:
            raise TimeoutError('Diagnostic worker timed out waiting for GPU admission')
        self._admitted_at = now
        idle_timeout = self.config.get('blender_timeout', 2400)
        if compute_mode == 'Exclusive_Process':
            limit = 30 if self.config.get('_workbench_parallel_worker') else 300
            idle_timeout = min(idle_timeout, limit)
        spec = dict(socket=self.socket_path, ready=str(self._ready_path),
                    failure=str(self._failure_path), idle_timeout=idle_timeout)
        write(self.out / 'startup.json', spec)

    def _launch(self):
        token = cancel_event.set(self._cancel)
        try:
            options = dict(on_yield=self._on_yield) if self.config.get('_workbench_episode') else {}
            workbench_runtime.run(self.config, self.command, self.log, env=self.env,
                                  on_admitted=self._write_startup, **options)
        except BaseException as error:
            self._error = error
        finally:
            cancel_event.reset(token)
            self._done.set()

    def _on_yield(self):
        # The launcher joins the broker listener. Never wait for RPC or shutdown here.
        with self._state:
            if self.retiring:
                return
            self.retiring = True
            if self._in_use or self._closing:
                return
        threading.Thread(target=self.close, kwargs=dict(report_error=False),
                         name='diagnostic-retire', daemon=True).start()

    @property
    def _in_use(self):
        return len(self._borrowers)

    def _release(self):
        with self._state:
            self._borrowers.remove(threading.current_thread())
            if not self._in_use:
                self._state.notify_all()
            return self.retiring and not self._in_use

    def _retire(self, *, wait=False):
        with self._state:
            self.retiring = True
            if wait and threading.current_thread() not in self._borrowers:
                return self._state.wait_for(lambda: not self._in_use or self._closing)
            return not self._in_use

    @contextmanager
    def borrow(self):
        with self._state:
            # Nested calls can finish an existing borrow, but cannot revive it.
            borrower = threading.current_thread()
            if self._closing or self._done.is_set() or (self.retiring and borrower not in self._borrowers):
                raise RuntimeError('Diagnostic worker is closed; see ' + str(self.log)) from self._error
            self._borrowers.append(borrower)
        try:
            yield self
        finally:
            if self._release():
                self.close(report_error=False)

    def _connect(self):
        start_timeout = self.config.get('diagnostic_worker_start_timeout', 150)
        while True:
            ready = self._ready_path.exists()
            current = time.monotonic()
            admitted_at = self._admitted_at
            deadline = self._queue_deadline if admitted_at is None else admitted_at + start_timeout
            remaining = deadline - current
            if remaining <= 0:
                if admitted_at is None:
                    raise TimeoutError('Diagnostic worker queue wait timed out; see ' + str(self.log))
                raise TimeoutError('Diagnostic worker did not become ready; see ' + str(self.log))
            if admitted_at is not None and ready:
                self._ready_at = current
                break
            if self._failure_path.exists() or self._done.wait(min(.1, remaining)):
                # Blender may have written the failure and exited during the wait.
                if self._failure_path.exists():
                    raise RuntimeError('Diagnostic worker startup failed: ' + str(read(self._failure_path)))
                if isinstance(self._error, TimeoutError):
                    raise self._error
                raise RuntimeError('Diagnostic worker exited before readiness; see ' + str(self.log)) from self._error
        self.ready = read(self._ready_path)
        workbench_runtime.verify(self.ready, self.binding)
        if self.binding is None:
            raise RuntimeError('Diagnostic worker has no admitted GPU identity')
        self._connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._connection.settimeout(self.config.get('blender_timeout', 2400))
        with socket_address(self.socket_path) as address:
            self._connection.connect(address)
        self._stream = self._connection.makefile('rwb')
        self.ready['timing'] = self._timing()
        write(self.out / 'ready.json', self.ready)

    def _timing(self):
        queued = None if self._admitted_at is None else round(self._admitted_at - self._created_at, 3)
        startup = None if self._ready_at is None else round(self._ready_at - self._admitted_at, 3)
        return dict(queued_seconds=queued, startup_seconds=startup)

    def request(self, operation, payload):
        """Run a bound native operation, returning its existing JSON receipt."""
        with self._rpc_lock:
            if self._closing or self._done.is_set():
                raise RuntimeError('Diagnostic worker is closed; see ' + str(self.log)) from self._error
            self._sequence += 1
            message = dict(id=self._sequence, operation=operation, payload=payload)
            try:
                self._stream.write(json.dumps(message).encode() + b'\n')
                self._stream.flush()
                line = self._stream.readline()
                if not line:
                    raise RuntimeError('Diagnostic worker closed the RPC connection')
                response = json.loads(line)
                if response.get('id') != self._sequence:
                    raise RuntimeError('Diagnostic worker response identity differs')
            except BaseException:
                self.close(abort=True)
                raise
            if not response['ok']:
                raise RuntimeError('Diagnostic operation failed: ' + response['error'] + '; see ' + str(self.log))
            result = response['result']
            if result.get('renderer') is not None:
                try:
                    workbench_runtime.verify(result, self.binding)
                except Exception:
                    self.close(abort=True)
                    raise
            result['_diagnostic_worker'] = dict(pid=self.ready['pid'], request_id=self._sequence,
                log=str(self.log), scene_load_count=response['scene_load_count'], operation=operation)
            return result

    def _stop_owned_group(self):
        evidence = self.out / 'gpu'
        receipts = [self.log.with_suffix('.log.process.json')]
        try:
            receipts.extend(sorted(evidence.rglob('*.log.process.json')))
        except Exception:
            pass
        groups = []
        for path in receipts:
            try:
                receipt = read(path)
                if 'finished_at' in receipt:
                    continue
                pid = receipt['pid']
                if os.getpgid(pid) == pid:
                    os.killpg(pid, signal.SIGTERM)
                    groups.append(pid)
            except Exception:
                pass
        if groups and not self._done.wait(5):
            for pid in groups:
                try:
                    if os.getpgid(pid) == pid:
                        os.killpg(pid, signal.SIGKILL)
                except OSError:
                    pass

    def _abort(self):
        self._cancel.set()
        if self._closing and not self._done.is_set():
            self._stop_owned_group()

    @interruptible_signals(defer=True)
    def close(self, *, abort=False, report_error=True):
        if abort:
            self._abort()
        # Serialize through join and cleanup, including close from a failed request.
        with self._rpc_lock:
            with self._state:
                if self._closed:
                    return
                self._closing = True
                self._state.notify_all()
            try:
                abort = self._shutdown(abort)
            finally:
                # Admission belongs to the launcher until every probe/producer exits.
                if not self._done.is_set():
                    self._cancel.set()
                while not self._done.wait(.1):
                    self._stop_owned_group()
                self._thread.join()
                self._closed = True
            self._local.cleanup()
            write(self.out / 'session.json', dict(status='failed' if self._error or abort else 'closed',
                requests=self._sequence, ready=self.ready, binding=self.binding,
                error=repr(self._error) if self._error else None, log=str(self.log), timing=self._timing()))
            if self._error is not None and not abort and report_error:
                raise RuntimeError('Diagnostic Blender process failed; see ' + str(self.log)) from self._error

    def _shutdown(self, abort):
        if self._stream is not None and not abort and not self._done.is_set():
            try:
                self._stream.write(json.dumps(dict(id=0, operation='close', payload={})).encode()+b'\n')
                self._stream.flush()
            except (OSError, ValueError):
                abort = True
        if self._stream is not None:
            try:
                self._stream.close()
            except OSError:
                pass
        if self._connection is not None:
            try:
                self._connection.close()
            except OSError:
                pass
        if abort or not self._done.wait(15):
            self._cancel.set()
            self._stop_owned_group()
        return abort


_current_scope = ContextVar('diagnostic_episode', default=None)


class EpisodeWorkers:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.session = {}
        self.episode = None
        self.pending_baseline = None
        self.worker = None
        self._lock = threading.RLock()
        self._worker_lock = threading.Lock()
        self._starting_cancel = None
        self._pending_aborts = 0

    def close(self, *, abort=False, worker=None):
        # Startup and graceful close hold _lock. Signal them before waiting for it.
        scope_abort = abort and worker is None
        if worker is None:
            with self._worker_lock:
                if abort:
                    self._pending_aborts += 1
                    if self._starting_cancel is not None:
                        self._starting_cancel.set()
                worker = self.worker
        try:
            if worker is None:
                with self._lock:  # Wait for any startup in progress to publish its worker.
                    worker = self.worker
                if worker is None:
                    return
            if abort:
                worker._abort()
            elif not worker._retire(wait=True):
                # The caller owns a borrow. Its final release will close the worker.
                return
            with self._lock:
                worker.close(abort=abort, report_error=False)
                if self.worker is worker:
                    with self._worker_lock:
                        self.worker = None
        finally:
            if scope_abort:
                with self._worker_lock:
                    self._pending_aborts -= 1

    def live_worker(self, *, borrow=False):
        with self._lock:
            self.sync()
            worker = self.worker
            if worker is None:
                return None
            with worker._state:
                if not (worker.retiring or worker._closing or worker._done.is_set()):
                    if borrow:
                        worker._borrowers.append(threading.current_thread())
                    return worker
                if worker._in_use:
                    # A reentrant lookup cannot drain its own outer borrow.
                    return None
            self.close()

    def prepare_baseline(self, candidate):
        with self._lock:
            if self.session.get('active_episode') is None and self.pending_baseline != candidate:
                if self.worker is not None and self.worker._retire():
                    self.close()
                self.pending_baseline = candidate

    def sync(self):
        with self._lock:
            episode = self.session.get('active_episode')
            if episode != self.episode:
                adopting_baseline = (self.pending_baseline is not None and episode is not None
                                     and self.session['episodes'][episode]['baseline'] == self.pending_baseline)
                if not adopting_baseline and self.worker is not None and self.worker._retire():
                    self.close()
                self.pending_baseline = None
                self.episode = episode

    @contextmanager
    def borrow(self, config, env=None, *, create=True):
        with self._lock:
            worker = self.live_worker(borrow=True)
            if worker is None and create:
                if self.worker is not None:
                    raise ValueError('A diagnostic worker is already active')
                cancel = threading.Event()
                with self._worker_lock:
                    if self._pending_aborts:
                        raise TimeoutError('Diagnostic worker startup aborted')
                    self._starting_cancel = cancel
                try:
                    self.directory.mkdir(parents=True, exist_ok=True)
                    # Live logs belong outside immutable per-operation artifact receipts.
                    parent = tempfile.mkdtemp(prefix=f'episode-{self.episode}-', dir=self.directory)
                    if cancel.is_set():
                        raise TimeoutError('Diagnostic worker startup aborted')
                    worker = DiagnosticWorker(dict(config, _workbench_episode=True),
                                              Path(parent) / 'worker', env=env, borrowed=True, cancel=cancel)
                finally:
                    with self._worker_lock:
                        self._starting_cancel = None
                        self.worker = worker
        try:
            yield worker
        finally:
            with self._lock:
                if worker is not None and worker._release() and self.worker is worker:
                    self.close()


def active_episode():
    scope = _current_scope.get()
    return scope if scope is not None and (scope.session.get('active_episode') is not None or scope.pending_baseline is not None) else None


def episode_worker(config, *, create=True):
    """Reuse an enclosing start() borrow or protect a single episode RPC."""
    worker = config.get('_diagnostic_worker')
    if worker is not None:
        return worker.borrow()
    scope = active_episode()
    return scope.borrow(config, create=create) if scope is not None else nullcontext()


@contextmanager
def episode_scope(directory):
    scope = EpisodeWorkers(directory)
    with interruptible_signals():
        token = _current_scope.set(scope)
        try:
            yield scope
        finally:
            _current_scope.reset(token)
            scope.close()


@contextmanager
def start(config, out, *, env=None):
    """Borrow the active episode's worker or own a standalone worker for this call."""
    if config.get('_diagnostic_worker') is not None:
        raise ValueError('A diagnostic worker is already active')
    scope = active_episode()
    with interruptible_signals():
        context = scope.borrow(config, env) if scope is not None else nullcontext(DiagnosticWorker(config, out, env=env))
        with context as worker:
            config['_diagnostic_worker'] = worker
            try:
                yield worker
            except BaseException:
                if scope is not None:
                    scope.close(abort=True, worker=worker)
                else:
                    worker.close(abort=True)
                raise
            finally:
                config.pop('_diagnostic_worker', None)
                if scope is None and worker._retire():
                    worker.close()

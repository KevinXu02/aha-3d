"""One admitted Blender process for a complete diagnostic production call."""
from contextlib import contextmanager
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
from aha3d.owned_process import interruptible_signals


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
    def __init__(self, config, out, *, env=None):
        if config.get('workbench_device', 'gpu') != 'gpu':
            raise ValueError('The shared diagnostic worker requires GPU Workbench')
        self.config = dict(config)
        self._cancel = threading.Event()
        self.config['_diagnostic_cancel'] = self._cancel
        self.out = Path(out).resolve()
        self.out.mkdir(parents=True, exist_ok=False)
        self.log = self.out / 'blender.log'
        self._local = tempfile.TemporaryDirectory(prefix='aha3d-diagnostic-')
        self.scratch = Path(self._local.name)
        self.socket_path = str(self.scratch / 'worker.sock')
        self.config['_workbench_session'] = self._session = dict(directory=str(self.out / 'gpu'))
        self.env = dict(os.environ if env is None else env)
        root = Path(__file__).resolve().parents[3]
        self.env['PYTHONPATH'] = os.pathsep.join([str(root / 'src'), str(root), self.env.get('PYTHONPATH', '')])
        self._done = threading.Event()
        self._error = None
        self._connection = None
        self._stream = None
        self._sequence = 0
        self._lock = threading.Lock()
        self._closed = False
        self.ready = None
        runtime = self.config['runtime']
        spec = dict(socket=self.socket_path, ready=str(self.out / 'ready.json'),
                    failure=str(self.out / 'startup_failure.json'), idle_timeout=self.config.get('blender_timeout', 2400))
        write(self.out / 'startup.json', spec)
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

    @property
    def binding(self):
        return self._session.get('binding')

    def _launch(self):
        try:
            workbench_runtime.run(self.config, self.command, self.log, env=self.env)
        except BaseException as error:
            self._error = error
        finally:
            self._done.set()

    def _connect(self):
        timeout = self.config.get('diagnostic_worker_start_timeout', 150)
        deadline = time.monotonic() + timeout
        ready_path = self.out / 'ready.json'
        while not ready_path.exists():
            failure = self.out / 'startup_failure.json'
            if failure.exists():
                raise RuntimeError('Diagnostic worker startup failed: ' + str(read(failure)))
            if self._done.wait(.1):
                raise RuntimeError('Diagnostic worker exited before readiness; see ' + str(self.log)) from self._error
            if time.monotonic() >= deadline:
                raise TimeoutError('Diagnostic worker did not become ready; see ' + str(self.log))
        self.ready = read(ready_path)
        workbench_runtime.verify(self.ready, self.binding)
        if self.binding is None:
            raise RuntimeError('Diagnostic worker has no admitted GPU identity')
        self._connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._connection.settimeout(self.config.get('blender_timeout', 2400))
        with socket_address(self.socket_path) as address:
            self._connection.connect(address)
        self._stream = self._connection.makefile('rwb')
        write(self.out / 'ready.json', self.ready)

    def request(self, operation, payload):
        """Run a bound native operation, returning its existing JSON receipt."""
        with self._lock:
            if self._closed or self._done.is_set():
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
        logs = [self.log, self.out / 'gpu' / 'vulkan_devices.log',
                self.out / 'gpu' / 'nvml_devices.log']
        groups = []
        for log in logs:
            path = Path(str(log) + '.process.json')
            if not path.exists():
                continue
            receipt = read(path)
            if 'finished_at' in receipt:
                continue
            pid = receipt['pid']
            try:
                if os.getpgid(pid) == pid:
                    os.killpg(pid, signal.SIGTERM)
                    groups.append(pid)
            except ProcessLookupError:
                pass
        if groups and not self._done.wait(5):
            for pid in groups:
                try:
                    if os.getpgid(pid) == pid:
                        os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    @interruptible_signals(defer=True)
    def close(self, *, abort=False, report_error=True):
        if self._closed:
            return
        self._closed = True
        if abort:
            self._cancel.set()
        if self._stream is not None and not abort and not self._done.is_set():
            try:
                self._stream.write(json.dumps(dict(id=0, operation='close', payload={})).encode()+b'\n')
                self._stream.flush()
            except OSError:
                abort = True
        if self._stream is not None:
            try:
                self._stream.close()
            except OSError:
                pass
        if self._connection is not None:
            self._connection.close()
        if abort or not self._done.wait(15):
            self._cancel.set()
            self._stop_owned_group()
        # A startup probe can still be running before the producer log is created.
        # Keep the admission owner alive until that bounded probe/producer exits.
        while not self._done.wait(.1):
            self._stop_owned_group()
        self._thread.join()
        self._local.cleanup()
        write(self.out / 'session.json', dict(status='failed' if self._error or abort else 'closed',
            requests=self._sequence, ready=self.ready, binding=self.binding,
            error=repr(self._error) if self._error else None, log=str(self.log)))
        if self._error is not None and not abort and report_error:
            raise RuntimeError('Diagnostic Blender process failed; see ' + str(self.log)) from self._error


_current_scope = ContextVar('diagnostic_episode', default=None)


class EpisodeWorkers:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.session = {}
        self.episode = None
        self.pending_baseline = None
        self.worker = None

    def close(self, *, abort=False):
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.close(abort=abort, report_error=False)

    def live_worker(self):
        self.sync()
        if self.worker is not None and (self.worker._closed or self.worker._done.is_set()):
            self.close()
        return self.worker

    def prepare_baseline(self, candidate):
        if self.session.get('active_episode') is None and self.pending_baseline != candidate:
            self.close()
            self.pending_baseline = candidate

    def sync(self):
        episode = self.session.get('active_episode')
        if episode != self.episode:
            adopting_baseline = (self.pending_baseline is not None and episode is not None
                                 and self.session['episodes'][episode]['baseline'] == self.pending_baseline)
            if not adopting_baseline:
                self.close()
            self.pending_baseline = None
            self.episode = episode

    def get(self, config, env=None):
        if self.live_worker() is None:
            self.directory.mkdir(parents=True, exist_ok=True)
            # Live logs belong outside immutable per-operation artifact receipts.
            parent = tempfile.mkdtemp(prefix=f'episode-{self.episode}-', dir=self.directory)
            self.worker = DiagnosticWorker(dict(config, _workbench_episode=True), Path(parent) / 'worker', env=env)
        return self.worker


def active_episode():
    scope = _current_scope.get()
    return scope if scope is not None and (scope.session.get('active_episode') is not None or scope.pending_baseline is not None) else None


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
        worker = scope.get(config, env) if scope is not None else DiagnosticWorker(config, out, env=env)
        config['_diagnostic_worker'] = worker
        try:
            yield worker
        except BaseException:
            if scope is not None:
                scope.close(abort=True)
            else:
                worker.close(abort=True)
            raise
        finally:
            config.pop('_diagnostic_worker', None)
            if scope is None:
                worker.close()

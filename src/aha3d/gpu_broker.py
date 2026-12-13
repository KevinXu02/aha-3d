"""One local GPU admission queue per run. Each connected client owns at most one lease."""
from array import array
from collections import Counter, defaultdict, deque
from contextlib import ExitStack, contextmanager, suppress
import fcntl
from functools import partial
from itertools import count
import json
import os
from pathlib import Path
import select
import selectors
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from . import runtime

_ENV = 'AHA3D_GPU_BROKER'
_POLL = 0.25
_REQUEST_ERRORS = (ValueError, RuntimeError, TypeError, OverflowError, KeyError, AttributeError, IndexError)


def _read_boot_id() -> str | None:
    try:
        return Path('/proc/sys/kernel/random/boot_id').read_text().strip() or None
    except Exception:
        return None


_BOOT_ID = _read_boot_id()


class GpuBroker:
    """Publish a private socket to descendants for the lifetime of the run."""

    def __init__(self, log_path=None):
        self.log_path = log_path

    def start(self):
        # A job's TMPDIR can exceed the Unix socket path limit.
        self.directory = tempfile.TemporaryDirectory(prefix='aha3d-gpu-', dir='/tmp')
        self.path = str(Path(self.directory.name) / 'broker')
        self.previous = os.environ.get(_ENV)
        command = [sys.executable, '-m', 'aha3d.gpu_broker', self.path]
        if self.log_path is not None:
            command.append(str(self.log_path))
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True,
            env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1])))
        try:
            with self.process.stdout as ready:
                if not ready.readline():
                    raise RuntimeError(f'GPU broker failed to start at {self.path}')
            os.environ[_ENV] = self.path
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.previous is None:
            os.environ.pop(_ENV, None)
        else:
            os.environ[_ENV] = self.previous
        # EOF also shuts down the broker if the controller is killed.
        self.process.stdin.close()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.directory.cleanup()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()


def _line(**message):
    return (json.dumps(message) + '\n').encode()


def _listen(sock, data, on_yield):
    try:
        while b'\n' not in data:
            chunk = sock.recv(4096)
            if not chunk:
                return
            data += chunk
    except OSError:
        return
    if json.loads(data)['op'] == 'yield':
        on_yield()


def _request(sock, cleanup, gpus, cancel, **options):
    path = os.environ[_ENV]
    if cancel is not None and cancel.is_set():
        raise TimeoutError('GPU lease acquisition cancelled')
    devices = gpus() if callable(gpus) else gpus
    data = b''
    fds = array('i')
    try:
        sock.connect(path)
        sock.sendall(_line(op='acquire', gpus=devices, **options))
        while b'\n' not in data:
            if (cancel is not None or callable(gpus)) and not select.select([sock], [], [], 0.1)[0]:
                if cancel is not None and cancel.is_set():
                    raise TimeoutError('GPU lease acquisition cancelled')
                # Requeue only when a Workbench session changes its pin.
                if callable(gpus) and gpus() != devices:
                    return None
                continue
            chunk, control, flags, _ = sock.recvmsg(4096, socket.CMSG_SPACE(2 * fds.itemsize), socket.MSG_CMSG_CLOEXEC)
            for level, kind, raw in control:
                if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                    received = array('i', raw)
                    for fd in received:
                        cleanup.callback(os.close, fd)
                    fds.extend(received)
            if flags & getattr(socket, 'MSG_CTRUNC', 0):
                raise RuntimeError('Truncated GPU broker lock descriptors')
            if not chunk:
                raise ConnectionError('disconnected before grant')
            data += chunk
    except TimeoutError:
        raise
    except OSError as exc:
        raise RuntimeError(f'Cannot reach GPU broker at {path}: {exc}') from exc
    if cancel is not None and cancel.is_set():
        raise TimeoutError('GPU lease acquisition cancelled')
    line, _, rest = data.partition(b'\n')
    reply = json.loads(line)
    if reply['op'] == 'busy':
        raise runtime.GpuBusyError(reply['error'])
    if reply['op'] == 'error':
        raise ValueError(reply['error'])
    if reply['op'] != 'grant' or not fds or len(fds) != reply.get('fd_count'):
        raise RuntimeError('Invalid GPU broker grant or lock descriptor count')
    if callable(gpus) and reply['gpu'] not in list(gpus()):
        # The pin changed during admission. ExitStack closes the received FDs before reconnecting.
        return None
    return reply, fds, rest


@contextmanager
def acquire(kind, lock, gpus, *, priority, require_idle, places=1, workbench_kind='single',
            yieldable=False, on_yield=None, cancel=None):
    """Keep the socket and our copies of the kernel locks open through the producer's exit."""
    if yieldable and on_yield is None:
        raise ValueError('A yieldable GPU lease requires on_yield')
    while True:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock, ExitStack() as cleanup:
            result = _request(sock, cleanup, gpus, cancel, kind=kind, lock=str(Path(lock).absolute()),
                              priority=priority, require_idle=require_idle, places=places,
                              workbench_kind=workbench_kind, yieldable=bool(yieldable))
            if result is None:
                continue
            grant, fds, rest = result
            listener = None
            if yieldable:
                guard = threading.Lock()
                closed = False

                def notify():
                    with guard:
                        if closed:
                            return
                    on_yield()

                listener = threading.Thread(target=_listen, args=(sock, rest, notify), daemon=True)
                listener.start()
            try:
                with runtime._lease_fds(fds):
                    yield grant
            finally:
                if listener is not None:
                    with guard:
                        closed = True
                with suppress(OSError):
                    sock.sendall(_line(op='release'))
                with suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
                if listener is not None:
                    listener.join()
            return


def _conflicts(requests, attempted):
    return any((path, fcntl.LOCK_EX) in attempted or
               (op == fcntl.LOCK_EX and (path, fcntl.LOCK_SH) in attempted)
               for path, op in requests)


class _Client:
    def __init__(self, sock, selector, log_path):
        self.sock = sock
        self.selector = selector
        self.log_path = log_path
        self.outbound = deque()
        self.data = b''
        self.seq = None
        self.kind = self.priority = self.gpu = self.mode = None
        self.workbench_cap = None
        self.locks = ExitStack()
        self.yield_requested = False
        self.retiring = None

    def log(self, event):
        if self.log_path is None:
            return
        now = time.monotonic()
        row = dict(ts_mono=now, ts_wall=time.time(), boot_id=_BOOT_ID, event=event, seq=self.seq, kind=self.kind,
                   priority=self.priority, gpu=self.gpu, mode=self.mode)
        if event == 'acquire':
            self.requested_at = now
        elif event == 'grant':
            self.granted_at = now
            row['wait_s'] = now - self.requested_at
        elif event == 'release':
            row['hold_s'] = now - self.granted_at
        with suppress(OSError):
            with self.log_path.open('a') as stream:
                stream.write(json.dumps(row, separators=(',', ':')) + '\n')

    def queue(self, op, *, fds=(), **fields):
        self.log(op)
        events = selectors.EVENT_WRITE
        if op in ('busy', 'error'):
            self.seq = None
        else:
            events |= selectors.EVENT_READ
        self.outbound.append((op, _line(op=op, **fields), fds))
        self.selector.modify(self.sock, events, self)

    def write(self):
        op, data, fds = self.outbound[0]
        if fds:
            sent = self.sock.sendmsg([data], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array('i', fds))])
        else:
            sent = self.sock.send(data)
        if not sent:
            return False
        if sent < len(data):
            # The first successful sendmsg transferred the descriptors with its first byte.
            self.outbound[0] = (op, data[sent:], ())
            return True
        self.outbound.popleft()
        if op in ('busy', 'error'):
            return False
        if not self.outbound:
            self.selector.modify(self.sock, selectors.EVENT_READ, self)
        return True

    def read(self, sequence, producers):
        chunk = self.sock.recv(4096)
        if not chunk:
            return False
        self.data += chunk
        while b'\n' in self.data:
            line, _, self.data = self.data.partition(b'\n')
            request = json.loads(line)
            if request['op'] == 'release':
                return False
            if self.kind is None and request['op'] == 'producer':
                self.kind = 'producer'
                producers.add(self)
                self.queue('ok')
                continue
            if self.kind is not None or request['op'] != 'acquire':
                raise ValueError('Expected one acquire per connection')
            self.seq = next(sequence)
            self.token = uuid.uuid4().hex
            self.priority = runtime._priority(request['priority'])
            self.kind = request['kind']
            self.log('acquire')
            self.lock = request['lock']
            self.idle = request.get('require_idle', False)
            self.yieldable = request.get('yieldable', False)
            if self.kind not in ('workbench', 'cuda_job', 'gpu_slot', 'gpu_job_place', 'metrics'):
                raise ValueError('Invalid GPU lease kind')
            if not isinstance(self.lock, str) or not self.lock or not request['gpus']:
                raise ValueError('Expected a GPU lock and at least one GPU')
            self.gpus = runtime.gpu_choices({'gpus': request['gpus']})
            runtime.gpu_render_lock(self.lock, self.gpus[0])
            self.places = request.get('places')
            if self.kind == 'workbench':
                kind = request['workbench_kind']
                if kind not in ('episode', 'tool', 'single'):
                    raise ValueError('Invalid Workbench kind')
                self.candidates, self.accept = runtime._workbench_locks(self.lock, kind == 'episode', self.places)
            elif self.kind in ('gpu_slot', 'metrics'):
                self.places = 1
            elif type(self.places) is not int or self.places < 1:
                raise ValueError('Invalid GPU places')
        return True

    def grant(self, gpu, mode, caps, blocked, attempted, reservations):
        if self.kind == 'workbench':
            candidates = self.candidates({gpu: mode})
            cap = runtime._workbench_cap(mode, self.places)
            effective_cap = min([cap, *caps])
            accept = partial(self.accept, effective_cap=effective_cap)
        else:
            candidates = runtime._job_candidates(self.lock, {gpu: mode}, self.places, cuda=self.kind != 'gpu_job_place')
            accept = None
        for result, requests in candidates:
            numbered = self.kind == 'workbench' and requests[0][0].suffix != '.reserved'
            if numbered:
                # A failed search reserves numbered capacity on this GPU as well as
                # individual paths. A tool can still take its separate reserved slot.
                if gpu in blocked:
                    break
                attempted.add(gpu)
                reservations.add(gpu)
            keys = tuple((path.resolve(), op) for path, op in requests)
            # An earlier waiter can block this candidate without hiding a holder from yield detection.
            attempted.update(keys)
            if _conflicts(keys, blocked):
                continue
            reservations.update(keys)
            if numbered and len(caps) >= effective_cap:
                continue
            with ExitStack() as stack:
                fds = stack.enter_context(runtime._try_slot(
                    result, requests, idle_lock=self.lock if self.idle else None,
                    accept=accept, workbench_places=self.places, lease_token=self.token))
                if fds is None:
                    continue
                render_lock = result[1] if self.kind == 'cuda_job' else ''
                # SCM_RIGHTS duplicates the open file descriptions. Never unlock explicitly:
                # inherited copies must still protect GPU children after either endpoint dies.
                self.gpu, self.mode = gpu, mode
                self.requests = keys
                if numbered:
                    self.workbench_cap = cap
                    caps.append(cap)
                self.queue('grant', gpu=gpu, mode=mode, render_lock=render_lock, fd_count=len(fds), fds=fds)
                self.locks = stack.pop_all()
                return True
        return False

    def retire(self, reason):
        self.queue('yield', gpu=self.gpu, reason=reason)
        self.yield_requested = True

    def request_yield(self, active, attempted):
        if self.retiring in active:
            return
        render = self.kind != 'metrics'
        for holder in sorted(active, key=lambda c: (render and c.kind == 'metrics', c.priority), reverse=True):
            conflict = _conflicts(holder.requests, attempted) or (
                holder.workbench_cap is not None and holder.gpu in attempted)
            blocked_render = render and holder.kind == 'metrics'
            if (conflict and (holder.priority > self.priority or blocked_render)
                    and holder.yieldable and not holder.yield_requested):
                holder.retire('blocked render' if blocked_render else 'higher priority request')
                self.retiring = holder
                return


def _reap_detached(detached):
    # A producer may still hold the controller's inherited lock descriptors.
    for requests, (_, _, token, _) in list(detached.items()):
        with suppress(OSError):
            # Only the final, exclusive slot identifies the lease. CUDA activity can be shared.
            with runtime.try_file_locks(requests[-1:]) as streams:
                if streams is None:
                    # Another lease may have taken the slot between polls.
                    parts = requests[-1][0].read_bytes().split()
                    if not parts or parts[-1] == token.encode():
                        continue
                del detached[requests]
                if streams is not None and len(requests) == 1:
                    # Workbench stores its cap and token in the slot itself.
                    streams[0].truncate(0)


def _schedule(clients, detached, producers):
    _reap_detached(detached)
    pending = [c for c in clients if c.seq is not None and c.gpu is None]
    active = [c for c in clients if c.gpu is not None]
    metrics = [c for c in active if c.kind == 'metrics']
    detached_metrics = sum(kind == 'metrics' for _, _, _, kind in detached.values())
    active_metrics = len(metrics) + detached_metrics
    if producers:
        # Keep at most one multi-device scorer. Retiring leases still count until release.
        keep = bool(detached_metrics)
        for holder in sorted(metrics, key=lambda c: (c.yieldable, c.priority, c.seq)):
            if holder.yield_requested:
                continue
            if not keep and (holder.can_stream or not holder.yieldable):
                keep = True
            elif holder.yieldable:
                holder.retire('render producers active')
    if not pending:
        return
    occupancy = Counter(c.gpu for c in active)
    caps = defaultdict(list)
    for client in active:
        if client.workbench_cap is not None:
            caps[client.gpu].append(client.workbench_cap)
    for gpu, cap, _, _ in detached.values():
        occupancy[gpu] += 1
        if cap is not None:
            caps[gpu].append(cap)
    requested = dict.fromkeys(gpu for c in pending for gpu in c.gpus)
    try:
        modes = runtime.cuda_admission_modes(requested)
    except ValueError:
        modes = {}

    def eligible(client):
        devices = [gpu for gpu in client.gpus if gpu in modes]
        if client.kind != 'workbench' and '{gpu}' not in client.lock:
            return devices[:1]
        return devices

    pinned = {devices[0] for c in pending if producers and c.kind != 'metrics'
              and len(devices := eligible(c)) == 1}

    def rank(gpu):
        # Stable sorting preserves requested order for idle devices and equal loads.
        if not occupancy[gpu] or modes[gpu] == 'Default':
            return occupancy[gpu]
        return float('inf')

    blocked = {key for requests in detached for key in requests}
    for client in sorted(pending, key=lambda c: (c.priority, c.seq)):
        attempted, reservations = set(), set()
        devices = eligible(client)
        try:
            if not devices:
                raise ValueError(f'No eligible CUDA GPU: compute mode is Prohibited on all requested GPUs {client.gpus}')
            if client.kind == 'metrics':
                client.can_stream = len(devices) >= 2
                if producers and (active_metrics or not client.can_stream):
                    if client.idle:
                        client.queue('busy', error='No idle GPU available for speculative work')
                    continue
                devices.sort(key=lambda gpu: (gpu in pinned, rank(gpu)))
            else:
                devices.sort(key=rank)
            for gpu in devices:
                if client.idle and occupancy[gpu]:
                    continue
                if client.grant(gpu, modes[gpu], caps[gpu], blocked, attempted, reservations):
                    active.append(client)
                    if client.kind == 'metrics':
                        active_metrics += 1
                    occupancy[gpu] += 1
                    break
            else:
                if client.idle:
                    client.queue('busy', error='No idle GPU available for speculative work')
                else:
                    # A lock freed mid-pass belongs to its earlier waiter. Independent
                    # slots (including the reserved Workbench tool slot) can still run.
                    blocked.update(reservations)
                    client.request_yield(active, attempted)
        except (OSError, *_REQUEST_ERRORS) as exc:
            client.queue('error', error=str(exc))


def _serve(path, log_path=None):
    if log_path is not None:
        log_path = Path(log_path)
        with suppress(OSError):
            log_path.parent.mkdir(parents=True, exist_ok=True)
    clients = set()
    producers = set()
    detached = {}
    sequence = count()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener, selectors.DefaultSelector() as selector:
        def close(client):
            selector.unregister(client.sock)
            clients.remove(client)
            producers.discard(client)
            client.sock.close()
            client.locks.close()
            if client.gpu is not None:
                detached[client.requests] = (client.gpu, client.workbench_cap, client.token, client.kind)
                client.log('release')

        listener.bind(path)
        listener.listen()
        selector.register(listener, selectors.EVENT_READ)
        selector.register(sys.stdin, selectors.EVENT_READ)
        print('ready', flush=True)
        try:
            while True:
                events = selector.select(_POLL)
                schedule = not events
                for key, mask in events:
                    if key.fileobj is sys.stdin:
                        return
                    if key.fileobj is listener:
                        sock, _ = listener.accept()
                        sock.setblocking(False)
                        client = _Client(sock, selector, log_path)
                        clients.add(client)
                        selector.register(sock, selectors.EVENT_READ, client)
                        continue
                    client = key.data
                    try:
                        if mask & selectors.EVENT_READ:
                            schedule = True
                            if not client.read(sequence, producers):
                                close(client)
                                continue
                        if mask & selectors.EVENT_WRITE and not client.write():
                            close(client)
                            schedule = True
                    except BlockingIOError:
                        continue
                    except OSError:
                        close(client)
                        schedule = True
                    except _REQUEST_ERRORS as exc:
                        client.queue('error', error=str(exc))
                if schedule:
                    _schedule(clients, detached, producers)
        finally:
            for client in list(clients):
                close(client)
            _reap_detached(detached)


if __name__ == '__main__':
    _serve(*sys.argv[1:])

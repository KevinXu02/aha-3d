"""Single-machine execution context: run identity, threads, GPU choice and background workers.

Stages run locally. GPU work uses the run's admission broker when configured,
with the same kernel locks shared across independent runs.
"""
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import fcntl
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import time

from .owned_process import cancel_event

NO_DEVICE = ('', '-1', 'none', 'void', 'NoDevFiles')
_GPU_LEASE_FDS = ContextVar('aha3d_gpu_lease_fds', default=())
_GPU_PRIORITY = ContextVar('aha3d_gpu_priority', default=None)
_PRIORITIES = {'foreground': 0, 'committed': 1, 'speculative': 2}


class GpuBusyError(RuntimeError):
    pass


def gpu_lease_fds():
    return _GPU_LEASE_FDS.get()


@contextmanager
def _lease_fds(fds):
    token = _GPU_LEASE_FDS.set((*gpu_lease_fds(), *fds))
    try:
        yield
    finally:
        _GPU_LEASE_FDS.reset(token)


def _priority(level):
    value = _PRIORITIES.get(level, level)
    if type(value) is not int or value not in (0, 1, 2):
        raise ValueError(f'Invalid GPU priority: {level}')
    return value


@contextmanager
def gpu_priority(level):
    """Set the priority of broker requests in this context. Ordinary jobs default to committed."""
    token = _GPU_PRIORITY.set(_priority(level))
    try:
        yield
    finally:
        _GPU_PRIORITY.reset(token)


@contextmanager
def _broker_slot(kind, lock, gpus, *, priority=None, require_idle=False, **options):
    from .gpu_broker import acquire
    level = _GPU_PRIORITY.get() if priority is None else _priority(priority)
    if level is None:
        level = 2 if require_idle else 1
    with acquire(kind, lock, gpus, priority=level, require_idle=require_idle, **options) as grant:
        gpu = grant['gpu']
        if kind == 'workbench':
            yield gpu, grant['mode']
        elif kind == 'cuda_job':
            # The broker uses absolute lock paths across processes. Preserve the caller's template.
            yield gpu, gpu_render_lock(lock, gpu) if grant['render_lock'] else ''
        else:
            yield gpu


@contextmanager
def producer_scope():
    """Register potential render demand until the connection closes, including on process exit."""
    if 'AHA3D_GPU_BROKER' not in os.environ:
        yield
        return
    from .gpu_broker import _line
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.connect(os.environ['AHA3D_GPU_BROKER'])
        sock.sendall(_line(op='producer'))
        with sock.makefile('rb') as stream:
            if json.loads(stream.readline()) != {'op': 'ok'}:
                raise RuntimeError('GPU broker did not acknowledge render producer')
        yield


def run_id():
    """Identity of this invocation, inherited by child processes for provenance and locks."""
    value = os.environ.get('INDOOR_RUN_ID')
    if not value:
        value = f"local-{socket.gethostname()}-{os.getpid()}-{time.strftime('%Y%m%dT%H%M%S')}"
        os.environ['INDOOR_RUN_ID'] = value
    return value


def threads(runtime=None):
    """CPU threads for Blender and numeric work: INDOOR_THREADS, then the runtime profile, then all cores."""
    value = os.environ.get('INDOOR_THREADS') or (runtime or {}).get('threads') or os.cpu_count() or 4
    value = int(value)
    if value < 1:
        raise ValueError('Thread count must be positive')
    return value


def gpu_visible(environ=None):
    """False only when CUDA devices were explicitly hidden; Torch/Blender still check usability."""
    env = os.environ if environ is None else environ
    return 'CUDA_VISIBLE_DEVICES' not in env or env['CUDA_VISIBLE_DEVICES'].strip() not in NO_DEVICE


def require_gpu(operation, environ=None):
    if not gpu_visible(environ):
        raise ValueError(f'{operation} needs a GPU, but CUDA_VISIBLE_DEVICES hides all devices; '
                         'unset it or use the CPU backend where one exists')


def default_gpu_lock():
    """Use one lock per GPU (``{gpu}``) in /var/tmp, shared across local jobs.
    Slurm jobs can have private /tmp mounts. The UID in the directory name
    avoids lock-file permission conflicts between users."""
    return f'/var/tmp/aha3d-locks-{os.getuid()}/gpu{{gpu}}.lock'


def visible_gpus(detected, environ=None):
    """The GPU indices of DETECTED (nvidia-smi numbering) that this process may use: none when CUDA_VISIBLE_DEVICES
    hides every device, only those it lists when it lists indices (a scheduler's allocation)."""
    env = os.environ if environ is None else environ
    if not gpu_visible(env):
        return []
    listed = [v.strip() for v in env.get('CUDA_VISIBLE_DEVICES', '').split(',') if v.strip()]
    if listed and all(v.isdigit() for v in listed):
        return [g for g in detected if str(g) in listed]
    return list(detected)


def cpu_only(runtime):
    """True when RUNTIME has no GPU: ``device: cpu``, recorded when a run is configured without a usable NVIDIA
    GPU or with ``aha3d run --gpus cpu`` (oss_config). Its GPU work then runs on the CPU without GPU locks."""
    return runtime.get('device') == 'cpu'


CPU_JOB_THREADS = 8  # Blender threads of one job (-t 8)


def cpu_job_places():
    """Blender jobs that run at once on a CPU-only runtime: one per CPU_JOB_THREADS cores."""
    return max(1, (os.cpu_count() or CPU_JOB_THREADS) // CPU_JOB_THREADS)


def gpu_choices(runtime):
    """Allowed CUDA indices: the profile's ``gpus`` list, else its single ``gpu``; none when cpu_only."""
    if cpu_only(runtime):
        return []
    values = runtime.get('gpus') or [runtime.get('gpu', 0)]
    if any(type(value) is not int or value < 0 for value in values) or len(set(values)) != len(values):
        raise ValueError('Runtime gpus must be distinct nonnegative CUDA device indices')
    return list(values)


def gpu_compute_modes(env=None):
    """Query the current compute modes by NVML index."""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,compute_mode', '--format=csv,noheader'],
            capture_output=True, text=True, check=True, timeout=10, env=env)
    except (OSError, subprocess.SubprocessError):
        return {}
    modes = {}
    for line in result.stdout.splitlines():
        index, _, mode = line.partition(',')
        if index.strip().isdecimal() and mode.strip():
            modes[int(index)] = mode.strip()
    return modes


def gpu_compute_mode(gpu, env=None):
    return gpu_compute_modes(env).get(gpu, 'Unknown')


def cuda_admission_modes(gpus):
    """Return eligible GPUs and their compute modes in the requested order."""
    gpus = list(gpus)
    observed = gpu_compute_modes() if gpus else {}
    modes = {gpu: observed.get(gpu, 'Unknown') for gpu in gpus if observed.get(gpu) != 'Prohibited'}
    if gpus and not modes:
        raise ValueError(f'No eligible CUDA GPU: compute mode is Prohibited on all requested GPUs {gpus}')
    return modes


def _job_candidates(lock, modes, places, *, cuda):
    devices = list(modes) or ['cpu']
    if '{gpu}' not in str(lock):
        devices = devices[:1]
    for place in range(places):
        job_place = None if cuda and places == 1 else place
        for device in devices:
            render_lock = gpu_render_lock(lock, device)
            base = Path(render_lock)
            if modes and modes[device] != 'Default':
                if place == 0:
                    yield (device, ''), cuda_job_locks(base, exclusive=True)
                continue
            result = (device if modes else None, render_lock if cuda and job_place is not None else '')
            if modes:
                yield result, cuda_job_locks(base, place=job_place)
            else:
                target = base if job_place is None else Path(f'{base}.job{job_place}')
                yield result, ((target, fcntl.LOCK_EX),)


@contextmanager
def gpu_job_place(lock, gpus, places, poll=1.0):
    """Hold a job place and yield the GPU index, or None for a CPU job place."""
    gpus = list(gpus)
    if not lock:
        yield next(iter(cuda_admission_modes(gpus)), None)
        return
    places = max(1, int(places)) if gpus else cpu_job_places()
    if gpus and 'AHA3D_GPU_BROKER' in os.environ:
        with _broker_slot('gpu_job_place', lock, gpus, places=places, cancel=cancel_event.get()) as gpu:
            yield gpu
        return

    def candidates():
        return _job_candidates(lock, cuda_admission_modes(gpus), places, cuda=False)

    with _locked_gpu(candidates, poll, cancel_event.get()) as (gpu, _):
        yield gpu


@contextmanager
def cuda_job_slot(lock, gpus, places, poll=1.0, *, require_idle=False, priority=None,
                  yieldable=False, on_yield=None):
    """Yield a CUDA GPU and its render lock path, or raise GpuBusyError if require_idle cannot be met."""
    if yieldable and on_yield is None:
        raise ValueError('A yieldable GPU lease requires on_yield')
    gpus = list(gpus)
    if not lock:
        if require_idle and gpus:
            raise GpuBusyError('Speculative GPU work requires gpu_lock to verify GPU idleness')
        yield next(iter(cuda_admission_modes(gpus)), None), ''
        return
    places = max(1, int(places))

    if gpus and 'AHA3D_GPU_BROKER' in os.environ:
        with _broker_slot('cuda_job', lock, gpus, places=places, require_idle=require_idle,
                          priority=priority, yieldable=yieldable, on_yield=on_yield, cancel=cancel_event.get()) as admission:
            yield admission
        return

    def candidates():
        return _job_candidates(lock, cuda_admission_modes(gpus), places, cuda=True)

    with _locked_gpu(candidates, poll, cancel_event.get(), idle_lock=lock if require_idle else None) as admission:
        yield admission


def gpu_render_lock(lock, gpu):
    """The GPU lock file of GPU index GPU, held by a Blender job only while it renders."""
    return str(lock).format(gpu=gpu)


def cuda_job_locks(base, *, exclusive=False, place=None):
    """Pair the GPU-wide activity lock with the render lock or an individual job place."""
    activity_mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    slot = base if place is None else Path(f'{base}.job{place}')
    return ((Path(f'{base}.cuda_active'), activity_mode), (slot, fcntl.LOCK_EX))


def gpu_env(gpu):
    """Child environment for one GPU, numbered as nvidia-smi numbers it; GPU None (cpu_only): no CUDA device."""
    return {'CUDA_VISIBLE_DEVICES': '' if gpu is None else str(gpu), 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'}


@contextmanager
def try_file_locks(requests):
    """Hold all requested flocks together, or release them and yield None if any is busy."""
    with ExitStack() as locks:
        streams = []
        for target, operation in requests:
            target.parent.mkdir(parents=True, exist_ok=True)
            stream = locks.enter_context(target.open('a+'))
            try:
                fcntl.flock(stream, operation | fcntl.LOCK_NB)
            except BlockingIOError:
                break
            streams.append(stream)
        else:
            yield streams
            return
    yield None


@contextmanager
def _try_idle_cuda_job_locks(lock, device, requests):
    """Probe Workbench while holding both GPU-wide CUDA locks exclusively."""
    guarded = requests
    downgrade = requests[0][1] == fcntl.LOCK_SH
    if downgrade:
        base = Path(gpu_render_lock(lock, device))
        numbered = requests[1][0] != base
        guarded = cuda_job_locks(base, exclusive=True)
        if numbered:
            guarded += requests[1:]
    with try_file_locks(guarded) as streams:
        if streams is not None and _workbench_idle(lock, device):
            if not downgrade:
                yield streams
                return
            # flock conversion can release the old lock first, so keep the render lock during conversion.
            try:
                fcntl.flock(streams[0], fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                if numbered:
                    streams.pop(1).close()
                yield streams
                return
    yield None


@contextmanager
def _try_slot(result, requests, *, idle_lock=None, accept=None, workbench_places=None, lease_token=None):
    if idle_lock and result[0] is not None:
        locks = _try_idle_cuda_job_locks(idle_lock, result[0], requests)
    else:
        locks = try_file_locks(requests)
    with locks as streams:
        if streams is None:
            yield None
            return
        for stream, (path, operation) in zip(streams, requests):
            if operation == fcntl.LOCK_EX:
                if accept is not None and path.suffix != '.reserved':
                    # Publish our own cap before scanning, even if a local holder has a lower cap.
                    cap = _workbench_cap(result[1], workbench_places)
                    marker = f'{cap} {lease_token}\n' if lease_token else f'{cap}\n'
                else:
                    marker = f'{lease_token}\n' if lease_token else str(os.getpid())
                stream.seek(0)
                stream.truncate()
                stream.write(marker)
                stream.flush()
        if accept is not None and not accept(result, requests):
            yield None
            return
        yield tuple(stream.fileno() for stream in streams)


@contextmanager
def _locked_gpu(candidates, poll, cancel=None, *, accept=None, idle_lock=None, workbench_places=None):
    """Find a candidate whose locks can all be held by the producer and pass any admission check."""
    while True:
        for result, requests in candidates():
            with _try_slot(result, requests, idle_lock=idle_lock, accept=accept,
                           workbench_places=workbench_places) as fds:
                if fds is None:
                    continue
                if cancel is not None and cancel.is_set():
                    raise TimeoutError('GPU lease acquisition cancelled')
                with _lease_fds(fds):
                    yield result
                return
        if idle_lock:
            raise GpuBusyError('No idle GPU available for speculative work')
        if cancel is None:
            time.sleep(poll)
        elif cancel.wait(poll):
            raise TimeoutError('GPU lease acquisition cancelled')


@contextmanager
def gpu_slot(lock, gpus, poll=5.0, *, cancel=None, priority=None, yieldable=False, on_yield=None):
    """Hold one allowed GPU's render lock for a CUDA job, with exclusive activity outside Default mode."""
    if yieldable and on_yield is None:
        raise ValueError('A yieldable GPU lease requires on_yield')
    gpus = list(gpus)
    if not gpus or not lock:
        yield next(iter(cuda_admission_modes(gpus)), None)
        return
    if 'AHA3D_GPU_BROKER' in os.environ:
        with _broker_slot('gpu_slot', lock, gpus, cancel=cancel, priority=priority,
                          yieldable=yieldable, on_yield=on_yield) as gpu:
            yield gpu
        return

    def candidates():
        return _job_candidates(lock, cuda_admission_modes(gpus), 1, cuda=True)

    with _locked_gpu(candidates, poll, cancel) as (gpu, _):
        yield gpu


def metrics_slot(lock, gpus, poll=1.0, *, cancel=None, priority=None, yieldable=False, on_yield=None):
    """Take a CUDA scoring lease subject to the run's active render demand."""
    options = dict(cancel=cancel, priority=priority, yieldable=yieldable, on_yield=on_yield)
    gpus = list(gpus)
    if lock and gpus and 'AHA3D_GPU_BROKER' in os.environ:
        return _broker_slot('metrics', lock, gpus, **options)
    return gpu_slot(lock, gpus, poll=poll, **options)


WORKBENCH_EPISODE_PLACES = 12  # A full dispatch_coverage batch.
EXCLUSIVE_WORKBENCH_PLACES = 4


def _workbench_base(lock, device):
    base = Path(gpu_render_lock(lock, device)).resolve()
    return base if '{gpu}' in str(lock) else base.with_name(f'{base.name}.gpu{device}')


def _workbench_idle_probe_locks(lock, device):
    base = Path(gpu_render_lock(lock, device)).resolve()
    # A Workbench holder may have used either the template or its expanded render path.
    bases = {base, base.with_name(f'{base.name}.gpu{device}')}
    paths = (Path(f'{root}.workbench{suffix}') for root in bases
             for suffix in ('.reserved', *range(WORKBENCH_EPISODE_PLACES)))
    requests, missing = [], []
    for path in sorted(paths):
        if path.exists():
            requests.append((path, fcntl.LOCK_EX))
        else:
            missing.append(path)
    return requests, missing


def _workbench_idle(lock, device):
    try:
        requests, missing = _workbench_idle_probe_locks(lock, device)
        with try_file_locks(requests) as streams:
            # Lock files persist, so rechecking absent paths covers handoffs during acquisition.
            return streams is not None and not any(path.exists() for path in missing)
    except OSError:
        return False


def _workbench_cap(mode, places):
    if places is not None:
        return places
    return WORKBENCH_EPISODE_PLACES if mode == 'Default' else EXCLUSIVE_WORKBENCH_PLACES


def workbench_slot(lock, gpu, *, episode=False, cancel=None, places=None, priority=None,
                   yieldable=False, on_yield=None):
    """Hold a Vulkan place and yield (GPU, compute mode).
    A callable GPU list is refreshed on each poll.
    Reserve a separate place for finite native tool calls that a controller can wait for
    while retaining its episode worker."""
    if yieldable and on_yield is None:
        raise ValueError('A yieldable GPU lease requires on_yield')
    if not callable(gpu):
        devices = [gpu] if isinstance(gpu, int) else list(gpu)
        if not devices:
            raise ValueError('Workbench requires at least one GPU')

    def current_devices():
        current = list(gpu()) if callable(gpu) else devices
        if not current:
            raise ValueError('Workbench requires at least one GPU')
        return current

    if lock and 'AHA3D_GPU_BROKER' in os.environ:
        return _broker_slot('workbench', lock, current_devices if callable(gpu) else devices,
                            workbench_kind='episode' if episode else 'tool', places=places,
                            cancel=cancel, priority=priority, yieldable=yieldable, on_yield=on_yield)

    candidates, accept = _workbench_locks(lock, episode, places)
    return _locked_gpu(lambda: candidates(cuda_admission_modes(current_devices())), 0.5, cancel,
                       accept=accept, workbench_places=places)


def _workbench_locks(lock, episode, places):
    if places is not None and (type(places) is not int or not 1 <= places <= WORKBENCH_EPISODE_PLACES):
        raise ValueError(f'Workbench places must be an integer in 1..{WORKBENCH_EPISODE_PLACES}')

    bases = {}

    def base_for(device):
        if device not in bases:
            bases[device] = _workbench_base(lock, device)
        return bases[device]

    def candidates(modes):
        if not episode:
            for device, mode in modes.items():
                yield (device, mode), ((Path(f'{base_for(device)}.workbench.reserved'), fcntl.LOCK_EX),)
        max_places = max(_workbench_cap(mode, places) for mode in modes.values())
        for place in range(max_places):
            for device, mode in modes.items():
                if place < _workbench_cap(mode, places):
                    yield (device, mode), ((Path(f'{base_for(device)}.workbench{place}'), fcntl.LOCK_EX),)

    def within_episode_cap(admission, requests, *, effective_cap=places):
        base = base_for(admission[0])
        if requests[0][0] == Path(f'{base}.workbench.reserved'):
            return True
        min_cap = _workbench_cap(admission[1], effective_cap)
        # Count after acquiring our slot, so other contenders see it while checking the cap.
        held = 0
        for place in range(WORKBENCH_EPISODE_PLACES):
            target = Path(f'{base}.workbench{place}')
            with try_file_locks(((target, fcntl.LOCK_EX),)) as streams:
                if streams is None:
                    held += 1
                    try:
                        holder_cap = int(target.read_bytes().split()[0])
                    except (OSError, ValueError, IndexError):
                        continue
                    if 1 <= holder_cap <= WORKBENCH_EPISODE_PLACES:
                        min_cap = min(min_cap, holder_cap)
        return held <= min_cap

    return candidates, within_episode_cap


def start_background(script, log, env=None):
    """Start a bash script detached from this terminal; return its pid.

    The script keeps running after the caller exits. Its combined output goes to
    ``log``. Callers record the pid and inspect status files, logs and exit codes.
    """
    script, log = Path(script), Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, 'ab') as out, open(os.devnull, 'rb') as devnull:
        process = subprocess.Popen(['bash', str(script)], stdin=devnull, stdout=out, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=True, pass_fds=gpu_lease_fds())
    return process.pid


def alive(pid):
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError, TypeError):
        return False
    return True


def sequential_script(lines_per_task, logs, env_script=None, preamble=()):
    """Bash that runs tasks one after another, continuing past failures and recording each exit code.

    ``lines_per_task`` holds one shell command per task; ``logs`` the per-task log paths.
    Writes ``<log>.exit`` beside each log and exits nonzero if any task failed.
    """
    lines = ['#!/usr/bin/env bash', 'set -uo pipefail', 'exec </dev/null']
    if env_script:
        lines.append('source ' + shlex.quote(str(env_script)))
    lines += list(preamble)
    lines.append('failed=0')
    for command, log in zip(lines_per_task, logs):
        log = shlex.quote(str(log))
        lines += [f'( {command} ) >{log} 2>&1', 'code=$?', f'echo "$code" >{log}.exit',
                  '[ "$code" -eq 0 ] || failed=1']
    lines.append('exit "$failed"')
    return '\n'.join(lines) + '\n'

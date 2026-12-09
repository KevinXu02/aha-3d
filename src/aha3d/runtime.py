"""Single-machine execution context: run identity, threads, GPU choice and background workers.

Every stage runs directly on the local workstation (one NVIDIA GPU by default).
There is no scheduler: long work is started as a detached local process whose
log, pid and exit status are written next to its outputs.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import fcntl
import os
from pathlib import Path
import shlex
import socket
import subprocess
import time

NO_DEVICE = ('', '-1', 'none', 'void', 'NoDevFiles')
_GPU_LEASE_FDS = ContextVar('aha3d_gpu_lease_fds', default=())


def gpu_lease_fds():
    return _GPU_LEASE_FDS.get()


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


@contextmanager
def gpu_job_place(lock, gpus, places, poll=1.0):
    """Hold one of PLACES job places of a free GPU (lock files ``<lock>.job<k>``) and yield the GPU index.

    For Blender jobs that take the GPU lock itself only while a render runs (``AHA3D_RENDER_LOCK``): up to
    PLACES such jobs of one GPU prepare scenes, textures and inventories at the same time while their renders
    still run one at a time. The GPU lock file itself is untouched here, so jobs that hold it for their whole
    life (metrics, other stages) still exclude every render. Places are taken place by place across the GPUs,
    so concurrent jobs of a multi-GPU runtime render on different devices. Without GPUS (cpu_only) the places are
    the cpu_job_places of the CPU (``<lock with {gpu}=cpu>.job<k>``) and None is yielded.
    """
    devices = list(gpus) or ['cpu']
    if not gpus:
        places = cpu_job_places()
    if not lock:
        yield gpus[0] if gpus else None
        return
    if '{gpu}' not in str(lock):
        devices = devices[:1]
    while True:
        for place in range(max(1, int(places))):
            for device in devices:
                target = Path((str(lock) + '.job{place}').format(gpu=device, place=place))
                target.parent.mkdir(parents=True, exist_ok=True)
                stream = target.open('a+')
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    stream.close()
                    continue
                try:
                    stream.seek(0); stream.truncate(); stream.write(str(os.getpid())); stream.flush()
                    yield device if gpus else None
                finally:
                    stream.close()
                return
        time.sleep(poll)


def gpu_render_lock(lock, gpu):
    """The GPU lock file of GPU index GPU, held by a Blender job only while it renders."""
    return str(lock).format(gpu=gpu)


def gpu_env(gpu):
    """Child environment for one GPU, numbered as nvidia-smi numbers it; GPU None (cpu_only): no CUDA device."""
    return {'CUDA_VISIBLE_DEVICES': '' if gpu is None else str(gpu), 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'}


@contextmanager
def _locked_gpu(candidates, poll, cancel=None):
    """Keep one candidate file locked, including in owned producer processes."""
    while True:
        for gpu, target in candidates:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('a+') as stream:
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if cancel is not None and cancel.is_set():
                    raise TimeoutError('GPU lease acquisition cancelled')
                stream.seek(0)
                stream.truncate()
                stream.write(str(os.getpid()))
                stream.flush()
                token = _GPU_LEASE_FDS.set((*gpu_lease_fds(), stream.fileno()))
                try:
                    yield gpu
                finally:
                    _GPU_LEASE_FDS.reset(token)
                return
        if cancel is None:
            time.sleep(poll)
        elif cancel.wait(poll):
            raise TimeoutError('GPU lease acquisition cancelled')


@contextmanager
def gpu_slot(lock, gpus, poll=5.0, *, cancel=None):
    """Hold the exclusive CUDA lock of one allowed GPU. A plain path selects the first GPU."""
    gpus = list(gpus)
    if not gpus or not lock:
        yield gpus[0] if gpus else None
        return
    if '{gpu}' not in str(lock):
        gpus = gpus[:1]
    candidates = [(gpu, Path(gpu_render_lock(lock, gpu))) for gpu in gpus]
    with _locked_gpu(candidates, poll, cancel) as gpu:
        yield gpu


WORKBENCH_EPISODE_PLACES = 10  # A full dispatch_coverage batch.


def workbench_slot(lock, gpu, *, episode=False, cancel=None):
    """Hold one Vulkan place. Leave the last place available for finite native tool calls
    that a controller can wait for while retaining its episode worker."""
    base = Path(gpu_render_lock(lock, gpu)).resolve()
    places = range(WORKBENCH_EPISODE_PLACES)
    if not episode:
        places = reversed(range(WORKBENCH_EPISODE_PLACES + 1))  # Use the reserved place first.
    candidates = [(gpu, Path(f'{base}.workbench{i}')) for i in places]
    return _locked_gpu(candidates, 0.5, cancel)


def start_background(script, log, env=None):
    """Start a bash script detached from this terminal; return its pid.

    The script keeps running after the caller exits. Its combined output goes to
    ``log``. Callers record the pid and inspect status files, logs and exit codes.
    """
    script, log = Path(script), Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, 'ab') as out, open(os.devnull, 'rb') as devnull:
        process = subprocess.Popen(['bash', str(script)], stdin=devnull, stdout=out, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=True)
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

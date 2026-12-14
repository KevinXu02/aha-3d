"""Run an owned process group and keep inherited GPU admission until it exits."""
from concurrent.futures import CancelledError
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import os
import signal
import subprocess
import sys
import threading
import time

# Seconds after which each process this context starts is killed, counted from its start (None: only each call's
# own timeout). Background prefetch (aha3d.video_input.prefetch) sets it per task; other callers never do.
time_limit = ContextVar('aha3d_owned_process_time_limit', default=None)
cancel_event = ContextVar('aha3d_owned_process_cancel_event', default=None)


def capped(timeout):
    """TIMEOUT (seconds or None), limited by both the process budget and the inherited deadline."""
    limit = time_limit.get()
    if deadline := os.environ.get('AHA3D_DEADLINE_UNIX'):
        remaining = max(0., float(deadline) - time.time())
        limit = remaining if limit is None else min(limit, remaining)
    if limit is None:
        return timeout
    return limit if timeout is None else min(timeout, limit)


class ProcessInterrupted(KeyboardInterrupt):
    def __init__(self, signum):
        self.signum = signum
        super().__init__('Producer interrupted by signal %d' % signum)


@contextmanager
def interruptible_signals(*, defer=False):
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    signals = {signal.SIGTERM, signal.SIGINT}

    @contextmanager
    def blocked():
        prior_mask = signal.pthread_sigmask(signal.SIG_BLOCK, signals)
        try:
            yield
        finally:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, signals - prior_mask)

    previous = {}
    pending = None

    def interrupted(signum, frame):
        nonlocal pending
        if defer:
            if pending is None:
                pending = signum
            return
        raise ProcessInterrupted(signum)

    try:
        with blocked():
            for sig in (signal.SIGTERM, signal.SIGINT):
                previous[sig] = signal.signal(sig, interrupted)
        yield
    finally:
        with blocked():
            try:
                if signal.SIGTERM in previous:
                    signal.signal(signal.SIGTERM, previous[signal.SIGTERM])
            finally:
                if signal.SIGINT in previous:
                    signal.signal(signal.SIGINT, previous[signal.SIGINT])
        if pending is not None:
            raise ProcessInterrupted(pending)


def _stop(child, grace):
    try: os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError: pass
    try: child.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try: os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError: pass
        child.wait()
    # A worker may have exited before other members of its owned group.
    try: os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError: pass


def parent_bound_command(command, death_signal):
    """Exec command with a Linux parent-death signal, including the spawn/exec race."""
    return [sys.executable, str(Path(__file__).resolve()), '--exec',
            str(os.getpid()), str(int(death_signal)), *command]


def _communicate(child, prompt, timeout, cancel):
    if cancel is None:
        child.communicate(prompt, timeout=timeout)
        return
    deadline = time.monotonic() + timeout if timeout is not None else None
    if prompt is not None:
        def write_prompt():
            try:
                with child.stdin as stream:
                    stream.write(prompt)
            except OSError:
                pass

        threading.Thread(target=write_prompt, daemon=True).start()
    while not cancel.is_set():
        wait = .1 if deadline is None else min(.1, max(0, deadline - time.monotonic()))
        try:
            child.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(child.args, timeout) from None
    raise CancelledError()


def run(command, log, *, cwd=None, env=None, timeout=None, prompt=None, grace=5):
    from aha3d.io import now, write
    from aha3d.runtime import gpu_lease_fds
    command = list(map(str, command))
    log = Path(log); log.parent.mkdir(parents=True, exist_ok=True)
    receipt = dict(command=command, started_at=now())
    child = None
    launch = parent_bound_command(command, signal.SIGKILL)
    cancel = cancel_event.get()
    if cancel is not None and cancel.is_set():
        raise CancelledError()
    with log.open('x') as stream, interruptible_signals():
        try:
            # Protect the spawn/assignment window; the exec shim restores these.
            mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
            try:
                child = subprocess.Popen(launch, cwd=cwd, env=env,
                    stdin=subprocess.PIPE if prompt is not None else subprocess.DEVNULL,
                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                    pass_fds=gpu_lease_fds())
                receipt['pid'] = child.pid
                write(str(log)+'.process.json', receipt)
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, mask)
            _communicate(child, prompt.encode() if prompt is not None else None, capped(timeout), cancel)
        except BaseException as error:
            mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
            try:
                if child is not None: _stop(child, grace)
                receipt.update(returncode=124 if isinstance(error, subprocess.TimeoutExpired) else (child.returncode if child else None),
                    actual_returncode=child.returncode if child else None, finished_at=now(), interrupted=True)
                write(str(log)+'.process.json', receipt)
                Path(str(log)+'.exit').write_text('TIMEOUT' if isinstance(error, subprocess.TimeoutExpired) else 'INTERRUPTED')
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, mask)
            raise
        receipt.update(returncode=child.returncode, finished_at=now())
        write(str(log)+'.process.json', receipt)
        Path(str(log)+'.exit').write_text(str(child.returncode)+'\n')
    return receipt


def _exec(parent, death_signal, command):
    # A fresh interpreter avoids unsafe preexec_fn use in threaded controllers.
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, death_signal, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'Cannot bind producer lifetime to its owner')
    if os.getppid() != parent:
        os._exit(1)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGINT})
    os.execvpe(command[0], command, os.environ)


if __name__ == '__main__':
    if sys.argv[1:2] != ['--exec']: raise SystemExit('Internal owned-process launcher')
    _exec(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])

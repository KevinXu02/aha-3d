"""Run a producer on its own atomically allocated X display."""
from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import select
import signal
import struct
import subprocess
import sys
import tempfile
import time

from aha3d.owned_process import parent_bound_command


_STOP_SIGNALS = {signal.SIGTERM, signal.SIGINT}
_POLL_INTERVAL = 0.1
_PR_SET_CHILD_SUBREAPER = 36


@contextmanager
def _spawning():
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, _STOP_SIGNALS)
    try:
        yield mask
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)


def _stop(process, grace):
    process.terminate()
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _stop_producer(child, server, grace):
    deadline = time.monotonic() + grace
    if child.returncode is None:
        _stop(child, grace)
    # Each time a launcher exits, Linux reparents its surviving children to
    # this guard. Reap each generation without touching Xvfb or the outer group.
    children = Path('/proc/thread-self/children')
    while workers := set(map(int, children.read_text().split())) - {server.pid}:
        for pid in workers:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for pid in workers:
            while True:
                try:
                    if os.waitpid(pid, os.WNOHANG)[0]:
                        break
                except ChildProcessError:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        os.waitpid(pid, 0)
                    except ChildProcessError:
                        pass
                    break
                time.sleep(min(_POLL_INTERVAL, remaining))


def _read_display(pipe, timeout, cancelled):
    deadline = time.monotonic() + timeout
    line = bytearray()
    while not cancelled():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print('Timed out waiting for Xvfb to report a display', file=sys.stderr)
            return None
        if select.select([pipe], [], [], min(remaining, _POLL_INTERVAL))[0]:
            chunk = os.read(pipe.fileno(), 256)
            if not chunk:
                break
            line.extend(chunk)
            if b'\n' in chunk:
                number = line.split(b'\n', 1)[0].strip()
                if number.isdigit():
                    return number.decode('ascii')
                break
    if not cancelled():
        print('Xvfb exited before reporting a display', file=sys.stderr)
    return None


def run(command, *, readiness_timeout=30, grace=5):
    if not command:
        raise ValueError('An Xvfb child command is required')
    signum = None

    def interrupted(sig, frame):
        # The readiness and producer waits check this flag. Cleanup can run to
        # completion even if the guard receives another signal while reaping.
        nonlocal signum
        if signum is None:
            signum = sig

    previous = {sig: signal.signal(sig, interrupted) for sig in _STOP_SIGNALS}
    try:
        return _run(command, readiness_timeout, grace, lambda: signum)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _run(command, readiness_timeout, grace, cancelled):
    with tempfile.TemporaryFile() as authority:
        # One private Xauthority record, matching the as-yet unknown display number.
        protocol = b'MIT-MAGIC-COOKIE-1'
        cookie = os.urandom(16)
        authority.write(struct.pack('>HHHH', 0xffff, 0, 0, len(protocol)) + protocol
                        + struct.pack('>H', len(cookie)) + cookie)
        authority.flush()
        auth_path = f'/proc/{os.getpid()}/fd/{authority.fileno()}'
        # If the guard itself is killed, Xvfb still gets to remove its sockets and lock.
        launch = parent_bound_command(
            ['Xvfb', '-displayfd', '1', '-screen', '0', '1280x1024x24',
             '-nolisten', 'tcp', '-auth', auth_path], signal.SIGTERM)
        server = child = None
        try:
            with _spawning():
                server = subprocess.Popen(launch, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
            display = _read_display(server.stdout, readiness_timeout, cancelled)
            if display is None or cancelled():
                return 128 + cancelled() if cancelled() else 125
            env = dict(os.environ, DISPLAY=':' + display, XAUTHORITY=auth_path)
            # Adopt orphaned producer descendants while preserving their process group.
            if ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0):
                raise OSError(ctypes.get_errno(), 'Cannot adopt producer descendants')
            try:
                # Forward inherited GPU leases only to the producer. The guard is
                # single-threaded, so the child can restore its mask before exec.
                with _spawning() as mask:
                    child = subprocess.Popen(
                        command, env=env, close_fds=False,
                        preexec_fn=lambda: signal.pthread_sigmask(signal.SIG_SETMASK, mask))
            except OSError as exc:
                print('XVFB_CHILD_LAUNCH_ERROR: ' + str(exc), file=sys.stderr)
                return 128 + cancelled() if cancelled() else 127
            while not cancelled():
                try:
                    code = child.wait(timeout=_POLL_INTERVAL)
                    if cancelled():
                        break
                    return code if code >= 0 else 128 - code
                except subprocess.TimeoutExpired:
                    continue
            return 128 + cancelled()
        finally:
            if child is not None:
                _stop_producer(child, server, grace)
            if server is not None:
                server.stdout.close()
                _stop(server, grace)


if __name__ == '__main__':
    raise SystemExit(run(sys.argv[1:]))

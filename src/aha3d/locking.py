"""Safe cleanup of directory locks owned by the current process."""
import errno
from pathlib import Path
import time


def remove_owned_lock_directory(path, *, timeout=1.0, poll=0.05):
    """Retry transient NFS cleanup; never delete entries or another lock.

    Call only after this process created the directory and removed its own
    owner metadata. A nonempty directory is preserved and remains an error.
    """
    if timeout < 0 or poll <= 0:
        raise ValueError('Invalid lock cleanup timeout or poll interval')
    path = Path(path)
    deadline = time.monotonic() + timeout
    while True:
        try:
            path.rmdir()
            return
        except OSError as exc:
            remaining = deadline - time.monotonic()
            if exc.errno not in (errno.ENOTEMPTY, errno.EBUSY) or remaining <= 0:
                raise
            time.sleep(min(poll, remaining))

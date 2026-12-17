"""Small filesystem primitives shared by orchestration and compute stages."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import tempfile

from . import runtime
from .locking import remove_owned_lock_directory


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_record(path):
    """Cheap file metadata, not evidence of content identity."""
    return dict(size=Path(path).stat().st_size)


def file_snapshot(path):
    """Transient cache key or mutation guard. Never persist in a binding."""
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns


def file_key(path):
    """Short cache filename from a path and its metadata, never file contents."""
    size, mtime_ns = file_snapshot(path)
    return signature(dict(path=str(Path(path).resolve()), file=dict(size=size, mtime_ns=mtime_ns)))[:24]


def file_matches(path, recorded, *, required=False):
    """Check existence and size, allowing absent metadata only for optional bindings."""
    path = Path(path)
    if recorded is None:
        return not required and path.is_file()
    return (isinstance(recorded, dict) and type(recorded.get('size')) is int
            and path.is_file() and recorded['size'] == path.stat().st_size)


def write(path, value, *, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.writing-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            if compact:
                stream.write(json.dumps(value, separators=(',', ':'), allow_nan=False))
            else:
                stream.write(json.dumps(value, indent=2, allow_nan=False))
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_frozen(path, value):
    """Preserve identical JSON and its metadata; require migration for changes.

    Callers own the output path under the task's single-writer contract.
    """
    path = Path(path)
    expected = json.loads(json.dumps(value))
    if path.exists():
        if read(path) != expected:
            raise ValueError('Frozen configuration changed; explicit migration required: ' + str(path))
        return False
    write(path, expected)
    return True


@contextmanager
def lock(path):
    path = Path(path)
    try:
        path.mkdir()
    except FileExistsError:
        raise ValueError(f'Already owned: {path}. Inspect owner.json and active jobs before recovery; locks never expire automatically.')
    try:
        write(path / 'owner.json', {'host': socket.gethostname(), 'pid': os.getpid(),
              'job_id': runtime.run_id(), 'created_at': now()})
        yield
    finally:
        (path / 'owner.json').unlink(missing_ok=True)
        remove_owned_lock_directory(path)


def files(path):
    return sorted(p for p in Path(path).rglob('*') if p.is_file() and '__pycache__' not in p.parts)


def inventory(folder):
    folder = Path(folder)
    return {p.relative_to(folder).as_posix(): digest(p) for p in files(folder)}


def intact(folder, recorded):
    return bool(recorded) and all((Path(folder) / p).is_file() and digest(Path(folder) / p) == checksum
                                  for p, checksum in recorded.items())

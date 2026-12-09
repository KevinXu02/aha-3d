"""Lightweight stat-stamp and session-binding helpers."""
from pathlib import Path

from aha3d.config import identifier
from aha3d.io import read, write


def binding_path(root, session):
    return Path(root) / 'tasks' / '.acceptance_sessions' / (identifier(session) + '.json')


def stamp(path):
    path = Path(path).resolve()
    stat = path.stat()
    return dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                ctime_ns=stat.st_ctime_ns, inode=stat.st_ino, device=stat.st_dev)


def cached_result(out):
    try:
        receipt = read(Path(out) / 'acceptance.json')
        if not receipt.get('files') or any(stamp(s['path']) != s for s in receipt['files']):
            raise ValueError('Validated evidence or authoritative state changed')
        return receipt['result']
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return dict(status='blocked', permitted=False,
                    blockers=[dict(code='ACCEPTANCE_REFRESH_REQUIRED', detail=str(exc))])

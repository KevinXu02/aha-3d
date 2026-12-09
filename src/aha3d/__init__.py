"""Shared aha3d pipeline. Heavy runtimes load only inside compute stages."""
import os as _os
import stat as _stat

__version__ = "0.1.0"


def _private(path):
    try:
        st = _os.lstat(path)
    except OSError:
        return False
    return _stat.S_ISDIR(st.st_mode) and st.st_uid == _os.getuid() and _stat.S_IMODE(st.st_mode) == 0o700


def private_runtime_dir(base=None):
    """XDG_RUNTIME_DIR for child processes: the current one if it is a private (owner-only 0700) directory,
    else a private directory on local BASE.

    Blender's PulseAudio client keeps its runtime directory there; without one it uses TMPDIR, and on NFS with an
    inherited ACL its new 0700 directory becomes 2770, which it rejects, so every Blender start made one more
    pulse-* directory after retrying every earlier name (minutes per start)."""
    current = _os.environ.get('XDG_RUNTIME_DIR')
    if current and _private(current):
        return current
    try:
        import tempfile
        if base is None:
            base = tempfile.gettempdir()
        path = _os.path.join(base, 'aha3d-runtime-%d' % _os.getuid())
        try:
            _os.mkdir(path, 0o700)
        except FileExistsError:
            pass
        st = _os.lstat(path)
        if _stat.S_ISDIR(st.st_mode) and st.st_uid == _os.getuid() and not _private(path):
            _os.chmod(path, 0o700)
        if _private(path):
            return path
        path = tempfile.mkdtemp(prefix='aha3d-runtime-', dir=base)
        _os.chmod(path, 0o700)
        return path
    except Exception:  # never fail an import over it
        return current


# Every process an aha3d process starts (Blender above all) inherits it.
_runtime = private_runtime_dir()
if _runtime:
    _os.environ['XDG_RUNTIME_DIR'] = _runtime

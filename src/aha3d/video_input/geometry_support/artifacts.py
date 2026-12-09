"""Persistent operation outputs, excluding NFS's transient open-unlink handles."""
from pathlib import Path
import re


def files(folder):
    """Do not record .nfs<hex> handles as evidence; keep all ordinary outputs."""
    for path in Path(folder).rglob('*'):
        if re.fullmatch(r'\.nfs[0-9a-fA-F]+', path.name):
            continue
        if path.is_file():
            yield path

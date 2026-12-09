"""Resolve project-relative or absolute paths cleanly."""
import os
from pathlib import Path


def migrated_path(root, value):
    root = Path(root).resolve()
    return Path(os.path.abspath(str(value if Path(value).is_absolute() else root / value)))

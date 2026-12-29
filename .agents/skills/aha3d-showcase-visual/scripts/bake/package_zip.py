"""Archive the tested tree, preserving hidden files and exact bytes."""

import argparse
import zipfile
from pathlib import Path


def package(site, path):
    site = site.resolve()
    if site in path.resolve().parents:
        raise ValueError("Keep the archive outside site")
    files = {p.relative_to(site).as_posix(): p for p in site.rglob("*") if p.is_file()}
    for key in ["index.html", ".nojekyll", "licenses.txt"]:
        if key not in files:
            raise FileNotFoundError(key)
    if not any(k.startswith("assets/") for k in files):
        raise FileNotFoundError("assets/")
    for p in files.values():
        if p.stat().st_size >= 45_000_000:
            print(f"Warning: {p} exceeds the <45 MB file budget")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for k, p in sorted(files.items()):
            z.write(p, k)
    with zipfile.ZipFile(path) as z:
        if sorted(z.namelist()) != sorted(files):
            raise ValueError("Archive member mismatch")
        for k, p in files.items():
            if z.read(k) != p.read_bytes():
                raise ValueError(k)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("site", type=Path)
    p.add_argument("zip", type=Path)
    args = p.parse_args()
    package(args.site, args.zip)

"""Images of intermediate scenes kept as files instead of packed copies (Blender side).

A texture apply saves one scene per keyframe group, and the next group opens it. Between these groups a scene references images as external files to avoid repeatedly writing
and reading packed image data.

- a packed image whose own file holds exactly its packed bytes (a keyframe photo, a swatch, atlas or depth
  map saved beside its job) keeps that path, so ``images.load(..., check_existing=True)`` still finds it;
- any other packed image (made in memory, such as a silhouette band, or whose file has changed since) is
  written once to a content-addressed store (``<sha256><ext>``) that the image then references.

Each such image carries a mark (MARK) with the sha256 of its packed bytes and its own path. A marked image's
file must still hold those bytes whenever it is read (content_sha256), so a missing or changed file fails the
saved-scene checks. The scene an apply registers packs them again (internalize) from the same bytes and with
their own paths, then packs the rest as before (``pack_all``): it holds the same packed images, paths and
names as a scene packed after every group.
"""
import hashlib
import json
import os
from pathlib import Path

import bpy

MARK = 'aha3d_file_image'
EXTENSIONS = {'PNG': '.png', 'JPEG': '.jpg', 'OPEN_EXR': '.exr', 'OPEN_EXR_MULTILAYER': '.exr', 'TIFF': '.tif',
              'TARGA': '.tga', 'TARGA_RAW': '.tga', 'BMP': '.bmp', 'HDR': '.hdr', 'WEBP': '.webp', 'JPEG2000': '.jp2'}
_FILES = {}  # (path, size, mtime_ns) -> sha256 of the file's bytes, for this process


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    stat = os.stat(path)
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _FILES:
        result = hashlib.sha256()
        with open(path, 'rb') as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                result.update(block)
        _FILES[key] = result.hexdigest()
    return _FILES[key]


def mark(image):
    """The mark of an image externalize() left as a file, or None."""
    value = image.get(MARK)
    return json.loads(value) if value is not None else None


def referenced_file(image):
    return bpy.path.abspath(image.filepath_raw)


def content_sha256(image):
    """sha256 of the image's packed bytes; for a marked file image, of its file, which must hold the bytes it
    was packed with (ValueError otherwise); None for any other image."""
    if image.packed_file:
        return _sha256(bytes(image.packed_file.data))
    value = mark(image)
    if value is None:
        return None
    path = referenced_file(image)
    if not os.path.isfile(path):
        raise ValueError('Image file missing: %s (%s)' % (image.name, path))
    sha = file_sha256(path)
    if sha != value['sha256']:
        raise ValueError('Image file changed since it was packed: %s (%s)' % (image.name, path))
    return sha


def _store(store, data, sha, image):
    target = Path(store) / (sha + EXTENSIONS.get(image.file_format, Path(image.filepath_raw).suffix or '.bin'))
    if not target.is_file() or file_sha256(target) != sha:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name('.%s.%d' % (target.name, os.getpid()))
        temporary.write_bytes(data)
        os.replace(temporary, target)
        return target, True
    return target, False


def externalize(store):
    """Reference every packed single-file image as a file (see the module notes) and drop its packed copy."""
    from aha3d.appearance.image_pixel_hash import note_externalized
    report = dict(kept_path=0, stored=0, written=0, bytes_written=0, left_packed=[])
    for image in bpy.data.images:
        if not image.packed_file or image.source == 'VIEWER':
            continue
        if image.source != 'FILE' or len(image.packed_files) != 1:
            report['left_packed'].append(image.name)  # tiled or multi-view images stay packed
            continue
        data = bytes(image.packed_file.data)
        sha, raw = _sha256(data), image.filepath_raw
        path = bpy.path.abspath(raw) if raw else ''
        target = None
        if not (path and os.path.isfile(path) and file_sha256(path) == sha):
            target, written = _store(store, data, sha, image)
            report['stored'] += 1
            if written:
                report['written'] += 1; report['bytes_written'] += len(data)
        else:
            report['kept_path'] += 1
        image[MARK] = json.dumps(dict(sha256=sha, filepath=raw, absolute=path or None,
                                      packed_filepath=image.packed_files[0].filepath), sort_keys=True)
        if target is not None:
            image.filepath_raw = str(target)
        image.unpack(method='REMOVE')  # keeps the loaded pixels; the saved scene reads the file
        note_externalized(image, sha)
    return report


def internalize():
    """Pack every marked image again from its file (the bytes it was packed with) under its own path and
    remove the mark. Returns {'repacked': n}."""
    from aha3d.appearance.image_pixel_hash import note_repacked
    count = 0
    for image in bpy.data.images:
        value = mark(image)
        if value is None:
            continue
        if image.packed_file:
            raise ValueError('Marked image is packed: ' + image.name)
        path, previous = referenced_file(image), image.filepath_raw
        try:
            data = Path(path).read_bytes()
        except OSError as exc:
            raise ValueError('Image file missing: %s (%s)' % (image.name, path)) from exc
        sha = _sha256(data)
        if sha != value['sha256']:
            raise ValueError('Image file changed since it was packed: %s (%s)' % (image.name, path))
        raw = value['filepath']
        if raw.startswith('//') and value.get('absolute'):
            raw = bpy.path.relpath(value['absolute'])  # a relative path, relative to this scene as saving keeps it
        # The packed file keeps the path it was packed under (saving remaps only the image's own path).
        image.filepath_raw = value.get('packed_filepath', raw)
        image.pack(data=data, data_len=len(data))
        image.filepath_raw = raw
        del image[MARK]
        note_repacked(image, previous, sha)
        count += 1
    return dict(repacked=count)


def marked():
    return sorted(image.name for image in bpy.data.images if MARK in image)

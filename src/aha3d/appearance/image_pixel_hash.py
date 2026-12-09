"""Pixel hashes and sizes of images decoded from the opened .blend, cached across Blender processes.

The same packed photograph sits in many scenes (one copy per projection), and decoding and hashing its
float pixels again in every job costs seconds per image; reading only its size decodes it as well. The
decoded pixels and size of an image depend only on its encoded bytes and decoding settings for one Blender
build, so both are cached under those. The bytes are the packed bytes, or for an image an intermediate
scene keeps as a file (image_files) the file's bytes, which must be the ones it was packed with. The cache
is used only for an image whose name and bytes (packed, or its marked file path) are those it had when the
file was opened, or that was packed again from that file (note_repacked), and whose pixels were not edited
since; every other image is decoded and hashed from its pixels.
"""
import hashlib
import json
import os
from pathlib import Path

import bpy
import numpy as np

from aha3d.appearance import image_files

CACHE = Path(os.environ.get('AHA3D_PIXEL_HASH_CACHE') or Path(__file__).resolve().parents[3] / '.runtime' / 'image_pixel_sha256')
VERSION = 'pixels+size/1'  # cache entries: "<pixel sha256> <width> <height>"
_AS_OPENED = {}  # image datablock pointer -> (name, bytes identity) as the opened file had it


def packed_sha256(image):
    return hashlib.sha256(bytes(image.packed_file.data)).hexdigest() if image.packed_file else None


def _opened(image):
    """The identity of an image's bytes as opened: its packed bytes' sha256, the path of a marked file image."""
    if image.packed_file:
        return packed_sha256(image)
    return ('file', image.filepath_raw) if image_files.MARK in image else None


@bpy.app.handlers.persistent
def remember_opened_images(*_):
    _AS_OPENED.clear()
    _AS_OPENED.update({im.as_pointer(): (im.name, _opened(im)) for im in bpy.data.images if not im.is_dirty})


def remember_loaded(images):
    """IMAGES were just read from another .blend into the open file (appended by bpy.data.libraries.load). Like
    the images of an opened file, an unedited one whose pixels are not decoded yet (has_data false) gets its
    pixels from its present bytes, so the cache is used for it from now on; images already recorded keep
    their entry."""
    for im in images:
        if im.as_pointer() not in _AS_OPENED and not im.is_dirty and not im.has_data:
            _AS_OPENED[im.as_pointer()] = (im.name, _opened(im))


def note_repacked(image, previous_path, sha):
    """IMAGE, a marked file image opened from PREVIOUS_PATH, was just packed from that file's bytes (SHA): its
    pixels are those of the packed bytes, so the cache stays usable for it."""
    if not image.is_dirty and _AS_OPENED.get(image.as_pointer()) == (image.name, ('file', previous_path)):
        _AS_OPENED[image.as_pointer()] = (image.name, sha)


def note_externalized(image, sha):
    """IMAGE, opened packed with bytes SHA, now references a file holding those bytes (image_files.externalize):
    the cache stays usable for it."""
    if not image.is_dirty and _AS_OPENED.get(image.as_pointer()) == (image.name, sha):
        _AS_OPENED[image.as_pointer()] = (image.name, ('file', image.filepath_raw))


# Job scripts import this (through appearance_blender) before editing the scene; files opened later in the
# same process are recorded by the load handler.
remember_opened_images()
bpy.app.handlers.load_post.append(remember_opened_images)


def _key(image, content, opened):
    if not content or image.is_dirty or _AS_OPENED.get(image.as_pointer()) != (image.name, opened):
        return None
    build = bpy.app.build_hash.decode() if isinstance(bpy.app.build_hash, bytes) else str(bpy.app.build_hash)
    return hashlib.sha256(json.dumps([VERSION, content, image.colorspace_settings.name, image.alpha_mode,
        image.use_half_precision, bpy.app.version_string, build]).encode()).hexdigest()


def image_record(image):
    """(sha256 of the encoded bytes: packed, or a marked file image's file, which must hold the bytes it was packed
    with; else None, sha256 of Image.pixels as little-endian float32, [width, height]). A file image and its packed
    copy give the same values and share cache entries."""
    content = packed_sha256(image)
    if content:
        key = _key(image, content, content)
    else:
        content = image_files.content_sha256(image)
        key = _key(image, content, ('file', image.filepath_raw))
    if key:
        try:
            cached = (CACHE / key[:2] / key).read_text().split()
        except OSError:
            cached = []
        if len(cached) == 3 and len(cached[0]) == 64:
            return content, cached[0], [int(cached[1]), int(cached[2])]
    size = list(image.size)
    values = np.empty(len(image.pixels), dtype='<f4'); image.pixels.foreach_get(values)
    pixels = hashlib.sha256(values.tobytes()).hexdigest()
    if key:
        try:
            target = CACHE / key[:2] / key; target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name('.%s.%d' % (key, os.getpid()))
            temporary.write_text('%s %d %d' % (pixels, size[0], size[1])); os.replace(temporary, target)
        except OSError:
            pass
    return content, pixels, size


def pixel_hashes(image):
    """(sha256 of the encoded bytes or None, as image_record, sha256 of Image.pixels as little-endian float32)."""
    return image_record(image)[:2]

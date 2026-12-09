"""Render inventories kept as a view-specific part plus content-addressed scene-wide sections.

Every keyframe view of one candidate has its own inventory (source_texture_blender --inventory), but most of
it is the same for all of them: materials, the saved appearance, geometry hashes, surface assignments (13-64 MB
per view; only object bounds, the camera, renderer, frame and the immutable states' camera entries differ).
Given a store directory the producer writes each such section once, as STORE/<sha[:2]>/<sha>.json named by the
SHA-256 of its stored bytes, and the view's inventory.json keeps the rest plus those digests (FORMAT).

read_inventory() returns the full inventory for either form. The stored form keeps every value, nested order
and number exactly; a dict section is stored with its top-level keys sorted (the material order of a view
follows Blender pointers, so views of one candidate differ only in it) and the view's own order is recorded
when it differs. The full inventory written with aha3d.io.write is therefore byte-identical to the file the
producer writes without a store. Stored entries are checked against their digest on every read.

Python standard library only: Blender's Python imports this module.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile

FORMAT = 'aha3d.inventory_split.v1'
# Sections that are the same for every keyframe view of one scene (an absent or null section stays in place).
SHARED = (('materials',), ('material_node_types',), ('geometry',), ('surface_assignments',),
          ('saved_appearance', 'materials'), ('saved_appearance', 'slots'), ('saved_appearance', 'images'),
          ('immutable_state', 'geometry'), ('geometry_camera_state', 'geometry'))


def _text(value):
    # ensure_ascii (the json default): the text is its own byte encoding.
    return json.dumps(value, separators=(',', ':'), allow_nan=False)


def _atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.writing-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def entry_path(store, sha256):
    return Path(store) / sha256[:2] / (sha256 + '.json')


def _stored(value):
    """(stored value, recorded key order or None): a dict section with sorted top-level keys."""
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        return value, None
    keys = list(value)
    ordered = sorted(keys)
    return {k: value[k] for k in ordered}, (None if keys == ordered else keys)


def put(store, value, known=None):
    """Store VALUE once; its digest. KNOWN (optional dict) maps id(value) -> (value, digest, order) for values
    already stored by this process, so a section reused for several views is serialised once."""
    if known is not None and id(value) in known and known[id(value)][0] is value:
        return known[id(value)][1:]
    stored, order = _stored(value)
    text = _text(stored)
    sha256 = hashlib.sha256(text.encode('ascii')).hexdigest()
    path = entry_path(store, sha256)
    try:
        present = path.stat().st_size == len(text)
    except FileNotFoundError:
        present = False
    if not present:
        _atomic(path, text)
    if known is not None:
        known[id(value)] = (value, sha256, order)
    return sha256, order


def _load(store, sha256, cache):
    if sha256 not in cache:
        path = entry_path(store, sha256)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError('Inventory store entry changed: ' + str(path))
        cache[sha256] = data
    # Parsed per use: two sections with the same content stay distinct objects, as in a full file.
    return json.loads(cache[sha256])


def _parent(root, path, copied):
    """The dict holding PATH's last key inside ROOT, each dict on the way copied once (COPIED: paths done), so
    the caller's nested dicts are never changed; None when the path is absent."""
    parent = root
    for depth, key in enumerate(path[:-1]):
        child = parent.get(key)
        if not isinstance(child, dict):
            return None
        if tuple(path[:depth + 1]) not in copied:
            child = parent[key] = dict(child)
            copied.add(tuple(path[:depth + 1]))
        parent = child
    return parent


def split(inventory, store, known=None):
    """The stored form of INVENTORY (the caller's dict is not changed); writes the shared sections to STORE."""
    view = dict(inventory)
    copied, shared = set(), []
    for path in SHARED:
        parent = _parent(view, path, copied)
        if parent is None or parent.get(path[-1]) is None:
            continue
        sha256, order = put(store, parent[path[-1]], known)
        shared.append(dict(path=list(path), sha256=sha256, **({} if order is None else dict(order=order))))
        parent[path[-1]] = None
    return dict(inventory_split=FORMAT, store=str(Path(store).resolve()), shared=shared, inventory=view)


def is_split(data):
    return isinstance(data, dict) and 'inventory_split' in data


def materialize(data, keys=None):
    """The full inventory of DATA (a stored form, or a full inventory returned as it is). KEYS: only these
    top-level sections (in inventory order), loading only the stored entries they need."""
    if not is_split(data):
        return data if keys is None else {k: v for k, v in data.items() if k in keys}
    if data['inventory_split'] != FORMAT:
        raise ValueError('Unknown inventory format: ' + str(data['inventory_split']))
    full = {k: v for k, v in data['inventory'].items() if keys is None or k in keys}
    copied, cache = set(), {}
    for entry in data['shared']:
        path = entry['path']
        parent = _parent(full, path, copied) if path[0] in full else None
        if parent is None:
            continue
        value = _load(data['store'], entry['sha256'], cache)
        if entry.get('order') is not None:
            value = {k: value[k] for k in entry['order']}
        parent[path[-1]] = value
    return full


def read_inventory(path, keys=None):
    """The full inventory saved at PATH in either form (see materialize for KEYS)."""
    return materialize(json.loads(Path(path).read_text()), keys)


def write_inventory(path, inventory, store=None, known=None):
    """Save INVENTORY at PATH: with aha3d.io.write without a store, else in its stored form (one compact line)."""
    if store is None:
        from aha3d.io import write
        write(path, inventory)
    else:
        _atomic(path, _text(split(inventory, store, known)) + '\n')

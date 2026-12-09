"""Read-only, exact-ID queries over a complete staged appearance catalog.

The catalog is Stage._context_bundle plus the original frames/cameras manifests.
Only the small summary is eager; queries return complete original fields. No
scene, image, cache, or referenced path is opened by this module.
"""
import argparse
import copy
import json
from pathlib import Path


SLOT_CONVENTION = (
    'Frame/view slots are zero-based positions in frames.frames and cameras.frames, '
    'not source_frame IDs. Source pixels use the recorded coordinate_conventions; '
    'projected root bounds are not proof of photo correspondence. Material slots '
    'belong to individual objects; different objects may use different materials '
    'at the same slot number.'
)


def _lookup(mapping, identity, label):
    if not isinstance(identity, str) or identity not in mapping:
        raise ValueError('Unknown exact %s: %r' % (label, identity))
    return mapping[identity]


def _frame(bundle, slot):
    frames, cameras = bundle['frames']['frames'], bundle['cameras']['frames']
    if type(slot) is not int or slot < 0 or slot >= len(frames):
        raise ValueError('Unknown frame slot: %r' % (slot,))
    if len(frames) != len(cameras):
        raise ValueError('Frame/camera counts differ')
    frame, camera = frames[slot], cameras[slot]
    if frame.get('slot', slot) != slot or camera.get('slot', slot) != slot:
        raise ValueError('Recorded frame/camera slot differs at %d' % slot)
    if frame['source_frame'] != camera['source_frame']:
        raise ValueError('Frame/camera source_frame differs at slot %d' % slot)
    return frame, camera


def _root(bundle, identity):
    compact = _lookup(bundle['inventory']['roots'], identity, 'root ID')
    source = _lookup(bundle['source_inventory']['roots'], identity, 'source root ID')
    return compact, source


def summary(bundle):
    """All root identities and counts, without material definitions or parts."""
    compact_roots = bundle['inventory']['roots']
    if set(compact_roots) != set(bundle['source_inventory']['roots']):
        raise ValueError('Compact/source root ID sets differ')
    roots = []
    for identity in compact_roots:
        compact, source = _root(bundle, identity)
        names = {entry['material'] for parts in source['views'].values()
                 for part in parts for entry in part.get('materials', [])
                 if entry.get('material') is not None}
        roots.append(dict(id=identity, semantic_class=compact.get('semantic_class'),
                          material_count=len(names), view_slots=list(source['views']),
                          keyframes=compact.get('keyframes', [])))
    slots = list(range(len(bundle['frames']['frames'])))
    for slot in slots:
        _frame(bundle, slot)
    return copy.deepcopy(dict(
        roots=roots, material_count=len(bundle['source_inventory']['materials']),
        frame_slots=slots,
        coordinate_conventions=bundle['inventory'].get('coordinate_conventions'),
        slot_convention=SLOT_CONVENTION))


def query(bundle, kind, identity=None, slot=None):
    """Return exact requested original data; missing IDs never choose a fallback."""
    if kind == 'summary':
        if identity is not None or slot is not None:
            raise ValueError('summary takes no identity or slot')
        return summary(bundle)
    if kind == 'material':
        if slot is not None:
            raise ValueError('material takes no slot')
        result = dict(name=identity, material=_lookup(
            bundle['source_inventory']['materials'], identity, 'material name'))
    elif kind in ('root', 'view'):
        compact, source = _root(bundle, identity)
        if kind == 'root':
            if slot is not None:
                raise ValueError('root takes no slot')
            result = dict(id=identity, root=compact, source_root=source)
            # Include available original planning/bounds fields without inventing them.
            if identity in bundle.get('plan', {}).get('texture', {}):
                result['plan'] = bundle['plan']['texture'][identity]
            if identity in bundle.get('bounds', {}).get('roots', {}):
                result['bounds'] = bundle['bounds']['roots'][identity]
        else:
            _frame(bundle, slot)
            key = str(slot)
            result = dict(id=identity, slot=slot,
                          view=_lookup(compact['views'], key, 'compact root/view slot'),
                          parts=_lookup(source['views'], key, 'source root/view slot'))
    elif kind == 'frame':
        if identity is not None:
            raise ValueError('frame takes slot, not identity')
        frame, camera = _frame(bundle, slot)
        result = dict(slot=slot, frame=frame, camera=camera,
                      frames_metadata={k: v for k, v in bundle['frames'].items() if k != 'frames'},
                      cameras_metadata={k: v for k, v in bundle['cameras'].items() if k != 'frames'})
    else:
        raise ValueError('Unknown inventory query kind: %r' % (kind,))
    return copy.deepcopy(result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', required=True, type=Path)
    commands = parser.add_subparsers(dest='kind', required=True)
    commands.add_parser('summary')
    for kind, argument in [('root', 'ROOT_ID'), ('material', 'MATERIAL_NAME'), ('view', 'ROOT_ID')]:
        command = commands.add_parser(kind)
        command.add_argument('identity', metavar=argument)
        if kind == 'view':
            command.add_argument('slot', metavar='SLOT', type=int)
    commands.add_parser('frame').add_argument('slot', metavar='SLOT', type=int)
    args = parser.parse_args(argv)
    try:
        bundle = json.loads(args.catalog.read_text())
        result = query(bundle, args.kind, getattr(args, 'identity', None), getattr(args, 'slot', None))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

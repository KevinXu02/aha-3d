"""Geometry preflight of a texture proposal on its stage input (master scene, animated camera): for every
operation the checks its apply runs before touching the scene, in seconds and without images or rendering:
the target lookup (appearance_blender.resolve_material_targets) and, for planar_complete, the camera-facing plane
from the operation's keyframe (source_texture_blender.planar_faces: ambiguous or missing planes, deforming
modifiers, instancing, full UV layers).

With `targets_out` in the spec, it also writes what each passing operation changes, for applying independent
keyframe groups at the same time (appearance.group_lanes): the top-level roots of its target objects (whole_object
planes: every mesh under the named roots), their object types, and `visibility` when the operation could change
which surfaces camera rays pass through (clear glass, source_texture_blender.clear_glass), which every other
operation's depth, guard and crop maps see: a procedural finish that transmits light or replaces clear glass,
bundles and exterior views, parameters that change clear glass (checked on a discarded copy, as
appearance_blender.material_op sets them), or a whole_object plane over faces whose see-through state differs.
`collection_instances` records collection instancing, whose material ownership the object mix does not support.

  blender -b MASTER --python texture_preflight_blender.py -- SPEC.json
SPEC: {out, operations: [{index, frame (timeline frame or null), op}], targets_out?}; OUT: {index: error} of the
failing ones; TARGETS_OUT: {schema_version, collection_instances, operations: {index: {roots, types, visibility?}}}.
"""
import json
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.appearance.appearance_blender import material_target_parts, resolve_material_targets  # noqa: E402
from aha3d.appearance.source_texture_blender import planar_faces  # noqa: E402
from aha3d.io import write  # noqa: E402
from aha3d.procedural.schema import INLINE_DEFAULTS  # noqa: E402
from aha3d.video_input import camera as video_camera  # noqa: E402


def visibility_change(op, objects):
    """Why operation OP on OBJECTS could change which surfaces camera rays pass through, or None."""
    from aha3d.appearance.appearance_blender import set_parameters
    from aha3d.appearance.source_texture_blender import clear_glass
    if 'procedural' in op:
        spec = op['procedural']
        kind = spec['kind']
        if kind == 'glass' or (kind == 'sheer' and spec.get('translucency', INLINE_DEFAULTS['sheer']['translucency']) > 0):
            return 'procedural finish transmits light'
        if clear_glass(bpy.data.materials[op['source_material']]):
            return 'procedural finish replaces clear glass'
        return None
    if 'bundle' in op or 'exterior_view' in op or not ('source_texture' in op or 'parameters' in op):
        return 'not a source texture or parameter operation'
    original = bpy.data.materials[op['source_material']]
    before = after = clear_glass(original)
    if op.get('parameters'):
        copy = original.copy()
        try:
            bsdf = next((n for n in copy.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None) if copy.node_tree else None
            set_parameters(copy, bsdf, op['parameters'])
            after = clear_glass(copy)
        except Exception as exc:  # the apply reports its own error; here only the effect is unknown
            return 'parameters could not be checked: %s: %s' % (type(exc).__name__, exc)
        finally:
            bpy.data.materials.remove(copy)
        if after != before:
            return 'parameters change whether rays pass through %s' % original.name
    spec = op.get('source_texture') or {}
    if spec.get('mapping') == 'box_repeat' and before and op.get('parameters', {}).get('bump_strength', .28) and spec.get('strength', 1):
        return 'box_repeat roughness changes whether rays pass through %s' % original.name
    if spec.get('mapping') == 'planar_complete' and spec.get('whole_object'):
        others = sorted({s.material.name for o in objects.values() for s in o.material_slots
                         if s.material and clear_glass(s.material) != after})
        if others:
            return 'whole_object plane over faces that differ in see-through state: %s' % others[:5]
    return None


def target_record(op, objects):
    from aha3d.appearance.source_texture_blender import top_root
    record = dict(roots=sorted({top_root(o) for o in objects.values()}), types=sorted({o.type for o in objects.values()}))
    reason = visibility_change(op, objects)
    if reason:
        record['visibility'] = reason
    return record


def main():
    spec = json.loads(Path(sys.argv[sys.argv.index('--') + 1]).read_text())
    scene = bpy.context.scene
    graph, errors, cameras, targets = {}, {}, {}, {}
    def check(entry, op):
        objects = resolve_material_targets(scene, op['objects'], op['source_material'], graph)
        if (op.get('source_texture') or {}).get('mapping') == 'planar_complete':
            if entry['frame'] not in cameras:
                video_camera.set_frame(scene, entry['frame'])
                cameras[entry['frame']] = scene.camera.matrix_world.translation.copy()
            objects = planar_faces(scene, objects, op, camera=cameras[entry['frame']])[0]
        return objects

    for entry in spec['operations']:
        op, index = entry['op'], str(entry['index'])
        try:
            objects = check(entry, op)
        except (ValueError, KeyError) as exc:
            objects = {}
            parts = material_target_parts(op, exc)
            if len(parts) > 1:
                for part in parts:
                    try:
                        objects.update(check(entry, part))
                    except (ValueError, KeyError):
                        continue  # Blender retries these parts independently and reports the failures.
            if not objects:
                errors[index] = '%s: %s' % (type(exc).__name__, exc)
                continue
        if spec.get('targets_out'):
            targets[index] = target_record(op, objects)
    write(spec['out'], errors)
    if spec.get('targets_out'):
        write(spec['targets_out'], dict(schema_version=1, operations=targets,
                                        collection_instances=any(o.instance_type == 'COLLECTION' for o in bpy.data.objects)))


if __name__ == '__main__':
    main()

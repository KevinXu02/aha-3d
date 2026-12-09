"""Construct furniture symmetry with shared Blender modifier frames."""
import json
import math

import bpy
from mathutils import Matrix

from aha3d.furniture_priors import META, applies, frame_matrix, same_plane

MEMBER = META + '_member'


def owner(obj):
    while obj:
        if obj.get('instance_id'): return obj
        obj = obj.parent
    return None


class FurnitureFrame:
    def __init__(self, root, name='body', center=(0, 0, 0), yaw=0, independent_reason='', parent=None):
        if not root.get('instance_id'):
            raise ValueError('Furniture frame requires an existing semantic root')
        self.obj = bpy.data.objects.new(root['instance_id'] + '_symmetry_' + name, None)
        bpy.context.scene.collection.objects.link(self.obj)
        parent = root if parent is None else parent
        if parent != root and owner(parent) != root:
            raise ValueError('Furniture frame parent belongs to another semantic root')
        bpy.context.view_layer.update()
        self.obj.parent = parent
        self.obj.matrix_world = root.matrix_world @ Matrix(frame_matrix(center, yaw))
        self.obj[META] = name
        self.obj[META + '_independent'] = independent_reason
        bpy.context.view_layer.update()

    def _attach(self, obj):
        if owner(obj) not in (None, owner(self.obj)):
            raise ValueError('Furniture symmetry cannot move another semantic object')
        if obj.parent not in (None, owner(self.obj), self.obj, self.obj.parent):
            raise ValueError('Preserve existing part/joint hierarchy: pass parent=obj.parent to furniture_frame')
        bpy.context.view_layer.update()
        matrix = obj.matrix_world.copy()
        obj.parent = self.obj
        obj.matrix_world = matrix

    def _mirror(self, obj, *, bisect, keep='positive'):
        if obj.type != 'MESH':
            raise ValueError('Convert parametric curves to a mesh before furniture symmetry')
        if keep not in ('positive', 'negative'):
            raise ValueError('Mirror side must be positive or negative')
        self._attach(obj)
        modifier = obj.modifiers.new('Furniture shared symmetry', 'MIRROR')
        modifier.use_axis = (True, False, False)
        modifier.use_bisect_axis = (bisect, False, False)
        modifier.use_bisect_flip_axis = (keep == 'negative', False, False)
        modifier.mirror_object = self.obj
        modifier.use_mirror_merge = True
        modifier.merge_threshold = 1e-7
        obj[MEMBER] = json.dumps(dict(kind='core' if bisect else 'pair', modifier=modifier.name))
        return obj

    def core(self, obj, *, keep='positive'):
        """Keep one observed half, then mirror a central part across this frame."""
        return self._mirror(obj, bisect=True, keep=keep)

    def pair(self, prototype):
        """Build both paired components from a single source mesh."""
        return self._mirror(prototype, bisect=False)

    def radial(self, prototype, *, count):
        if type(count) is not int or count < 2:
            raise ValueError('Radial repetition needs integer count >= 2')
        if prototype.type != 'MESH':
            raise ValueError('Radial furniture prototype must be a mesh')
        self._attach(prototype)
        offset = bpy.data.objects.new(prototype.name + '_radial_step', None)
        bpy.context.scene.collection.objects.link(offset)
        offset.parent = self.obj
        modifier = prototype.modifiers.new('Furniture radial repetition', 'ARRAY')
        modifier.count = count
        modifier.use_relative_offset = modifier.use_constant_offset = False
        modifier.use_object_offset = True
        modifier.offset_object = offset
        prototype[MEMBER] = json.dumps(dict(kind='radial', modifier=modifier.name, count=count))
        return prototype

    def exception(self, obj, reason):
        """A local source-supported difference retains independent geometry."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError('Furniture asymmetry exception requires a source reason')
        self._attach(obj)
        obj[MEMBER] = json.dumps(dict(kind='exception', reason=reason))
        return obj


def furniture_frame(root, name='body', center=(0, 0, 0), yaw=0, independent_reason='', parent=None):
    return FurnitureFrame(root, name, center, yaw, independent_reason, parent)


def finish(scene, *, external_ids=(), targets=None, bake=False):
    """Enforce declared operators after authored edits and after pose fitting.

    Existing scenes are not modified on load. This contract applies when a new
    author/repair script executes. Externally validated, unedited assets can be
    explicitly exempted by their importer; shape edits need local declarations.
    """
    bpy.context.view_layer.update()
    report, missing, planes = [], [], {}
    registered = {owner(o)['instance_id'] for o in scene.objects if MEMBER in o and owner(o)}
    required = None if targets is None else set(targets) | registered
    for obj in scene.objects:
        root = owner(obj)
        if (obj.type not in {'MESH', 'CURVE', 'SURFACE'} or obj.hide_render or root is None
                or not applies(root.get('semantic_class')) or root['instance_id'] in external_ids):
            continue
        value = obj.get(MEMBER)
        group = obj.parent
        if not value or group is None or META not in group:
            if required is not None and root['instance_id'] not in required:
                report.append(dict(root=root['instance_id'], object=obj.name, status='legacy_unconstrained'))
                continue
            missing.append(obj.name); continue
        value = json.loads(value)
        if value['kind'] == 'exception':
            if not value.get('reason', '').strip(): raise ValueError('Empty furniture exception reason')
        else:
            modifier = obj.modifiers.get(value['modifier'])
            if not modifier or not modifier.show_viewport or not modifier.show_render:
                raise ValueError('Furniture symmetry modifier was removed/disabled: ' + obj.name)
            # No later deformation may undo the construction symmetry.
            if list(obj.modifiers)[-1] != modifier:
                raise ValueError('Keep furniture symmetry as the final geometry modifier: ' + obj.name)
            if value['kind'] in ('core', 'pair'):
                if (modifier.type != 'MIRROR' or modifier.mirror_object != group or
                        tuple(modifier.use_axis) != (True, False, False) or
                        bool(modifier.use_bisect_axis[0]) != (value['kind'] == 'core')):
                    raise ValueError('Furniture shared mirror frame changed: ' + obj.name)
                if not group.get(META + '_independent'):
                    matrix = group.matrix_local if group.parent == root else root.matrix_world.inverted() @ group.matrix_world
                    key = root['instance_id']
                    if key in planes and not same_plane(planes[key], matrix):
                        raise ValueError('Fixed furniture parts must share one symmetry plane: ' + obj.name)
                    planes[key] = matrix.copy()
            elif value['kind'] == 'radial':
                if (modifier.type != 'ARRAY' or modifier.count != value['count'] or
                        modifier.use_relative_offset or modifier.use_constant_offset or
                        not modifier.use_object_offset or modifier.offset_object is None):
                    raise ValueError('Furniture radial repeat changed: ' + obj.name)
                rotation = Matrix.Rotation(2 * math.pi / value['count'], 4, 'Z')
                modifier.offset_object.matrix_world = group.matrix_world @ rotation @ group.matrix_world.inverted() @ obj.matrix_world
            else: raise ValueError('Unknown furniture symmetry operation')
        report.append(dict(root=root['instance_id'], object=obj.name, frame=group.name, **value))
    if missing:
        raise ValueError('Use furniture_frame core/pair/radial or a reasoned local exception for: ' + ', '.join(missing))
    bpy.context.view_layer.update()
    if bake:
        # Final full geometry gets independent UVs later: geometric symmetry must
        # never mirror a poster, logo, writing or other asymmetric surface image.
        graph = bpy.context.evaluated_depsgraph_get()
        for item in report:
            if item.get('kind') in (None, 'exception'): continue
            obj = scene.objects[item['object']]
            mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(graph),
                preserve_all_data_layers=True, depsgraph=graph)
            obj.modifiers.clear()
            obj.data = mesh
            item['construction_baked'] = True
    return report

"""Pin world-space material lookups to the surface of objects that are about to move.

The appearance stage's photo projections compute their image lookup from the world-space shading
position (Geometry > Position), and some masks use the world normal, so the pattern belongs to a place
in the room, not to the object: once the object moves or turns, its surface slides through a fixed
projection and the pattern changes. pin_textures() gives every mesh that will move private copies of
the affected materials (and node groups) in which those world-space inputs are rebuilt from object space
with the mesh's current transform: at the current pose every shading point sees exactly the inputs it saw
before, and afterwards the inputs travel with the surface. Any other world- or view-space input that
cannot be pinned this way is reported as an error instead of being left to slide.
"""
import bpy
from mathutils import Matrix

PINNED = {'Position': ('Object', 'POINT'), 'Normal': ('Normal', 'NORMAL'), 'True Normal': ('Normal', 'NORMAL')}
UNSUPPORTED = {('ShaderNodeNewGeometry', 'Tangent'), ('ShaderNodeTexCoord', 'Window'), ('ShaderNodeTexCoord', 'Camera'),
               ('ShaderNodeTexCoord', 'Reflection'), ('ShaderNodeObjectInfo', 'Location')}


def _sources(tree):
    """Linked world-dependent outputs in this tree: (node, output name, pinnable)."""
    found = []
    for link in tree.links:
        node, name = link.from_node, link.from_socket.name
        if node.bl_idname == 'ShaderNodeNewGeometry' and name in PINNED:
            found.append((link, True))
        elif (node.bl_idname, name) in UNSUPPORTED or (
                node.bl_idname == 'ShaderNodeTexCoord' and name == 'Object' and node.object is not None) or (
                node.bl_idname == 'ShaderNodeVectorTransform' and 'WORLD' in (node.convert_from, node.convert_to)):
            found.append((link, False))
    return found


def _depends(tree, seen=None):
    seen = set() if seen is None else seen
    if tree.name in seen:
        return False
    seen.add(tree.name)
    return bool(_sources(tree)) or any(n.bl_idname == 'ShaderNodeGroup' and n.node_tree and _depends(n.node_tree, seen)
                                       for n in tree.nodes)


def _rest_transform(matrix):
    """Location, XYZ Euler and scale whose Mapping-node composition equals matrix (mirrors allowed)."""
    flip = matrix.to_3x3().determinant() < 0
    base = matrix @ Matrix.Diagonal((-1, 1, 1, 1)) if flip else matrix
    loc, rot, scale = base.decompose()
    if flip:
        scale.x = -scale.x
    again = Matrix.LocRotScale(loc, rot, scale)
    error = max(abs(a - b) for r1, r2 in zip(again, matrix) for a, b in zip(r1, r2))
    if error > 1e-5:
        raise ValueError('Transform has shear (%.2g); a Mapping node cannot pin it' % error)
    return loc, rot.to_euler('XYZ'), scale


def _patch(tree, loc, euler, scale, where, report):
    mapped = {}
    for link, pinnable in _sources(tree):
        node, name = link.from_node, link.from_socket.name
        if not pinnable:
            raise ValueError('%s uses %s.%s, which cannot be pinned to the object' % (where, node.bl_idname, name))
        coord_out, kind = PINNED[name]
        if kind not in mapped:
            coords = tree.nodes.new('ShaderNodeTexCoord')
            mapping = tree.nodes.new('ShaderNodeMapping')
            mapping.vector_type = kind
            mapping.label = 'Pinned rest-pose world ' + ('position' if kind == 'POINT' else 'normal')
            y = node.location.y - 200 * len(mapped)
            coords.location, mapping.location = (node.location.x - 400, y), (node.location.x - 200, y)
            if kind == 'POINT':
                mapping.inputs['Location'].default_value = loc
            mapping.inputs['Rotation'].default_value = euler
            mapping.inputs['Scale'].default_value = scale
            tree.links.new(coords.outputs[coord_out], mapping.inputs['Vector'])
            mapped[kind] = mapping
        target = link.to_socket
        tree.links.remove(link)
        tree.links.new(mapped[kind].outputs['Vector'], target)
        report.append(where + ': ' + name)
    for node in tree.nodes:
        if node.bl_idname == 'ShaderNodeGroup' and node.node_tree and _depends(node.node_tree):
            node.node_tree = node.node_tree.copy()
            _patch(node.node_tree, loc, euler, scale, where + ' > ' + node.node_tree.name, report)


def pin_textures(meshes):
    """Pin every world-dependent material on these mesh objects at their current pose; returns a report."""
    report = {}
    bpy.context.view_layer.update()
    for obj in meshes:
        slots = [s for s in obj.material_slots if s.material and s.material.use_nodes and _depends(s.material.node_tree)]
        if not slots:
            continue
        loc, euler, scale = _rest_transform(obj.matrix_world)
        changes = []
        for slot in slots:
            copy = slot.material.copy()
            copy.name = slot.material.name + ' | pinned ' + obj.name
            _patch(copy.node_tree, loc, euler, scale, copy.name, changes)
            slot.link = 'OBJECT'  # this object only; shared mesh data and other users keep the original
            slot.material = copy
        report[obj.name] = changes
    return report

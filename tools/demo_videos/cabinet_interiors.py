"""Build leaf-aligned recesses and moving drawer boxes for room demos."""

from itertools import product

import bmesh
import bpy
from mathutils import Matrix, Vector


FRAME_INSET = .015
BACK_WALL = .018
BOARD = .012


def bounds(obj, to_leaf):
    points = [to_leaf @ obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    return [Vector(fn(p[i] for p in points) for i in range(3)) for fn in (min, max)]


def leaf_frame(panel, front_hint):
    """Return a rigid metre-scale frame with Y pointing into the cabinet."""
    rotation = panel.matrix_world.to_3x3()
    candidates = [Vector((axis.x, axis.y, 0)).normalized() for axis in rotation.col if axis.xy.length > 1e-6]
    corners = [rotation @ Vector(c) for c in panel.bound_box]
    inward = min(candidates, key=lambda axis: max(p.dot(axis) for p in corners) - min(p.dot(axis) for p in corners))
    if inward.dot(front_hint) > 0:
        inward.negate()
    up = Vector((0, 0, 1))
    frame = Matrix((inward.cross(up), inward, up)).transposed().to_4x4()
    frame.translation = panel.matrix_world.translation
    return frame


def box_object(name, frame, boxes, material, parent=None):
    """Create one mesh with outward-facing faces for each board."""
    vertices, faces = [], []
    corners = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
               (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
    sides = ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    for lo, hi in boxes:
        start = len(vertices)
        vertices.extend(tuple((lo, hi)[c[i]][i] for i in range(3)) for c in corners)
        faces.extend(tuple(start + i for i in side) for side in sides)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
        obj.matrix_parent_inverse = parent.matrix_world.inverted()
    obj.matrix_world = frame
    return obj


def image_color(tree):
    for node in tree.nodes:
        if node.type == 'GROUP' and node.node_tree:
            color = image_color(node.node_tree)
            if color is not None:
                return color
        if node.type != 'TEX_IMAGE' or node.image is None:
            continue
        image = node.image
        width, height = image.size
        channels = image.channels
        if not width or not height or channels < 3:
            continue
        pixels = image.pixels
        totals = [0., 0., 0.]
        count = 0
        for y in range(0, height, max(1, height // 24)):
            for x in range(0, width, max(1, width // 24)):
                start = (y * width + x) * channels
                for i, value in enumerate(pixels[start:start + 3]):
                    totals[i] += value
                count += 1
        return tuple(.8 * value / count for value in totals)
    return None


def interior_material(name, carcasses, color):
    if color is None:
        for obj in carcasses:
            for slot in obj.material_slots:
                if slot.material and slot.material.node_tree:
                    color = image_color(slot.material.node_tree)
                    if color is not None:
                        break
            if color is not None:
                break
    rgb = tuple(color[:3]) if color is not None else (.55, .5, .45)
    material = bpy.data.materials.new(name + ' interior')
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = (*rgb, 1.)
    bsdf.inputs['Roughness'].default_value = .7
    material.diffuse_color = (*rgb, 1.)
    return material, rgb


def closed_volume(mesh):
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        if not bm.faces or any(not edge.is_manifold or not edge.is_contiguous for edge in bm.edges):
            return 0.
        return abs(bm.calc_volume())
    finally:
        bm.free()


def cut_carcasses(carcasses, cutter, material):
    """Evaluate every cut before replacing any carcass data in the demo scene."""
    pending = []
    graph = bpy.context.evaluated_depsgraph_get()
    for obj in carcasses:
        volume = closed_volume(obj.evaluated_get(graph).data)
        if not volume:
            reason = obj.name + ' is not a closed manifold'
            break
        modifier = obj.modifiers.new('Demo cavity', 'BOOLEAN')
        modifier.operation = 'DIFFERENCE'
        modifier.solver = 'EXACT'
        modifier.material_mode = 'TRANSFER'
        modifier.object = cutter
        try:
            bpy.context.view_layer.update()
            mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(graph), preserve_all_data_layers=True,
                                                   depsgraph=graph)
        except RuntimeError as exc:
            reason = 'Exact Boolean failed on ' + obj.name + ': ' + str(exc)
            break
        finally:
            obj.modifiers.remove(modifier)
        pending.append((obj, mesh))
        cut_volume = closed_volume(mesh)
        cut_faces = {i for i, mat in enumerate(mesh.materials) if mat == material}
        if not 0. < cut_volume < volume or not any(p.material_index in cut_faces for p in mesh.polygons):
            reason = 'Exact Boolean did not produce a closed recess in ' + obj.name
            break
    else:
        for obj, mesh in pending:
            slots = [(slot.link, slot.material) for slot in obj.material_slots]
            obj.modifiers.clear()
            obj.data = mesh
            for slot, (link, assigned) in zip(obj.material_slots, slots):
                slot.link = link
                slot.material = assigned
        bpy.context.view_layer.update()
        return None
    for _, mesh in pending:
        bpy.data.meshes.remove(mesh)
    return reason


def fallback_liner(name, frame, lo, hi, material, root):
    """Put the back and four returns on the visible side of the intact carcass."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    t = .001
    boxes = [
        ((x0, y1, z0), (x1, y1 + t, z1)),
        ((x0 - t, y0, z0), (x0, y1, z1)),
        ((x1, y0, z0), (x1 + t, y1, z1)),
        ((x0 - t, y0, z0 - t), (x1 + t, y1, z0)),
        ((x0 - t, y0, z1), (x1 + t, y1, z1 + t)),
    ]
    return box_object(name + ' liner', frame, boxes, material, root)


def drawer_box(name, frame, lo, hi, material, pivot):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    boxes = [
        ((x0, y0, z0), (x1, y1, z0 + BOARD)),
        ((x0, y0, z0 + BOARD), (x0 + BOARD, y1, z1)),
        ((x1 - BOARD, y0, z0 + BOARD), (x1, y1, z1)),
        ((x0 + BOARD, y1 - BOARD, z0 + BOARD), (x1 - BOARD, y1, z1)),
    ]
    return box_object(name + ' drawer box', frame, boxes, material, pivot)


def build_interior(root, members, parts, frame, pivot, *, color, shelves, drawer):
    panel = members[0]
    to_leaf = frame.inverted()
    front_lo, front_hi = bounds(panel, to_leaf)
    lo, hi = front_lo.copy(), front_hi.copy()
    # Give the moving boards half a millimetre of clearance around each edge.
    inset = FRAME_INSET - .0005 if drawer else FRAME_INSET
    for axis in (0, 2):
        lo[axis] += inset
        hi[axis] -= inset
    name = 'Demo ' + panel.name
    candidates, trim = [], []
    for obj in parts:
        if obj in members:
            continue
        a, b = bounds(obj, to_leaf)
        if not all(a[i] < hi[i] and b[i] > lo[i] for i in (0, 2)):
            continue
        if a.y <= front_hi.y + .08 and b.y > front_hi.y + .04:
            candidates.append((obj, a.y, b.y))
        elif drawer and a.y >= front_lo.y and a.y < front_hi.y < b.y:
            # A stationary stile can overlap a drawer opening behind its face.
            trim.append((obj, a.y))
    carcasses = [obj for obj, _, _ in candidates]
    material, rgb = interior_material(name, carcasses, color)
    report = {'cavity_box': None, 'method': 'fallback', 'interior_color': rgb, 'shelves': 0,
              'drawer_box_dims': None, 'carcasses': [o.name for o in carcasses]}
    if lo.x >= hi.x or lo.z >= hi.z:
        report['fallback_reason'] = 'Leaf too small for the frame inset'
        return report, None

    mouth = min((a for _, a, _ in candidates), default=front_hi.y + .025)
    lo.y = mouth
    hi.y = max((b for _, _, b in candidates), default=mouth) - BACK_WALL
    reason = 'No carcass behind the leaf'
    if candidates and hi.y > max(front_hi.y, mouth):
        cut_lo = lo.copy()
        cut_lo.y = min(front_hi.y, mouth, *(y for _, y in trim)) - .005
        cutter = box_object(name + ' cutter', frame, [(cut_lo, hi)], material)
        try:
            reason = cut_carcasses(carcasses + [obj for obj, _ in trim], cutter, material)
            if trim and reason is None:
                report['trim_cut'] = [obj.name for obj, _ in trim]
        finally:
            cutter_mesh = cutter.data
            bpy.data.objects.remove(cutter, do_unlink=True)
            bpy.data.meshes.remove(cutter_mesh)
    elif candidates:
        reason = 'Carcass is too shallow for a recess'
    if reason is None:
        report['method'] = 'boolean'
    else:
        report['fallback_reason'] = reason
        # Extend the shallow liner into the door's thickness if the door and case touch.
        hi.y = min(mouth, front_hi.y + .035) - .002
        lo.y = max(front_lo.y + .001, min(front_hi.y, hi.y - .004))
        if lo.y >= hi.y:
            report['fallback_reason'] += '; no space for a liner behind the front'
            return report, None
        fallback_liner(name, frame, lo, hi, material, root)

    corners = [frame @ Vector(corner) for corner in product(*zip(lo, hi))]
    report['cavity_box'] = {key: [float(fn(p[i] for p in corners)) for i in range(3)]
                            for key, fn in (('min', min), ('max', max))}

    if not drawer:
        count = shelves if shelves is not None else int(hi.z - lo.z > .45)
        for i in range(count):
            z = lo.z + (hi.z - lo.z) * (i + 1) / (count + 1)
            box_object(name + ' shelf', frame,
                       [((lo.x, lo.y + .001, z - .009), (hi.x, hi.y, z + .009))], material, root)
        report['shelves'] = count
        return report, None

    existing = next((obj for obj in members[1:] if 'box' in obj.name.lower()), None)
    if existing is not None:
        a, b = bounds(existing, to_leaf)
        report['drawer_box_dims'] = [b.x - a.x, b.z - a.z, b.y - a.y]
        report['existing_drawer_box'] = existing.name
        return report, None
    depth = min(hi.y - lo.y - .01, hi.y - front_hi.y - .001, .45)
    a = Vector((front_lo.x + FRAME_INSET, front_hi.y, front_lo.z + FRAME_INSET))
    b = Vector((front_hi.x - FRAME_INSET, front_hi.y + depth, front_hi.z - FRAME_INSET))
    if b.x - a.x <= 2 * BOARD or min(b.z - a.z, depth) <= BOARD:
        report['drawer_box_reason'] = 'Insufficient space for 1.2 cm drawer boards'
        return report, None
    report['drawer_box_dims'] = [b.x - a.x, b.z - a.z, depth]
    return report, drawer_box(name, frame, a, b, material, pivot)

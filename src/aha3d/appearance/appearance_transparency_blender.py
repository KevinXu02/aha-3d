"""Transparency in Blender: the exterior-view operation, the surface survey and preset trials.

exterior_view (a material operation): `surface` makes the named surfaces show the source photo
(camera projection, emission, unlit) on view paths, keeping their shading for room light; `behind` adds one plane behind each named glass object, in
the gap between the glass and whatever is behind it, showing the photo where the glass is the
first visible surface (other objects' pixels filled from the glass pixels). The planes are tagged
EXTERIOR_LAYER: camera, glossy and transmission rays see them; they cast no shadow and send no
diffuse light into the room.

survey: per (root, material) surface visible in the source view (first camera hit, see-through
shaders included): visible pixels, photo bounds, share inside the photo's glass/mirror
segmentation, shader values.

trials: per candidate surface, render only its region as it is and with each preset (a list of
material operations), restoring the scene after each preset.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.appearance.source_texture import EXTERIOR_LAYER
from aha3d.appearance.source_texture_blender import instance_key, instance_roots, projection_matrix, render_instance_visibility
from aha3d.io import digest, read, write

MAP_WIDTH = 512
MAX_GAP = .05     # m behind the glass's back face at most
MIN_GAP = .004    # m; a smaller gap puts the plane inside the glass thickness


def first_hit(scene, dg, origin, direction, visibility, skip=()):
    """(location, instance key, evaluated object, polygon index) of the first visible surface,
    see-through shaders included; objects named in `skip` are passed through."""
    start = origin.copy()
    for _ in range(64):
        hit, location, _, index, obj, transform = scene.ray_cast(dg, start, direction)
        if not hit:
            return None
        if visibility.get(instance_key(obj, transform), False) and obj.original.name not in skip:
            return location, instance_key(obj, transform), obj, index
        start = location + direction * 1e-4
    return None


def slot_material(obj, index, cache, dg):
    """Material of polygon `index` (of the evaluated mesh, modifiers applied) of the object a ray hit."""
    name = obj.original.name
    if name not in cache:
        evaluated = obj.evaluated_get(dg)
        mesh = evaluated.to_mesh()
        cache[name] = np.asarray([p.material_index for p in mesh.polygons], dtype=np.int32)
        evaluated.to_mesh_clear()
    indices = cache[name]
    if not 0 <= index < len(indices):
        return None
    slots = obj.original.material_slots
    return slots[indices[index]].material if indices[index] < len(slots) else None


def rays(scene, size):
    w = min(MAP_WIDTH, size[0])
    h = max(1, round(w * size[1] / size[0]))
    inv = projection_matrix(scene).inverted()
    origin = scene.camera.matrix_world.translation.copy()
    for y in range(h):
        for x in range(w):
            p = inv @ Vector((2 * (x + .5) / w - 1, 2 * (y + .5) / h - 1, 0, 1))
            yield (w, h), (h - 1 - y, x), origin, (Vector(p[:3]) / p.w - origin).normalized()


def surface_map(scene, size):
    """Index of the first visible (root, object, material) per pixel, MAP_WIDTH wide, rows from the top."""
    dg = bpy.context.evaluated_depsgraph_get()
    visibility, roots = render_instance_visibility(scene, dg), instance_roots(dg)
    keys, ids, faces = {}, None, {}
    for shape, (row, column), origin, direction in rays(scene, size):
        if ids is None:
            ids = np.full((shape[1], shape[0]), -1, np.int32)
        hit = first_hit(scene, dg, origin, direction, visibility)
        if hit:
            material = slot_material(hit[2], hit[3], faces, dg)
            key = (roots.get(hit[1]), hit[2].original.name, material.name if material else None)
            ids[row, column] = keys.setdefault(key, len(keys))
    return ids, [list(k) for k, _ in sorted(keys.items(), key=lambda kv: kv[1])]


def surface_map_cached(scene, size, cache):
    if 'surface_map' not in cache:
        cache['surface_map'] = surface_map(scene, size)
    return cache['surface_map']


def shader_values(material):
    if material is None or material.node_tree is None:
        return dict(kind='none')
    nodes = material.node_tree.nodes
    output = next((n for n in nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
    surface = output.inputs['Surface'].links[0].from_node if output and output.inputs['Surface'].is_linked else None
    images = sorted(n.image.name for n in nodes if n.type == 'TEX_IMAGE' and n.image)
    bsdf = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)
    values = dict(kind=surface.type if surface else 'none', images=len(images))
    if bsdf:
        get = lambda name: None if bsdf.inputs[name].is_linked else bsdf.inputs[name].default_value
        color = get('Base Color')
        values.update(color=None if color is None else [round(c, 3) for c in color[:3]],
                      **{key: None if get(name) is None else round(float(get(name)), 3) for key, name in (
                          ('roughness', 'Roughness'), ('metallic', 'Metallic'), ('transmission', 'Transmission Weight'),
                          ('alpha', 'Alpha'), ('emission_strength', 'Emission Strength'))})
    return values


def survey(spec, out):
    from aha3d.appearance.texture_guards import load_class_masks, resample
    scene = bpy.context.scene
    size = spec['size']
    ids, keys = surface_map(scene, size)
    masks = {name: resample(mask, (ids.shape[1], ids.shape[0])) for name, mask in load_class_masks(spec.get('class_masks')).items()
             if name in ('glass', 'mirror')}
    scale = size[0] / ids.shape[1]
    surfaces = {}
    for index, (root, obj, material) in enumerate(keys):
        own = ids == index
        entry = surfaces.setdefault((root, material), dict(root=root, material=material, objects=[], pixels=0,
                                                           glass=0., mirror=0., rows=[], columns=[]))
        entry['objects'].append(obj)
        entry['pixels'] += int(own.sum())
        for name, mask in masks.items():
            entry[name] += float(mask[own].sum())
        rows, columns = np.nonzero(own)
        entry['rows'] += [int(rows.min()), int(rows.max()) + 1]
        entry['columns'] += [int(columns.min()), int(columns.max()) + 1]
    result = []
    for entry in surfaces.values():
        rows, columns = entry.pop('rows'), entry.pop('columns')
        bounds = [min(columns) * scale, min(rows) * scale, max(columns) * scale, max(rows) * scale]
        result.append(dict(entry, objects=sorted(set(entry['objects'])), fraction=entry['pixels'] / ids.size,
                           glass=round(entry['glass'] / entry['pixels'], 3), mirror=round(entry['mirror'] / entry['pixels'], 3),
                           bbox_px=[round(min(max(v, 0), size[i % 2]), 1) for i, v in enumerate(bounds)],
                           shader=shader_values(bpy.data.materials.get(entry['material'])) if entry['material'] else dict(kind='none')))
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / 'surface_map.npz', ids=ids, keys=np.asarray([json.dumps(k) for k in keys], dtype=object))
    write(out / 'survey.json', dict(schema_version=1, source_scene=bpy.data.filepath, size=size, map_size=[ids.shape[1], ids.shape[0]],
                                    segmentation=sorted(masks), surface_map=str(out / 'surface_map.npz'),
                                    surfaces=sorted(result, key=lambda s: -s['pixels'])))


# ---------- exterior view ----------
def photo_emission(scene, tree, image):
    """Emission output showing `image` by the saved camera's projection of the surface position."""
    nodes, links = tree.nodes, tree.links

    def math_node(operation, a, b):
        node = nodes.new('ShaderNodeMath'); node.operation = operation
        for socket, value in zip(node.inputs, (a, b)):
            links.new(value, socket) if hasattr(value, 'node') else setattr(socket, 'default_value', value)
        return node.outputs[0]
    geometry = nodes.new('ShaderNodeNewGeometry')
    clip = []
    for row in projection_matrix(scene):
        dot = nodes.new('ShaderNodeVectorMath'); dot.operation = 'DOT_PRODUCT'
        links.new(geometry.outputs['Position'], dot.inputs[0]); dot.inputs[1].default_value = tuple(row[:3])
        clip.append(math_node('ADD', dot.outputs['Value'], row[3]))
    coords = nodes.new('ShaderNodeCombineXYZ')
    for axis, socket in zip((0, 1), ('X', 'Y')):
        links.new(math_node('ADD', math_node('MULTIPLY', math_node('DIVIDE', clip[axis], clip[3]), .5), .5), coords.inputs[socket])
    texture = nodes.new('ShaderNodeTexImage'); texture.image = image; texture.extension = 'EXTEND'
    links.new(coords.outputs[0], texture.inputs['Vector'])
    emission = nodes.new('ShaderNodeEmission'); emission.inputs['Strength'].default_value = 1
    links.new(texture.outputs['Color'], emission.inputs['Color'])
    return emission.outputs[0]


def projected_emission(scene, name, image):
    """Unlit material showing `image` by camera projection (exterior planes)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    output = mat.node_tree.nodes.new('ShaderNodeOutputMaterial')
    mat.node_tree.links.new(photo_emission(scene, mat.node_tree, image), output.inputs['Surface'])
    mat['exterior_view_image'] = image.name
    return mat


def shown_on_view_paths(scene, original, name, image):
    """Copy of `original` that shows the photo on view paths and keeps its own shading for the
    room's light transport (a surface that is the outdoor view)."""
    from aha3d.appearance.appearance_blender import view_path
    mat = original.copy(); mat.name = name
    tree = mat.node_tree
    output = next((n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
    if not output or not output.inputs['Surface'].is_linked:
        raise ValueError('exterior view needs a linked surface output: ' + original.name)
    mix = tree.nodes.new('ShaderNodeMixShader')
    tree.links.new(view_path(tree), mix.inputs['Fac'])
    tree.links.new(output.inputs['Surface'].links[0].from_socket, mix.inputs[1])
    tree.links.new(photo_emission(scene, tree, image), mix.inputs[2])
    tree.links.new(mix.outputs[0], output.inputs['Surface'])
    mat['exterior_view_image'] = image.name
    return mat


def exterior_image(photo, own, name):
    """Packed photo copy: the glass's own pixels (one pixel inside its edge) kept, the rest
    filled from them, so frames and curtains in front are not painted onto the outside."""
    from aha3d.appearance.texture_guards import erode, push_pull_fill, resample
    w, h = photo.size
    keep = resample(own, (w, h))
    inner = erode(keep, 1)
    keep = inner if inner.sum() >= .25 * keep.sum() else keep
    pixels = np.empty(len(photo.pixels), dtype=np.float32); photo.pixels.foreach_get(pixels)
    top = pixels.reshape((h, w, 4))[::-1].copy()
    top[..., :3] = push_pull_fill(top[..., :3], keep)
    top[..., 3] = 1  # an RGBA photo's alpha would not survive the packed byte round trip
    image = bpy.data.images.new(name, width=w, height=h)
    image.colorspace_settings.name = photo.colorspace_settings.name
    image.pixels.foreach_set(np.ascontiguousarray(top[::-1]).ravel()); image.pack()
    return image, int(keep.sum())


def plane_behind(scene, obj, index, material):
    """A plane parallel to the glass faces of `obj` (slot `index`), just behind them."""
    dg = bpy.context.evaluated_depsgraph_get()
    matrix, normal_matrix = obj.matrix_world, obj.matrix_world.to_3x3().inverted().transposed()
    faces = [f for f in obj.data.polygons if f.material_index == index]
    if not faces:
        raise ValueError('exterior view: no glass faces on ' + obj.name)
    # The pane's normal is the dominant axis of its area-weighted face normals (front and back faces
    # of a box point opposite ways, so their plain sum cancels).
    moments, center, area = np.zeros((3, 3)), Vector(), 0.
    for face in faces:
        weight = face.area
        n = np.asarray((normal_matrix @ face.normal).normalized())
        moments += weight * np.outer(n, n)
        center += (matrix @ face.center) * weight
        area += weight
    camera = scene.camera.matrix_world.translation
    center /= area
    normal = Vector(np.linalg.eigh(moments)[1][:, -1]).normalized()
    if normal.dot(center - camera) < 0:
        normal = -normal
    points = [matrix @ obj.data.vertices[v].co for f in faces for v in f.vertices]
    depth = [normal.dot(p - center) for p in points]
    front, back = min(depth), max(depth)
    side = normal.cross(Vector((0, 0, 1)))
    side = side.normalized() if side.length > 1e-6 else normal.cross(Vector((1, 0, 0))).normalized()
    up = normal.cross(side).normalized()
    us, vs = [side.dot(p - center) for p in points], [up.dot(p - center) for p in points]
    visibility = render_instance_visibility(scene, dg)
    gaps = []
    for face in faces[:64]:
        # The first visible surface behind the glass's back face along a camera ray through it.
        direction, start = ((matrix @ face.center) - camera).normalized(), camera.copy()
        for _ in range(64):
            hit, location, _, _, other, transform = scene.ray_cast(dg, start, direction)
            if not hit:
                break
            gap = normal.dot(location - center) - back
            if other.original.name != obj.name and gap > -1e-4 and visibility.get(instance_key(other, transform), False):
                gaps.append(gap)
                break
            start = location + direction * 1e-4
    gap = float(np.median(gaps)) if gaps else float('inf')
    offset = back + min(MAX_GAP, gap / 2) if gap > MIN_GAP or back - front < 1e-3 else (front + back) / 2
    margin = .02
    u0, u1, v0, v1 = min(us) - margin, max(us) + margin, min(vs) - margin, max(vs) + margin
    origin = center + normal * offset
    corners = [origin + side * u + up * v for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
    mesh = bpy.data.meshes.new(obj.name + ' exterior view')
    mesh.from_pydata([tuple(c) for c in corners], [], [(0, 1, 2, 3)])
    mesh.materials.append(material)
    plane = bpy.data.objects.new(obj.name + ' exterior view', mesh)
    for collection in obj.users_collection:
        collection.objects.link(plane)
    root = obj
    while root.parent:
        root = root.parent
    plane.parent = root
    plane.matrix_parent_inverse = root.matrix_world.inverted()
    plane[EXTERIOR_LAYER] = True
    plane['appearance_exterior_for'] = obj.name
    for attribute, value in (('visible_diffuse', False), ('visible_shadow', False), ('visible_volume_scatter', False),
                             ('visible_camera', True), ('visible_glossy', True), ('visible_transmission', True)):
        setattr(plane, attribute, value)
    return dict(object=plane.name, glass=obj.name, center=[round(x, 4) for x in origin], normal=[round(x, 4) for x in normal],
                size=[round(u1 - u0, 3), round(v1 - v0, 3)], glass_thickness=round(back - front, 4),
                gap_behind=None if gap == float('inf') else round(gap, 4), offset_from_center=round(offset, 4))


def apply_exterior_view(scene, objects, op, out, cache):
    spec = op['exterior_view']
    original = bpy.data.materials[op['source_material']]
    matched = [(o, i) for o in objects.values() for i, s in enumerate(o.material_slots) if s.material == original]
    if not matched:
        raise ValueError('No named material slots matched: ' + str(op))
    photo = bpy.data.images.load(spec['image'], check_existing=True)
    size = list(photo.size)
    binding = dict(image=spec['image'], sha256=digest(spec['image']), mode=spec['mode'], packed=True,
                   projection='saved-camera homogeneous world-position projection; emission strength 1 (unlit) on view paths')
    if spec['mode'] == 'surface':
        photo_copy = photo.copy(); photo_copy.pack()
        mat = shown_on_view_paths(scene, original, original.name + ' | exterior view', photo_copy)
        for obj, i in matched:
            obj.material_slots[i].link = 'OBJECT'; obj.material_slots[i].material = mat
        return dict(operation=op, changed=sorted({o.name for o, _ in matched}), material=mat.name, binding=binding)
    if any(o.type != 'MESH' for o, _ in matched):
        raise ValueError('exterior view behind glass needs mesh glass objects')
    ids, keys = surface_map_cached(scene, size, cache)
    names = {o.name for o, _ in matched}
    own = np.isin(ids, [k for k, (_, obj, material) in enumerate(keys) if obj in names and material == original.name])
    if not own.any():
        raise ValueError('exterior view: the glass is not visible in the source view')
    image, kept = exterior_image(photo, own, original.name + ' | exterior view photo')
    mat = projected_emission(scene, original.name + ' | exterior view', image)
    planes = [plane_behind(scene, obj, i, mat) for obj, i in matched]
    binding.update(kept_glass_pixels=kept, planes=planes, light='planes are seen through the glass only: no shadow, no diffuse light')
    return dict(operation=op, changed=sorted(names), material=mat.name, binding=binding)


def exterior_layer_report(scene):
    """Checks of every tagged exterior plane: one quad under a root, unlit projected photo."""
    report = []
    for obj in bpy.data.objects:
        if not obj.get(EXTERIOR_LAYER):
            continue
        materials = [s.material for s in obj.material_slots]
        ok = (obj.type == 'MESH' and len(obj.data.vertices) == 4 and len(obj.data.polygons) == 1 and obj.parent is not None
              and materials and all(m and m.get('exterior_view_image') and bpy.data.images[m['exterior_view_image']].packed_file
                                    and {n.type for n in m.node_tree.nodes} <= {'NEW_GEOMETRY', 'VECT_MATH', 'MATH', 'COMBXYZ', 'TEX_IMAGE',
                                                                                'EMISSION', 'OUTPUT_MATERIAL'} for m in materials)
              and not obj.visible_shadow and not obj.visible_diffuse)
        if not ok:
            raise ValueError('Invalid exterior view layer: ' + obj.name)
        report.append(dict(object=obj.name, glass=obj.get('appearance_exterior_for'), parent=obj.parent.name,
                           material=materials[0].name, image=materials[0]['exterior_view_image']))
    return report


# ---------- trials ----------
def snapshot(objects):
    return dict(slots={o.name: [(s.link, s.material) for s in o.material_slots] for o in objects},
                data={kind: set(getattr(bpy.data, kind)) for kind in ('objects', 'meshes', 'materials', 'images')})


def restore(state):
    for name, slots in state['slots'].items():
        obj = bpy.data.objects[name]
        for slot, (link, material) in zip(obj.material_slots, slots):
            slot.link = link
            if link == 'OBJECT' or slot.material != material:
                slot.material = material
    for kind in ('objects', 'meshes', 'materials', 'images'):
        collection = getattr(bpy.data, kind)
        for block in set(collection) - state['data'][kind]:
            collection.remove(block)


def apply_ops(ops, out, cache):
    from aha3d.appearance.appearance_blender import material_op, resolve_material_targets
    return [material_op(op, resolve_material_targets(bpy.context.scene, op['objects'], op['source_material']), out, cache)
            for op in ops]


def trials(spec, out):
    from aha3d.appearance.appearance_ablation_blender import set_region
    from aha3d.appearance.appearance_blender import render
    recipe = read(spec)
    if Path(bpy.data.filepath).resolve() != Path(recipe['source_scene']).resolve():
        raise ValueError('Wrong source scene')
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    scene, cache = bpy.context.scene, {}
    applied = apply_ops(recipe.get('apply', []), out, cache)
    if applied:
        cache.pop('surface_map', None)  # recomputed on the scene with the applied choices
    bpy.context.view_layer.update()
    scene.render.use_persistent_data = True
    results = {}
    for candidate in recipe['candidates']:
        folder = out / candidate['id']
        folder.mkdir()
        set_region(scene, candidate['render_region'])
        started = time.time()
        render(scene, folder / 'keep.png')
        entry = dict(keep=str(folder / 'keep.png'), presets={}, failed={})
        targets = [bpy.data.objects[n] for root in candidate['objects'] for n in _members(root)]
        for preset in candidate['presets']:
            state = snapshot(targets)
            try:
                reports = apply_ops(preset['ops'], out, cache)
                bpy.context.view_layer.update()
                render(scene, folder / (preset['name'] + '.png'))
                entry['presets'][preset['name']] = dict(image=str(folder / (preset['name'] + '.png')),
                                                        planes=[p for r in reports for p in r['binding'].get('planes', [])])
            except ValueError as exc:
                entry['failed'][preset['name']] = str(exc)[:400]
            restore(state)
            bpy.context.view_layer.update()
        entry['seconds'] = round(time.time() - started, 1)
        results[candidate['id']] = entry
    write(out / 'trials.json', dict(schema_version=1, recipe=recipe, recipe_sha256=digest(spec), applied=[r['changed'] for r in applied],
                                    candidates=results,
                                    policy='one surface changed at a time; only its region rendered (camera rays), whole-scene light transport'))


def _members(root):
    obj = bpy.data.objects[root]
    return [obj.name] + [c.name for c in obj.children_recursive]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--survey', type=Path)
    parser.add_argument('--trials', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    if args.survey:
        spec = read(args.survey)
        if Path(bpy.data.filepath).resolve() != Path(spec['source_scene']).resolve():
            raise ValueError('Wrong source scene')
        survey(spec, args.out)
    else:
        trials(args.trials, args.out)

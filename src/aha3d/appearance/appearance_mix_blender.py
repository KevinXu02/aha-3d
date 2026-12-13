"""Compose static appearance from saved per-root materials and surface assignments.

Recipes in the input are provenance only. No projection, atlas completion or
material recipe operation is executed here. Unsupported shader dependencies fail
closed before an output scene is saved.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.appearance import image_files
from aha3d.appearance.appearance_blender import (
    appearance_state, controls, geometry, lighting_inventory, render, saved_appearance_evidence,
)
from aha3d.appearance.image_pixel_hash import pixel_hashes, remember_loaded
from aha3d.appearance.source_texture import MATERIAL_SURFACE_TYPES, assert_unchanged
from aha3d.appearance.source_texture_blender import (geometry_snapshot, immutable_state, scalar_properties,
    state_hash, surface_assignment_state, top_root)
from aha3d.io import digest, read, write
from aha3d.procedural.materials_blender import inline_footprint_node


_ID_PROPERTIES = {p.identifier for p in bpy.types.ID.bl_rna.properties}
_STRUCT_SKIP = {'rna_type', 'id_data', 'node', 'links', 'internal_links', 'parent'}
_SCALAR_TYPES = {str, int, float, bool}
_ARRAY_SCALAR_TYPES = {'BOOLEAN', 'INT', 'FLOAT'}
_STRUCT_PROPS = {}


def _struct_props(owner):
    rna = owner.bl_rna
    rna_id = rna.identifier
    props = _STRUCT_PROPS.get(rna_id)
    if props is None:
        items = []
        for prop in rna.properties:
            key = prop.identifier
            if key in _STRUCT_SKIP or key.startswith('bl_'):
                continue
            # Readonly scalar UI/computed state is not a shader parameter.
            if prop.is_readonly and prop.type not in {'POINTER', 'COLLECTION'}:
                continue
            flat_array = (getattr(prop, 'is_array', False)
                          and prop.type in _ARRAY_SCALAR_TYPES
                          and sum(d > 0 for d in getattr(prop, 'array_dimensions', ())) == 1)
            items.append((key, prop.type, flat_array))
        props = (rna_id, tuple(items))
        _STRUCT_PROPS[rna_id] = props
    return props


def _array_hash(values):
    return hashlib.sha256(values.tobytes()).hexdigest()


class Fingerprints:
    """Content identity ignores ID renaming, but retains node/socket/UV names.

    Nested RNA NodeTree pointers (e.g. ShaderNodeGroup.node_tree) are cached once per tree
    pointer within an immutable snapshot and represented by {'node_tree_sha256': sha256},
    with the full content-addressed tree stored in self.node_trees.
    """
    def __init__(self, *, sort_links=False):
        self.sort_links = sort_links
        self.images = {}
        self.materials = {}
        self.material_hashes = {}
        self.material_references = {}
        self.trees = {}
        self.node_trees = {}
        self.references = []
        self._active_refs = self.references

    def image(self, image):
        key = image.as_pointer()
        if key not in self.images:
            if image.source not in {'FILE', 'GENERATED'} or image.type not in {'IMAGE', 'UV_TEST'}:
                raise ValueError('Unsupported non-static image: ' + image.name)
            if not len(image.pixels):
                raise ValueError('Image has no loaded pixels: ' + image.name)
            # Same hash of the float pixels as hashing them here; cached for an unedited image of the opened file.
            packed, pixels = pixel_hashes(image)
            # Packing and the filepath do not change sampled image content.
            self.images[key] = dict(size=list(image.size), channels=image.channels,
                color_space=image.colorspace_settings.name, alpha_mode=image.alpha_mode,
                is_float=image.is_float, pixels_sha256=pixels)
            if image.source == 'FILE':
                # Verify encoded atlas/file bytes too, independent of ID names.
                if image.packed_file:
                    payload = packed
                else:
                    payload = digest(bpy.path.abspath(image.filepath, library=image.library))
                self.images[key]['payload_sha256'] = payload
        return self.images[key]

    def value(self, value, path):
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, bpy.types.Image):
            return {'image': self.image(value)}
        if isinstance(value, bpy.types.Object):
            self._active_refs.append(dict(path=path, object=value.name))
            return {'object': value.name}
        if isinstance(value, bpy.types.NodeTree):
            return self.tree(value, path)
        if isinstance(value, bpy.types.Text):
            return {'text': value.as_string()}
        if isinstance(value, bpy.types.ID):
            raise ValueError('Unsupported material ID dependency: ' + type(value).__name__)
        if isinstance(value, set):
            return sorted(value)
        if hasattr(value, 'bl_rna'):
            return self.struct(value, path)
        if hasattr(value, 'to_dict'):
            return {k: self.value(v, path + [k]) for k, v in value.to_dict().items()}
        if hasattr(value, 'keys'):
            return {k: self.value(value[k], path + [k]) for k in value.keys()}
        try:
            return [self.value(v, path + [i]) for i, v in enumerate(value)]
        except TypeError as exc:
            raise ValueError('Unsupported material value at ' + str(path)) from exc

    def custom(self, owner, path):
        result = {}
        for key in owner.keys():
            value = owner[key]
            if key == 'source_texture_image':
                image = bpy.data.images.get(value)
                if image is None:
                    raise ValueError('Missing source_texture_image: ' + value)
                result[key] = {'image': self.image(image)}
            else:
                result[key] = self.value(value, path + [key])
        return result

    def _nested_tree(self, tree, path):
        key = tree.as_pointer()
        cached = self.trees.get(key)
        if cached is None:
            rel_refs = []
            prev_refs = self._active_refs
            self._active_refs = rel_refs
            try:
                body = self.tree(tree, [], allow_footprint=False)
            finally:
                self._active_refs = prev_refs
            sha256 = state_hash(body)
            self.node_trees.setdefault(sha256, body)
            cached = (body, sha256, tuple(rel_refs))
            self.trees[key] = cached
        _, sha256, rel_refs = cached
        for ref in rel_refs:
            self._active_refs.append(dict(path=path + ref['path'], object=ref['object']))
        return {'node_tree_sha256': sha256}

    def struct(self, owner, path):
        rna_id, props = _struct_props(owner)
        result = {'rna_type': rna_id}
        for key, prop_type, flat_array in props:
            value = getattr(owner, key)
            if value is None or type(value) in _SCALAR_TYPES:
                result[key] = value
            elif flat_array:
                result[key] = list(value)
            elif prop_type == 'COLLECTION':
                result[key] = [self.value(item, path + [key, i]) for i, item in enumerate(value)]
            elif prop_type == 'POINTER' and isinstance(value, bpy.types.NodeTree):
                result[key] = self._nested_tree(value, path + [key])
            else:
                result[key] = self.value(value, path + [key])
        return result

    def tree(self, tree, path, *, allow_footprint=False):
        footprint = None
        if tree.animation_data:
            footprint = inline_footprint_node(tree) if allow_footprint else None
            if footprint is None:
                raise ValueError('Animated shader graphs are unsupported: ' + tree.name)
        nodes = []
        for i, node in enumerate(tree.nodes):
            value = self.struct(node, path + ['nodes', i])
            value['name'] = node.name
            value['parent'] = node.parent.name if node.parent else None
            value['custom'] = self.custom(node, path + ['nodes', i])
            if node == footprint:
                value['outputs'][0]['default_value'] = 'active render footprint'
            nodes.append(value)
        links = [dict(from_node=l.from_node.name,
            from_socket=l.from_socket.identifier, to_node=l.to_node.name,
            to_socket=l.to_socket.identifier, muted=l.is_muted) for l in tree.links]
        if self.sort_links:
            links.sort(key=lambda item: json.dumps(item, sort_keys=True))
        return dict(nodes=nodes, links=links, custom=self.custom(tree, path))

    def material(self, material):
        if material is None:
            return None
        key = material.as_pointer()
        if key not in self.materials:
            if material.animation_data:
                raise ValueError('Animated materials are unsupported: ' + material.name)
            tree = material.node_tree
            mat_refs = []
            prev_refs = self._active_refs
            self._active_refs = mat_refs
            try:
                body = dict(properties=scalar_properties(material, _ID_PROPERTIES),
                    custom=self.custom(material, []),
                    graph=self.tree(tree, ['node_tree'], allow_footprint=True) if tree else None)
            finally:
                self._active_refs = prev_refs
            self.materials[key] = body
            self.material_references[key] = tuple(mat_refs)
            prev_refs.extend(mat_refs)
        return self.materials[key]

    def material_sha256(self, material):
        """state_hash of material(material), computed once per material: surfaces sharing a material
        reference the same content (fingerprints describe one unchanged scene)."""
        key = material.as_pointer()
        if key not in self.material_hashes:
            self.material_hashes[key] = state_hash(self.material(material))
        return self.material_hashes[key]

    def material_source(self, material):
        """Return cached fingerprint, its content sha256, and this material's object references."""
        fingerprint = self.material(material)
        key = material.as_pointer()
        return dict(fingerprint=fingerprint, sha256=self.material_sha256(material),
            object_references=list(self.material_references[key]))


def membership(scene):
    """Exact top-level ownership, including singly owned collection definitions."""
    def entry(obj, root):
        return dict(root=root, type=obj.type, parent=obj.parent.name if obj.parent else None)

    result = {obj.name: entry(obj, top_root(obj)) for obj in scene.objects}
    visited = set()

    def add_instances(obj, root):
        if obj.instance_type != 'COLLECTION' or not obj.instance_collection or (obj.name, root) in visited:
            return
        visited.add((obj.name, root))
        for child in obj.instance_collection.all_objects:
            owned = result.setdefault(child.name, entry(child, root))
            if owned['root'] != root:
                raise ValueError('Collection instance definition belongs to multiple roots: ' + child.name)
            add_instances(child, root)

    for obj in scene.objects:
        add_instances(obj, result[obj.name]['root'])
    return result


def static_scene():
    for objects in (bpy.data.objects, bpy.data.materials, bpy.data.node_groups,
                    bpy.data.scenes, bpy.data.worlds, bpy.data.lights, bpy.data.cameras,
                    bpy.data.meshes, bpy.data.shape_keys, bpy.data.curves):
        if any(getattr(x, 'animation_data', None) for x in objects):
            raise ValueError('Saved material composition supports static scenes only')
    if any(o.get('actor_id') for o in bpy.data.objects):
        raise ValueError('Actor scenes are unsupported')


def raw_surface(obj):
    result = dict(type=obj.type, active_material_index=obj.active_material_index,
        data_materials=[m.name if m else None for m in obj.data.materials],
        slots=[dict(link=s.link, material=s.material.name if s.material else None) for s in obj.material_slots])
    if obj.type != 'MESH':
        if obj.type in {'CURVE', 'SURFACE'}:
            result['spline_indices'] = np.asarray([s.material_index for s in obj.data.splines], dtype='<i4')
        elif obj.type == 'FONT':
            # text objects keep a material index per character; the fingerprint stays unchanged
            result['char_indices'] = np.asarray([c.material_index for c in obj.data.body_format], dtype='<i4')
        return result
    layers = []
    for layer in obj.data.uv_layers:
        uv = np.empty(len(layer.data) * 2, dtype='<f4')
        layer.data.foreach_get('uv', uv)
        flags = {}
        for name in ('pin_uv', 'select', 'select_edge'):
            if len(layer.data) and not hasattr(layer.data[0], name):
                continue
            values = np.empty(len(layer.data), dtype=np.bool_)
            layer.data.foreach_get(name, values)
            flags[name] = values
        layers.append(dict(name=layer.name, uv=uv, flags=flags,
            active_render=layer.active_render, active_clone=layer.active_clone))
    polygons = obj.data.polygons
    indices = np.empty(len(polygons), dtype='<i4')
    if len(polygons):
        polygons.foreach_get('material_index', indices)
    result.update(layers=layers, active_uv_index=obj.data.uv_layers.active_index,
        indices=indices)
    return result


def curve_geometry_state(data):
    """Legacy curve geometry and generated-coordinate inputs, excluding materials."""
    return dict(properties=scalar_properties(data, _ID_PROPERTIES),
        bevel_object=data.bevel_object.name if data.bevel_object else None,
        taper_object=data.taper_object.name if data.taper_object else None,
        splines=[dict(properties=scalar_properties(spline, {'material_index'}),
            points=[scalar_properties(point) for point in spline.points],
            bezier_points=[scalar_properties(point) for point in spline.bezier_points])
            for spline in data.splines])


def surface_fingerprint(obj, fingerprints, raw=None):
    if raw is None:
        raw = raw_surface(obj)
    result = dict(type=obj.type, active_material_index=raw['active_material_index'],
        data_materials=[fingerprints.material_sha256(m) if m else None for m in obj.data.materials],
        slots=[dict(link=s.link, material_sha256=fingerprints.material_sha256(s.material) if s.material else None)
               for s in obj.material_slots])
    if obj.type == 'MESH':
        vertices = np.empty(len(obj.data.vertices) * 3, dtype='<f4')
        loops = np.empty(len(obj.data.loops), dtype='<i4')
        obj.data.vertices.foreach_get('co', vertices)
        obj.data.loops.foreach_get('vertex_index', loops)
        polygons = obj.data.polygons
        n_polys = len(polygons)
        if n_polys:
            starts = np.empty(n_polys, dtype='<i4')
            totals = np.empty(n_polys, dtype='<i4')
            polygons.foreach_get('loop_start', starts)
            polygons.foreach_get('loop_total', totals)
            topology = np.stack((starts, totals), axis=-1).astype('<i4', copy=False)
        else:
            topology = np.empty((0, 2), dtype='<i4')
        result.update(active_uv_index=raw['active_uv_index'],
            raw_geometry_sha256=hashlib.sha256(vertices.tobytes() + loops.tobytes() + topology.tobytes()).hexdigest(),
            uv_layers=[dict(name=x['name'], uv_sha256=_array_hash(x['uv']), loops=len(x['uv']) // 2,
                flags={k: _array_hash(v) for k, v in x['flags'].items()},
                active_render=x['active_render'], active_clone=x['active_clone']) for x in raw['layers']],
            material_indices_sha256=_array_hash(raw['indices']))
    if obj.type in {'CURVE', 'SURFACE'}:
        result.update(raw_geometry_sha256=state_hash(curve_geometry_state(obj.data)),
            spline_material_indices_sha256=_array_hash(raw['spline_indices']))
    return result


def surfaces():
    cache = Fingerprints()
    return {o.name: surface_fingerprint(o, cache) for o in bpy.data.objects if o.type in MATERIAL_SURFACE_TYPES}


def _resolve(owner, path):
    for token in path:
        owner = owner[token] if isinstance(token, int) else getattr(owner, token)
    return owner


def _remap_material(material, source, baseline_objects, image_cache=None):
    for ref in source['object_references']:
        target = baseline_objects.get(ref['object'])
        if target is None:
            raise ValueError('Shader references object outside baseline: ' + ref['object'])
        parent = _resolve(material, ref['path'][:-1])
        setattr(parent, ref['path'][-1], target)
    # The shader's image pointer is authoritative. The custom metadata uses a
    # name string and must follow Blender's collision-renaming during append.
    if material.get('source_texture_image'):
        wanted = source['fingerprint']['custom']['source_texture_image']['image']
        cache = Fingerprints() if image_cache is None else image_cache
        found = []
        def visit(tree):
            if tree is None:
                return
            for node in tree.nodes:
                image = getattr(node, 'image', None)
                if image and cache.image(image) == wanted:
                    found.append(image)
                if node.type == 'GROUP':
                    visit(node.node_tree)
        visit(material.node_tree)
        if not found:
            raise ValueError('Source texture metadata has no matching shader image')
        material['source_texture_image'] = found[0].name


def _image_key(image):
    return json.dumps(Fingerprints().image(image), sort_keys=True)


def source_image_keys():
    """{content key: image} of the open source scene's static images (Fingerprints.image: size, channels, colour
    space, alpha, pixels and encoded bytes; names and paths ignored)."""
    keys = {}
    for image in bpy.data.images:
        try:
            keys.setdefault(_image_key(image), image)
        except ValueError:
            continue  # not a static image (Fingerprints.image): never reused
    return keys


def reuse_images(appended, keys):
    """Replace each APPENDED image whose content key is in KEYS by that source image and remove it. Returns
    [(removed name, kept name)]."""
    reused = []
    for image in appended:
        try:
            existing = keys.get(_image_key(image))
        except ValueError:
            continue
        if existing is not None and existing != image:
            reused.append((image.name, existing.name))
            image.user_remap(existing)
            bpy.data.images.remove(image)
    return reused


def transfer_surface(obj, source, materials):
    if obj.type not in {'MESH', 'CURVE', 'SURFACE', 'FONT'}:
        raise ValueError('Changed surface type is unsupported: ' + obj.type + ': ' + obj.name)
    # Isolate shared data, including object-linked materials. This also protects
    # unlinked objects and omitted roots sharing the original mesh.
    if obj.data.users > 1 or obj.data.library:
        obj.data = obj.data.copy()
    obj.data.materials.clear()
    for name in source['data_materials']:
        obj.data.materials.append(materials[name] if name is not None else None)
    for slot, saved in zip(obj.material_slots, source['slots']):
        slot.link = saved['link']
        slot.material = materials[saved['material']] if saved['material'] is not None else None
    obj.active_material_index = source['active_material_index']
    if obj.type in {'CURVE', 'SURFACE'}:
        obj.data.splines.foreach_set('material_index', source['spline_indices'])
        obj.data.update_tag()
        return
    if obj.type == 'FONT':
        # Material slots carry a text object's surface (texture operations replace slot materials).
        for character, index in zip(obj.data.body_format, source.get('char_indices', [])):
            character.material_index = int(index)
        obj.data.update_tag()
        return
    for layer in list(obj.data.uv_layers):
        obj.data.uv_layers.remove(layer)
    for saved in source['layers']:
        layer = obj.data.uv_layers.new(name=saved['name'], do_init=False)
        layer.data.foreach_set('uv', saved['uv'])
        for name, values in saved['flags'].items():
            layer.data.foreach_set(name, values)
    if source['layers']:
        obj.data.uv_layers.active_index = source['active_uv_index']
        for layer, saved in zip(obj.data.uv_layers, source['layers']):
            layer.active_render = saved['active_render']
            layer.active_clone = saved['active_clone']
    obj.data.polygons.foreach_set('material_index', source['indices'])
    obj.data.update()


def run(spec, out):
    recipe = read(spec)
    if recipe.get('schema_version') != 1:
        raise ValueError('Unsupported mix schema')
    source = Path(recipe['source_scene']).resolve()
    if Path(bpy.data.filepath).resolve() != source:
        raise ValueError('Wrong source scene')
    candidates, choices = recipe['candidates'], recipe['choices']
    if not isinstance(choices, dict) or not choices or 'original' not in candidates:
        raise ValueError('Mix requires explicit roots and the original candidate')
    if set(choices.values()) - set(candidates):
        raise ValueError('Unknown chosen candidate')
    for key, candidate in candidates.items():
        if digest(candidate['scene']) != candidate['sha256']:
            raise ValueError('Candidate scene hash mismatch: ' + key)
    if Path(candidates['original']['scene']).resolve() != source:
        raise ValueError('Original candidate must be the exact source scene')
    static_scene()
    scene = bpy.context.scene
    members = membership(scene)
    roots = {entry['root'] for entry in members.values() if entry['type'] in MATERIAL_SURFACE_TYPES}
    if set(choices) - roots:
        raise ValueError('Unknown semantic surface roots: ' + str(sorted(set(choices) - roots)))
    frozen = controls(scene)
    geom = geometry(scene)
    geo = geometry_snapshot(scene)
    before = immutable_state(scene, geometry=geo)
    geometry_before = immutable_state(scene, preserve_lighting=False, geometry=geo)
    expected = surfaces()
    original_surfaces = expected.copy()
    selected = {}
    material_sources = {}
    evidence_node_trees = {}
    candidate_proofs = {}
    for key in sorted(set(choices.values()) - {'original'}):
        candidate = candidates[key]
        bpy.ops.wm.open_mainfile(filepath=str(Path(candidate['scene']).resolve()))
        static_scene()
        if membership(bpy.context.scene) != members:
            raise ValueError('Candidate root/object membership differs: ' + key)
        actual_immutable = immutable_state(bpy.context.scene)
        assert_unchanged(before, actual_immutable)
        cache = Fingerprints()
        names = [name for name, entry in members.items()
                 if choices.get(entry['root'], 'original') == key and entry['type'] in MATERIAL_SURFACE_TYPES]
        saved_materials = {}
        for name in names:
            obj = bpy.data.objects[name]
            raw = raw_surface(obj)
            selected[name] = dict(candidate=key, surface=raw)
            expected[name] = surface_fingerprint(obj, cache, raw=raw)
            for mat in list(obj.data.materials) + [s.material for s in obj.material_slots]:
                if mat and mat.name not in saved_materials:
                    saved_materials[mat.name] = cache.material_source(mat)
        evidence_node_trees.update(cache.node_trees)
        material_sources[key] = saved_materials
        candidate_proofs[key] = dict(scene=str(Path(candidate['scene']).resolve()),
            sha256=candidate['sha256'], immutable_sha256=state_hash(actual_immutable),
            membership_sha256=state_hash(members), objects=names,
            materials={name: value['sha256'] for name, value in saved_materials.items()})
    bpy.ops.wm.open_mainfile(filepath=str(source))
    scene = bpy.context.scene
    assert_unchanged(before, immutable_state(scene))
    baseline_objects = {o.name: o for o in bpy.data.objects}
    baseline_object_set = set(baseline_objects.values())
    # Recipe `reuse_source_images` (a parallel texture apply's merge): an appended image whose content equals an
    # image of the source scene is that image. A lane's material copy references the source's image, which
    # appending would duplicate; the sequential apply's copy shares it.
    source_images = source_image_keys() if recipe.get('reuse_source_images') else None
    reused = []
    baseline_collections = set(bpy.data.collections)
    baseline_cache = Fingerprints()
    baseline_materials = {}
    for material in bpy.data.materials:
        baseline_materials.setdefault(baseline_cache.material_sha256(material), material)
    for key, sources in material_sources.items():
        materials = {}
        append_names = []
        for name, value in sources.items():
            existing = baseline_materials.get(value['sha256'])
            if existing is not None:
                materials[name] = existing
            else:
                append_names.append(name)
        if append_names:
            images_before = {im.as_pointer() for im in bpy.data.images}
            with bpy.data.libraries.load(candidates[key]['scene'], link=False) as (available, loaded):
                if set(append_names) - set(available.materials):
                    raise ValueError('Chosen saved materials disappeared: ' + key)
                loaded.materials = list(append_names)
            appended = [im for im in bpy.data.images if im.as_pointer() not in images_before]
            remember_loaded(appended)
            if source_images is not None:
                reused += reuse_images(appended, source_images)
            appended_pairs = list(zip(append_names, loaded.materials))
            image_cache = Fingerprints()
            for name, material in appended_pairs:
                if material is None:
                    raise ValueError('Failed to append material: ' + name)
                _remap_material(material, sources[name], baseline_objects, image_cache=image_cache)
            # Fingerprint after all remapping finishes so shared groups are cached over an immutable scene.
            fingerprints = Fingerprints()
            for name, material in appended_pairs:
                if fingerprints.material(material) != sources[name]['fingerprint']:
                    raise ValueError('Appended material content mismatch: ' + name)
                materials[name] = material
        # Append may bring object-pointer dependencies with it. All such shader
        # pointers were remapped before removal; no imported objects survive.
        for obj in list(bpy.data.objects):
            if obj not in baseline_object_set:
                bpy.data.objects.remove(obj, do_unlink=True)
        for collection in list(bpy.data.collections):
            if collection not in baseline_collections:
                bpy.data.collections.remove(collection, do_unlink=True)
        for name, value in selected.items():
            if value['candidate'] == key and expected[name] != original_surfaces[name]:
                transfer_surface(bpy.data.objects[name], value['surface'], materials)
        # A source-texture material names its original, which the transfer may leave without users;
        # keep it as the candidate scene did, or saving drops it and the export cannot find it.
        for material in materials.values():
            original = material.get('source_texture_original')
            if original and original in bpy.data.materials:
                bpy.data.materials[original].use_fake_user = True
    bpy.context.view_layer.update()
    geo = geometry_snapshot(scene)
    after = immutable_state(scene, geometry=geo)
    geometry_after = immutable_state(scene, preserve_lighting=False, geometry=geo)
    assert_unchanged(before, after)
    assert_unchanged(geometry_before, geometry_after)
    actual_surfaces = surfaces()
    assert_unchanged(expected, actual_surfaces)
    if controls(scene) != frozen or geometry(scene) != geom:
        raise ValueError('Transfer changed geometry or comparison controls')
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    scene['appearance_object_mix'] = json.dumps(recipe, sort_keys=True)
    # Materials appended from an intermediate texture-group scene (a parallel apply's lanes) bring images kept as
    # files (image_files): packed again from the bytes they were packed with and under their own paths, as the
    # scene a sequential apply registers packs them (appearance_blender.save_images).
    images = image_files.internalize() if image_files.marked() else None
    bpy.ops.file.pack_all()
    if image_files.marked():
        raise ValueError('Images left as files in a mixed scene: ' + str(image_files.marked()[:5]))
    assert_unchanged(expected, surfaces())
    saved_appearance = appearance_state(scene)
    saved_assignments = surface_assignment_state()
    bpy.ops.wm.save_as_mainfile(filepath=str(out / 'scene.blend'))
    bpy.ops.wm.open_mainfile(filepath=str(out / 'scene.blend'))
    scene = bpy.context.scene
    geo = geometry_snapshot(scene)
    reopened = immutable_state(scene, geometry=geo)
    geometry_reopened = immutable_state(scene, preserve_lighting=False, geometry=geo)
    assert_unchanged(before, reopened)
    assert_unchanged(geometry_before, geometry_reopened)
    assert_unchanged(saved_appearance, appearance_state(scene))
    assert_unchanged(saved_assignments, surface_assignment_state())
    reopened_surfaces = surfaces()
    assert_unchanged(expected, reopened_surfaces)
    if controls(scene) != frozen or geometry(scene) != geom:
        raise ValueError('Reopened scene changed geometry or comparison controls')
    for key, candidate in candidates.items():
        if digest(candidate['scene']) != candidate['sha256']:
            raise ValueError('Candidate changed during transfer: ' + key)
    write(out / 'immutable_before.json', before)
    write(out / 'immutable_reopened.json', reopened)
    write(out / 'geometry_camera_before.json', geometry_before)
    write(out / 'geometry_camera_reopened.json', geometry_reopened)
    write(out / 'object_surface_expected.json', expected)
    write(out / 'object_surface_reopened.json', reopened_surfaces)
    evidence_materials = {}
    evidence_fingerprints = {}
    for key, sources in material_sources.items():
        evidence_materials[key] = {}
        for name, value in sources.items():
            fp_sha = value['sha256']
            evidence_fingerprints.setdefault(fp_sha, value['fingerprint'])
            evidence_materials[key][name] = dict(fingerprint_sha256=fp_sha,
                object_references=value['object_references'])
    write(out / 'material_transfer_sources.json', dict(schema_version=2,
        materials=evidence_materials, fingerprints=evidence_fingerprints,
        node_trees=evidence_node_trees), compact=True)
    render(scene, out / 'render.png')
    assert_unchanged(before, immutable_state(scene))
    proofs = {}
    for root in sorted(roots):
        key = choices.get(root, 'original')
        names = sorted(name for name, entry in members.items() if entry['root'] == root and name in expected)
        proofs[root] = dict(verified=True, candidate=key, source_scene=candidates[key]['scene'],
            source_scene_sha256=candidates[key]['sha256'],
            objects={name: dict(source_sha256=state_hash(expected[name]),
                transferred_sha256=state_hash(actual_surfaces[name]),
                reopened_sha256=state_hash(reopened_surfaces[name])) for name in names})
    invariance = lambda first, second, third: dict(verified=True, before_sha256=state_hash(first),
        after_sha256=state_hash(second), reopened_sha256=state_hash(third))
    write(out / 'appearance.json', dict(schema_version=1, status='diagnostic; source review required',
        enabled=True, recipe=recipe, recipe_sha256=digest(spec),
        source_scene_sha256=candidates['original']['sha256'], source_image_sha256=digest(recipe['source_image']),
        observations_sha256=digest(recipe['observations']) if recipe.get('observations') else None,
        renderer=frozen, geometry_unchanged=True, geometry=geom, materials=recipe.get('materials', []),
        materials_provenance_only=True, lights=[], diagnostics={}, lighting_inventory=lighting_inventory(scene),
        preserve_lighting=True, combined_state_persisted=True,
        material_only_invariance=invariance(before, after, reopened),
        geometry_camera_invariance=invariance(geometry_before, geometry_after, geometry_reopened),
        **saved_appearance_evidence(saved_appearance),
        saved_surface_assignment_verified=True, saved_surface_assignments=saved_assignments,
        source_transfer_verified=True, object_choices=choices, object_transfer=proofs,
        candidate_transfer=candidate_proofs,
        transfer_evidence={filename: dict(path=str(out / filename), sha256=digest(out / filename))
            for filename in ['object_surface_expected.json', 'object_surface_reopened.json', 'material_transfer_sources.json']},
        unselected_objects_preserved=sorted(set(original_surfaces) - set(selected)),
        **({'file_images_repacked': images['repacked']} if images else {}),
        **({'reused_source_images': reused} if source_images is not None else {}),
        artifacts={key: dict(path=str(out / filename), sha256=digest(out / filename))
            for key, filename in [('scene', 'scene.blend'), ('render', 'render.png')]},
        export_limitations='Blender material graphs and packed images in scene.blend are authoritative; glTF may approximate these shaders'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    run(args.spec, args.out)

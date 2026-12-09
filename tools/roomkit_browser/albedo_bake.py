"""Bake image-driven surface colour into packed atlases for the browser export.

Without this step each browser material keeps one representative colour
(material_export.linked_color). Appearance stages compute base colour from
source photographs with camera projections, swatch box mapping and planar
atlases: node graphs that read world position, normals and named UV layers.
Cycles evaluates such graphs exactly when the colour input is routed into an
Emission shader on a temporary material copy and baked (EMIT).

Only meshes that use at least one image-driven material are baked. Their
evaluated geometry is copied twice: a world-space copy is unwrapped with Smart
UV Project, so texel density is uniform across objects, and its UVs are copied
to a copy that keeps the original object transform, which is the one baked.
Positions, normals and UV layers seen by the shaders therefore match the
source scene. Source data is never changed or saved; every temporary datablock
is removed afterwards. Atlases hold surface colour only: no lighting, shadows,
reflections or view-dependent effects.
"""
import base64
import math
import os
import time
from pathlib import Path

import numpy as np

UV_NAME = 'BrowserAlbedo'
IMAGE_NODES = {'TEX_IMAGE', 'TEX_ENVIRONMENT'}


# --- Pure helpers (no Blender dependency) -------------------------------------------------

def linear_to_srgb(rgb):
    """IEC 61966-2-1 transfer function for linear values in [0, 1]."""
    rgb = np.clip(np.asarray(rgb, dtype=np.float64), 0., 1.)
    return np.where(rgb <= .0031308, rgb * 12.92, 1.055 * np.power(rgb, 1 / 2.4) - .055)


def plan_atlases(items, density=(500., 200.), size=4096, fill=.55, max_atlases=8, minimum=256):
    """Group meshes into atlases of at most ``size`` pixels per side.

    ``items`` are ``(key, world_area_m2, structural)``. Objects target
    ``density[0]`` and structural surfaces ``density[1]`` pixels per metre;
    ``fill`` is the expected packed UV fraction. Bins are filled first-fit by
    decreasing area. When more than ``max_atlases`` would be needed, both
    densities are lowered together. Returns dicts with ``keys``,
    ``resolution``, ``structural`` and the planned ``density``.
    """
    items = [(k, float(a), bool(s)) for k, a, s in items if a > 0]
    if not items:
        return []
    capacity = size * size * fill
    scale = 1.
    for _ in range(64):
        bins = []
        for structural in (False, True):
            d = density[1 if structural else 0] * scale
            for key, area, _ in sorted((i for i in items if i[2] == structural), key=lambda i: -i[1]):
                need = area * d * d
                target = next((b for b in bins if b['structural'] == structural and b['pixels'] + need <= capacity), None)
                if target is None:
                    target = {'keys': [], 'pixels': 0., 'area': 0., 'structural': structural, 'density': d}
                    bins.append(target)
                target['keys'].append(key)
                target['pixels'] += need
                target['area'] += area
        if len(bins) <= max_atlases:
            break
        scale *= math.sqrt(max_atlases / len(bins)) * .97
    else:
        raise ValueError('Albedo atlas planning did not converge')
    for b in bins:
        side = math.sqrt(max(b['pixels'], 1.) / fill)
        b['resolution'] = int(min(size, max(minimum, 2 ** math.ceil(math.log2(side)))))
        b['density'] = min(b['density'], math.sqrt(b['resolution'] ** 2 * fill / max(b['area'], 1e-12)))
        del b['pixels']
    return bins


# --- Shader graph inspection ---------------------------------------------------------------

def _tree_has_image(tree, depth=0):
    if depth > 16:
        return False
    for node in tree.nodes:
        if node.type in IMAGE_NODES and getattr(node, 'image', None) is not None:
            return True
        if node.type == 'GROUP' and node.node_tree and _tree_has_image(node.node_tree, depth + 1):
            return True
    return False


def image_driven(socket):
    """True when an image (directly or inside a node group) feeds ``socket``."""
    seen, stack = set(), [socket]
    while stack:
        current = stack.pop()
        for link in current.links:
            node = link.from_node
            if node.as_pointer() in seen:
                continue
            seen.add(node.as_pointer())
            if node.type in IMAGE_NODES and getattr(node, 'image', None) is not None:
                return True
            if node.type == 'GROUP' and node.node_tree and _tree_has_image(node.node_tree):
                return True
            stack.extend(i for i in node.inputs if i.is_linked)
    return False


def _active_output(tree):
    outputs = [n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL']
    return (next((n for n in outputs if n.is_active_output and n.target in ('ALL', 'CYCLES')), None)
            or next((n for n in outputs if n.is_active_output), None) or (outputs[0] if outputs else None))


def color_source(mat):
    """``(kind, node_name, input_name)`` of the colour a viewer shows, else None.

    ``kind`` is ``base`` for the first Principled BSDF reached from the active
    output through mix/add shaders, or ``emission`` for emission-only surfaces
    (an image-driven Emission is preferred, for example a camera-ray branch).
    """
    if mat is None or not mat.use_nodes or not mat.node_tree:
        return None
    output = _active_output(mat.node_tree)
    if output is None or not output.inputs['Surface'].is_linked:
        return None
    shaders, stack, seen = [], [output.inputs['Surface'].links[0].from_node], set()
    while stack:
        node = stack.pop(0)
        if node.as_pointer() in seen:
            continue
        seen.add(node.as_pointer())
        if node.type in ('MIX_SHADER', 'ADD_SHADER'):
            stack.extend(i.links[0].from_node for i in node.inputs if i.type == 'SHADER' and i.is_linked)
        elif node.type == 'REROUTE' and node.inputs[0].is_linked:
            stack.append(node.inputs[0].links[0].from_node)
        else:
            shaders.append(node)
    principled = [n for n in shaders if n.type == 'BSDF_PRINCIPLED']
    if principled:
        return ('base', principled[0].name, 'Base Color')
    emissions = [n for n in shaders if n.type == 'EMISSION']
    if emissions and len(emissions) == len(shaders):
        chosen = next((n for n in emissions if image_driven(n.inputs['Color'])), emissions[0])
        return ('emission', chosen.name, 'Color')
    return None


def image_kind(mat):
    """Colour kind when the shown colour is image-driven, else None."""
    source = color_source(mat)
    if source and image_driven(mat.node_tree.nodes[source[1]].inputs[source[2]]):
        return source[0]
    return None


# --- Blender bake ----------------------------------------------------------------------------
MISSING_UV = 'BrowserAlbedo no source UV'  # absent layer: reads zero, like a default UV on a mesh without UVs


def _explicit_uv(tree, name):
    """Point every implicit default-UV read at the named layer. Joining meshes for one
    bake merges UV layers by name and keeps one render-active layer, so implicit reads
    would otherwise follow another object's layer."""
    nodes, links = tree.nodes, tree.links
    for node in list(nodes):
        uses_default = (node.type == 'TEX_IMAGE' and node.projection == 'FLAT' and not node.inputs['Vector'].is_linked)
        uv_links = [l for l in links if l.from_node == node and l.from_socket.name == 'UV'] if node.type == 'TEX_COORD' else []
        if not uses_default and not uv_links:
            continue
        uv = nodes.new('ShaderNodeUVMap')
        uv.uv_map = name
        if uses_default:
            links.new(uv.outputs['UV'], node.inputs['Vector'])
        for link in uv_links:
            target = link.to_socket
            links.remove(link)
            links.new(uv.outputs['UV'], target)


def _configure_device(scene, bpy):
    device = os.environ.get('ROOMKIT_BAKE_DEVICE', 'CPU').upper()
    if device not in ('CPU', 'OPTIX', 'CUDA'):
        raise ValueError('ROOMKIT_BAKE_DEVICE must be CPU, OPTIX or CUDA')
    if device != 'CPU':
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = device
        prefs.get_devices()
        for item in prefs.devices:
            item.use = item.type == device
        if not any(item.use for item in prefs.devices):
            raise RuntimeError('No allocated Cycles ' + device + ' device')
    scene.cycles.device = 'CPU' if device == 'CPU' else 'GPU'
    return device


class AlbedoBake:
    """Collect exported meshes during export, then bake their colour atlases."""

    def __init__(self, graph, samples=16, margin=4, quality=90, lighting=False, **plan):
        """``lighting=True`` bakes what each surface shows under the scene's own lights instead of
        its colour: Cycles COMBINED (emission + diffuse direct and indirect) with the original
        materials, in the source scene, so lights, world, emitters and occluders all contribute."""
        import bpy
        self.bpy, self.graph = bpy, graph
        self.samples, self.margin, self.quality, self.plan, self.lighting = samples, margin, quality, plan, lighting
        self.entries, self.skipped, self.temporary = [], [], {'meshes': [], 'objects': [], 'materials': [], 'images': []}

    def add(self, index, obj, matrix_world, loops, positions, materials, structural):
        """Copy one exported evaluated mesh. ``loops`` lists the source loop of
        every exported corner, in export order; ``positions`` are the exported
        local corner positions used to verify that correspondence."""
        bpy = self.bpy
        mesh = bpy.data.meshes.new_from_object(obj, preserve_all_data_layers=True, depsgraph=self.graph)
        self.temporary['meshes'].append(mesh)
        loops = np.asarray(loops, dtype=np.int64)
        vertex_of_loop = np.empty(len(mesh.loops), dtype=np.int64)
        mesh.loops.foreach_get('vertex_index', vertex_of_loop)
        coords = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get('co', coords)
        coords = coords.reshape(-1, 3)
        if len(loops) == 0 or loops.max() >= len(mesh.loops):
            self.skipped.append({'mesh': obj.original.name, 'reason': 'loop correspondence unavailable'})
            return False
        error = float(np.abs(coords[vertex_of_loop[loops]] - np.asarray(positions, dtype=np.float64).reshape(-1, 3)).max())
        if error > 1e-5:
            self.skipped.append({'mesh': obj.original.name, 'reason': 'evaluated copy differs from export', 'max_error': error})
            return False
        # Replace slots in place: clearing would reset every face's material index.
        while len(mesh.materials) > max(len(materials), 1):
            mesh.materials.pop(index=len(mesh.materials) - 1)
        while len(mesh.materials) < len(materials):
            mesh.materials.append(None)
        for slot, material in enumerate(materials):
            mesh.materials[slot] = material
        world = np.asarray(matrix_world, dtype=np.float64)
        points = coords @ world[:3, :3].T + world[:3, 3]
        mesh.calc_loop_triangles()
        tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
        mesh.loop_triangles.foreach_get('vertices', tris)
        tris = points[tris.reshape(-1, 3)]
        area = float(.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1).sum())
        self.entries.append({'index': index, 'name': obj.original.name, 'source': obj.original, 'mesh': mesh, 'matrix': matrix_world.copy(),
                             'loops': loops, 'area': area, 'structural': structural})
        return True

    def _material(self, mat, image, fallback, cache, render_uv):
        key = (mat.name if mat else None, image.name, render_uv)
        if key in cache:
            return cache[key]
        bpy = self.bpy
        if self.lighting:
            if mat is not None and mat.use_nodes and mat.node_tree:
                copy = mat.copy()
            else:
                copy = bpy.data.materials.new('Browser lit flat')
                copy.use_nodes = True
                copy.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (*fallback[:3], 1.)
            copy.name = 'Browser lighting bake (temporary)'
            self.temporary['materials'].append(copy)
            _explicit_uv(copy.node_tree, render_uv or MISSING_UV)
            target = copy.node_tree.nodes.new('ShaderNodeTexImage')
            target.image = image
            for node in copy.node_tree.nodes:
                node.select = False
            target.select = True
            copy.node_tree.nodes.active = target
            cache[key] = copy
            return copy
        if mat is not None and mat.use_nodes and mat.node_tree:
            copy = mat.copy()
        else:
            copy = bpy.data.materials.new('Browser albedo flat')
            copy.use_nodes = True
        copy.name = 'Browser albedo bake (temporary)'
        self.temporary['materials'].append(copy)
        tree = copy.node_tree
        nodes, links = tree.nodes, tree.links
        output = _active_output(tree) or nodes.new('ShaderNodeOutputMaterial')
        emission = nodes.new('ShaderNodeEmission')
        emission.inputs['Strength'].default_value = 1.
        source = color_source(copy) if mat is not None else None
        if source:
            socket = nodes[source[1]].inputs[source[2]]
            if socket.is_linked:
                links.new(socket.links[0].from_socket, emission.inputs['Color'])
            else:
                emission.inputs['Color'].default_value = tuple(socket.default_value)
        else:
            emission.inputs['Color'].default_value = (*fallback[:3], 1.)
        for link in list(output.inputs['Surface'].links):
            links.remove(link)
        links.new(emission.outputs['Emission'], output.inputs['Surface'])
        _explicit_uv(tree, render_uv or MISSING_UV)
        target = nodes.new('ShaderNodeTexImage')
        target.image = image
        for node in nodes:
            node.select = False
        target.select = True
        nodes.active = target
        cache[key] = copy
        return copy

    def run(self, out, fallback_colors):
        """Bake every collected mesh. ``fallback_colors`` maps a source
        material name (``None`` for no material) to the exporter's colour.
        Returns ``(atlases, per_entry, info)``; ``per_entry[index]`` holds ``atlas``,
        ``uv`` (per exported corner) and ``triangle_rgb`` (linear mean colour
        sampled at each exported triangle's centroid).

        Blender bakes selected objects one at a time and synchronizes the whole
        scene for each, so each atlas is baked as ONE joined copy of its meshes in a
        temporary scene that holds only that copy (positions, normals and named UV
        layers are kept in world space by the join)."""
        bpy = self.bpy
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        scene = bpy.context.scene
        view_layer = bpy.context.view_layer
        saved = {'active': view_layer.objects.active, 'selected': [o for o in view_layer.objects if o.select_get()]}
        for o in saved['selected']:
            o.select_set(False)
        collection = bpy.data.collections.new('Browser albedo bake (temporary)')
        scene.collection.children.link(collection)
        bake_scene = bpy.data.scenes.new('Browser albedo bake (temporary)')
        atlases, per_entry, timing = [], {}, []
        saved_render = (scene.render.engine, scene.cycles.samples, scene.cycles.device)
        try:
            bake_scene.render.engine = 'CYCLES'
            device = _configure_device(bake_scene, bpy)
            bake_scene.cycles.samples = self.samples
            bake_scene.cycles.use_denoising = False
            bake_scene.render.threads_mode = scene.render.threads_mode
            if self.lighting:
                scene.render.engine = 'CYCLES'
                _configure_device(scene, bpy)
                scene.cycles.samples = self.samples
            bins = plan_atlases([(i, e['area'], e['structural']) for i, e in enumerate(self.entries)], **self.plan)
            for atlas_index, plan in enumerate(bins):
                clock = time.time()
                entries = [self.entries[i] for i in plan['keys']]
                resolution = plan['resolution']
                print('Albedo bake: atlas', atlas_index, 'meshes', len(entries), 'resolution', resolution, flush=True)
                self._unwrap(entries, collection, plan)
                unwrapped = time.time()
                image = bpy.data.images.new('Browser albedo atlas %d' % atlas_index, resolution, resolution,
                                            alpha=False, float_buffer=True)
                image.colorspace_settings.name = 'Linear Rec.709'
                self.temporary['images'].append(image)
                cache, parts, separate = {}, [], []
                for entry in entries:
                    mesh = entry['mesh'].copy()
                    self.temporary['meshes'].append(mesh)
                    mirrored = entry['matrix'].determinant() < 0
                    if mirrored and not mesh.has_custom_normals:
                        # Joining applies the mirror without flipping faces; flip first so normals stay outward.
                        mesh.flip_normals()
                    render_uv = next((l.name for l in entry['mesh'].uv_layers if l.active_render and l.name != UV_NAME), None)
                    for slot, mat in enumerate(list(mesh.materials)):
                        fallback = fallback_colors.get(mat.name if mat else None, (.5, .5, .5))
                        mesh.materials[slot] = self._material(mat, image, fallback, cache, render_uv)
                    if not len(mesh.materials):
                        mesh.materials.append(self._material(None, image, fallback_colors.get(None, (.5, .5, .5)), cache, render_uv))
                    obj = bpy.data.objects.new('Browser albedo bake (temporary)', mesh)
                    obj.matrix_world = entry['matrix']
                    bake_scene.collection.objects.link(obj)
                    self.temporary['objects'].append(obj)
                    # Mirrored meshes with custom normals keep their own transform and bake separately.
                    (separate if mirrored and mesh.has_custom_normals else parts).append(obj)
                target_scene = scene if self.lighting else bake_scene
                if self.lighting:  # the copies stand in for their originals inside the real scene
                    for obj in parts + separate:
                        bake_scene.collection.objects.unlink(obj)
                        collection.objects.link(obj)
                targets = ([self._join(target_scene, parts)] if parts else []) + separate
                prepared = time.time()
                hidden = []
                if self.lighting:
                    for entry in entries:
                        if not entry['source'].hide_render:
                            entry['source'].hide_render = True
                            hidden.append(entry['source'])
                try:
                    for number, obj in enumerate(targets):
                        self._bake(target_scene, obj, clear=number == 0)
                    if self.lighting:
                        # Reconstructed panels are often single-sided with arbitrary normals; renders shade
                        # the side facing the camera, a bake only the side the normal faces. Bake the
                        # flipped side too and keep the brighter texel (closed meshes keep their outside).
                        front = np.empty(resolution * resolution * 4, dtype=np.float32)
                        image.pixels.foreach_get(front)
                        for obj in targets:
                            if obj.data.has_custom_normals:
                                obj.data.normals_split_custom_set([(0., 0., 0.)] * len(obj.data.loops))
                            obj.data.flip_normals()
                        for number, obj in enumerate(targets):
                            self._bake(target_scene, obj, clear=number == 0)
                        back = np.empty_like(front)
                        image.pixels.foreach_get(back)
                        front, back = front.reshape(-1, 4), back.reshape(-1, 4)
                        weights = np.array([.2126, .7152, .0722, 0.], dtype=np.float32)
                        choose = (back @ weights) > (front @ weights)
                        front[choose] = back[choose]
                        image.pixels.foreach_set(front.reshape(-1))
                finally:
                    for source in hidden:
                        source.hide_render = False
                baked = time.time()
                pixels = np.empty(resolution * resolution * 4, dtype=np.float32)
                image.pixels.foreach_get(pixels)
                linear = pixels.reshape(resolution, resolution, 4)[:, :, :3]
                if not np.isfinite(linear).all() or float(linear.max()) <= 0:
                    raise ValueError('Albedo atlas %d is empty or nonfinite' % atlas_index)
                encoded = self._encode(linear, out / ('albedo-atlas-%02d.jpg' % atlas_index))
                uv_area = 0.
                for entry in entries:
                    uv = np.empty(len(entry['mesh'].loops) * 2, dtype=np.float32)
                    entry['mesh'].uv_layers[UV_NAME].data.foreach_get('uv', uv)
                    corner = uv.reshape(-1, 2)[entry['loops']]
                    tri = corner.reshape(-1, 3, 2)
                    uv_area += float(.5 * np.abs(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])).sum())
                    centroid = np.clip(tri.mean(axis=1), 0, 1)
                    x = np.minimum((centroid[:, 0] * resolution).astype(int), resolution - 1)
                    y = np.minimum((centroid[:, 1] * resolution).astype(int), resolution - 1)
                    per_entry[entry['index']] = {'atlas': atlas_index, 'uv': corner.reshape(-1).tolist(),
                                                 'triangle_rgb': linear[y, x]}
                atlases.append({'width': resolution, 'height': resolution, 'mime': 'image/jpeg',
                                'base64': base64.b64encode(encoded).decode(), 'meshes': len(entries),
                                'structural': plan['structural'], 'world_area_m2': round(plan['area'], 3), 'lit': self.lighting,
                                'uv_fill': round(uv_area, 4),
                                'density_px_per_m': round(math.sqrt(uv_area * resolution ** 2 / max(plan['area'], 1e-12)), 1)})
                timing.append({'atlas': atlas_index, 'bake_calls': len(targets) * (2 if self.lighting else 1), 'unwrap_s': round(unwrapped - clock, 1), 'prepare_s': round(prepared - unwrapped, 1),
                               'bake_s': round(baked - prepared, 1), 'encode_s': round(time.time() - baked, 1)})
                print('Albedo bake: atlas', atlas_index, 'timing', timing[-1], flush=True)
            return atlases, per_entry, {'device': device, 'samples': self.samples, 'margin_px': self.margin,
                                        'jpeg_quality': self.quality, 'skipped': self.skipped, 'timing_s': timing}
        finally:
            scene.render.engine, scene.cycles.samples, scene.cycles.device = saved_render
            self._cleanup(collection)
            if bake_scene.name in bpy.data.scenes:
                bpy.data.scenes.remove(bake_scene)
            for o in saved['selected']:
                o.select_set(True)
            view_layer.objects.active = saved['active']

    def _join(self, bake_scene, parts):
        bpy = self.bpy
        layer = bake_scene.view_layers[0]
        layer.update()
        for obj in parts:
            obj.select_set(True, view_layer=layer)
        layer.objects.active = parts[0]
        with bpy.context.temp_override(scene=bake_scene, view_layer=layer,
                                       active_object=parts[0], object=parts[0],
                                       selected_objects=parts, selected_editable_objects=parts):
            if len(parts) > 1:
                bpy.ops.object.join()
        joined = parts[0]
        for obj in parts[1:]:
            self.temporary['objects'].remove(obj)
        return joined

    def _bake(self, bake_scene, joined, clear=True):
        bpy = self.bpy
        layer = bake_scene.view_layers[0]
        layer.update()
        for obj in layer.objects:
            obj.select_set(obj == joined, view_layer=layer)
        layer.objects.active = joined
        kind = dict(type='COMBINED', pass_filter={'EMIT', 'DIRECT', 'INDIRECT', 'DIFFUSE'}) if self.lighting else dict(type='EMIT')
        with bpy.context.temp_override(scene=bake_scene, view_layer=layer, active_object=joined, object=joined,
                                       selected_objects=[joined], selected_editable_objects=[joined]):
            bpy.ops.object.bake(**kind, uv_layer=UV_NAME, margin=self.margin, margin_type='EXTEND',
                                use_clear=clear, target='IMAGE_TEXTURES')

    def _unwrap(self, entries, collection, plan):
        """Smart UV Project on world-space copies, then copy UVs to bake copies."""
        bpy = self.bpy
        view_layer = bpy.context.view_layer
        unwrap = []
        for entry in entries:
            if UV_NAME not in entry['mesh'].uv_layers:
                render = next((l for l in entry['mesh'].uv_layers if l.active_render), None)
                entry['mesh'].uv_layers.new(name=UV_NAME, do_init=False)
                if render is not None:
                    render.active_render = True
            copy = entry['mesh'].copy()
            self.temporary['meshes'].append(copy)
            copy.transform(entry['matrix'])
            copy.uv_layers.active = copy.uv_layers[UV_NAME]
            obj = bpy.data.objects.new('Browser albedo unwrap (temporary)', copy)
            collection.objects.link(obj)
            self.temporary['objects'].append(obj)
            unwrap.append((entry, obj))
        view_layer.update()
        for _, obj in unwrap:
            obj.select_set(True)
        view_layer.objects.active = unwrap[0][1]
        margin = max(2 * self.margin, 2) / plan['resolution']
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            bpy.ops.mesh.reveal(select=False)
            bpy.ops.mesh.select_all(action='SELECT')
            bpy.ops.uv.smart_project(angle_limit=math.radians(66.), margin_method='FRACTION', island_margin=margin,
                                     area_weight=0., correct_aspect=True, scale_to_bounds=False)
            bpy.ops.uv.pack_islands(udim_source='CLOSEST_UDIM', rotate=True, scale=True, margin_method='FRACTION',
                                    margin=margin, shape_method='CONCAVE')
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
        for entry, obj in unwrap:
            uv = np.empty(len(obj.data.loops) * 2, dtype=np.float32)
            obj.data.uv_layers[UV_NAME].data.foreach_get('uv', uv)
            if not np.isfinite(uv).all():
                raise ValueError('Nonfinite albedo UVs for ' + entry['name'])
            entry['mesh'].uv_layers[UV_NAME].data.foreach_set('uv', uv)
            obj.select_set(False)
            collection.objects.unlink(obj)

    def _encode(self, linear, path, file_format='JPEG'):
        """Write sRGB-encoded bytes; Blender byte images store given values as is."""
        bpy = self.bpy
        height, width = linear.shape[:2]
        rgba = np.ones((height, width, 4), dtype=np.float32)
        rgba[:, :, :3] = np.round(linear_to_srgb(linear) * 255) / 255
        image = bpy.data.images.new('Browser albedo encode (temporary)', width, height, alpha=False, float_buffer=False)
        self.temporary['images'].append(image)
        image.colorspace_settings.name = 'sRGB'
        image.pixels.foreach_set(rgba.reshape(-1))
        image.filepath_raw = str(path)
        image.file_format = file_format
        image.save(filepath=str(path), quality=self.quality)
        return Path(path).read_bytes()

    def _cleanup(self, collection):
        bpy = self.bpy
        for obj in self.temporary['objects']:
            if obj.name in bpy.data.objects:
                bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in self.temporary['meshes']:
            if mesh.name in bpy.data.meshes and mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        for mat in self.temporary['materials']:
            if mat.name in bpy.data.materials:
                bpy.data.materials.remove(mat)
        for image in self.temporary['images']:
            if image.name in bpy.data.images:
                bpy.data.images.remove(image)
        if collection.name in bpy.data.collections:
            bpy.data.collections.remove(collection)
        self.temporary = {'meshes': [], 'objects': [], 'materials': [], 'images': []}

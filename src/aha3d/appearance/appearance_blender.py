"""Apply a source-linked static appearance recipe to a distinct saved scene."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.appearance.appearance import validate_recipe
from aha3d.appearance.source_texture import EXTERIOR_LAYER, MATERIAL_SURFACE_TYPES, material_children, resolve_material_names
from aha3d.core.blender_export import calibration
from aha3d.blender.procedural_materials import apply_material, load_material
from aha3d.appearance.image_pixel_hash import image_record
from aha3d.io import digest, read, write


_ID_PROPERTIES = {p.identifier for p in bpy.types.ID.bl_rna.properties}


def controls(scene):
    v, r, c = scene.view_settings, scene.render, scene.cycles
    eevee=getattr(scene,'eevee',None)
    samples=c.samples if r.engine=='CYCLES' else getattr(eevee,'taa_render_samples',None) if r.engine.startswith('BLENDER_EEVEE') else None
    result = dict(blender_version=bpy.app.version_string,camera=calibration(scene), engine=r.engine, device=c.device,
        samples=samples, seed=c.seed, denoising=c.use_denoising,
        resolution_percentage=r.resolution_percentage, exposure=v.exposure, gamma=v.gamma,
        view_transform=v.view_transform, look=v.look, display=scene.display_settings.display_device,
        threads=r.threads, threads_mode=r.threads_mode, pixel_aspect=[r.pixel_aspect_x,r.pixel_aspect_y],
        output=dict(format=r.image_settings.file_format, mode=r.image_settings.color_mode,
                    depth=r.image_settings.color_depth), use_compositing=r.use_compositing,
        use_sequencer=r.use_sequencer, white_balance=getattr(v,'use_white_balance',False))
    result['cycles']={k:getattr(c,k) for k in ('use_adaptive_sampling','adaptive_threshold',
        'adaptive_min_samples','max_bounces','diffuse_bounces','glossy_bounces','transmission_bounces',
        'transparent_max_bounces','denoiser','use_light_tree')}
    result['film_transparent']=r.film_transparent
    result['material_overrides']={layer.name:layer.material_override.name if layer.material_override else None for layer in scene.view_layers}
    for key in ('temperature', 'tint', 'use_curve_mapping'):
        if hasattr(v, key): result[key] = getattr(v,key)
    return result


def scene_images():
    """Used images that are scene content. Viewer images (Render Result, a compositor
    Viewer Node) are runtime output buffers that renders rewrite, not appearance inputs."""
    return [im for im in bpy.data.images if im.users and im.source != 'VIEWER']


def appearance_state(scene):
    """Persist actual shader graphs, image bytes, world and light settings."""
    from aha3d.appearance.source_texture_blender import graph_state, scalar_properties, matrix
    groups={}
    mats={slot.material for obj in bpy.data.objects if obj.type in MATERIAL_SURFACE_TYPES
          for slot in obj.material_slots if slot.material}
    images={}
    for im in scene_images():
        content,pixels,size=image_record(im)  # the size too comes from the cache: reading it decodes the image
        images[im.name]=dict(size=size,color_space=im.colorspace_settings.name,
            packed=bool(im.packed_file),pixels_sha256=pixels,content_sha256=content or pixels)
    return dict(materials={m.name:dict(properties=scalar_properties(m, exclude=_ID_PROPERTIES),
            graph=graph_state(m.node_tree,groups)) for m in mats},
        slots={o.name:[dict(material=s.material.name if s.material else None,link=s.link) for s in o.material_slots]
            for o in bpy.data.objects if o.type in MATERIAL_SURFACE_TYPES},
        lights={o.name:dict(type=o.data.type,energy=o.data.energy,color=list(o.data.color),
            position=list(o.matrix_world.translation),matrix=matrix(o.matrix_world),
            properties=scalar_properties(o.data, exclude=_ID_PROPERTIES),graph=graph_state(o.data.node_tree,groups),
            group=o.get('appearance_light_group')) for o in scene.objects if o.type=='LIGHT'},
        world=dict(name=scene.world.name,properties=scalar_properties(scene.world, exclude=_ID_PROPERTIES),
            graph=graph_state(scene.world.node_tree,groups)) if scene.world else None,
        images=images)


def emission_strength(node):
    if node.type == 'EMISSION':
        return node.inputs['Strength']
    if node.type in {'BSDF_PRINCIPLED', 'PRINCIPLED_VOLUME'}:
        return node.inputs['Emission Strength']
    return None


def implicit_emission(socket, group_stack=()):
    """Follow surface shader links that can convert a non-shader value to emission."""
    for link in socket.links:
        if not link.is_valid or link.is_muted:
            continue
        node, source = link.from_node, link.from_socket
        if node.type == 'REROUTE':
            if implicit_emission(node.inputs[0], group_stack):
                return True
        elif node.mute:
            if any(passthrough.to_socket == source and implicit_emission(passthrough.from_socket, group_stack)
                   for passthrough in node.internal_links):
                return True
        elif source.type != 'SHADER':
            if node.type == 'RGB' and not any(source.default_value[:3]):
                continue
            if node.type == 'VALUE' and source.default_value == 0:
                continue
            return True
        elif node.type == 'GROUP' and node.node_tree:
            output = next((n for n in node.node_tree.nodes if n.type == 'GROUP_OUTPUT' and n.is_active_output), None)
            if output and any(s.identifier == source.identifier and implicit_emission(s, (*group_stack, node))
                              for s in output.inputs):
                return True
        elif node.type == 'GROUP_INPUT' and group_stack:
            if any(s.identifier == source.identifier and implicit_emission(s, group_stack[:-1])
                   for s in group_stack[-1].inputs):
                return True
        elif node.type in {'ADD_SHADER', 'MIX_SHADER'}:
            inputs = [s for s in node.inputs if s.type == 'SHADER']
            if node.type == 'MIX_SHADER' and not node.inputs[0].is_linked:
                factor = node.inputs[0].default_value
                if factor <= 0:
                    inputs = inputs[:1]
                elif factor >= 1:
                    inputs = inputs[1:]
            if any(implicit_emission(s, group_stack) for s in inputs):
                return True
    return False


def material_emits(tree):
    """Conservatively detect explicit emitters and implicit emission on the surface path."""
    for node in tree.nodes:
        if node.type == 'OUTPUT_MATERIAL' and node.is_active_output and implicit_emission(node.inputs['Surface']):
            return True
        if node.type == 'GROUP' and node.node_tree and material_emits(node.node_tree):
            return True
        strength = emission_strength(node)
        blackbody = node.inputs.get('Blackbody Intensity') if node.type == 'PRINCIPLED_VOLUME' else None
        if any(socket is not None and (socket.is_linked or socket.default_value > 0)
               for socket in (strength, blackbody)):
            return True
    return False


def lighting_inventory(scene):
    """Compact actual sources for authoring; source image still determines grouping."""
    lights=[];emissions=[]
    for o in scene.objects:
        if o.type!='LIGHT':continue
        d=o.data
        lights.append(dict(object=o.name,type=d.type,energy=d.energy,color=list(d.color),
            position=list(o.matrix_world.translation),direction=list(o.matrix_world.to_quaternion()@Vector((0,0,-1))),
            size=getattr(d,'size',None),size_y=getattr(d,'size_y',None),
            spot_size=getattr(d,'spot_size',None),spread=getattr(d,'spread',None),
            group=o.get('appearance_light_group'),hidden=o.hide_render))
    users={}  # material -> names of scene objects with a slot using it, gathered once for all materials
    for o in scene.objects:
        for s in o.material_slots:
            if s.material is not None:users.setdefault(s.material.as_pointer(),set()).add(o.name)
    for mat in bpy.data.materials:
        if not mat.use_nodes:continue
        objects=sorted(users.get(mat.as_pointer(),()))
        if not objects:continue
        for node in mat.node_tree.nodes:
            if node.type not in {'EMISSION', 'BSDF_PRINCIPLED'}:continue
            socket=emission_strength(node)
            if socket is None:continue
            color=node.inputs.get('Color') if node.type=='EMISSION' else node.inputs.get('Emission Color')
            if not socket.is_linked and socket.default_value==0:continue
            emissions.append(dict(material=mat.name,node=node.name,socket=socket.name,strength=socket.default_value,
                color=list(color.default_value) if color else None,linked=socket.is_linked,objects=objects,
                group=mat.get('appearance_light_group')))
    world=None
    if scene.world:
        world=dict(name=scene.world.name,use_nodes=scene.world.use_nodes,color=list(scene.world.color),backgrounds=[])
        for node in scene.world.node_tree.nodes if scene.world.use_nodes else []:
            if node.type=='BACKGROUND':world['backgrounds'].append(dict(node=node.name,
                strength=node.inputs['Strength'].default_value,color=list(node.inputs['Color'].default_value),
                linked=node.inputs['Strength'].is_linked,color_linked=node.inputs['Color'].is_linked))
    return dict(lights=lights,world=world,emissions=emissions)


def material_lock_state(scene, groups):
    """Only explicitly named, typed emission power may differ during relighting."""
    from aha3d.appearance.source_texture_blender import surface_assignment_state
    state=appearance_state(scene)
    state.pop('lights')
    for group in groups:
        if 'world' in group:
            world=scene.world;name=group['world'].get('node','Background')
            node=world.node_tree.nodes.get(name) if world and world.use_nodes else None
            if not node or node.type!='BACKGROUND':raise ValueError('Missing world Background')
            inputs=state['world']['graph']['nodes'][name]['inputs']
            inputs[node.inputs['Strength'].identifier]='allowed world strength'
            if 'color' in group['world']:inputs[node.inputs['Color'].identifier]='allowed world color'
        for emission in group.get('emissions',[]):
            mat=bpy.data.materials.get(emission['material'])
            if not mat or not mat.use_nodes:raise ValueError('Missing emitting material')
            node=mat.node_tree.nodes.get(emission['node']);name=emission.get('socket','Strength')
            if not node or (node.type,name) not in {('EMISSION','Strength'),('BSDF_PRINCIPLED','Emission Strength')}:
                raise ValueError('Binding must name an actual emission power socket')
            socket=node.inputs[name]
            if socket.is_linked:raise ValueError('Linked emission power cannot be edited')
            inputs=state['materials'][mat.name]['graph']['nodes'][node.name]['inputs']
            inputs[socket.identifier]='allowed emission power'
            if 'color' in emission:
                csock=node.inputs['Color' if node.type=='EMISSION' else 'Emission Color']
                if csock.is_linked:raise ValueError('Linked emission power cannot be edited')
                inputs[csock.identifier]='allowed emission color'
    state['surfaces']=surface_assignment_state()
    return state


def geometry(scene):
    """Evaluated world vertices/topology and visibility; material/UV edits excluded."""
    graph = bpy.context.evaluated_depsgraph_get()
    result = {}
    for obj in scene.objects:
        if obj.type not in {'MESH','CURVE','SURFACE','FONT','META'} or obj.get(EXTERIOR_LAYER): continue
        evaluated = obj.evaluated_get(graph); mesh = evaluated.to_mesh()
        h = hashlib.sha256()
        coords = np.empty((len(mesh.vertices), 3), dtype=np.float32)
        mesh.vertices.foreach_get('co', coords.ravel())
        mat = np.asarray(evaluated.matrix_world, dtype=np.float64)
        vertices = coords.astype(np.float64) @ mat[:3, :3].T + mat[:3, 3]
        h.update(np.ascontiguousarray(vertices, dtype='<f8'))
        indices = np.empty(len(mesh.loops), dtype='<i4')
        mesh.loops.foreach_get('vertex_index', indices)
        h.update(indices)
        starts = np.empty(len(mesh.polygons), dtype='<i4')
        totals = np.empty_like(starts)
        mesh.polygons.foreach_get('loop_start', starts)
        mesh.polygons.foreach_get('loop_total', totals)
        h.update(np.column_stack((starts, totals)))
        result[obj.name] = dict(sha256=h.hexdigest(), vertices=len(mesh.vertices),
            polygons=len(mesh.polygons), hidden=obj.hide_render,
            parent=obj.parent.name if obj.parent else None)
        evaluated.to_mesh_clear()
    return result


def resolve_material_targets(scene,names,material,cache=None,*,owners=None):
    """Bind complete surface roots without touching unselected shared instances. cache: a dict shared
    by read-only callers that resolve many targets in one unchanged scene (the object graph is built once)."""
    if cache is None:cache={}
    if 'graph' not in cache:
        from aha3d.appearance.source_texture_blender import material_entries_by_scene, material_object_links

        graph = material_object_links()
        for obj in bpy.data.objects:
            graph[obj.name].update(type=obj.type,
                                   materials=[slot.material.name if slot.material else None for slot in obj.material_slots])
        entries = material_entries_by_scene()
        cache.update(graph=graph, children=material_children(graph),
                     entries=sorted(set().union(*entries.values())), scene_entries=entries)
    resolved = resolve_material_names(cache['graph'], cache['entries'], names, material,
                                      owners=owners, children=cache['children'])
    if owners is not None:
        for roots in owners.values():
            roots.intersection_update(cache['scene_entries'][scene.name])
    return {name:bpy.data.objects[name] for name in resolved}


DATABLOCKS = ('materials', 'node_groups', 'images', 'meshes')


def datablocks():
    return {kind: set(getattr(bpy.data, kind).keys()) for kind in DATABLOCKS}


def discard_unused(before):
    """Remove the unused data blocks a skipped operation created before it failed (an atlas image, a material copy),
    which saving would drop and the reopened-scene check would report."""
    for kind in DATABLOCKS:
        blocks = getattr(bpy.data, kind)
        for name in sorted(set(blocks.keys()) - before[kind]):
            if blocks[name].users == 0:
                blocks.remove(blocks[name])


def material_target_parts(op, error):
    """Keep selectors under one scene root together, including pieces of a photographed plane."""
    # An ambiguous plane has no known target to remove. Its shared photo polygon still describes one surface.
    if len(op['objects']) < 2 or 'Multiple ambiguous dominant planes' in str(error):
        return [op]
    from aha3d.appearance.source_texture_blender import top_root

    groups = {}
    for name in op['objects']:
        obj = bpy.data.objects.get(name)
        groups.setdefault(top_root(obj) if obj else name, []).append(name)
    return [dict(op, objects=names) for names in groups.values()]


def material_ops(ops, out=None, guards=None, skipped=None, skip_failed=False, source_image=None,
                 repeat_cameras=None, repeat_frames=None):
    """Apply material operations in order. With texture guards (skip_failed) or skip_failed alone an
    operation that fails its checks is recorded in `skipped` and the others are still applied."""
    report = []; cache = dict(guards=guards) if guards else {}
    if source_image:
        cache['source_image'] = source_image
    if repeat_cameras and any(op.get('source_texture', {}).get('mapping') == 'box_repeat' for op in ops):
        cache['repeat_cameras'] = read(repeat_cameras)
        if repeat_frames:
            cache['repeat_timeline'] = {f['source_frame']: f['timeline_frame'] for f in read(repeat_frames)['frames']}
    skip = bool(guards and guards['skip_failed']) or bool(skip_failed)
    def failed(index, op, exc):
        if not skip: raise exc
        skipped.append(dict(index=index, objects=op.get('objects'), source_material=op.get('source_material'),
                            mapping=(op.get('source_texture') or {}).get('mapping'), error=str(exc)))
    # Preflight before any assignment so subsequent operations resolve against the original slots.
    scene, graph = bpy.context.scene, {}

    def resolve(op):
        owners = {}
        objects = resolve_material_targets(scene, op['objects'], op['source_material'], graph, owners=owners)
        return objects, owners

    targets = []
    for index, op in enumerate(ops):
        try:
            targets.append((index, op, resolve(op)))
        except ValueError as exc:
            parts = material_target_parts(op, exc) if skip else [op]
            if len(parts) == 1:
                failed(index, op, exc)
                continue
            for part in parts:
                try:
                    targets.append((index, part, resolve(part)))
                except ValueError as error:
                    failed(index, part, error)

    def apply(index, op, target, *, retry_parts=True):
        objects, owners = target
        before = datablocks() if skip else None
        try:
            applied = material_op(op, objects, out, cache)
        except ValueError as exc:
            if skip:
                before['images'].update(im.name for im, _ in cache.get('source_photos', {}).values())
                discard_unused(before)
                parts = material_target_parts(op, exc) if retry_parts else [op]
                if len(parts) > 1:
                    for part in parts:
                        try:
                            resolved = resolve(part)
                        except ValueError as error:
                            failed(index, part, error)
                            continue
                        apply(index, part, resolved, retry_parts=False)
                    return
            failed(index, op, exc)
            return
        applied['changed_roots'] = sorted({root for name in applied['changed'] for root in owners.get(name, ())})
        report.append(applied)

    for index, op, target in targets:
        apply(index, op, target)
    for image, newly_loaded in cache.get('source_photos', {}).values():
        if newly_loaded and image.users == 0 and not image.use_fake_user:
            bpy.data.images.remove(image)
    if skip and ops and not report:
        raise ValueError('Every material operation failed its checks: '+'; '.join(s['error'] for s in skipped))
    return report


SOCKETS = dict(color='Base Color', roughness='Roughness', metallic='Metallic', transmission='Transmission Weight',
               ior='IOR', thin_wall='Thin Wall', specular='Specular IOR Level')


def set_parameters(mat, bsdf, params):
    """Parameter overrides. With view_only (transparency presets) every change applies to view paths
    only (camera rays and what they pass through), so the room's light transport stays as fitted."""
    tree = mat.node_tree
    gate = view_path(tree) if params.get('view_only') else None
    for key, value in params.items():
        if key == 'bump_strength':
            for node in tree.nodes:
                if node.type=='BUMP':node.inputs['Strength'].default_value=value
        elif key in SOCKETS:
            socket=bsdf.inputs[SOCKETS[key]]
            value=(*value,1) if key=='color' else value
            if gate is not None and socket.type in ('VALUE','RGBA'):
                blend(tree, socket, value, gate)
                continue
            for link in list(socket.links):tree.links.remove(link)
            socket.default_value=value
    if params.get('hide_emission_from_camera'):hide_camera_emission(tree, bsdf)
    if params.get('coverage', 1) < 1 or params.get('translucency', 0) > 0:  # any surface shader
        sheer(tree, bsdf, params.get('coverage', 1), params.get('translucency', 0), gate)


def view_path(tree):
    """1 on view paths: camera rays and rays that only passed through transmissive or transparent
    surfaces since the camera (no diffuse or glossy bounce, no shadow ray); 0 for room light transport."""
    path = tree.nodes.new('ShaderNodeLightPath')
    def math(operation, a, b):
        node = tree.nodes.new('ShaderNodeMath'); node.operation = operation
        for socket, value in zip(node.inputs, (a, b)):
            tree.links.new(value, socket) if hasattr(value, 'node') else setattr(socket, 'default_value', value)
        return node.outputs[0]
    direct = math('MULTIPLY', math('LESS_THAN', path.outputs['Diffuse Depth'], .5), math('LESS_THAN', path.outputs['Glossy Depth'], .5))
    return math('MULTIPLY', direct, math('SUBTRACT', 1., path.outputs['Is Shadow Ray']))


def blend(tree, socket, value, gate):
    """socket <- its current input (link or value) on room light paths, value on view paths."""
    kind = 'RGBA' if socket.type == 'RGBA' else 'FLOAT'
    mix = tree.nodes.new('ShaderNodeMix'); mix.data_type = kind
    a = next(i for i in mix.inputs if i.identifier == 'A_' + ('Color' if kind == 'RGBA' else 'Float'))
    b = next(i for i in mix.inputs if i.identifier == 'B_' + ('Color' if kind == 'RGBA' else 'Float'))
    if socket.is_linked: tree.links.new(socket.links[0].from_socket, a)
    else: a.default_value = socket.default_value
    b.default_value = value
    tree.links.new(gate, mix.inputs['Factor'])
    tree.links.new(next(o for o in mix.outputs if o.identifier == 'Result_' + ('Color' if kind == 'RGBA' else 'Float')), socket)


def hide_camera_emission(tree, bsdf):
    """Emission stays room light (diffuse/glossy/shadow paths) but view paths see through it."""
    socket = bsdf.inputs['Emission Strength']
    if socket.is_linked: raise ValueError('Linked emission strength cannot be hidden from the camera')
    keep = tree.nodes.new('ShaderNodeMath'); scale = tree.nodes.new('ShaderNodeMath')
    keep.operation = 'SUBTRACT'; keep.inputs[0].default_value = 1; tree.links.new(view_path(tree), keep.inputs[1])
    scale.operation = 'MULTIPLY'; scale.inputs[1].default_value = socket.default_value
    tree.links.new(keep.outputs[0], scale.inputs[0]); tree.links.new(scale.outputs[0], socket)


def sheer(tree, bsdf, coverage, translucency, gate=None):
    """Fabric that light passes through (Translucent mix) and that covers only part of the view
    (Transparent mix): coverage 1 = opaque. With a gate only view paths see the change."""
    output = next((n for n in tree.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output), None)
    if not output or not output.inputs['Surface'].is_linked: raise ValueError('Coverage/translucency need a linked surface output')
    shader = output.inputs['Surface'].links[0].from_socket
    def factor(mix, value, inverse=False):
        if gate is None:
            mix.inputs['Fac'].default_value = value
            return
        # gated: value on view paths, the original (no translucency, opaque) elsewhere
        node = tree.nodes.new('ShaderNodeMath'); node.operation = 'MULTIPLY_ADD'
        tree.links.new(gate, node.inputs[0]); node.inputs[1].default_value = value - (1 if inverse else 0)
        node.inputs[2].default_value = 1 if inverse else 0
        tree.links.new(node.outputs[0], mix.inputs['Fac'])
    if translucency > 0:
        light = tree.nodes.new('ShaderNodeBsdfTranslucent'); base = bsdf.inputs['Base Color'] if bsdf else None
        if base is not None and base.is_linked: tree.links.new(base.links[0].from_socket, light.inputs['Color'])
        else: light.inputs['Color'].default_value = base.default_value if base is not None else (.8, .8, .8, 1)
        mix = tree.nodes.new('ShaderNodeMixShader'); factor(mix, translucency)
        tree.links.new(shader, mix.inputs[1]); tree.links.new(light.outputs[0], mix.inputs[2]); shader = mix.outputs[0]
    if coverage < 1:
        clear = tree.nodes.new('ShaderNodeBsdfTransparent'); mix = tree.nodes.new('ShaderNodeMixShader')
        factor(mix, coverage, inverse=True)
        tree.links.new(clear.outputs[0], mix.inputs[1]); tree.links.new(shader, mix.inputs[2]); shader = mix.outputs[0]
    tree.links.new(shader, output.inputs['Surface'])


def material_op(op, objects, out, cache):
    def lock_color(mat):
        if op.get('lock_color') is True:
            mat['aha3d_lock_color'] = True
        elif 'aha3d_lock_color' in mat:
            del mat['aha3d_lock_color']

    if 'source_texture' in op:
        from aha3d.appearance.source_texture_blender import apply_source_texture
        result=apply_source_texture(bpy.context.scene,objects,op,out,cache)
        mat=bpy.data.materials[result['material']]
        if op.get('parameters'):  # surface parameters on the textured material (the photo gives the colour)
            if op['source_texture'].get('mapping') != 'box_repeat':
                bsdf=next((n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED'), None)
                if bsdf is None:raise ValueError('Surface parameters need a Principled surface: '+mat.name)
                set_parameters(mat, bsdf, op['parameters'])
            result['parameters']=op['parameters']
        lock_color(mat)
        return result
    if 'exterior_view' in op:
        from aha3d.appearance.appearance_transparency_blender import apply_exterior_view
        result = apply_exterior_view(bpy.context.scene,objects,op,out,cache)
        lock_color(bpy.data.materials[result['material']])
        return result
    if 'procedural' in op:
        from aha3d.procedural.materials_blender import build_inline_material

        spec = dict(op['procedural'])
        original = bpy.data.materials[op['source_material']]
        if original.use_nodes and material_emits(original.node_tree):
            raise ValueError('Procedural replacement does not support emitting material: ' + original.name)
        matched = [(obj, [slot for slot in obj.material_slots if slot.material == original])
                   for obj in objects.values()]
        floor_measurement = None
        if (spec['kind'] in ('wood_plank', 'wood_herringbone')
                and 'axis_deg' not in spec and spec.get('axis', 'auto') == 'auto'
                and cache.get('source_image') and out is not None):
            from aha3d.procedural.floor_measure import measure_floor_in_scene
            mesh_objs = [obj for obj, slots in matched if slots and obj.type == 'MESH']
            if mesh_objs:
                try:
                    measured = measure_floor_in_scene(bpy.context.scene, mesh_objs[0], cache['source_image'], out,
                                                      cache, kind=spec['kind'])
                except Exception:
                    measured = None
                if measured is not None:
                    floor_measurement = measured
                    spec['axis_deg'] = measured['axis_deg']
                    if spec['kind'] == 'wood_plank' and 'plank_width_m' not in spec and 'plank_width_m' in measured:
                        spec['plank_width_m'] = measured['plank_width_m']
        materials = {}
        for obj, slots in matched:
            if slots:
                mat = build_inline_material(f'{original.name} | {spec["kind"]}', spec, obj=obj)
                mat['procedural_kind'] = spec['kind']
                lock_color(mat)
                materials[obj.name] = mat
        if not materials:
            raise ValueError('No named material slots matched: ' + str(op))
        for obj, slots in matched:
            for slot in slots:
                slot.link = 'OBJECT'
                slot.material = materials[obj.name]
        binding = dict(procedural=spec, color_space='linear RGB')
        if floor_measurement is not None:
            binding['floor_measurement'] = floor_measurement
        return dict(operation=op, changed=sorted(materials),
                    materials={name: mat.name for name, mat in materials.items()},
                    binding=binding)
    if 'bundle' in op:
        if any(o.type!='MESH' for o in objects.values()):raise ValueError('PBR bundle UV projection requires mesh slots; use parameters or source_texture for other surfaces')
        mat = load_material(op['bundle'])
        changed = apply_material(objects.values(),mat,op['source_material'])
        binding = dict(bundle=op['bundle'],sha256=digest(op['bundle']),
                       maps={k:digest(Path(op['bundle']).parent/p) for k,p in read(op['bundle'])['maps'].items()})
    else:
        original = bpy.data.materials[op['source_material']]
        mat = original.copy(); mat.name=original.name+' | source fit'
        bsdf = next((n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED'), None) if mat.node_tree else None
        if bsdf is None and set(op['parameters'])-{'coverage','translucency','view_only'}:
            raise ValueError('Parameter overrides need a Principled surface: '+original.name)
        set_parameters(mat, bsdf, op['parameters'])
        changed=[]
        for obj in objects.values():
            for slot in obj.material_slots:
                if slot.material==original:
                    slot.link='OBJECT';slot.material=mat;changed.append(obj.name)
        if not changed:raise ValueError('No named material slots matched: '+str(op))
        binding=dict(parameters=op['parameters'], color_space='linear RGB',resolved_targets=[dict(object=o.name,type=o.type) for o in objects.values()])
    lock_color(mat)
    return dict(operation=op, changed=sorted(set(changed)), material=mat.name, binding=binding)


def ceiling_fill_group(scene):
    """Place one downward area light inside the room's evaluated geometry bounds."""
    from aha3d.procedural.classify import tokens
    room, surfaces, ceilings = [], [], []
    graph = bpy.context.evaluated_depsgraph_get()
    for instance in graph.object_instances:
        obj = instance.object
        owner = instance.parent.original if instance.parent else obj.original
        if (obj.type not in MATERIAL_SURFACE_TYPES or obj.hide_render or owner.hide_render
                or obj.original.get(EXTERIOR_LAYER) or owner.get(EXTERIOR_LAYER)):
            continue
        box = [instance.matrix_world @ Vector(corner) for corner in obj.bound_box]
        surfaces.extend(box)
        roles = set(tokens(obj.name))
        while owner is not None:
            roles.update(tokens(owner.get('semantic_class') or owner.name))
            owner = owner.parent
        if roles.intersection(('floor', 'wall', 'ceiling')):
            room.extend(box)
        if 'ceiling' in roles:
            ceilings.append(min(point[2] for point in box))
    points = np.asarray(room or surfaces)
    lower, upper = points.min(axis=0), points.max(axis=0)
    x, y = ((lower + upper) / 2)[:2]
    ceiling = max(ceilings) if ceilings else max(upper[2], scene.camera.matrix_world.translation[2] + .5)
    size = max(.1, .5 * min((upper - lower)[:2]))
    z = ceiling - .1
    name = 'Analytical Ceiling Fill'
    while name in bpy.data.objects:
        name += '_'
    reason = 'Interior fill basis for a scene with no Blender light objects'
    return dict(id='analytical_ceiling_fill', reason=reason, lights=[dict(
        object=name, type='AREA', create=True, evidence=reason, color=[1., 1., 1.], energy=100., size=float(size),
        position=[float(x), float(y), float(z)], target=[float(x), float(y), float(z - 1.)])])


def configure_groups(groups, *, allow_unbound_world=False):
    scene=bpy.context.scene
    bound={item['object'] for g in groups for item in g.get('lights',[])}
    remaining={o.name for o in scene.objects if o.type=='LIGHT'}-bound
    if remaining:raise ValueError('Unbound scene lights: '+str(sorted(remaining)))
    for g in groups:
        for item in g.get('lights',[]):
            obj=bpy.data.objects.get(item['object'])
            if item.get('create'):
                if obj:raise ValueError('New light name already exists: '+item['object'])
            elif not obj or obj.name not in scene.objects or obj.type!='LIGHT':
                raise ValueError('Missing scene light: '+item['object'])
    # Bind each active Background explicitly; hidden material emitters are listed
    # separately in the report, never silently modified as environment fill.
    backgrounds=[n for n in scene.world.node_tree.nodes if n.type=='BACKGROUND'] if scene.world and scene.world.use_nodes else []
    bound_world={g['world'].get('node','Background') for g in groups if 'world' in g}
    if not allow_unbound_world and any(n.name not in bound_world and (n.inputs['Strength'].is_linked or n.inputs['Strength'].default_value>0) for n in backgrounds):
        raise ValueError('Unbound active world Background')
    material_lock_state(scene,groups)  # Validate socket types before changing anything.
    report=[];switches={}
    for g in groups:
        switches[g['id']]=[]
        for item in g.get('lights',[]):
            if item.get('create'):
                data=bpy.data.lights.new(item['object'],item['type']);obj=bpy.data.objects.new(item['object'],data)
                scene.collection.objects.link(obj)
                obj['appearance_source_evidence']=item['evidence']
            else:
                obj=scene.objects[item['object']];obj.data=obj.data.copy();data=obj.data
            if 'type' in item:
                data.type=item['type'];data=obj.data
            for key in ('energy','color','size','spot_blend'):
                if key in item:
                    if not hasattr(data,key):raise ValueError('Light type does not support '+key)
                    setattr(data,key,item[key])
            for key in ('spot_size','spread'):
                if key in item:setattr(data,key,math.radians(item[key]))
            if 'position' in item:
                matrix=obj.matrix_world.copy();matrix.translation=Vector(item['position']);obj.matrix_world=matrix
            if 'target' in item:
                direction=Vector(item['target'])-obj.matrix_world.translation
                if direction.length==0:raise ValueError('Light target equals position')
                # Assign world orientation, including parented fixtures.
                rotation=direction.to_track_quat('-Z','Y').to_matrix().to_4x4()
                rotation.translation=obj.matrix_world.translation;obj.matrix_world=rotation
            obj['appearance_light_group']=g['id'];data['appearance_on_energy']=data.energy
            switches[g['id']].append((data,'energy',data.energy))
        if 'world' in g:
            if not scene.world or not scene.world.use_nodes:raise ValueError('Missing node-based world Background')
            bg=scene.world.node_tree.nodes.get(g['world'].get('node','Background'))
            if not bg or bg.type!='BACKGROUND':raise ValueError('Missing world Background')
            if bg.inputs['Strength'].is_linked:raise ValueError('Linked world strength is not editable')
            if 'color' in g['world']:
                if bg.inputs['Color'].is_linked:raise ValueError('Linked world color is not editable')
                bg.inputs['Color'].default_value=(*g['world']['color'],1)
            bg.inputs['Strength'].default_value=g['world']['strength']
            bg['appearance_light_group']=g['id'];bg['appearance_on_strength']=bg.inputs['Strength'].default_value
            switches[g['id']].append((bg.inputs['Strength'],'default_value',bg.inputs['Strength'].default_value))
        for emission in g.get('emissions',[]):
            mat=bpy.data.materials[emission['material']];node=mat.node_tree.nodes[emission['node']]
            socket=node.inputs[emission.get('socket','Strength')]
            if 'strength' in emission:socket.default_value=emission['strength']
            if 'color' in emission:
                csock=node.inputs['Color' if node.type=='EMISSION' else 'Emission Color']
                csock.default_value=(*emission['color'],1)
            mat['appearance_light_group']=g['id'];node['appearance_on_strength']=socket.default_value
            switches[g['id']].append((socket,'default_value',socket.default_value))
    bpy.context.view_layer.update()
    actual=lighting_inventory(scene)
    for g in groups:
        report.append(dict(id=g['id'],kind=g.get('kind','window' if 'window' in g['id'].lower() else 'fixture'),
            fixture_id=g.get('fixture_id'),reason=g['reason'],
            lights=[item for item in actual['lights'] if item['group']==g['id']],
            world=g.get('world'),emissions=[item for item in actual['emissions'] if item['group']==g['id']]))
    scene['appearance_light_groups']=json.dumps(report,sort_keys=True)
    return switches,report


def set_state(switches, state, window_ids=()):
    for identity,items in switches.items():
        for owner,attribute,value in items:
            setattr(owner,attribute,value if state in ('combined','neutral',identity) or (state=='window_only' and identity in window_ids) else 0)


def render(scene, path):
    scene.render.filepath=str(path)
    bpy.ops.render.render(write_still=True)


def save_images(image_store=None):
    """Prepare the images of the open scene for saving. Every image is packed (an intermediate scene's file
    images packed again from the bytes they were packed with, image_files.internalize, then pack_all as
    always), except with IMAGE_STORE: an intermediate texture-group scene, whose packed images are kept as
    files instead (image_files.externalize)."""
    from aha3d.appearance import image_files
    if image_store:
        return dict(mode='files',store=str(image_store),**image_files.externalize(image_store))
    report=dict(mode='packed',**image_files.internalize())
    bpy.ops.file.pack_all()
    if image_files.marked():raise ValueError('Images left as files in a packed scene: '+str(image_files.marked()[:5]))
    return report


def save_and_reopen(out, frozen, before, image_store=None):
    """Save the open scene as OUT/scene.blend (images as save_images prepares them) and reopen it: controls,
    geometry, appearance (materials, slots, lights, world, image bytes and pixels) and UV/material-index state
    must be those saved. Returns the reopened scene, the expected appearance and surface state and the image report."""
    from aha3d.appearance.source_texture_blender import surface_assignment_state
    images=save_images(image_store);expected_appearance=appearance_state(bpy.context.scene);expected_surface_assignments=surface_assignment_state()
    bpy.ops.wm.save_as_mainfile(filepath=str(out/'scene.blend'))
    # Reopen the deliverable, not an unsaved in-memory scene, for the final render.
    bpy.ops.wm.open_mainfile(filepath=str(out/'scene.blend'));scene=bpy.context.scene
    if controls(scene)!=frozen or geometry(scene)!=before:raise ValueError('Saved scene changed controls')
    reopened_appearance=appearance_state(scene)
    if reopened_appearance!=expected_appearance:
        write(out/'appearance_expected.json',expected_appearance)
        write(out/'appearance_reopened.json',reopened_appearance)
        raise ValueError('Saved scene changed materials, textures or lights; see appearance_expected/reopened.json')
    if surface_assignment_state()!=expected_surface_assignments:raise ValueError('Saved scene changed UV layers or polygon material assignments')
    return scene,expected_appearance,expected_surface_assignments,images


def saved_appearance_evidence(appearance):
    """Keep slot names for review and bind the verified graph, image and lighting snapshot."""
    from aha3d.appearance.source_texture_blender import state_hash
    return dict(saved_appearance_verified=True, saved_appearance=dict(slots=appearance['slots']),
                saved_appearance_sha256=state_hash(appearance))


def run(spec, out, *, joint=False, image_store=None, render_outputs=True, ceiling_fill=False,
        repeat_cameras=None, repeat_frames=None):
    """Apply recipe SPEC to the open scene, save OUT/scene.blend, reopen and check it, render. IMAGE_STORE: an
    intermediate texture-group scene, saved with its images as files (save_images); render_outputs=False: no
    render (an intermediate scene nothing shows). Returns what the saved scene was checked against."""
    if joint:
        from aha3d.appearance.appearance import validate_joint_recipe
        from aha3d.appearance.appearance_joint_blender import apply_responses, joint_lock_state
    scene=bpy.context.scene
    recipe=read(spec)
    if ceiling_fill:
        recipe['light_groups'].append(ceiling_fill_group(scene))
    recipe=(validate_joint_recipe if joint else validate_recipe)(recipe)
    if not recipe['enabled']:raise ValueError('Disabled recipe must be skipped before Blender')
    if Path(bpy.data.filepath).resolve()!=Path(recipe['source_scene']).resolve():raise ValueError('Wrong source scene')
    if any(o.get('actor_id') or o.animation_data for o in scene.objects):raise ValueError('Static scenes only')
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    from aha3d.appearance.source_texture_blender import geometry_snapshot, immutable_state, state_hash, surface_assignment_state
    from aha3d.appearance.source_texture import assert_unchanged
    frozen=controls(scene);before=geometry(scene)
    preserve_lighting=recipe.get('preserve_lighting',False) or (joint and not recipe['light_groups'])
    geo=geometry_snapshot(scene)
    locked_before=immutable_state(scene,preserve_lighting=False,geometry=geo)
    preserved=immutable_state(scene,geometry=geo) if preserve_lighting else None
    lighting_only=not joint and not preserve_lighting and not recipe.get('materials')
    material_before=material_lock_state(scene,recipe.get('light_groups',[])) if lighting_only else None
    joint_before=joint_lock_state(scene,recipe['light_groups']) if joint else None
    guards,skipped=None,[]
    if not joint and recipe.get('texture_guards'):
        from aha3d.appearance.texture_guards import validate as validate_guards
        guards=validate_guards(recipe['texture_guards'])
    materials=[] if joint else material_ops(recipe.get('materials',[]),out,guards,skipped,
                                            skip_failed=recipe.get('skip_failed_operations',False),
                                            source_image=recipe.get('source_image'), repeat_cameras=repeat_cameras,
                                            repeat_frames=repeat_frames)
    switches,lights=({},[]) if preserve_lighting else configure_groups(recipe['light_groups'], allow_unbound_world=ceiling_fill)
    if joint:
        materials=apply_responses(scene,recipe['material_responses'],skipped)
        if not preserve_lighting:
            actual_emissions=lighting_inventory(scene)['emissions']
            for group in lights:
                group['emissions']=[item for item in actual_emissions if item['group']==group['id']]
            scene['appearance_light_groups']=json.dumps(lights,sort_keys=True)
    set_state(switches,'combined')
    bpy.context.view_layer.update()
    if controls(scene)!=frozen or geometry(scene)!=before:
        raise ValueError('Appearance recipe changed geometry, camera or comparison conditions')
    geo=geometry_snapshot(scene)
    locked_after=immutable_state(scene,preserve_lighting=False,geometry=geo)
    assert_unchanged(locked_before,locked_after)
    if lighting_only:assert_unchanged(material_before,material_lock_state(scene,recipe['light_groups']))
    joint_after=joint_lock_state(scene,recipe['light_groups'],materials) if joint else None
    if joint:assert_unchanged(joint_before,joint_after)
    after=immutable_state(scene,geometry=geo) if preserved else None
    if preserved:assert_unchanged(preserved,after)
    scene['appearance_recipe']=json.dumps(recipe,sort_keys=True)
    scene['appearance_stage_enabled']=True
    scene['appearance_light_state']='combined'
    if not render_outputs and recipe.get('diagnostics'):raise ValueError('Diagnostic renders need render_outputs')
    scene,expected_appearance,expected_surface_assignments,images=save_and_reopen(out,frozen,before,image_store)
    geo=geometry_snapshot(scene)
    locked_reopened=immutable_state(scene,preserve_lighting=False,geometry=geo)
    assert_unchanged(locked_before,locked_reopened)
    material_reopened=material_lock_state(scene,recipe['light_groups']) if lighting_only else None
    if lighting_only:assert_unchanged(material_before,material_reopened)
    joint_reopened=joint_lock_state(scene,recipe['light_groups'],materials) if joint else None
    if joint:
        assert_unchanged(joint_before,joint_reopened)
        write(out/'joint_content_before.json',joint_before)
        write(out/'joint_content_reopened.json',joint_reopened)
    write(out/'geometry_camera_before.json',locked_before)
    write(out/'geometry_camera_reopened.json',locked_reopened)
    reopened=immutable_state(scene,geometry=geo) if preserved else None
    if preserved:
        write(out/'immutable_before.json',preserved)
        write(out/'immutable_reopened.json',reopened)
        assert_unchanged(preserved,reopened)
    if render_outputs:render(scene,out/'render.png')
    switches={}
    for group in recipe.get('light_groups',[]):
        items=[]
        for item in group.get('lights',[]):
            data=scene.objects[item['object']].data;items.append((data,'energy',data.energy))
        if 'world' in group:
            socket=scene.world.node_tree.nodes[group['world'].get('node','Background')].inputs['Strength'];items.append((socket,'default_value',socket.default_value))
        for item in group.get('emissions',[]):
            material_names=[item['material']]
            if joint:
                material_names.extend(binding['material'] for binding in materials
                    if binding['source_material']==item['material'])
            for material_name in material_names:
                socket=bpy.data.materials[material_name].node_tree.nodes[item['node']].inputs[item.get('socket','Strength')]
                items.append((socket,'default_value',socket.default_value))
        switches[group['id']]=items
    window_ids={g['id'] for g in recipe.get('light_groups',[]) if g.get('kind')=='window' or ('kind' not in g and 'window' in g['id'].lower())}
    states={}
    for state in recipe.get('diagnostics',[]):
        set_state(switches,state,window_ids)
        old={layer:layer.material_override for layer in scene.view_layers}
        if state=='neutral':
            neutral=bpy.data.materials.new('Diagnostic neutral');neutral.use_nodes=True
            p=neutral.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(.5,.5,.5,1);p.inputs['Roughness'].default_value=.8
            for layer in scene.view_layers:layer.material_override=neutral
        render(scene,out/(state+'.png'))
        for layer,mat in old.items():layer.material_override=mat
        states[state]=dict(image=str(out/(state+'.png')),sha256=digest(out/(state+'.png')))
    set_state(switches,'combined')
    from aha3d.appearance.appearance_transparency_blender import exterior_layer_report
    write(out/'appearance.json',dict(schema_version=3 if joint else 1,status='diagnostic; source review required',
        enabled=True,recipe=recipe,recipe_sha256=digest(spec),
        source_scene_sha256=digest(recipe['source_scene']),source_image_sha256=digest(recipe['source_image']),
        observations_sha256=digest(recipe['observations']),renderer=frozen,
        geometry_unchanged=True,geometry=before,materials=materials,lights=lights,diagnostics=states,
        texture_guards=guards,skipped_operations=skipped,exterior_layers=exterior_layer_report(scene),
        material_responses=materials if joint else None,
        joint_content_invariance=dict(verified=True,before_sha256=state_hash(joint_before),
            after_sha256=state_hash(joint_after),reopened_sha256=state_hash(joint_reopened)) if joint else None,
        lighting_inventory=lighting_inventory(scene),combined_state_persisted=True,
        geometry_camera_invariance=dict(verified=True,before_sha256=state_hash(locked_before),after_sha256=state_hash(locked_after),reopened_sha256=state_hash(locked_reopened)),
        lighting_material_invariance=dict(verified=True,before_sha256=state_hash(material_before),reopened_sha256=state_hash(material_reopened)) if lighting_only else None,
        **saved_appearance_evidence(expected_appearance),
        saved_surface_assignment_verified=True,saved_surface_assignments=expected_surface_assignments,
        preserve_lighting=bool(preserved),material_only_invariance=dict(verified=True,
            before_sha256=state_hash(preserved),after_sha256=state_hash(after),reopened_sha256=state_hash(reopened)) if preserved else None,
        export_limitations='World-position source photo shader is authoritative in scene.blend/render; glTF does not preserve this shader' if any('source_texture' in op for op in recipe.get('materials',[])) else None,
        cumulative_parameter_pass=recipe['budget']['prior_attempts']+recipe['budget']['pass_index'],
        artifacts={k:dict(path=str(out/p),sha256=digest(out/p)) for k,p in [('scene','scene.blend'),('render','render.png')] if (out/p).is_file()},
        scene_images=images,
        ambiguity='Effective appearance fit only: source photo pixels include baked lighting/shadows and can be lit again; single-image physical lighting/reflectance are not measured',
        constant_emissive_content='Unbound material emission remains unchanged and is listed in lighting_inventory; neutral diagnostic overrides all surfaces'))
    return dict(appearance=expected_appearance,surfaces=expected_surface_assignments,geometry=before)


def repack(out, render_output=True):
    """The open saved scene (an intermediate texture-group scene) with every image packed (save_images),
    saved as OUT/scene.blend and reopened with run()'s checks (save_and_reopen; geometry/camera and the
    complete immutable state unchanged), then rendered as run() renders it. Returns what it was checked against."""
    from aha3d.appearance.source_texture_blender import immutable_state, state_hash
    from aha3d.appearance.source_texture import assert_unchanged
    scene=bpy.context.scene;source=bpy.data.filepath
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    frozen=controls(scene);before=geometry(scene)
    locked_before=immutable_state(scene,preserve_lighting=False);preserved=immutable_state(scene)
    scene,expected_appearance,expected_surface_assignments,images=save_and_reopen(out,frozen,before)
    locked_reopened=immutable_state(scene,preserve_lighting=False);assert_unchanged(locked_before,locked_reopened)
    reopened=immutable_state(scene);assert_unchanged(preserved,reopened)
    if render_output:render(scene,out/'render.png')
    write(out/'repack.json',dict(schema_version=1,source_scene=source,source_scene_sha256=digest(source),scene_images=images,
        geometry_camera_invariance=dict(verified=True,before_sha256=state_hash(locked_before),reopened_sha256=state_hash(locked_reopened)),
        immutable_invariance=dict(verified=True,before_sha256=state_hash(preserved),reopened_sha256=state_hash(reopened)),
        saved_appearance_verified=True,saved_appearance_sha256=state_hash(expected_appearance),
        saved_surface_assignment_verified=True,saved_surface_assignments_sha256=state_hash(expected_surface_assignments),
        artifacts={k:dict(path=str(out/p),sha256=digest(out/p)) for k,p in [('scene','scene.blend'),('render','render.png')] if (out/p).is_file()}))
    return dict(appearance=expected_appearance,surfaces=expected_surface_assignments,geometry=before)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    # A video texture group (aha3d.video_input.appearance apply_group): an intermediate scene keeps its images as
    # files in --image-store and is not rendered (--no-render); --restore-out then restores the saved view to the
    # master camera in this process (views_blender.restore_saved, with its saved-scene check).
    p.add_argument('--image-store',type=Path);p.add_argument('--no-render',action='store_true')
    p.add_argument('--ceiling-fill',action='store_true')
    p.add_argument('--restore-out',type=Path);p.add_argument('--cameras',type=Path);p.add_argument('--frames',type=Path)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    expected=run(a.spec,a.out,image_store=a.image_store,render_outputs=not a.no_render,ceiling_fill=a.ceiling_fill,
                 repeat_cameras=a.cameras, repeat_frames=a.frames)
    if a.restore_out:
        from aha3d.video_input.views_blender import restore_saved
        restore_saved(a.out/'scene.blend',a.cameras,a.frames,a.restore_out,expected)

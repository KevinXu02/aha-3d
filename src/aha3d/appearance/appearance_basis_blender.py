"""Read-only linear renders for deterministic appearance fits; the scene is never saved.

mode=lights renders each light group alone, plus the fixed remainder, as linear
Combined arrays. mode=passes renders diffuse passes with root/material indices.
Arrays are top-left float32 .npy files at the requested resolution percentage.
"""
import argparse
import json
import re
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.appearance.appearance_blender import controls, resolve_material_targets
from aha3d.appearance.source_texture import MATERIAL_SURFACE_TYPES
from aha3d.io import read, write
from aha3d.procedural.materials_blender import FrozenInlineFootprints


def group_key(name):
    """Fixture key without Blender duplicate suffixes or per-instance numbering."""
    return re.sub(r'(\.\d{3})+$', '', re.sub(r'\s+\d+$', '', re.sub(r'(\.\d{3})+$', '', name))) or name


def root_of(obj):
    while obj.parent:
        obj = obj.parent
    return obj


def surface_objects(scene):
    return [o for o in scene.objects if o.type in MATERIAL_SURFACE_TYPES and not o.hide_render]


def light_elements(scene, *, fit_emissions=True):
    """Group scalable emitters; linked or image-driven emission stays fixed content."""
    elements = {}
    def add(key, kind, member, active):
        element = elements.setdefault((kind if kind == 'world' else 'emitter', key),
                                      dict(key=key, kind=kind, members=[], active=False))
        element['members'].append(member)
        element['active'] |= active
    for obj in scene.objects:
        if obj.type != 'LIGHT':
            continue
        key = obj.get('appearance_light_group') or group_key(obj.name)
        member = dict(type='light', object=obj.name, value=float(obj.data.energy))
        raw_c = getattr(obj.data, 'color', None)
        if raw_c is not None and len(raw_c) >= 3:
            member['color'] = [float(c) for c in raw_c[:3]]
        add(key, 'light', member, not obj.hide_render and obj.data.energy > 0)
    world = scene.world
    if world and world.use_nodes:
        for node in world.node_tree.nodes:
            if node.type == 'BACKGROUND':
                socket = node.inputs['Strength']
                if socket.is_linked:
                    raise ValueError('Linked world strength cannot be fitted')
                if socket.default_value > 0:
                    member = dict(type='world', node=node.name, value=float(socket.default_value))
                    csock = node.inputs.get('Color') if hasattr(node.inputs, 'get') else None
                    raw_c = getattr(csock, 'default_value', None) if csock is not None and not csock.is_linked else None
                    if raw_c is not None and len(raw_c) >= 3:
                        member['color'] = [float(c) for c in raw_c[:3]]
                    add('world', 'world', member, True)
    materials = {s.material for o in surface_objects(scene) for s in o.material_slots if s.material} if fit_emissions else set()
    for mat in sorted(materials, key=lambda m: m.name):
        if not mat.use_nodes:
            continue
        for node in mat.node_tree.nodes:
            if node.type == 'EMISSION':
                socket, color = node.inputs['Strength'], node.inputs['Color']
            elif node.type == 'BSDF_PRINCIPLED':
                socket, color = node.inputs['Emission Strength'], node.inputs['Emission Color']
            else:
                continue
            if socket.is_linked or color.is_linked or socket.default_value <= 0:
                continue
            key = mat.get('appearance_light_group') or group_key(mat.name)
            member = dict(type='emission', material=mat.name, node=node.name,
                          socket=socket.name, value=float(socket.default_value))
            raw_c = getattr(color, 'default_value', None)
            if raw_c is not None and len(raw_c) >= 3:
                member['color'] = [float(c) for c in raw_c[:3]]
            add(key, 'emission', member, True)
    return sorted(elements.values(), key=lambda e: (e['kind'] != 'world', e['key']))


def member_socket(member):
    if member['type'] == 'light':
        return bpy.data.objects[member['object']].data, 'energy'
    if member['type'] == 'world':
        return bpy.context.scene.world.node_tree.nodes[member['node']].inputs['Strength'], 'default_value'
    return bpy.data.materials[member['material']].node_tree.nodes[member['node']].inputs[member['socket']], 'default_value'


def has_fixed_emitters(scene, elements):
    """Can the scene still emit light with every scalable member switched off?"""
    members = [m for element in elements for m in element['members']]
    lights = {m['object'] for m in members if m['type'] == 'light'}
    strengths = {(m['material'], m['node'], m['socket']) for m in members if m['type'] == 'emission'}
    backgrounds = {m['node'] for m in members if m['type'] == 'world'}

    def emits(tree, material=None, nested=False):
        for node in tree.nodes:
            if node.type == 'GROUP' and node.node_tree and emits(node.node_tree, material, nested=True):
                return True
            if node.type in {'OUTPUT_MATERIAL', 'OUTPUT_WORLD'} and node.inputs['Volume'].is_linked:
                return True
            if node.type == 'BACKGROUND':
                strength = node.inputs['Strength']
                if strength.is_linked or (strength.default_value > 0 and (nested or node.name not in backgrounds)):
                    return True
            if node.type in {'EMISSION', 'BSDF_PRINCIPLED'}:
                power, color = ('Strength', 'Color') if node.type == 'EMISSION' else ('Emission Strength', 'Emission Color')
                strength = node.inputs[power]
                if strength.is_linked or (strength.default_value > 0 and
                        (node.inputs[color].is_linked or nested or (material, node.name, power) not in strengths)):
                    return True
        return False

    world = scene.world
    if world and (emits(world.node_tree) if world.use_nodes else any(world.color)):
        return True
    if any(o.type == 'LIGHT' and o.name not in lights and o.data.energy > 0 for o in scene.objects):
        return True
    materials = {s.material for o in surface_objects(scene) for s in o.material_slots if s.material}
    return any(not mat.use_nodes or emits(mat.node_tree, mat.name) for mat in materials)


def set_elements(elements, enabled):
    for index, element in enumerate(elements):
        for member in element['members']:
            owner, attribute = member_socket(member)
            setattr(owner, attribute, member['value'] if index in enabled else 0.)
    bpy.context.view_layer.update()


def read_layers(path):
    import OpenImageIO as oiio
    image = oiio.ImageInput.open(str(path))
    if image is None:
        raise ValueError('Cannot read render layers: ' + str(path))
    layers, index = {}, 0
    try:
        while image.seek_subimage(index, 0):
            spec = image.spec()
            name = spec.getattribute('name') or ''
            layers[name.split('.', 1)[-1]] = np.asarray(image.read_image(format='float'), dtype=np.float32)
            index += 1
    finally:
        image.close()
    return layers


def render_layers(scene, path):
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    return read_layers(path)


def configure(scene, spec):
    settings = scene.render.image_settings
    settings.media_type = 'MULTI_LAYER_IMAGE'
    settings.file_format = 'OPEN_EXR_MULTILAYER'
    settings.color_depth = '32'
    scene.render.use_compositing = False
    scene.render.resolution_percentage = int(spec.get('resolution_percentage', 50))


def run_lights(scene, out, *, fit_emissions=True):
    FrozenInlineFootprints(scene)
    elements = light_elements(scene, fit_emissions=fit_emissions)
    records = []
    fixed = shape = None
    persistent = scene.render.use_persistent_data
    scene.render.use_persistent_data = True
    try:
        if not any(e['active'] for e in elements) or has_fixed_emitters(scene, elements):
            set_elements(elements, set())
            fixed = render_layers(scene, out / 'fixed.exr')['Combined'][..., :3]
            shape = fixed.shape
            np.save(out / 'fixed.npy', fixed)
        for index, element in enumerate(elements):
            record = dict(element, file=None)
            if element['active']:
                set_elements(elements, {index})
                name = f'basis_{index:02d}'
                alone = render_layers(scene, out / (name + '.exr'))['Combined'][..., :3]
                if shape is None:
                    shape = alone.shape
                    np.save(out / 'fixed.npy', np.zeros(shape, dtype=np.float32))
                np.save(out / (name + '.npy'), alone if fixed is None else alone - fixed)
                record['file'] = name + '.npy'
            records.append(record)
    finally:
        scene.render.use_persistent_data = persistent
        set_elements(elements, set(range(len(elements))))
    return dict(elements=records, fixed='fixed.npy', shape=list(shape[:2]))


def joint_targets(scene):
    """Visible root/slot materials that the joint backend can scale safely."""
    cache = {}  # one object graph for every (root, material) lookup; this function only reads the scene
    roots = sorted({root_of(o).name for o in surface_objects(scene)})
    materials = sorted({s.material.name for o in surface_objects(scene) for s in o.material_slots if s.material})
    targets, skipped = [], []
    for root in roots:
        used = sorted({s.material.name for o in surface_objects(scene) if root_of(o).name == root
                       for s in o.material_slots if s.material})
        for name in used:
            mat = bpy.data.materials[name]
            shaders = [n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'] if mat.use_nodes else []
            reason = None
            if len(shaders) != 1:
                reason = 'requires exactly one top-level Principled BSDF'
            elif any(n.type == 'EMISSION' for n in mat.node_tree.nodes):
                reason = 'emissive content or fixture'
            elif shaders[0].inputs['Emission Strength'].is_linked or shaders[0].inputs['Emission Strength'].default_value > 0:
                reason = 'emissive fixture'
            elif shaders[0].inputs['Transmission Weight'].is_linked or shaders[0].inputs['Transmission Weight'].default_value > .5:
                reason = 'transmissive surface'
            else:
                try:
                    surfaces = resolve_material_targets(scene, [root], name, cache)
                except ValueError as exc:
                    reason = str(exc)
            if reason:
                skipped.append(dict(root=root, material=name, reason=reason))
                continue
            metallic = shaders[0].inputs['Metallic']
            family = 'dielectric' if not metallic.is_linked and metallic.default_value == 0 else 'metal'
            alpha = shaders[0].inputs['Alpha']
            transmission = shaders[0].inputs['Transmission Weight']
            opaque = (not alpha.is_linked and alpha.default_value == 1 and transmission.default_value == 0
                      and not any(n.type in ('BSDF_TRANSPARENT', 'BSDF_TRANSLUCENT', 'BSDF_GLASS', 'BSDF_REFRACTION')
                                  for n in mat.node_tree.nodes))
            target = dict(root=root, material=name, family=family,
                          root_index=roots.index(root) + 1, material_index=materials.index(name) + 1,
                          opaque=opaque, locked_color=bool(mat.get('aha3d_lock_color', False)))
            if mat.get('procedural_kind'):
                target['procedural_kind'] = mat['procedural_kind']
                if target['procedural_kind'] == 'paint_plaster':
                    target['paint_color'] = list(mat.diffuse_color[:3])
                    target['surfaces'] = [dict(object=obj.name, slot=slot.name) for obj in surfaces.values()
                                          for slot in obj.material_slots if slot.material == mat]
            targets.append(target)
    return roots, materials, targets, skipped


def run_passes(scene, out, spec):
    roots, materials, targets, skipped = joint_targets(scene)
    for obj in bpy.data.objects:
        obj.pass_index = roots.index(root_of(obj).name) + 1 if root_of(obj).name in roots else 0
    for mat in bpy.data.materials:
        mat.pass_index = materials.index(mat.name) + 1 if mat.name in materials else 0
    layer = bpy.context.view_layer
    for name in ('use_pass_diffuse_color', 'use_pass_diffuse_direct', 'use_pass_diffuse_indirect',
                 'use_pass_object_index', 'use_pass_material_index'):
        setattr(layer, name, True)
    # Passes are only consistent with Combined without denoising.
    scene.cycles.use_denoising = False
    scene.cycles.samples = max(scene.cycles.samples, int(spec.get('samples', 64)))
    layers = render_layers(scene, out / 'passes.exr')
    names = dict(combined='Combined', diffuse_color='Diffuse Color', diffuse_direct='Diffuse Direct',
                 diffuse_indirect='Diffuse Indirect', object_index='Object Index', material_index='Material Index')
    files = {}
    for key, name in names.items():
        if name not in layers:
            raise ValueError('Render pass missing: ' + name)
        values = layers[name][..., :1] if key.endswith('index') else layers[name][..., :3]
        np.save(out / (key + '.npy'), values[..., 0] if key.endswith('index') else values)
        files[key] = key + '.npy'
    return dict(roots=roots, materials=materials, targets=targets, skipped=skipped, files=files,
                samples=scene.cycles.samples, denoising=False, shape=list(layers['Combined'].shape[:2]))


def run(spec_path, out):
    spec = read(spec_path)
    scene = bpy.context.scene
    if scene.render.engine != 'CYCLES':
        raise ValueError('Linear appearance fits require Cycles')
    if any(o.get('actor_id') or o.animation_data for o in scene.objects):
        raise ValueError('Static scenes only')
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    renderer = controls(scene)
    configure(scene, spec)
    if spec['mode'] == 'lights':
        result = run_lights(scene, out, fit_emissions=spec.get('fit_emissions', True))
    elif spec['mode'] == 'passes':
        result = run_passes(scene, out, spec)
    else:
        raise ValueError('Unknown basis mode')
    write(out / 'manifest.json', dict(schema_version=1, mode=spec['mode'], source_scene=bpy.data.filepath,
        resolution_percentage=scene.render.resolution_percentage, renderer=renderer, scene_saved=False,
        orientation='top-left rows', color='linear scene-referred Cycles output before view transform', **result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    run(args.spec, args.out)

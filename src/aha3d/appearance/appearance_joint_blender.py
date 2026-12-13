"""Bounded joint response on fixed saved materials, with reversible content proof.

Only fresh response nodes and object-slot material copies are authored.
The content lock removes precisely those verified nodes from its fingerprints;
every original shader input, output, image, mapping and surface remains locked.
"""
import argparse
import copy
import json
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.appearance.appearance_blender import resolve_material_targets, scene_images
from aha3d.appearance.appearance_mix_blender import Fingerprints, static_scene, surface_fingerprint
from aha3d.appearance.source_texture import MATERIAL_SURFACE_TYPES
from aha3d.appearance.source_texture_blender import scalar_properties
from aha3d.procedural.materials_blender import INLINE_TONE_GAIN


def _sort_links(links):
    return sorted(links, key=lambda item: json.dumps(item, sort_keys=True))


def _canonical(value):
    """Link iteration order is not shader content; preserve socket/node order."""
    if isinstance(value, list):
        return [_canonical(item) for item in value]
    if isinstance(value, dict):
        result = {key: _canonical(item) for key, item in value.items()}
        if 'nodes' in result and 'links' in result:
            result['links'] = _sort_links(result['links'])
        return result
    return value


def _node_index(graph, name):
    matches = [index for index, node in enumerate(graph['nodes']) if node['name'] == name]
    if len(matches) != 1:
        raise ValueError('Missing or ambiguous joint shader node: ' + name)
    return matches[0]


def _node(graph, name):
    return graph['nodes'][_node_index(graph, name)]


def _copy_top_level(value, *, copy_custom=False):
    copied = value.copy()
    if copied['graph'] is not None:
        graph = copied['graph'].copy()
        graph['nodes'] = graph['nodes'].copy()
        graph['links'] = graph['links'].copy()
        copied['graph'] = graph
    if copy_custom:
        copied['custom'] = copied['custom'].copy()
    return copied


def _emission_lock(value, material, groups):
    for group in groups:
        for item in group.get('emissions', []):
            if item['material'] != material.name:
                continue
            node = material.node_tree.nodes.get(item['node']) if material.use_nodes else None
            socket_name = item.get('socket', 'Strength')
            if not node or (node.type, socket_name) not in {
                    ('EMISSION', 'Strength'), ('BSDF_PRINCIPLED', 'Emission Strength')}:
                raise ValueError('Binding must name an actual emission power socket')
            socket = node.inputs[socket_name]
            if socket.is_linked:
                raise ValueError('Linked emission power cannot be edited')
            node_idx = _node_index(value['graph'], node.name)
            saved_node = copy.deepcopy(value['graph']['nodes'][node_idx])
            value['graph']['nodes'][node_idx] = saved_node
            index = list(node.inputs).index(socket)
            saved_node['inputs'][index]['default_value'] = 'allowed emission power'
            saved_node['custom'].pop('appearance_on_strength', None)
            value['custom'].pop('appearance_light_group', None)
    return value


def _unwrap_response(value, binding):
    """Accept only the exact requested wrappers, then recover the original graph."""
    graph = value['graph']
    names = {node['name'] for node in binding['response_nodes']}
    for expected in binding['response_nodes']:
        if _node(graph, expected['name']) != expected:
            raise ValueError('Joint response node changed outside the declared scalar: ' + expected['name'])
    added_links = [link for link in graph['links']
                   if link['from_node'] in names or link['to_node'] in names]
    if added_links != binding['response_links']:
        raise ValueError('Joint response wiring changed')
    graph['nodes'] = [node for node in graph['nodes'] if node['name'] not in names]
    restored_links = [link for link in graph['links']
                      if link['from_node'] not in names and link['to_node'] not in names]
    restored_links.extend(copy.deepcopy(binding['original_links']))
    graph['links'] = _sort_links(restored_links)
    return value


def joint_lock_state(scene, groups, bindings=()):
    """Full original content and assignment identity, allowing verified response only."""
    by_material = {binding['material']: binding for binding in bindings}
    if len(by_material) != len(bindings):
        raise ValueError('Joint bindings must isolate each object slot')
    for obj in bpy.data.objects:
        if obj.type not in MATERIAL_SURFACE_TYPES:
            continue
        if any(material and material.name in by_material for material in obj.data.materials):
            raise ValueError('Joint response leaked into shared surface data')
        for index, slot in enumerate(obj.material_slots):
            binding = by_material.get(slot.material.name) if slot.material else None
            if binding and (binding['object'], binding['slot']) != (obj.name, index):
                raise ValueError('Joint response leaked into an undeclared object slot')

    emission_materials = {item['material'] for group in groups for item in group.get('emissions', [])}

    class JointFingerprints(Fingerprints):
        def __init__(self):
            super().__init__(sort_links=True)

        def material(self, material):
            value = super().material(material)
            if value is None:
                return None
            binding = by_material.get(material.name)
            source_name = binding['source_material'] if binding is not None else material.name
            is_emission = source_name in emission_materials
            if binding is None and not is_emission:
                return value
            value = _copy_top_level(value, copy_custom=is_emission)
            source = material
            if binding is not None:
                value = _unwrap_response(value, binding)
                source = bpy.data.materials.get(binding['source_material'])
                if source is None:
                    raise ValueError('Missing original joint material')
            if is_emission:
                value = _emission_lock(value, source, groups)
            return value

    fingerprints = JointFingerprints()
    objects = {obj.name: surface_fingerprint(obj, fingerprints)
               for obj in bpy.data.objects if obj.type in MATERIAL_SURFACE_TYPES}
    for binding in bindings:
        obj = bpy.data.objects.get(binding['object'])
        if obj is None or binding['slot'] >= len(obj.material_slots):
            raise ValueError('Joint surface/slot disappeared')
        slot = obj.material_slots[binding['slot']]
        if slot.link != 'OBJECT' or slot.material is None or slot.material.name != binding['material']:
            raise ValueError('Joint surface assignment changed')
        objects[obj.name]['slots'][binding['slot']]['link'] = binding['original_slot_link']
    # Retain material names as well as content: equivalent material replacement
    # of an undeclared slot is not permission to change that slot.
    assignments = {obj.name: [dict(material=(by_material[slot.material.name]['source_material']
        if slot.material and slot.material.name in by_material else slot.material.name if slot.material else None),
        link=objects[obj.name]['slots'][i]['link']) for i, slot in enumerate(obj.material_slots)]
        for obj in bpy.data.objects if obj.type in MATERIAL_SURFACE_TYPES}
    world = None
    if scene.world:
        world = dict(name=scene.world.name, properties=scalar_properties(scene.world),
                     graph=fingerprints.tree(scene.world.node_tree, ['world']) if scene.world.use_nodes else None)
        for group in groups:
            if 'world' not in group:
                continue
            name = group['world'].get('node', 'Background')
            node = scene.world.node_tree.nodes.get(name) if scene.world.use_nodes else None
            if not node or node.type != 'BACKGROUND':
                raise ValueError('Missing world Background')
            saved = _node(world['graph'], name)
            for socket_name in ('Strength', 'Color') if 'color' in group['world'] else ('Strength',):
                socket = node.inputs[socket_name]
                if socket.is_linked:
                    raise ValueError('Linked world response cannot be edited')
                saved['inputs'][list(node.inputs).index(socket)]['default_value'] = 'allowed world ' + socket_name
            saved['custom'].pop('appearance_on_strength', None)
            saved['custom'].pop('appearance_light_group', None)
    images = {image.name: fingerprints.image(image) for image in scene_images()}
    return dict(surfaces=objects, assignments=assignments, world=world, images=images)


def apply_responses(scene, operations, skipped=None):
    """Preflight independent selectors and isolate one material copy per successful slot."""
    static_scene()
    targets = []
    seen = set()
    cache = {}  # this preflight only reads the scene: one object graph serves every selector

    def reject(index, op, error, **target):
        if skipped is None:
            raise ValueError(str(error))
        skipped.append(dict(index=index, root=op['root'], source_material=op['source_material'],
                            error=str(error), **target))

    for index, op in enumerate(operations):
        color_gain = op.get('color_gain')
        neutral_color = all(x == 1 for x in color_gain) if color_gain is not None else op['brightness_gain'] == 1
        if neutral_color and op['roughness_delta'] == 0 and op['metallic_delta'] == 0:
            continue
        try:
            objects = resolve_material_targets(scene, [op['root']], op['source_material'], cache)
            material = bpy.data.materials[op['source_material']]
            shaders = [node for node in material.node_tree.nodes if node.type == 'BSDF_PRINCIPLED'] if material.use_nodes else []
            if len(shaders) != 1:
                raise ValueError('Joint response requires exactly one top-level Principled shader')
            bsdf = shaders[0]
            metallic = bsdf.inputs['Metallic']
            if op['material_family'] == 'dielectric' and (metallic.is_linked or metallic.default_value != 0):
                raise ValueError('Dielectric source metallic must already be unlinked zero')
            tone = material.node_tree.nodes.get('Tone Gain')
            color = tone.inputs[0] if tone and tone.get(INLINE_TONE_GAIN) else bsdf.inputs['Base Color']
            edited = ([color] if not neutral_color else [])
            edited += [bsdf.inputs[socket] for socket, key in (('Roughness', 'roughness_delta'), ('Metallic', 'metallic_delta'))
                       if op[key]]
            if any(len(socket.links) > 1 for socket in edited):
                raise ValueError('Ambiguous joint shader input')
        except (ValueError, KeyError) as exc:
            reject(index, op, exc)
            continue
        slots = {(obj.name, i): obj for obj in objects.values()
                 for i, slot in enumerate(obj.material_slots) if slot.material == material}
        requested = [tuple(slot) for slot in op['slots']] if 'slots' in op else slots
        for key in requested:
            if key not in slots or key in seen:
                reason = 'Overlapping joint root/slot target' if key in seen else 'Missing joint root/slot target'
                reject(index, op, reason, object=key[0], slot=key[1])
                continue
            seen.add(key)
            targets.append((op, slots[key], key[1], material, bsdf.name))
    result = []
    fingerprints = Fingerprints(sort_links=True)
    for op, obj, index, original, shader_name in targets:
        color_gain = op.get('color_gain')
        before = fingerprints.material(original)
        # An object-linked original may lose its only user; keep it for the reopened lock proof.
        original.use_fake_user = True
        material = original.copy()
        material.name = original.name + ' | joint ' + obj.name + ' ' + str(index)
        tree = material.node_tree
        bsdf = tree.nodes[shader_name]
        original_links = []
        added = []
        tone_gain = tree.nodes.get('Tone Gain')
        color_input = bsdf.inputs['Base Color']
        if tone_gain is not None and tone_gain.get(INLINE_TONE_GAIN):
            color_input = tone_gain.inputs[0]
        for name, parameter in (('Base Color', 'brightness_gain'), ('Roughness', 'roughness_delta'),
                                ('Metallic', 'metallic_delta')):
            amount = op[parameter]
            use_color_gain = name == 'Base Color' and color_gain is not None
            if use_color_gain:
                if all(x == 1 for x in color_gain):
                    continue
            elif amount == (1 if name == 'Base Color' else 0):
                continue
            socket = color_input if name == 'Base Color' else bsdf.inputs[name]
            links = list(socket.links)
            node = tree.nodes.new('ShaderNodeVectorMath' if name == 'Base Color' else 'ShaderNodeMath')
            node.name = 'Joint response ' + name
            node.label = 'Joint ' + name
            node.location = (bsdf.location.x - 180, bsdf.location.y - len(added) * 160)
            if name == 'Base Color':
                node.inputs[0].default_value = tuple(socket.default_value[:3])
                if use_color_gain:
                    node.operation = 'MULTIPLY'
                    node.inputs[1].default_value = tuple(color_gain)
                else:
                    node.operation = 'SCALE'
                    node.inputs['Scale'].default_value = amount
            else:
                node.operation = 'ADD'
                node.use_clamp = True
                node.inputs[0].default_value = socket.default_value
                node.inputs[1].default_value = amount
            for link in links:
                original_links.append(dict(from_node=link.from_node.name, from_socket=link.from_socket.identifier,
                    to_node=link.to_node.name, to_socket=link.to_socket.identifier, muted=link.is_muted))
                source_socket = link.from_socket
                tree.links.remove(link)
                tree.links.new(source_socket, node.inputs[0])
            tree.links.new(node.outputs[0], socket)
            added.append(node.name)
        value = fingerprints.material(material)
        graph = value['graph']
        binding = dict(root=op['root'], source_material=original.name, object=obj.name, slot=index,
            material=material.name, original_slot_link=obj.material_slots[index].link, operation=copy.deepcopy(op),
            response_nodes=[node for node in graph['nodes'] if node['name'] in added],
            response_links=[link for link in graph['links'] if link['from_node'] in added or link['to_node'] in added],
            original_links=original_links)
        # Independent full-graph proof precedes material assignment.
        restored = _unwrap_response(_copy_top_level(value), binding)
        if restored != before:
            raise ValueError('Joint response changed unlisted shader content')
        slot = obj.material_slots[index]
        slot.link = 'OBJECT'
        slot.material = material
        result.append(binding)
    bpy.context.view_layer.update()
    return result


def run(spec, out):
    from aha3d.appearance.appearance_blender import run as shared_run
    return shared_run(spec, out, joint=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    run(args.spec, args.out)

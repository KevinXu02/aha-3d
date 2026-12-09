"""Material defaults for architectural pane slots in fixed-video authoring."""

import re

from aha3d.blender.semantics import surface_slots
from aha3d.engine.author_runner import owner


_ROUGHNESS_AND_SHADOW = {'clear': (.06, .94), 'frosted': (.34, .84)}
_ROLES = {f'glazing/{kind}': kind for kind in _ROUGHNESS_AND_SHADOW}
_ARCHITECTURE = {'window', 'door', 'partition', 'glazing'}
_GLASS = {'glass', 'glazing', 'pane'}
_OPAQUE = {'opaque', 'frame', 'trim', 'blind', 'shutter', 'backing', 'mirror', 'screen',
           'block', 'spandrel', 'wood', 'metal', 'fabric', 'plastic', 'painted'}
_FROSTED = {'frosted', 'etched', 'translucent'}


def _legacy_kind(root, material):
    """Recognize an older, flat placeholder on a tagged architectural root."""
    if root.get('asset_id'):
        return None
    classes = set(re.findall('[a-z]+', root['semantic_class'].lower()))
    names = set(re.findall('[a-z]+', material.name.lower()))
    if not classes & _ARCHITECTURE or not names & _GLASS or names & _OPAQUE:
        return None
    if not material.use_nodes or len(material.node_tree.nodes) != 2:
        return None
    output = next((n for n in material.node_tree.nodes if n.type == 'OUTPUT_MATERIAL'), None)
    if not output or not output.inputs['Surface'].is_linked:
        return None
    shader = output.inputs['Surface'].links[0].from_node
    if shader.type != 'BSDF_PRINCIPLED' or any(socket.is_linked for socket in shader.inputs):
        return None
    if shader.inputs['Alpha'].default_value != 1 or any(
        shader.inputs[name].default_value != 0 for name in ('Metallic', 'Transmission Weight', 'Emission Strength')
    ):
        return None
    return 'frosted' if names & _FROSTED else 'clear'


def _pane_material(original, kind):
    roughness, shadow_transmittance = _ROUGHNESS_AND_SHADOW[kind]
    material = original.copy()
    material.name = f'{original.name} | {kind} glazing'
    material['aha3d_glazing'] = kind
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new('ShaderNodeOutputMaterial')
    glass = tree.nodes.new('ShaderNodeBsdfPrincipled')
    glass.label = f'{kind.title()} glazing'
    glass.inputs['Base Color'].default_value = (.98, .99, 1, 1)
    glass.inputs['Transmission Weight'].default_value = 1
    glass.inputs['IOR'].default_value = 1.45
    glass.inputs['Roughness'].default_value = roughness

    # Straight-through attenuated shadow rays approximate thin panes when
    # refractive caustics are disabled. Other rays keep the dielectric BSDF.
    path = tree.nodes.new('ShaderNodeLightPath')
    shadow = tree.nodes.new('ShaderNodeBsdfTransparent')
    shadow.label = 'Thin-pane shadow transmittance per interface'
    shadow.inputs['Color'].default_value = (shadow_transmittance,) * 3 + (1,)
    mix = tree.nodes.new('ShaderNodeMixShader')
    for node, location in ((path, (-530, 330)), (glass, (-530, 60)), (shadow, (-530, -480)),
                           (mix, (-145, 140)), (output, (80, 140))):
        node.location = location
    tree.links.new(path.outputs['Is Shadow Ray'], mix.inputs[0])
    tree.links.new(glass.outputs['BSDF'], mix.inputs[1])
    tree.links.new(shadow.outputs['BSDF'], mix.inputs[2])
    tree.links.new(mix.outputs[0], output.inputs['Surface'])
    return material


def apply_glazing(scene):
    """Use explicit pane roles first, then recognize older flat pane materials."""
    replacements = {}
    changes = []
    for obj in scene.objects:
        if obj.type != 'MESH' or not obj.get('visual', True) or obj.get('layer') == 'collision':
            continue
        root = owner(obj)
        if not root or not root.get('semantic_class'):
            continue
        roles = surface_slots(obj)
        for index, slot in enumerate(obj.material_slots):
            material = slot.material
            if not material or material.get('aha3d_glazing'):
                continue
            role = roles.get(index)
            kind = _ROLES.get(role) if role is not None else _legacy_kind(root, material)
            if kind is None:
                continue
            key = (material, kind)
            if key not in replacements:
                replacements[key] = _pane_material(material, kind)
            # A shared mesh or material can also belong to a non-pane object.
            slot.link = 'OBJECT'
            slot.material = replacements[key]
            changes.append(dict(root=root['instance_id'], object=obj.name, slot=index, kind=kind,
                                source_material=material.name, material=slot.material.name))
    return changes

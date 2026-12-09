"""Native Principled PBR import for immutable scanned-pbr-v1 bundles."""
import json
import math
from pathlib import Path


def load_material(bundle):
    import bpy
    from aha3d.blender.procedural_materials import UV_NAME
    bundle = Path(bundle).resolve()
    spec = json.loads(bundle.read_text())
    if spec.get('schema_version') != 1 or spec.get('generator') != 'scanned-pbr-v1':
        raise ValueError('Unsupported scanned material')
    maps, mapping = spec['maps'], spec['mapping']
    if not {'baseColor', 'roughness', 'normal'} <= maps.keys() or maps.keys() - {'baseColor', 'roughness', 'normal', 'metallic'}:
        raise ValueError('Unsupported scanned map set')
    tile = mapping['tile_m']; angle = mapping['rotation']
    if len(tile) != 2 or any(not math.isfinite(v) or v <= 0 for v in tile) or not math.isfinite(angle):
        raise ValueError('Invalid physical mapping')
    images = {}
    for key, relative in maps.items():
        path = (bundle.parent / relative).resolve()
        if not path.is_relative_to(bundle.parent) or not path.is_file():
            raise ValueError('Map must be inside the bundle')
        file = spec['provenance']['files'][key]
        if path.stat().st_size != file['size']:
            raise ValueError('Scanned map size mismatch: ' + key)
        image = bpy.data.images.load(str(path), check_existing=False)
        image.colorspace_settings.name = 'sRGB' if key == 'baseColor' else 'Non-Color'
        image.pack(); images[key] = image
    material = bpy.data.materials.new('Poly Haven | ' + spec['provenance']['id'])
    material.use_nodes = True
    material['aha3d_scanned_material'] = json.dumps(spec, sort_keys=True)
    tree = material.node_tree; bsdf = tree.nodes.get('Principled BSDF')
    bsdf.inputs['Metallic'].default_value = 0.
    uv = tree.nodes.new('ShaderNodeUVMap'); uv.uv_map = UV_NAME
    transform = tree.nodes.new('ShaderNodeMapping'); transform.vector_type = 'POINT'
    transform.inputs['Scale'].default_value = (1 / tile[0], 1 / tile[1], 1)
    transform.inputs['Rotation'].default_value[2] = math.radians(angle)
    tree.links.new(uv.outputs['UV'], transform.inputs['Vector'])
    for key, image in images.items():
        node = tree.nodes.new('ShaderNodeTexImage'); node.image = image; node.extension = 'REPEAT'
        tree.links.new(transform.outputs['Vector'], node.inputs['Vector'])
        if key == 'normal':
            normal = tree.nodes.new('ShaderNodeNormalMap'); normal.uv_map = UV_NAME
            tree.links.new(node.outputs['Color'], normal.inputs['Color'])
            tree.links.new(normal.outputs['Normal'], bsdf.inputs['Normal'])
        else:
            socket = dict(baseColor='Base Color', roughness='Roughness', metallic='Metallic')[key]
            tree.links.new(node.outputs['Color'], bsdf.inputs[socket])
    return material

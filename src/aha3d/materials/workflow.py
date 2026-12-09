"""Resolve Poly Haven material IDs to local PBR bundles before applying them."""
import copy
from pathlib import Path

from .polyhaven import Library


def cache_path(config):
    path = Path(config.get('material_retrieval', {}).get('cache') or Path(config['work_dir']) / 'material_cache')
    return path.resolve()


def resolve_operations(config, operations):
    """Resolve explicit selected IDs before the existing recipe validation and Blender path."""
    result = copy.deepcopy(operations)
    for op in result:
        if 'polyhaven' not in op:
            continue
        if any(key in op for key in ('bundle', 'parameters', 'source_texture', 'procedural', 'exterior_view')):
            raise ValueError('Choose polyhaven OR another material operation')
        spec = op.pop('polyhaven')
        if not isinstance(spec, dict) or set(spec) - {'id', 'resolution', 'tile_m', 'rotation'} or 'id' not in spec:
            raise ValueError('polyhaven needs id and optional resolution/tile_m/rotation')
        op['bundle'] = Library(cache_path(config)).fetch(spec['id'], spec.get('resolution', '1k'),
                                                       spec.get('tile_m'), spec.get('rotation', 0.))
    return result

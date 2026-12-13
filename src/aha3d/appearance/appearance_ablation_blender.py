"""Per-object texture ablation renders: one root changed at a time, only its region rendered.

Blender opens the stage input scene. For each requested root it renders the root's region
as it is ("before"), transfers only that root's saved surfaces from the candidate scene,
renders the same region again ("after") and restores the root. Only camera rays inside the
region are traced; light transport still uses the whole scene. The visible top-level root
of every pixel (512 px wide, rows from the top) is saved for masking. Nothing is saved
back to a .blend file.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from aha3d.appearance.appearance_blender import render
from aha3d.appearance.appearance_mix_blender import (Fingerprints, _remap_material, membership, raw_surface,
                                                      static_scene, transfer_surface)
from aha3d.appearance.source_texture import MATERIAL_SURFACE_TYPES
from aha3d.appearance.source_texture_blender import depth_texture
from aha3d.io import digest, read, write
from aha3d.procedural.materials_blender import FrozenInlineFootprints


def set_region(scene, box):
    """Render only the top-left pixel box [x0, y0, x1, y1] (half-pixel inset against rounding)."""
    width, height = scene.render.resolution_x, scene.render.resolution_y
    x0, y0, x1, y1 = box
    render_settings = scene.render
    render_settings.use_border = True
    render_settings.use_crop_to_border = True
    render_settings.border_min_x = (x0 + .5) / width
    render_settings.border_max_x = (x1 + .5) / width
    render_settings.border_min_y = (height - y1 + .5) / height
    render_settings.border_max_y = (height - y0 + .5) / height


def run(spec, out):
    recipe = read(spec)
    if recipe.get('schema_version') != 1:
        raise ValueError('Unsupported ablation schema')
    source = Path(recipe['source_scene']).resolve()
    if Path(bpy.data.filepath).resolve() != source:
        raise ValueError('Wrong source scene')
    candidate = recipe['candidate']
    if digest(candidate['scene']) != candidate['sha256']:
        raise ValueError('Candidate scene hash mismatch')
    static_scene()
    members = membership(bpy.context.scene)
    roots = recipe['roots']
    unknown = set(roots) - {entry['root'] for entry in members.values()}
    if unknown:
        raise ValueError('Unknown roots: ' + str(sorted(unknown)))
    # Candidate surfaces and the materials they use, per object of the requested roots.
    bpy.ops.wm.open_mainfile(filepath=str(Path(candidate['scene']).resolve()))
    static_scene()
    if membership(bpy.context.scene) != members:
        raise ValueError('Candidate root/object membership differs')
    wanted = {name for name, entry in members.items() if entry['root'] in roots and entry['type'] in MATERIAL_SURFACE_TYPES}
    after_surfaces, sources, fingerprints = {}, {}, {}
    cache = Fingerprints()
    for name in sorted(wanted):
        obj = bpy.data.objects[name]
        after_surfaces[name] = raw_surface(obj)
        fingerprints[name] = [cache.material(s.material) for s in obj.material_slots]
        for material in list(obj.data.materials) + [s.material for s in obj.material_slots]:
            if material and material.name not in sources:
                sources[material.name] = cache.material_source(material)
    bpy.ops.wm.open_mainfile(filepath=str(source))
    scene = bpy.context.scene
    baseline_objects = {o.name: o for o in bpy.data.objects}
    baseline_object_set = set(baseline_objects.values())
    baseline_collections = set(bpy.data.collections)
    before_surfaces = {name: raw_surface(bpy.data.objects[name]) for name in sorted(wanted)}
    before_materials = {m.name: m for m in bpy.data.materials}
    base_cache = Fingerprints()
    changed = {name for name in wanted
               if [base_cache.material(s.material) for s in bpy.data.objects[name].material_slots] != fingerprints[name]
               or not _same_surface(before_surfaces[name], after_surfaces[name])}
    materials = {}
    append = []
    baseline_by_content = {}
    for material in bpy.data.materials:
        baseline_by_content.setdefault(base_cache.material_sha256(material), material)
    for name, value in sources.items():
        existing = baseline_by_content.get(value['sha256'])
        if existing is not None:
            materials[name] = existing
        else:
            append.append(name)
    if append:
        with bpy.data.libraries.load(candidate['scene'], link=False) as (available, loaded):
            if set(append) - set(available.materials):
                raise ValueError('Candidate materials disappeared')
            loaded.materials = list(append)
        image_cache = Fingerprints()
        for name, material in zip(append, loaded.materials):
            _remap_material(material, sources[name], baseline_objects, image_cache=image_cache)
            materials[name] = material
        for obj in list(bpy.data.objects):
            if obj not in baseline_object_set:
                bpy.data.objects.remove(obj, do_unlink=True)
        for collection in list(bpy.data.collections):
            if collection not in baseline_collections:
                bpy.data.collections.remove(collection, do_unlink=True)
    out = Path(out).resolve()
    (out / 'before').mkdir(parents=True, exist_ok=False)
    (out / 'after').mkdir()
    # Root map of the stage input: the visible top-level root of each pixel, rows from the top.
    maps = {}
    depth_texture(scene, out, (scene.render.resolution_x, scene.render.resolution_y), maps)
    ids, names = maps['root_ids']
    np.savez_compressed(out / 'root_map.npz', ids=ids, names=np.asarray(names, dtype=object))
    FrozenInlineFootprints(scene)
    scene.render.use_persistent_data = True
    results = {}
    for root in roots:
        objects = sorted(name for name in wanted if members[name]['root'] == root)
        box = recipe['regions'].get(root)
        entry = dict(objects=objects, changed=sorted(set(objects) & changed), region=box)
        if not box or not entry['changed']:
            entry['status'] = 'no region' if not box else 'unchanged by the candidate'
            results[root] = entry
            continue
        set_region(scene, box)
        started = time.time()
        render(scene, out / 'before' / (root + '.png'))
        for name in entry['changed']:
            transfer_surface(bpy.data.objects[name], after_surfaces[name], materials)
        bpy.context.view_layer.update()
        render(scene, out / 'after' / (root + '.png'))
        for name in entry['changed']:
            transfer_surface(bpy.data.objects[name], before_surfaces[name], before_materials)
        bpy.context.view_layer.update()
        entry.update(status='rendered', seconds=round(time.time() - started, 1),
                     before=str(out / 'before' / (root + '.png')), after=str(out / 'after' / (root + '.png')))
        results[root] = entry
    write(out / 'ablation.json', dict(schema_version=1, recipe=recipe, recipe_sha256=digest(spec),
        root_map=str(out / 'root_map.npz'), roots=results,
        policy='one root changed at a time on the stage input; only its region rendered (camera rays), whole-scene light transport'))


def _same_surface(a, b):
    """Raw surface equality (material names, slots, UVs and indices)."""
    def norm(value):
        if isinstance(value, np.ndarray):
            return value.tobytes()
        if isinstance(value, dict):
            return {k: norm(v) for k, v in value.items()}
        if isinstance(value, list):
            return [norm(v) for v in value]
        return value
    return norm(a) == norm(b)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    run(args.spec, args.out)

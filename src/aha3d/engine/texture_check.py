"""Check target material slots against the saved scene inventory before running Blender.

- unknown_object: a named object is not in the scene (backend: "Unknown or empty material roots");
- not_carried: neither the named objects nor their children carry `source_material` (backend preflight: "No named
  material slots matched: [objects] / material"), typically the look the model wants written as the slot name;
- shared_owner: a matched definition also occurs along an unselected path in the scene;
- already_changed: an earlier operation of the same proposal already replaced that material on every target
  (backend apply: "No named material slots matched: {op}" or "No planar source material polygons matched");
- planar_not_mesh: a planar_complete target is not a mesh (backend: "planar_complete requires mesh surfaces");
- planar_uv_limit: more than MAX_PLANAR planar_complete operations resolve to one and the same single object; each adds
  a UV layer there and Blender keeps at most 8 per mesh (backend: the UV-layer limit).
  Operations reaching several objects are not counted: only the objects holding the chosen plane get a layer.

Operations are simulated in order as appearance_blender applies them: parameters, procedural, bundle, camera/box_repeat
source_texture and exterior_view operations replace the material in every matching slot of their targets;
planar_complete moves only the chosen faces to a new slot, so the original slot stays. Checks the backend makes on
geometry, modifiers and photo regions are not replayed.
"""
from collections import defaultdict

from aha3d.appearance.source_texture import (
    MATERIAL_SURFACE_TYPES, SharedMaterialOwnersError, check_material_owners, material_children, material_subtree,
)

MAX_PLANAR = 8   # planar completions per object: Blender's 8 UV layers (a mesh may have none of its own; the inventory
                 # does not record them, so a mesh that has one fails at the 8th inside Blender, where it is skipped)


def planar(op):
    return isinstance(op.get('source_texture'), dict) and op['source_texture'].get('mapping') == 'planar_complete'


def matching_material_roots(objects, operations):
    """Top-level roots with a surface slot matched by a material operation."""
    children = material_children(objects)
    roots = set()
    for op in operations:
        names, material = op.get('objects'), op.get('source_material')
        if not names or not material:
            continue
        for name in material_subtree(children, [names] if isinstance(names, str) else names):
            entry = objects.get(name, {})
            if entry.get('type') in MATERIAL_SURFACE_TYPES and any(
                    slot.get('material') == material for slot in entry.get('materials', [])):
                roots.update(entry.get('owning_roots') or (entry.get('root') or name,))
    return roots


def check(proposal, inventory):
    """Problems of a texture proposal: [{index, kind, objects, material, message, ...}] (empty = passes)."""
    objects = inventory['objects']
    children = material_children(objects)
    ownership = inventory.get('material_ownership')
    if ownership:
        owner_children = material_children(ownership['objects'])
        scene_entries = ownership['entries']
    else:
        owner_children = children
        scene_entries = [name for name, entry in objects.items() if entry.get('root') == name]
    surface = {name for name, entry in objects.items() if entry.get('type') in MATERIAL_SURFACE_TYPES}
    original = {name: [slot.get('material') for slot in entry.get('materials') or []] for name, entry in objects.items()}
    current = {name: list(slots) for name, slots in original.items()}
    changed_by = {}
    planar_count = defaultdict(int)
    carriers = defaultdict(set)
    for name in surface:
        for material in original[name]:
            if material:
                entry = objects[name]
                carriers[material].update(entry.get('owning_roots') or (entry.get('root') or name,))

    problems = []
    for index, op in enumerate(proposal.get('materials') or []):
        if not isinstance(op, dict):
            continue
        names, material = list(op.get('objects') or []), op.get('source_material')
        base = dict(index=index, objects=names, material=material)
        unknown = [n for n in names if n not in objects]
        if unknown:
            problems.append(dict(base, kind='unknown_object', message='materials[%d]: unknown objects %s; name roots or objects of '
                                 'the inventory' % (index, unknown)))
            continue
        reach = material_subtree(children, names)
        targets = sorted(n for n in reach if n in surface and material in original[n])
        if not targets:
            carried = sorted({m for n in reach if n in surface for m in original[n] if m})
            where = sorted(carriers.get(material, ()))
            problems.append(dict(base, kind='not_carried', carried=carried, carried_by=where, message=(
                'materials[%d]: %s carry no material "%s" (source_material must be the slot name these objects have now in the '
                'inventory, not the look you want). Their materials: %s. %s' % (
                    index, names, material, ', '.join(carried) or 'none',
                    ('"%s" is on %s.' % (material, ', '.join(where))) if where else 'No object has a material "%s".' % material))))
            continue
        try:
            check_material_owners(owner_children, scene_entries, names, targets)
        except SharedMaterialOwnersError as exc:
            problems.append(dict(base, kind='shared_owner', message=f'Shared definition in materials[{index}]: {exc}'))
            continue
        except ValueError as exc:
            problems.append(dict(base, kind='cyclic_ownership', message=f'Cyclic ownership in materials[{index}]: {exc}'))
            continue
        if planar(op):
            wrong = [n for n in targets if objects[n].get('type') != 'MESH']
            if wrong:
                problems.append(dict(base, kind='planar_not_mesh', message='materials[%d]: planar_complete needs mesh surfaces; '
                                     '%s are %s' % (index, wrong, sorted({objects[n]['type'] for n in wrong}))))
                continue
            full = [n for n in targets if planar_count[n] >= MAX_PLANAR] if len(targets) == 1 else []
            if full:
                problems.append(dict(base, kind='planar_uv_limit', message='materials[%d]: %s already get %d planar_complete '
                                     'operations in this proposal; each adds a UV layer and Blender keeps at most 8 per mesh. '
                                     'Use box_repeat or parameters for the remaining materials of these objects.'
                                     % (index, full, MAX_PLANAR)))
                continue
        slots = [(n, k) for n in targets for k, m in enumerate(current[n]) if m == material]
        if not slots:
            earlier = sorted({changed_by[(n, k)] for n in targets for k, m in enumerate(original[n])
                              if m == material and (n, k) in changed_by})
            problems.append(dict(base, kind='already_changed', earlier=earlier, message=(
                'materials[%d] changes "%s" on %s, but materials%s already replaced that material on those objects (an '
                'operation changes every object it names, children included). Merge them into one operation (a source_texture '
                'operation can also set roughness, metallic and specular) or name disjoint objects.' % (
                    index, material, names, earlier))))
            continue
        if planar(op):
            if len(targets) == 1:
                planar_count[targets[0]] += 1
        else:
            for n, k in slots:
                current[n][k] = '%s | materials[%d]' % (material, index)
                changed_by[(n, k)] = index
    return problems


def message(problems):
    return 'The texture proposal would fail in Blender: ' + ' '.join(p['message'] for p in problems)


def without(proposal, problems):
    """The proposal without the operations that would fail (last resort after a correction)."""
    bad = {p['index'] for p in problems}
    return dict(proposal, materials=[op for i, op in enumerate(proposal.get('materials') or []) if i not in bad])

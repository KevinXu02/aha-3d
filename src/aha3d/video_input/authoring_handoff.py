"""Host-generated authoring contract and concise source index; no model call."""
import json
from pathlib import Path

import numpy as np
from aha3d import plugins
from aha3d.io import read, write
from aha3d.json_query import command


BUILD_EXAMPLE = """# Interface example, not a reconstruction: choose IDs, geometry and positions from source evidence.
def build(ctx):
    item = root('example_object', 'cabinet')
    material = make_material('example_base', {'color': [0.45, 0.35, 0.25], 'roughness': 0.8})
    part = box('example_body', (0, 0, 0.5), (0.8, 0.4, 1.0), material)
    attach(part, item)
    # The example dimensions/position above are room-local only when this frame is supplied.
    if ctx.world_from_room is not None:
        item.matrix_world = ctx.world_from_room @ item.matrix_world
    # Do not transform an automatically loaded shell root again.
"""


def scripts_for_assignment(revisions, candidate, ids):
    """Follow the selected lineage, including only merged edits that cover these roots."""
    scripts = {}

    def collect(path, roots, revisions, stop=None):
        while path and path != stop:
            folder = Path(path).parent
            revision = revisions.get(path, {})
            request = revision.get('request')
            if request is None:
                operation = folder/'request.json'
                if not operation.is_file():
                    operation = folder/'receipt.json'
                request = read(operation)['request'] if operation.is_file() else {}
            parent = revision.get('parent') or request.get('candidate') or revision.get('copied_from')
            scope = request.get('edit_scope', {})
            affected = set(revision.get('change_report', {}).get('changed_ids', []))
            for key in ('targets', 'add', 'reclassify'):
                affected.update(scope.get(key, []))
            relevant = roots.intersection(affected)
            script = folder/'author.py'
            if (not parent or relevant) and (script.is_file() or request.get('script_path')):
                entry = dict(role='edit' if parent else 'base', candidate=path)
                if script.is_file():
                    entry['author'] = str(script)
                if request.get('script_path'):
                    entry['submitted_script'] = request['script_path']
                if parent:
                    entry['roots'] = sorted(relevant)
                if parent and path in scripts:
                    entry['roots'] = sorted(relevant.union(scripts[path]['roots']))
                scripts[path] = entry
            for worker in revision.get('coverage_dispatch', []):
                assigned = roots.intersection(worker['ids'])
                if worker['status'] == 'closed' and worker['candidate'] != parent and assigned:
                    child_state = read(Path(worker['directory'])/'agent_state.json')
                    collect(worker['candidate'], assigned, child_state['refinement_session']['revisions'], parent)
            path = parent
    collect(candidate, set(ids), revisions)
    return list(scripts.values())


def prepare(config, data, state, out, shell):
    out = Path(out)
    inventory_path = out/'source_inventory/inventory.json'
    objects = state.get('source_inventory', {}).get('objects', {})
    index = [{key: row[key] for key in ('id', 'name', 'semantic_class', 'status', 'source_slots', 'model_root_ids')
              if key in row} for row in objects.values()]
    index_path = out/'preparation/object_index.json'
    write(index_path, dict(objects=index, complete=True, details=str(inventory_path),
        note='All source IDs, including uncertain/excluded observations; not a mandatory geometry checklist. Small items may stay brief and be expanded as needed.'))
    layout = read(shell['path']) if shell else None
    identity = np.eye(4)
    world = np.asarray((layout.get('room_frame') or {}).get('world_from_room', identity)) if layout else None
    parts = np.asarray((layout.get('structural_frame') or {}).get('world_from_parts', identity)) if layout else None
    shell_rows = [{key: part[key] for key in ('id', 'kind', 'xy', 'z', 'normal', 'thickness') if key in part}
                  for part in layout['parts']] if layout else []
    python = config['runtime']['python']
    script = str(out/'authoring/build_scene.py')
    arguments = dict(script_path=script, objects=[dict(id='example_object', semantic_class='cabinet', name='Example cabinet')])
    contract = dict(
        context=dict(config=str(out/'decisions/reconstruction_context.json'),
            frames=str(data.frames_path), cameras=str(data.cameras_path),
            source_raster=list(data.size),
            camera='ctx.K and ctx.c2w describe the calibrated anchor in OpenCV camera convention. Source image pixels are top-left. Host installs all timeline cameras; never reorient them.',
            coordinate_units=data.cameras.get('units', 'Original source-world units; do not rescale'),
            world_from_room=world.tolist() if world is not None else None,
            room_from_world=np.linalg.inv(world).tolist() if world is not None else None,
            world_from_parts=parts.tolist() if parts is not None else None,
            working_up=parts[:3, 2].tolist() if parts is not None else None,
            note='Room convenience axes and structural-part axes are distinct. Source world is not assumed Z-up. Without a shell the ctx room-frame fields are None; author directly in calibrated world coordinates.'),
        shell=dict(layout=shell, automatically_loaded=bool(shell), roots=shell_rows,
            validation_status=read(layout['validation']).get('status') if layout and layout.get('validation') else None,
            quality_policy=layout.get('quality_policy', 'strict') if layout else None,
            common_apertures=config.get('common_apertures'),
            behavior='Host creates these shell roots before build(ctx) and merges their declarations. Do not recreate, move or parent their geometry. Use separate roots for fixtures. Structural repairs use the existing explicit repair operations.',
            helpers=({'shell_material(identity, material)':'Assign a material to one existing shell surface.',
                'shell_opening(wall_id, start, end, bottom, top)':'Use inner-face arc lengths from xy[0] for start/end on straight (2 points) or curved (3+ points) walls. Use part z for bottom/top. Use source-supported bounds inside its span. Common apertures, when configured, remain locked. For closed doors with visible reveals, recess the leaf to the observed depth and seal perimeter gaps with opaque stops.'} if shell else {})),
        helpers=dict(
            context='ctx.scene, K, c2w, size, photo, frames, cameras, world_from_room, room_from_world, working_up',
            globals='bpy, np, math, random, Vector, Matrix, Euler',
            root='root(identity, semantic_class): stable semantic root; an existing shell ID resolves to its loaded root.',
            attach='attach(obj, parent): preserve the child position while parenting. Author children in one coordinate frame, then transform their new root once.',
            box='box(name, location, dimensions, material=None, target=None, edge=.008, **semantics)',
            material='make_material(name, spec): color is RGB; roughness and other supported material fields follow the normal author API.',
            furniture='furniture_frame(root, name="body", center=(0,0,0), yaw=0, independent_reason="", parent=None)',
            grounding='place_on_support(root, support, surfaces=[mesh], feet=[foot]) along world Z or flush_to_wall(root, wall, inward_world_normal). Mesh lists optional. Check status. Read-only probes: part_clearance(subject, target), support_height(support, xy).',
            scratch='Use aha3d.video_input.agent_tools.scratch_build(config, Path(script_path), objects, new_dir) with the loaded context.config for a calibrated build including the prepared shell. No selection or review credit.',
            soft_furnishings='Build supports first, then pillow_craft(ctx, item) for cushions or cloth_drape(ctx, item) for fabrics.',
            others='area_light(name, position, target, energy, size), place_asset(identity, **kwargs), tag_root, tag_surface'),
        build_example=BUILD_EXAMPLE,
        submission=dict(author_file=script,
            decision=dict(operation='create_scene', arguments_json=json.dumps(arguments), observations=[], findings=[]),
            note='Write your source-supported build(ctx) file at author_file (create its parent directory). Replace example declarations with every root your script authors. For large lists, replace objects with objects_path pointing to a JSON list under this task output; inspect count or specific IDs without echoing the full operation, then submit the complete structured operation once. Host snapshots source, installs cameras, runs the producer, saves room.blend/camera.json and returns candidate/receipt paths. Native experiments are not automatically selected. Do not invoke Blender manually just to discover this entrypoint.'),
        queries=dict(
            inventory_index=command(index_path, '/objects', ['id', 'name', 'semantic_class', 'status', 'source_slots', 'model_root_ids'], python=python)+' --all',
            object_details=command(inventory_path, '/objects/ESCAPED_SOURCE_ID', python=python, values=True),
            object_details_note='Replace ESCAPED_SOURCE_ID with the exact object ID, JSON-Pointer escaping ~ as ~0 and / as ~1; shell-quote the resulting path.',
            shell_part=(command(shell['path'], '/parts', python=python, values=True)+' --ids PART_ID') if shell else None,
            source_views=state.get('source_inventory', {}).get('source_views', {})),
        evidence='Shell measurements and source observations are revisable evidence, not proof of source fidelity. Complete data and native image revisits remain available; no view/object quotas or inspection acknowledgements.')
    if config.get('plugin_artifacts'):
        contract['plugin_artifacts'] = config['plugin_artifacts']
        if priors := plugins.artifact_paths(config, 'structural_priors'):
            contract['queries']['structural_priors'] = [command(p, python=python, values=True) for p in priors]
    path = out/'preparation/authoring_contract.json'
    write(path, contract)
    return dict(contract_path=str(path), **contract, source_objects=index, source_object_index=str(index_path))

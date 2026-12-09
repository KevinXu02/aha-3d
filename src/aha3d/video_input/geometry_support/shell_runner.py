"""CPU Blender bridge: install a shell once, bind and protect it on saved edits."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parents[4] / 'src')]

from aha3d.io import file_record, read, write
from aha3d.video_input import fixed_runner, shell_blender

OriginalShell = shell_blender.Shell


def plain(value):
    return json.loads(json.dumps(value))


def mesh_state(shell):
    return {identity: dict(root_name=root.name, mesh_name=shell.meshes[identity].name,
                          root=plain(shell_blender._geometry(root)),
                          mesh=plain(shell_blender._geometry(shell.meshes[identity])))
            for identity, root in shell.roots.items()}


def root_geometry(scene):
    """Exact transient evaluated geometry per semantic root; no content hashes."""
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    records = {}
    for obj in scene.objects:
        owner = obj
        while owner and not owner.get('instance_id'):
            owner = owner.parent
        if owner is None:
            continue
        identity = owner['instance_id']
        geometry = ()
        if obj.type in ('MESH', 'CURVE', 'SURFACE', 'FONT', 'META'):
            evaluated = obj.evaluated_get(graph)
            mesh = evaluated.to_mesh()
            try:
                if mesh:
                    coords = np.empty(3 * len(mesh.vertices), np.float32)
                    indices = np.empty(len(mesh.loops), np.int32)
                    starts = np.empty(len(mesh.polygons), np.int32)
                    totals = np.empty_like(starts)
                    mesh.vertices.foreach_get('co', coords)
                    mesh.loops.foreach_get('vertex_index', indices)
                    mesh.polygons.foreach_get('loop_start', starts)
                    mesh.polygons.foreach_get('loop_total', totals)
                    geometry = (tuple(map(tuple, coords.reshape(-1, 3).tolist())),
                                tuple(tuple(indices[s:s+n].tolist()) for s, n in zip(starts, totals)))
            finally:
                evaluated.to_mesh_clear()
        records.setdefault(identity, []).append((obj.name, obj.type,
            tuple(tuple(row) for row in obj.matrix_world), obj.hide_render, obj.hide_get(), geometry))
    return {identity: sorted(rows, key=lambda row: row[0]) for identity, rows in records.items()}


def run(script, spec, out):
    instances = []
    changes = []
    author_before = {}
    from aha3d.video_input.geometry_support import aperture_stage, aperture_topology
    aperture_payload = aperture_stage.checked(spec['aperture_manifest']) if spec.get('aperture_manifest') else None
    common_openings = aperture_stage.desired_openings(aperture_payload) if aperture_payload else None
    ownership = aperture_payload.get('surface_ownership', []) if aperture_payload else []

    class ProtectedShell(OriginalShell):
        def __init__(self, scene, layout):
            self._saved_topology = None
            if not spec.get('source_scene'):
                super().__init__(scene, layout)
                if aperture_payload:
                    self.openings = defaultdict(list, {k: list(v) for k, v in common_openings.items()})
                    self.finish()
                    self.states = {i: (shell_blender._geometry(r), shell_blender._geometry(self.meshes[i]))
                                   for i, r in self.roots.items()}
            else:
                record = spec.get('shell_state')
                if not record or file_record(record['path']) != record['file']:
                    raise ValueError('Saved shell geometry state is missing or changed')
                state = read(record['path'])
                if aperture_payload:
                    aperture_stage.validate_locked_state(state, aperture_payload)
                if state['shell_layout'] != spec['shell_layout']:
                    raise ValueError('Saved shell state belongs to another layout; migrate its external layout binding explicitly')
                if not aperture_payload:
                    ownership[:] = state.get('surface_ownership', [])
                self._saved_topology = dict(openings=plain(aperture_stage.canonical(state['openings'])),
                                            ownership=plain(ownership))
                self.scene = scene
                self.parts = {p['id']: p for p in layout['parts']}
                if set(state['objects']) != set(self.parts):
                    raise ValueError('Saved shell IDs differ from accepted layout')
                self.roots, self.meshes = {}, {}
                self.openings = defaultdict(list, {k: [tuple(h) for h in holes]
                                                   for k, holes in state['openings'].items()})
                for identity, expected in state['objects'].items():
                    roots = [o for o in scene.objects if o.get('instance_id') == identity]
                    mesh = scene.objects.get(expected['mesh_name'])
                    if len(roots) != 1 or mesh is None or mesh.type != 'MESH':
                        raise ValueError('Missing or duplicated saved shell root/mesh: ' + identity)
                    root = roots[0]
                    if root.name != expected['root_name'] or mesh.parent != root:
                        raise ValueError('Saved shell hierarchy changed: ' + identity)
                    self.roots[identity], self.meshes[identity] = root, mesh
                if mesh_state(self) != state['objects']:
                    raise ValueError('Loaded shell geometry differs from saved protected geometry')
                self.states = {i: (shell_blender._geometry(r), shell_blender._geometry(self.meshes[i]))
                               for i, r in self.roots.items()}
                # Check semantic labels, constraints, hidden changes and unexpected
                # structural roots before allowing the furniture edit to run.
                self.finish()
                self.states = {i: (shell_blender._geometry(r), shell_blender._geometry(self.meshes[i]))
                               for i, r in self.roots.items()}
            instances.append(self)

        def opening(self, wall_id, start, end, bottom, top):
            if common_openings is not None and (float(start), float(end), float(bottom), float(top)) not in common_openings.get(wall_id, []):
                raise ValueError('Furniture editing cannot change common apertures; reopen the structural stage')
            super().opening(wall_id, start, end, bottom, top)
            self.openings[wall_id] = list(dict.fromkeys(self.openings[wall_id]))

        def finish(self):
            if common_openings is not None and aperture_stage.canonical(self.openings) != common_openings:
                raise ValueError('Queued openings differ from the accepted common aperture set')
            topology = dict(openings=plain(aperture_stage.canonical(self.openings)), ownership=plain(ownership))
            if self._saved_topology is None:
                result = super().finish()
            else:
                # Run every protected hierarchy/geometry check, while exposing
                # only newly queued cuts to the mesh builder. Existing ownership
                # geometry may differ from a plain prism even with empty cuts.
                openings = self.openings
                old = self._saved_topology['openings']
                changed = {i: openings.get(i, []) for i in set(old) | set(topology['openings'])
                           if old.get(i, []) != topology['openings'].get(i, [])}
                try:
                    self.openings = defaultdict(list, changed)
                    result = super().finish()
                finally:
                    self.openings = openings
                result['openings'] = dict(openings)
            # Existing saved topology was checked exactly. Rebuilding it would
            # discard reviewed UVs and per-face material assignments on a no-op.
            if self._saved_topology != topology:
                aperture_topology.apply(self, ownership)
                self._saved_topology = topology
            if author_before:
                after = root_geometry(self.scene)
                changed = sorted(i for i in author_before.keys() | after.keys()
                                 if author_before.get(i) != after.get(i))
                changes.extend(changed)
                if 'allowed_modified_ids' in spec:
                    forbidden = set(changed) - set(spec['allowed_modified_ids'])
                    if forbidden:
                        raise ValueError('Edit changed roots outside the allowed target/neighborhood: ' + ', '.join(sorted(forbidden)))
            return result

    # This replacement is local to this one disposable Blender process. Existing
    # fixed_runner supplies calibrated cameras, semantic checking and scene save.
    def execute_with_guard(code, names):
        exec(code, names)
        author = names.get('build')
        if not callable(author):
            return

        def guarded(ctx):
            author_before.clear()
            author_before.update(root_geometry(ctx.scene))
            author(ctx)
        names['build'] = guarded

    shell_blender.Shell = ProtectedShell
    fixed_runner.exec = execute_with_guard
    try:
        result = fixed_runner.build(script, spec, out)
    finally:
        shell_blender.Shell = OriginalShell
        del fixed_runner.exec
    if len(instances) != 1:
        raise ValueError('Expected exactly one protected shell in the saved candidate')
    shell = instances[0]
    write(Path(out) / 'shell_state.json', dict(shell_layout=spec['shell_layout'],
          objects=mesh_state(shell), openings=dict(shell.openings), surface_ownership=ownership,
          policy='Exact saved structural geometry protected; local declared openings preserved'))
    write(Path(out) / 'edit_guard.json', dict(changed_ids=sorted(set(changes)),
          allowed_modified_ids=spec.get('allowed_modified_ids'),
          scope='Evaluated per-root geometry, world transforms and visibility; material edits are not compared'))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('script', 'context', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    run(args.script, read(args.context), args.out)

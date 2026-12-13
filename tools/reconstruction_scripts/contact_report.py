"""Sample root contacts and support at one evaluated Blender frame."""
from pathlib import Path

from aha3d.io import read


def run(spec, out):
    import bpy
    from aha3d.blender import placement_check as placement
    from aha3d.placement.config import normalize

    if bool(spec.get('candidate')) == bool(spec.get('blend')):
        raise ValueError('Supply a candidate or a blend')
    record = read(spec['candidate']) if spec.get('candidate') else {}
    scene_path = Path(record['scene'] if record else spec['blend']).resolve()
    bpy.ops.wm.open_mainfile(filepath=str(scene_path), load_ui=False)
    scene = bpy.context.scene
    if scene.rigidbody_world:
        scene.rigidbody_world.enabled = False
    config = normalize(dict(physics='off', frame=spec.get('frame')))
    discovery_issues = []
    objects, coverage = placement.discover(scene, config, discovery_issues)
    subjects = set(spec['roots'])
    if not subjects:
        raise ValueError('Request at least one root')
    lookup = {obj['id']: obj for obj in objects}
    partners = set(spec.get('partners', lookup))
    contacts = []
    seen = set()
    for a in sorted(subjects & lookup.keys()):
        for b in sorted((partners & lookup.keys()) - {a}):
            pair = tuple(sorted((a, b)))
            if pair not in seen:
                placement.collision_checks([lookup[i] for i in pair], config, contacts)
                seen.add(pair)
    support_method = placement.support_checks(objects, config, [], subjects)
    support = {}
    for root in sorted(subjects & lookup.keys()):
        row = lookup[root]['support']
        if 'partners' not in spec:
            support[root] = row
            continue
        others = sorted(partners.intersection(row.get('other_contacts', [])))
        if row.get('target') is None or row['target'] in partners:
            support[root] = {k: v for k, v in row.items() if k != 'other_contacts'}
        if others:
            # The primary target owns gap_m and sample_contact_fraction.
            support.setdefault(root, dict(status=row['status']))['other_contacts'] = others
    layout = record.get('authoring_frame', {})
    if record.get('shell_layout'):
        from aha3d.video_input.shell_fit import load
        layout = load(record['shell_layout'])
    matrix = layout.get('structural_frame', {}).get('world_from_parts')
    return dict(scene=str(scene_path), frame=coverage['frame'], units='meters',
                physics='off', support_axis_world=[0, 0, -1],
                working_up_world=[row[2] for row in matrix[:3]] if matrix else None,
                contacts=[dict(code=row['code'], endpoints=row['objects'], **row['evidence']) for row in contacts],
                support=support, support_sampling=support_method,
                missing_roots=sorted(subjects - lookup.keys()),
                missing_partners=sorted(partners - lookup.keys()),
                discovery_issues=[row for row in discovery_issues if subjects.intersection(row['objects'])
                                  or partners.intersection(row['objects'])],
                penetration_tolerance_m=config['penetration_m'], max_samples_per_component=config['max_samples'],
                limitations='One evaluated frame. Collision depth is the deepest sampled interior witness. '
                            'Open components have no containment test. A surface crossing can lack a depth '
                            'and witness. People and structure-structure collision pairs are excluded. '
                            'escape_vector_m is a single-witness nearest-surface world hint. '
                            'suggested_delta_z_m is a sampled world-Z hint from downward rays, '
                            'independent of structural working-up. Neither guarantees a collision-free pose. '
                            'The checker does not retain support hit coordinates.')

"""Small shell observations and current-proposal part revisions; no quality policy."""
from collections import Counter
import copy
from pathlib import Path

from aha3d.io import read, write
from aha3d.json_query import command


def bind_proposal(path, proposal, source):
    """Keep the current host proposal; the explicit path identifies its revision."""
    path = Path(path).resolve()
    current = copy.deepcopy(dict(parts=proposal['parts'], limitations=proposal.get('limitations', [])))
    value = dict(proposal=current, source=source, revision_path=str(path))
    if path.exists():
        if read(path) != value:
            raise ValueError('Shell review revision has a different proposal/source; use a new revision directory')
    else:
        write(path, value)
    return dict(path=str(path), base_id=str(path), proposal=current)


def _ids(parts):
    if not isinstance(parts, list) or any(not isinstance(p, dict) or not isinstance(p.get('id'), str) or not p['id'] for p in parts):
        raise ValueError('Parts require stable IDs')
    ids = [p['id'] for p in parts]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate part IDs')
    return ids


def revised_proposal(answer, binding):
    """Apply the current delta protocol; omitted parts retain their exact values."""
    base = binding['proposal']
    current_ids = [part['id'] for part in base['parts']]
    delta = answer.get('part_changes')
    if 'parts' in answer:
        raise ValueError('Shell review uses part_changes; full parts is not a review protocol')
    if not isinstance(delta, dict) or set(delta) != {'base_id', 'upsert', 'remove'}:
        raise ValueError('part_changes requires base_id, upsert and remove')
    if delta['base_id'] != binding['base_id']:
        raise ValueError('Part changes refer to a different shell review base')
    updated_ids = _ids(delta['upsert'])
    fields = {'id', 'kind', 'xy', 'z', 'thickness', 'color', 'plane_mode'}
    if any(set(row) != fields for row in delta['upsert']):
        raise ValueError('Upserts require complete current part rows with exactly the declared fields')
    removed = delta['remove']
    if not isinstance(removed, list) or any(not isinstance(i, str) for i in removed) or len(set(removed)) != len(removed):
        raise ValueError('remove requires distinct part IDs')
    if set(removed) - set(current_ids):
        raise ValueError('Cannot remove unknown shell parts')
    if set(removed) & set(updated_ids):
        raise ValueError('Cannot remove and upsert the same shell part')
    table = {p['id']: copy.deepcopy(p) for p in base['parts']}
    for identity in removed:
        del table[identity]
    for part in delta['upsert']:
        table[part['id']] = copy.deepcopy(part)
    return dict(parts=list(table.values()), limitations=list(dict.fromkeys([
        *base.get('limitations', []), *answer.get('limitations', [])])))


def changes(before, after):
    old = {p['id']: p for p in before['parts']}; new = {p['id']: p for p in after['parts']}
    return dict(added=sorted(new.keys()-old.keys()), removed=sorted(old.keys()-new.keys()),
                updated=sorted(i for i in new.keys() & old.keys() if new[i] != old[i]))


def page(values, count=12):
    return dict(items=values[:count], total=len(values), next_offset=count if len(values)>count else None)


def source_summary(evidence, path, *, python):
    return dict(parts=len(evidence), kinds=dict(Counter(r['kind'] for r in evidence)),
        rejected_patches={r['id']: r['rejected_patches'] for r in evidence if r.get('rejected_patches')},
        confirmed_predictions=sum(any((r.get(k) or {}).get('confirmed') for k in ('plane', 'curve')) for r in evidence),
        ids=page([r['id'] for r in evidence]), complete_evidence=str(Path(path).resolve()),
        query=command(path, '/source_structure', ['id', 'kind', 'bounds', 'plane', 'curve', 'source_slots'], python=python),
        note='Predictions and source observations, not GT or visual acceptance. Query any IDs or all rows.')


def review_summary(layout, checks, conflicts, binding, report_path, changed, *, python):
    walls = checks.get('walls', [])
    clearance = checks.get('capture_camera_clearance', {})
    collisions = clearance.get('collisions', [])
    return dict(part_count=len(layout['parts']), kinds=dict(Counter(p['kind'] for p in layout['parts'])),
        part_ids=page([p['id'] for p in layout['parts']]),
        wall_support_counts=dict(Counter(r['status'] for r in walls)),
        warnings=page(checks.get('warnings', [])), conflict_ids=page(list(dict.fromkeys(conflicts))),
        possible_open_boundary_count=len(checks.get('possible_open_boundaries', [])),
        camera_clearance=dict(status=clearance.get('status', 'see_full_report'), collision_count=len(collisions),
                              affected_parts=page(sorted({r['root_id'] for r in collisions}))),
        changed_ids={k: page(v) for k, v in changed.items()},
        base={k: binding[k] for k in ('path', 'base_id')},
        full_report=str(Path(report_path).resolve()),
        queries=dict(proposal=command(binding['path'], '/proposal/parts', python=python, values=True),
                     support=command(report_path, '/walls', python=python, values=True),
                     collisions=command(report_path, '/capture_camera_clearance/collisions', python=python, values=True)),
        interpretation='Diagnostic summary only. Not inspected, accepted, or passed; full precision is retained in the files.')

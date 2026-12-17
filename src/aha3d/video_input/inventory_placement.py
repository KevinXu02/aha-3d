"""Project one inventory pass onto revision-local audit rows and compact findings."""
from collections import defaultdict
import math

HINT_NOTE = ('escape_m is a single-witness world-space hint and suggested_delta_z_m is a sampled world-Z hint; '
             'move only authorized movable roots, verify source views and contacts, and never auto-apply.')


def _contact_core(items):
    if items is None:
        return None
    return [{k: v for k, v in contact.items() if k != 'escape_m'} for contact in items]


def _short(entry):
    size = entry.get('depth_m') if 'objects' in entry else entry.get('gap_m')
    # Escape IDs so 'a/b'+'c' and 'a'+'b/c' stay distinct pair keys.
    ids = [i.replace('~', '~0').replace('/', '~1') for i in entry.get('objects') or [entry['id']]]
    name = '/'.join(ids)
    return name, None if size is None else f'{100 * size:.1f}cm'


def project_report(object_ids, report, *, reason=None) -> tuple[dict[str, dict], dict[str, list]]:
    """Project inventory witnesses and coverage without mutating the audit ledger."""
    contacts = defaultdict(list)
    categories = defaultdict(list)
    pair_evidence = {}
    for issue in report.get('issues', []):
        objs = issue.get('objects', [])
        if len(objs) != 2:
            continue
        key = (issue['code'], tuple(sorted(objs)))
        evidence = issue['evidence']
        depth = evidence.get('sampled_interior_depth_m')
        if key not in pair_evidence or abs(depth or 0) > abs(pair_evidence[key].get('sampled_interior_depth_m') or 0):
            pair_evidence[key] = evidence
    for (code, (a, b)), evidence in pair_evidence.items():
        depth = None if code == 'surface_overlap' else evidence.get('sampled_interior_depth_m')
        categories[code].append(dict(objects=[a, b], depth_m=depth))
        vec = evidence.get('escape_vector_m')
        source_id, target_id = evidence.get('source_id'), evidence.get('target_id')
        valid_hint = (source_id != target_id and (source_id, target_id) in ((a, b), (b, a))
                      and isinstance(vec, (list, tuple)) and len(vec) == 3
                      and all(type(v) in (int, float) and math.isfinite(v) for v in vec))
        for root, partner in ((a, b), (b, a)):
            entry = dict(partner=partner, code=code, depth_m=depth)
            if valid_hint:
                entry['escape_m'] = [round(float(v) if root == source_id else -float(v), 4) for v in vec]
            contacts[root].append(entry)

    excluded = set(report.get('excluded_people', []))
    open_meshes = {root for issue in report.get('discovery_issues', []) if issue['code'] == 'open_geometry'
                   for root in issue['objects']}
    placements = {}
    for root in object_ids:
        support = report.get('support', {}).get(root)
        availability = ('unavailable' if not support or root in excluded else
                        'partial' if root in open_meshes else 'available')
        measured = dict(availability=availability, contacts=contacts[root], support=support)
        if reason:
            measured['reason'] = reason
        elif root in excluded:
            measured['reason'] = 'person excluded from static collision checks'
        elif not support:
            measured['reason'] = 'no evaluated geometry'
        elif root in open_meshes:
            measured['reason'] = 'open components lack containment coverage'
        if availability != 'available':
            categories['missing_coverage'].append(dict(id=root, reason=measured['reason']))
        if support and support['status'] not in ('contact_observed', 'not_applicable'):
            categories['support_' + support['status']].append(dict(id=root, target=support.get('target'),
                                                                   gap_m=support.get('gap_m')))
        placements[root] = measured
    return placements, dict(categories)


def attach(state, candidate, record, report_path, report, changed, reason=None, parent=None):
    from aha3d.video_input.geometry_support import audit

    ledger = audit.ensure(state, candidate, record, [])
    placements, categories = project_report([obj['id'] for obj in record['objects']], report, reason=reason)
    refreshed = set(report.get('refreshed_support', []))
    changed = set(changed)
    for root, measured in placements.items():
        row = ledger['objects'].setdefault(root, dict(status='pending'))
        old = row.get('placement', {})
        contacts = measured['contacts']
        partners = {c['partner'] for c in old.get('contacts', []) + contacts}
        affected = root in changed or root in refreshed or bool(partners & changed)
        if affected or any(old.get(k) != v for k, v in measured.items()):
            if row.get('inherited_from') and (affected or _contact_core(old.get('contacts')) != _contact_core(contacts)):
                row = ledger['objects'][root] = dict(status='pending')
            row['placement'] = dict(measured, candidate=candidate, report=report_path)

    counts = {code: len(entries) for code, entries in categories.items()}
    for code in ('penetration', 'support_gap', 'missing_coverage'):
        counts.setdefault(code, 0)
    ranked = {code: sorted(entries, key=lambda e: abs(e.get('depth_m') or e.get('gap_m') or 0), reverse=True)
              for code, entries in categories.items()}
    ledger['placement'] = dict(status='available' if report else 'unavailable', counts=counts, object_count=len(record['objects']),
                               top_issues={code: entries[:15] for code, entries in ranked.items()},
                               # Keyed rows let workflow deltas send only changed entries.
                               remaining={code: dict(map(_short, entries[15:])) for code, entries in ranked.items()
                                          if report and len(entries) > 15},
                               report=report_path)
    before = state['object_audit'].get(parent, {}).get('placement', {}) if parent else {}
    if report and before.get('status') == 'available':
        before = before['counts']
        ledger['placement']['since_parent'] = {code: [before.get(code, 0), counts.get(code, 0)]
                                               for code in sorted(set(before) | set(counts))}
    if reason:
        ledger['placement']['reason'] = reason

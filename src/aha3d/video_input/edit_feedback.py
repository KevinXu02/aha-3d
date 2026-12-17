"""Compare verified revision-local placement witnesses without running diagnostics."""
import math

from aha3d.io import read
from . import inventory_placement

DELTA_EPS_M = 1e-4
OK_SUPPORT = frozenset(('contact_observed', 'not_applicable'))
COMPACT_BUCKETS = ('new_violations', 'worsened_violations', 'unknown_comparisons',
                   'resolved_violations', 'improved_violations', 'support_changes')


def _short_error(error):
    lines = str(error).splitlines()
    return lines[0][:180] if lines else type(error).__name__


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _finite_nonneg(value):
    return _finite(value) and value >= 0


def _validated_placement(objects_map, root, *, valid_candidates, must_be_candidate=None):
    placement = (objects_map.get(root) or {}).get('placement')
    if not isinstance(placement, dict) or not placement:
        return None, 'missing_placement'
    candidate = placement.get('candidate')
    if must_be_candidate is not None:
        valid = candidate == must_be_candidate
    else:
        if callable(valid_candidates):
            valid_candidates = valid_candidates(root)
        valid = valid_candidates is None or candidate in valid_candidates
    if not valid:
        return None, 'stale_or_unverified_provenance'
    return placement, None


def _placements(objects, ids, valid_candidates, candidate=None, fresh=()):
    placements, reasons = {}, {}
    for root in sorted(ids):
        placement, reason = _validated_placement(objects, root, valid_candidates=valid_candidates,
                                                  must_be_candidate=candidate if root in fresh else None)
        if placement is None:
            reasons[root] = reason
        else:
            placements[root] = placement
    return placements, reasons


def _contacts(placement):
    contacts = placement.get('contacts')
    return contacts if isinstance(contacts, list) else []


def compute_scope(core, before, after):
    """Expand one hop from the same seeds on both sides, including incoming support."""
    scope = set(core)
    for placements in (before, after):
        for root, placement in placements.items():
            support = placement.get('support')
            target = support.get('target') if isinstance(support, dict) else None
            if root in core and target:
                scope.add(target)
            if target in core:
                scope.add(root)
            for contact in _contacts(placement):
                partner = contact['partner']
                if root in core or partner in core:
                    scope.update((root, partner))
    return scope


def _contact_pairs(placements, scope):
    pairs = {}
    for root, placement in placements.items():
        for contact in _contacts(placement):
            partner = contact['partner']
            if root not in scope and partner not in scope:
                continue
            a, b = sorted((root, partner))
            key = ('contact', contact['code'], a, b)
            depth = None if contact['code'] == 'surface_overlap' else contact.get('depth_m')
            pair = pairs.setdefault(key, dict(depth_m=depth, escape_by_object={}))
            # A valid mirror must not hide an invalid depth on the other endpoint.
            if not _finite_nonneg(depth):
                pair['depth_m'] = None
            vec = contact.get('escape_m')
            if isinstance(vec, (list, tuple)) and len(vec) == 3 and all(map(_finite, vec)):
                pair['escape_by_object'][root] = list(vec)
    return pairs


def _availability(placement):
    value = placement.get('availability')
    return value if value in ('available', 'partial') else 'unavailable'


def _contact_coverage(placements, endpoints, code, pair):
    # A verified crossing on either endpoint proves presence. Absence needs both surfaces checked.
    if code == 'surface_overlap' and pair:
        return 'available'
    coverage = 'available'
    for root in endpoints:
        placement = placements.get(root, {})
        availability = _availability(placement)
        if availability == 'unavailable' or not isinstance(placement.get('contacts'), list):
            return 'unavailable'
        # Open components lack containment tests, but their triangles are still checked.
        if availability == 'partial' and code != 'surface_overlap':
            coverage = 'partial'
    return coverage


def _classify(buckets, row, before_bad, after_bad, before_cov, after_cov, *, added=False):
    """A missing violation is evidence only with complete coverage on that side."""
    if added:
        row.update(object_added=True, before_m=None)
    elif not before_bad and before_cov == 'partial':
        buckets['unknown_comparisons'].append(dict(row, reason='partial_coverage_before'))
        return
    elif not after_bad and after_cov == 'partial':
        buckets['unknown_comparisons'].append(dict(row, reason='partial_coverage_after'))
        return

    if not before_bad:
        bucket = 'new_violations'
    elif not after_bad:
        bucket = 'resolved_violations'
    elif row['after_m'] is None:
        bucket = 'unchanged_violations'
    else:
        delta = round(row['after_m'] - row['before_m'], 4)
        row['delta_m'] = delta
        bucket = ('worsened_violations' if delta > DELTA_EPS_M else
                  'improved_violations' if delta < -DELTA_EPS_M else 'unchanged_violations')
    buckets[bucket].append(row)


def _compare_contacts(buckets, before, after, scope, added, removed):
    old, new = _contact_pairs(before, scope), _contact_pairs(after, scope)
    for key in sorted(old.keys() | new.keys()):
        kind, code, a, b = key
        endpoints = [a, b]
        if removed.intersection(endpoints):
            continue
        is_added = bool(added.intersection(endpoints))
        if is_added and key not in new:
            continue
        prior = None if is_added else old.get(key)
        current = new.get(key)
        row = dict(kind=kind, code=code, objects=endpoints)
        if code != 'surface_overlap' and any(pair and pair['depth_m'] is None for pair in (prior, current)):
            buckets['unknown_comparisons'].append(dict(row, reason='invalid_depth_measurement'))
            continue
        before_cov = _contact_coverage(before, endpoints, code, prior)
        after_cov = _contact_coverage(after, endpoints, code, current)
        if after_cov == 'unavailable' or (not is_added and before_cov == 'unavailable'):
            buckets['unknown_comparisons'].append(dict(row, reason='unavailable_coverage'))
            continue
        row.update(before_m=prior and prior['depth_m'], after_m=current and current['depth_m'])
        if current and current['escape_by_object']:
            row['escape_by_object'] = current['escape_by_object']
        _classify(buckets, row, bool(prior), bool(current), before_cov, after_cov, added=is_added)


def _support(placement):
    support = placement.get('support')
    if _availability(placement) != 'unavailable' and isinstance(support, dict):
        status = support.get('status')
        if isinstance(status, str) and status:
            return support
    return None


def _compare_support(buckets, root, before, after, *, added, reason):
    prior = None if added else _support(before)
    current = _support(after)
    row = dict(kind='support', id=root)
    if current is None or (not added and prior is None):
        buckets['unknown_comparisons'].append(dict(row, reason=reason or 'unavailable_support'))
        return
    before_status = prior and prior['status']
    after_status = current['status']
    before_bad = not added and before_status not in OK_SUPPORT
    after_bad = after_status not in OK_SUPPORT
    row.update(before_status=before_status, after_status=after_status,
               before_target=prior and prior.get('target'), after_target=current.get('target'))
    if not added and (before_status != after_status or row['before_target'] != row['after_target']):
        buckets['support_changes'].append(row.copy())
        if before_bad and after_bad:
            buckets['unknown_comparisons'].append(dict(row, reason='support_status_or_target_changed'))
            return
    if not before_bad and not after_bad:
        return
    before_gap = prior.get('gap_m') if before_status == 'gap' else None
    after_gap = current.get('gap_m') if after_status == 'gap' else None
    if ((before_status == 'gap' and not _finite_nonneg(before_gap))
            or (after_status == 'gap' and not _finite_nonneg(after_gap))):
        buckets['unknown_comparisons'].append(dict(row, reason='invalid_gap_measurement'))
        return
    row.update(before_m=before_gap, after_m=after_gap)
    if after_status == 'gap' and _finite(current.get('suggested_delta_z_m')):
        row['suggested_delta_z_m'] = current['suggested_delta_z_m']
    _classify(buckets, row, before_bad, after_bad, _availability(before), _availability(after), added=added)


def placement_delta(before_objects, after_objects, *, before_ids, after_ids, changed_ids,
                    affected_ids=(), added_ids=None, removed_ids=None, before_candidate=None,
                    after_candidate=None, before_valid_candidates=None, after_valid_candidates=None,
                    fresh_after_ids=(), before_report=None, after_report=None, before_path=None, after_path=None):
    """Compare audit rows using object membership from the two verified records."""
    membership = before_ids is not None and after_ids is not None
    before_id_set = set(before_ids) if membership else set()
    after_id_set = set(after_ids) if membership else set()
    added_set = after_id_set - before_id_set
    removed_set = before_id_set - after_id_set
    surviving_set = before_id_set & after_id_set
    changed, affected = set(changed_ids), set(affected_ids)
    core = changed | affected | added_set | removed_set
    # Requested additions and removals can expand scope, never establish membership.
    core.update(added_ids or (), removed_ids or ())
    before, before_errors = _placements(before_objects, before_id_set, before_valid_candidates)
    after, after_errors = _placements(after_objects, after_id_set, after_valid_candidates,
                                       after_candidate, set(fresh_after_ids) | added_set)
    scope = compute_scope(core, before, after) & (before_id_set | after_id_set)
    buckets = {key: [] for key in (*COMPACT_BUCKETS, 'unchanged_violations')}
    if not membership:
        buckets['unknown_comparisons'].append(dict(kind='membership', reason='membership_unavailable'))
    _compare_contacts(buckets, before, after, scope, added_set, removed_set)
    unavailable, partial = set(), set()
    measured = set()
    for root in sorted(scope):
        prior, current = before.get(root, {}), after.get(root, {})
        for ids, placement in ((before_id_set, prior), (after_id_set, current)):
            if root not in ids:
                continue
            availability = _availability(placement)
            if availability == 'unavailable':
                unavailable.add(root)
            else:
                measured.add(root)
                if availability == 'partial':
                    partial.add(root)
        if root not in surviving_set and root not in added_set:
            continue
        if ((root in surviving_set and prior and not isinstance(prior.get('contacts'), list))
                or (current and not isinstance(current.get('contacts'), list))):
            buckets['unknown_comparisons'].append(dict(kind='contact', id=root, reason='unavailable_coverage'))
        reason = after_errors.get(root) or before_errors.get(root)
        _compare_support(buckets, root, prior, current, added=root in added_set, reason=reason)
    status = ('unavailable' if not measured else
              'partial' if unavailable or partial or buckets['unknown_comparisons'] else 'complete')
    measurement = dict(status=status, unavailable_ids=sorted(unavailable), partial_ids=sorted(partial),
                       before_report=before_path or (before_report or {}).get('report'),
                       after_report=after_path or (after_report or {}).get('report'))
    return dict(schema_version=1, operation='edit_scene', before_candidate=before_candidate,
                after_candidate=after_candidate, changed_ids=sorted(changed), affected_ids=sorted(affected),
                added_ids=sorted(added_set), removed_ids=sorted(removed_set), scope_ids=sorted(scope),
                hint_scope='single_witness', automatic_application=False, hint_note=inventory_placement.HINT_NOTE,
                measurement=measurement, summary={key: len(rows) for key, rows in buckets.items()}, **buckets)


def placement_delta_from_reports(before_report, after_report, *, before_ids, after_ids, changed_ids,
                                 before_candidate, after_candidate, before_path=None, after_path=None):
    """Use the same projection and comparisons for two fresh inventory reports."""
    def project(ids, report, candidate, path):
        placements, _ = inventory_placement.project_report(ids, report)
        return {root: dict(placement=dict(value, candidate=candidate, report=path))
                for root, value in placements.items()}

    before_ids, after_ids = list(before_ids), list(after_ids)
    before = project(before_ids, before_report, before_candidate, before_path)
    after = project(after_ids, after_report, after_candidate, after_path)
    return placement_delta(before, after, before_ids=before_ids, after_ids=after_ids, changed_ids=changed_ids,
                           before_candidate=before_candidate, after_candidate=after_candidate,
                           before_valid_candidates={before_candidate}, after_valid_candidates={after_candidate},
                           fresh_after_ids=after_ids, before_report=before_report, after_report=after_report,
                           before_path=before_path, after_path=after_path)


def _valid_candidates_for_root(revisions, tip, root):
    """Allow inheritance up to and including the last revision that touched this root."""
    result = set()
    cur = tip
    while cur and cur not in result:
        result.add(cur)
        revision = revisions.get(cur, {})
        change = revision.get('change_report') or {}
        if (root in (revision.get('affected_ids') or ())
                or root in (change.get('changed_ids') or ())
                or root in (change.get('affected_neighbors') or ())
                or root in (change.get('added_ids') or ())):
            break
        cur = revision.get('parent')
    return result


def build_feedback(state, parent, candidate, request, change_report, diagnostic_receipt, *, affected_ids=None):
    """Read verified lifecycle membership separately from potentially incomplete audits."""
    scope = request.get('edit_scope', {})
    changed = set(change_report.get('changed_ids', []))
    affected = set(affected_ids or ()).union(change_report.get('affected_neighbors', []),
                                            scope.get('targets', []), scope.get('neighbors', []),
                                            scope.get('reclassify', []))
    revisions = state.get('refinement_session', {}).get('revisions', {})
    audits = state.get('object_audit', {})
    before, after = audits.get(parent, {}), audits.get(candidate, {})
    try:
        before_ids = {obj['id'] for obj in read(parent)['objects']}
        after_ids = {obj['id'] for obj in read(candidate)['objects']}
    except (OSError, ValueError, TypeError, KeyError):
        before_ids = after_ids = None
    report = placement_delta(before.get('objects', {}), after.get('objects', {}),
                             before_ids=before_ids, after_ids=after_ids, changed_ids=changed, affected_ids=affected,
                             added_ids=scope.get('add'), removed_ids=scope.get('remove'),
                             before_candidate=parent, after_candidate=candidate,
                             before_valid_candidates=lambda root: _valid_candidates_for_root(revisions, parent, root),
                             after_valid_candidates=lambda root: _valid_candidates_for_root(revisions, candidate, root),
                             fresh_after_ids=changed | affected,
                             before_report=before.get('placement'), after_report=after.get('placement'))
    result = diagnostic_receipt.get('result', {})
    report['preview'] = dict(status=result.get('status'), evidence_receipt=result.get('evidence_receipt'),
                             image_count=len(result.get('images', [])))
    return report


def compact_feedback(report, *, report_path=None, max_total_items=12, max_ids=12):
    """Bound the entire observation while retaining exact counts and a full report pointer."""
    out = dict(status=report['measurement']['status'], summary=report['summary'],
               hint_scope=report['hint_scope'], automatic_application=report['automatic_application'],
               hint_note=report['hint_note'], report=report_path, truncated=False)
    for name in ('changed', 'added', 'removed'):
        key = name + '_ids'
        ids = report[key]
        out[key] = ids[:max_ids]
        out[name + '_count'] = len(ids)
        if len(ids) > max_ids:
            out['truncated'] = True
    remaining = max_total_items
    for key in COMPACT_BUCKETS:
        rows = report[key]
        if len(rows) > remaining:
            out['truncated'] = True
        if rows and remaining:
            out[key] = rows[:remaining]
            remaining -= len(out[key])
    return out

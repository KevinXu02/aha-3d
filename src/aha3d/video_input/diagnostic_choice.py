"""Cheap affected-search suggestions and explicit author diagnostic choices.

A search suggestion and a diagnostic selection are not review evidence. Nothing
here opens Blender, changes findings, or adds search members to round obligations.
"""
from pathlib import Path
from aha3d.io import read, write, file_record, signature
from . import refinement_session as session

CHECKS = ('shape', 'placement', 'neighbors', 'source_alignment')


DEFAULT = ('xray', 'signed_depth')
MODALITIES = (*DEFAULT, 'rgb')


def selection(value, *, slot_count=None):
    """Normalize the shared defaults and exact per-root overrides of a diagnostic request."""
    options = value.get('per_object', {})
    if not isinstance(options, dict) or any(not isinstance(i, str) or not i for i in options):
        raise ValueError('per_object must map root IDs to diagnostic options')
    ids = value.get('object_ids', list(options))
    if 'object_ids' in value and (not isinstance(ids, list) or any(not isinstance(i, str) or not i for i in ids)
                                  or len(set(ids)) != len(ids)):
        raise ValueError('Diagnostic object_ids must be distinct nonempty strings')
    if options and (value.get('scope') == 'full' or value.get('group_ids') or set(options) - set(ids)):
        raise ValueError('Per-object options require matching selected root IDs')
    for settings in [value, *options.values()]:
        if not isinstance(settings, dict):
            raise ValueError('Specify a dictionary of diagnostic options for each root')
        if 'modalities' in settings:
            modes = settings['modalities']
            if not isinstance(modes, list) or not modes or any(m not in MODALITIES for m in modes) or len(set(modes)) != len(modes):
                raise ValueError('modalities must select distinct xray, signed_depth or rgb entries')
        if 'slots' in settings:
            slots = settings['slots']
            if not isinstance(slots, list) or not slots or any(type(slot) is not int or slot < 0 or (slot_count is not None and slot >= slot_count) for slot in slots) or len(set(slots)) != len(slots):
                raise ValueError('slots must select distinct nonnegative calibrated source slots')
        if type(settings.get('pose', False)) is not bool:
            raise ValueError('Diagnostic pose must be boolean')
    for settings in options.values():
        if set(settings) - {'slots','modalities','pose'}:
            raise ValueError('Per-root options are slots, modalities and pose')
    return dict(value, object_ids=ids) if options else value


def pose_selection(value):
    """Optional pose targets and their source-camera restrictions."""
    options = value.get('per_object', {})
    targets = [i for i in (value.get('object_ids') or []) if options.get(i, {}).get('pose', value.get('pose', False))]
    return targets, {i: slots for i in targets if (slots := options.get(i, {}).get('slots', value.get('slots'))) is not None}


def validate(value, *, slot_count=None):
    if value is None:
        return None
    if not isinstance(value, dict) or value.get('decision') not in ('trigger', 'skip'):
        raise ValueError('diagnostic_decision needs decision trigger|skip')
    if not isinstance(value.get('reason'), str) or not value['reason'].strip():
        raise ValueError('Diagnostic choice needs a short reason')
    value = selection(value, slot_count=slot_count)
    ids = value.get('object_ids', [])
    checks = value.get('checks', [])
    if not isinstance(ids, list) or any(not isinstance(i, str) or not i for i in ids) or len(ids) != len(set(ids)):
        raise ValueError('Diagnostic object_ids must be distinct nonempty strings')
    if not isinstance(checks, list) or any(i not in CHECKS for i in checks) or len(checks) != len(set(checks)):
        raise ValueError('Diagnostic checks are shape, placement, neighbors, source_alignment')
    if value['decision'] == 'trigger' and not ids:
        raise ValueError('Triggered local diagnostics need explicit object_ids')
    if type(value.get('pose', False)) is not bool:
        raise ValueError('Diagnostic pose must be boolean')
    if value['decision'] == 'skip' and (value.get('pose') or value.get('per_object') or value.get('modalities')):
        raise ValueError('Skipped diagnostics cannot select producers')
    return dict(value, object_ids=ids, checks=checks)


def scope_review(state, ids, checks, candidate):
    """Only explicit inspection selections add review/reuse/defer obligations."""
    s = session.initialize(state)
    if s['active_episode'] is None:
        pending = state.setdefault('unassigned_diagnostic_reviews', {}).setdefault(candidate, {})
        for identity in ids: pending[identity] = sorted(set(pending.get(identity, [])) | set(checks))
        return
    episode = s['episodes'][s['active_episode']]
    episode['review_targets'] = sorted(set(episode.get('review_targets', [])) | set(ids))
    for identity in ids:
        episode.setdefault('review_checks', {})[identity] = sorted(set(episode.get('review_checks', {}).get(identity, [])) | set(checks))


def attach_review_scope(state, candidate):
    pending = state.setdefault('unassigned_diagnostic_reviews', {}).pop(candidate, {})
    for identity, checks in pending.items(): scope_review(state, [identity], checks, candidate)


def record(state, candidate, phase, value, out):
    """Persist the selection separately from verdict events and source findings."""
    choice = validate(value)
    item = dict(candidate=candidate, phase=phase, decision='not_requested', object_ids=[], checks=[]) if choice is None else dict(choice, candidate=candidate, phase=phase)
    journal = state.setdefault('diagnostic_choices', [])
    if choice is not None:
        previous = next((r for r in reversed(journal) if r['candidate'] == candidate), None)
        if previous and previous['decision'] == 'not_requested':
            item['responds_to_event'] = previous.get('event')
            item['search_phase'] = previous['phase']
    item.update(event=len(journal) + 1, review_performed=False)
    path = Path(out)/'diagnostic_decision.json'
    write(path, item)
    journal.append(dict(item, path=str(path)))
    return item


def impact(state, data, candidate, parent, request, out):
    """Read existing verified diffs/support only; retain full members on demand."""
    s = session.initialize(state)
    scope = request.get('edit_scope', {})
    declared = sorted(set(i for k in ('targets', 'add', 'remove', 'reclassify') for i in scope.get(k, [])))
    explicit = sorted(set(scope.get('neighbors', [])))
    reports, artifacts, lineage = [], {}, []
    current = candidate
    status = 'available'
    while parent and current != parent:
        revision = s['revisions'].get(current, {})
        if current in lineage or not revision.get('parent'):
            status = 'partial_ancestry'; break
        saved = revision.get('change_report') or {}
        report = read(saved['report']) if saved.get('report') else saved
        if not report:
            status = 'change_report_unavailable'; break
        reports.append(report); lineage.append(current)
        if saved.get('report'):
            artifacts[saved['report']] = file_record(saved['report'])
        current = revision['parent']
    actual = sorted({i for r in reports for i in r.get('changed_ids', [])})
    added = sorted({i for r in reports for i in r.get('added_ids', [])})
    removed = sorted({i for r in reports for i in r.get('removed_ids', [])})
    world, projected, by_root = set(), set(), {}
    for report in reports:
        for identity, reasons in report.get('neighbor_reasons', {}).items():
            for relation, key, dest in (('world_near', 'world_near_ids', world), ('projection_overlap', 'projected_overlap_ids', projected)):
                if reasons.get(key): dest.add(identity)
                for changed in reasons.get(key, []):
                    by_root.setdefault(changed, {}).setdefault(relation, set()).add(identity)
    supports = []
    for path in dict.fromkeys([candidate, parent]):
        if not path: continue
        record_id = read(path)['candidate_id']
        report = state.get('inventory_support', {}).get(record_id, {}).get('report')
        if report and Path(report).is_file():
            supports.append(read(report)); artifacts[report] = file_record(report)
    seeds = set(actual or declared + explicit)
    connected = set()
    for report in supports:
        for identity, row in report.items():
            neighbors = set(row.get('other_contacts', ()))
            if row.get('target'):
                neighbors.add(row['target'])
            if identity in seeds:
                connected.update(neighbors)
            if seeds.intersection(neighbors):
                connected.add(identity)
    search = list(dict.fromkeys(declared + explicit + sorted(set(actual) | world | connected)))
    categories = dict(actual_changed=actual, added=added, removed=removed, declared=declared,
        explicit_neighbors=explicit, world_near=sorted(world), projection_only=sorted(projected-world),
        one_hop_support=sorted(connected))
    causes = [dict(id=i, world_near_count=len(rows.get('world_near',[])),
        exclusive_world_near_count=sum(1 for n in rows.get('world_near',[]) if sum(n in r.get('world_near',[]) for r in by_root.values())==1),
        projection_overlap_count=len(rows.get('projection_overlap',[]))) for i,rows in by_root.items()]
    causes.sort(key=lambda r:(-r['world_near_count'],r['id']))
    document = dict(candidate=candidate, comparison_parent=parent, status=status, lineage=lineage,
        change_kind=dict(geometry='unknown', appearance='unknown', reason='Existing root diff does not separate geometry from appearance; added/removed roots are reported explicitly.'),
        categories=categories, search_union=search, expansion_causes=causes,
        by_changed_root={i:{k:sorted(v) for k,v in rows.items()} for i,rows in by_root.items()},
        unpaired_declared_targets=sorted(set(declared)-set(s['evidence'].get(parent or candidate,{}).get('targets',[]))),
        source_artifacts=artifacts, interpretation='Conservative search suggestions only; no diagnostics or reviews executed.')
    path = Path(out)/'impact_scope.json'; write(path, document)
    focus = list(dict.fromkeys(actual + declared + explicit + search))[:8]
    rows = [dict(id=i, relations=[k for k,v in categories.items() if i in v]) for i in focus]
    prior = s['evidence'].get(parent or candidate, {})
    brief = dict(candidate=candidate, comparison_parent=parent, status=status,
        counts={k:len(v) for k,v in categories.items()}, actual_changed=actual, search_union_count=len(search),
        change_kind=document['change_kind'], focus=rows, expansion_causes=causes[:8], details=str(path),
        unpaired_declared_target_count=len(document['unpaired_declared_targets']),
        query='python -m aha3d.json_query '+str(path)+' --path /categories --values; query /by_changed_root/<root>/world_near for causes',
        existing_evidence=dict(candidate=parent or candidate, status=prior.get('status', 'not_computed'), receipt=prior.get('receipt')),
        instruction='Choose diagnostic_decision trigger with explicit object_ids/checks, or skip with a reason in your next normal action. Search members are not an inspection quota or round obligations.')
    return brief, {str(path):file_record(path), **artifacts}


def reuse_key(candidate, choice):
    fields = ('object_ids','checks','slots','context_scale','view_mode','pose','modalities','per_object')
    return signature([candidate, {k:choice[k] for k in fields if k in choice}])

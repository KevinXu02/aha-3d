"""Native conversation handoff at a completed coverage group boundary."""
from pathlib import Path

from . import coverage_queue, inventory_placement, repair_priorities, source_inventory
from aha3d.engine.evidence import pages
from aha3d.io import file_key
from aha3d.oss_config import GEOMETRY_ROTATE_DEFAULTS, geometry_feedback

# The last native response's input includes its context, unlike cumulative billing.
ROTATE_AT_INPUT_TOKENS = GEOMETRY_ROTATE_DEFAULTS['context_rotate_tokens']

WORKER_FINISH = (
    'After completing all required visual and diagnostic review, disposition every assigned ID. '
    'If the current verified candidate is ready for final selection and no further inspection is needed, '
    'close and finish in one call with update_coverage(..., close=true, finish=true, reason=...). '
    'Otherwise call update_coverage(close=true) separately and continue reviewing, use end_refinement/finish '
    'later, or use stop_partial for unresolved work.')


def large_history(thread, limit=ROTATE_AT_INPUT_TOKENS):
    native = getattr(thread, 'state', None)
    calls = native.get('calls', []) if isinstance(native, dict) else []
    if not calls or not calls[-1].get('attempts'):
        return False
    attempt = calls[-1]['attempts'][-1]
    if 'context_tokens' in attempt:
        return attempt['context_tokens'] >= limit
    usage = attempt.get('observed_transport_usage') or attempt.get('usage') or {}
    return (usage.get('input_tokens') or 0) >= limit


def switch(state, directory, reviewer=None):
    """Keep evidence credit and incremental prompt checkpoints with their recipient."""
    previous = state.get('coverage_conversation', 'decisions')
    if directory == previous:
        return
    if previous != 'decisions' and reviewer is not None:
        state.setdefault('coverage_usage', {})[previous] = reviewer.usage()
    saved = state.setdefault('conversation_delivery', {})
    keys = ('display_queue', 'delivered_receipts', 'workflow_context_delivered', 'source_inventory_delivered',
            'operation_rules_version', 'workflow_prompt_policy')
    saved[previous] = {k: state.pop(k) for k in keys if k in state}
    state.update(saved.pop(directory, {}))
    state.setdefault('delivered_receipts', {})
    state.pop('merge_review', None)
    state['coverage_conversation'] = directory


def _pending_pages(state):
    """The next reviewer needs whole receipts, including pages already shown."""
    pending = state.pop('display_queue', [])
    for page in pending:
        shown = state.get('delivered_receipts', {}).get(page['receipt'], {}).get('images', [])
        page['remaining'] = list(dict.fromkeys(shown + page['remaining']))
    return pending


def redeliver(state):
    """A replacement ACP session cannot inherit the previous session's visual review."""
    pages = _pending_pages(state)
    queued = {page['receipt'] for page in pages}
    active = state.get('active_candidate')
    for path, delivery in state.get('delivered_receipts', {}).items():
        if active and delivery.get('render_candidate') == active and path not in queued:
            pages.append(dict(receipt=path, remaining=delivery['images']))
    state['display_queue'] = pages
    state['delivered_receipts'] = {}
    state.pop('source_inventory_delivered', None)
    state.pop('workflow_context_delivered', None)


def rotate(state, reviewer, number, boundary, config=None):
    """A new controller owns its next receipt and snapshot, never earlier deliveries."""
    cfg = config or {}
    key = 'episode_rotate_tokens' if boundary == 'episode' else 'context_rotate_tokens'
    limit = cfg.get(key) or GEOMETRY_ROTATE_DEFAULTS[key]
    dedicated_merge = boundary == 'merge' and cfg.get('merge')
    if state.get('coverage_assignment') or state.get('planned_controller'):
        return
    if 'merge_review' in state and not dedicated_merge:
        return
    if not dedicated_merge and (state.get('display_queue') or not large_history(reviewer, limit)):
        return
    directory = f'coverage_decisions/{boundary}_{number:05d}'
    if boundary != 'group' and not dedicated_merge:
        state['controller_conversation'] = directory
        state['planned_controller'] = directory
    pending = _pending_pages(state) if dedicated_merge else []
    switch(state, directory, reviewer)
    if dedicated_merge:
        state['merge_review'] = {}
    if pending:
        state.setdefault('display_queue', []).extend(pending)


def return_from_merge(state, reviewer):
    """Keep interrupted operations with their reviewer until the host advances the turn."""
    reviewed = state.get('merge_review', {}).get('turn')
    if reviewed is None or state['next_turn'] <= reviewed:
        return False
    pending = _pending_pages(state)
    switch(state, state.get('controller_conversation', 'decisions'), reviewer)
    if pending:
        state.setdefault('display_queue', []).extend(pending)
    return True


def _placement_partners(placements):
    neighbors = set()
    for placement in placements:
        neighbors.update(c['partner'] for c in placement.get('contacts', []))
        target = (placement.get('support') or {}).get('target')
        if target:
            neighbors.add(target)
    return neighbors


def _placement_entry(identity, measured, provenance, contact_scope=None):
    if not measured:
        return measured
    entry = {k: v for k, v in measured.items() if k not in ('candidate', 'report')}
    for key in ('candidate', 'report'):
        value = measured.get(key)
        if value != provenance[key]:
            # An empty exception key denotes a missing artifact path (JSON null).
            provenance['exceptions'].setdefault(key, {}).setdefault(value or '', []).append(identity)
    if contact_scope is not None:
        entry['contacts'] = [c for c in measured.get('contacts', []) if c['partner'] in contact_scope]
    return entry


def _authoring_frame(record, candidate):
    frame = record.get('authoring_frame')
    if (not isinstance(frame, dict) or 'parts' not in frame
            or any(key in frame for key in ('path', 'json_pointer', 'parts_omitted', 'parts_count', 'note'))):
        return frame
    # A structural edit can carry the frame in its candidate without a shell_layout binding.
    summary = {key: value for key, value in frame.items() if key != 'parts'}
    summary.update(path=candidate, json_pointer='/authoring_frame', parts_omitted=True,
                   note='Full shell part polygons omitted; read path#/authoring_frame before shell-polygon-dependent edits.')
    if 'parts' in frame:
        summary['parts_count'] = len(frame['parts'])
    return summary


def _sources(state, record, scope):
    coverage = source_inventory.candidate_coverage(state, record)
    return [r for r in coverage['objects'] if scope.intersection(r['model_root_ids'])]


def assignment_source_slots(config, state, data, record):
    assigned = set(state['coverage_assignment'])
    source_slots = {i: [] for i in sorted(assigned)}
    for row in _sources(state, record, assigned):
        for i in assigned.intersection(row['model_root_ids']):
            source_slots[i].extend(row['source_slots'])
    for i, slots in source_slots.items():
        slots.extend(state['parent_diagnostics'].get(i, {}).get('slots', []))
        source_slots[i] = list(dict.fromkeys(s for s in slots if type(s) is int and 0 <= s < len(data.frames)))
    # One primary view per root before filling the attachment list from the remaining slots.
    candidates = [v[0] for v in source_slots.values() if v] + [s for v in source_slots.values() for s in v]
    slots_by_path = {}
    for slot in dict.fromkeys(candidates):
        path = str(Path(data.frames[slot]['path']).resolve())
        slots_by_path.setdefault(path, slot)
    return source_slots, list(slots_by_path.values())[:geometry_feedback(config)['auto_image_limit']]


def assignment_photos(data, config, slots):
    """Keep native slot selection and camera bindings, resize only the attached RGB."""
    from PIL import Image
    from aha3d.engine.evidence import display
    images = []
    for slot in slots:
        source = data.frames[slot]['path']
        path = Path(config['_diagnostic_frames']) / f'slot_{slot}_{file_key(source)}.jpg'
        if path.exists():
            images.append(str(path.resolve()))
            continue
        with Image.open(source) as im:
            im.thumbnail((1120, 710), Image.Resampling.LANCZOS)
            images.append(display(im, path))
    return images


def _priorities(state, candidate):
    """Keep urgent evidence and read-only neighbors visible even in snapshot-only prompts."""
    ids = set(state['coverage_assignment'])
    queue = state['coverage_queues'][candidate]
    issues, depths = [], []
    for i, row in state['parent_findings'].items():
        for item in row.get('deferred', []):
            issues.append((i, 'deferred', item['issue'][:80], item['reason'][:100]))
        if row.get('status') in ('issue', 'uncertain'):
            issues.append((i, row['status'], (row.get('reason') or '')[:120]))
        depths.extend((i, d) for d in row.get('depth_priorities', []))
    depths.sort(key=lambda pair: repair_priorities.rank_key(pair[1]))
    contacts, boundary = [], []
    for code, a, b, value in queue['measurements']:
        if a in ids or b in ids:
            group = contacts if a in ids and b in ids else boundary
            group.append((code, a, b, round(value, 4) if value is not None else None))
    for i, (_, status, target, gap) in queue['support'].items():
        if target and (i in ids) != (target in ids) and status == 'contact_observed':
            boundary.append(('support', i, target, gap))

    def priority(row):
        return row[0] != 'penetration', row[0] in ('support_gap', 'support_unknown', 'support_missing'), -abs(row[3] or 0)

    limit = 12 if any('best_slots' in d for _, d in depths) else 2
    depth = [dict(id=i, p50_signed_mm=d['p50_signed_mm'], mae_mm=d['mae_mm'], best_slots=d['best_slots'])
             if 'best_slots' in d else dict(id=i, slot=d['slot'], direction=d['direction'], score=d['score'])
             for i, d in depths[:limit]]
    return dict(issues=sorted(issues, key=lambda row: row[1])[:3], depth=depth,
                contacts_m=sorted(contacts, key=priority)[:3], read_only_boundary_m=sorted(boundary, key=priority)[:5])


def startup(state, data, config, out, candidate, record):
    _, slots = assignment_source_slots(config, state, data, record)
    images = next(pages(assignment_photos(data, config, slots)), [])
    packet = dict(candidate=candidate, scene=record['scene'], assigned=state['coverage_assignment'],
                  authoring_contract=str(out/'preparation/authoring_contract.json'),
                  source_views=str(out/'source_views.json'), image_order=slots[:len(images)],
                  parent_instructions=state['parent_instructions'],
                  parent_findings=_priorities(state, candidate),
                  full_state=str(out/'agent_state.json'),
                  reference_policy='Parent observations are references only. Use your own evidence for review.')
    return packet, images


def child_context(state, out, record, workflow, findings):
    """Project the verified room audit onto the fixed dispatch assignment before diffing."""
    candidate = workflow['candidate']
    ids = set(state['coverage_assignment'])
    queue = state['coverage_queues'][candidate]
    rows = state['object_audit'][candidate]['objects']
    seams = [s for s in queue['seams'] if ids.intersection(s['endpoints'])]
    scope = ids | _placement_partners(rows.get(i, {}).get('placement', {}) for i in ids)
    scope.update(i for seam in seams for i in seam['endpoints'])

    # A supported book can depend on an assigned shelf without a reciprocal contact.
    # Group these incoming support edges by target without expanding a second audit.
    supported = {}
    for i, row in rows.items():
        target = (row.get('placement', {}).get('support') or {}).get('target')
        if target in ids and i not in scope:
            supported.setdefault(target, []).append(i)
    sources = _sources(state, record, scope)
    dependents = {i for roots in supported.values() for i in roots}
    related = scope | dependents
    source_ids = related | {r['id'] for r in sources}
    local = []
    for f in findings:
        kind, identity = f['kind'], f['id']
        if kind == 'concern':
            targets = state['concerns'][identity].get('object_ids') or ([identity] if identity in rows else [])
            if not targets or related.intersection(targets):
                local.append(f)
        elif kind == 'omission' and identity in source_ids:
            local.append(f)
        elif kind == 'object' and identity in related and (identity in scope or f['status'] != 'pending'):
            local.append(f)
    # quality_findings omits supported roots, whose review used to ride in coverage.assigned.
    local.extend(dict(kind='object', id=i, status='supported', reason=rows[i].get('reason'))
                 for i in sorted(scope) if rows.get(i, {}).get('status') == 'supported')

    current_report = state['object_audit'][candidate].get('placement', {}).get('report')
    provenance = dict(candidate=candidate, report=current_report, exceptions={}, hint_note=inventory_placement.HINT_NOTE)
    placement = {}
    for i in sorted(scope):
        if measured := rows.get(i, {}).get('placement'):
            placement[i] = _placement_entry(i, measured, provenance, None if i in ids else scope)
    # The candidate is shared by all dispositions on this revision. The complete
    # issue-by-issue recording and inheritance lineage stays in full_state.
    dispositions = {i: {issue: {k: d[k] for k in ('status', 'reason')} for issue, d in decisions.items()}
                    for i, decisions in queue['dispositions'].items() if i in ids}
    coverage = dict(cursor=queue['cursor'], working_parent=queue['working_parent'],
                    read_only_cluster_ids=coverage_queue.cluster_context(queue, ids),
                    assigned=state['coverage_assignment'], needs_decision=[i for i in queue['needs_decision'] if i in ids],
                    dispositions=dispositions, cross_group_pairs=seams)
    packet = dict(candidate=candidate, session=workflow['session'], evidence=workflow['evidence'],
                  coverage=coverage, placement=placement, supported_roots=supported,
                  placement_provenance=provenance,
                  source_slots={r['id']: dict(roots=r['model_root_ids'], slots=r['source_slots'],
                                origin=r.get('source_slots_origin', 'inventory')) for r in sources if r['source_slots']},
                  source_views=str(out/'source_views.json'), full_state=str(out/'agent_state.json'))
    return packet, local


def context(state, data, config, out, q, record, workflow, findings):
    candidate = q['candidate']
    ids = set(coverage_queue.current(q))
    coverage = workflow['coverage']
    neighbors = _placement_partners(item['placement'] for item in coverage['assigned'].values())
    revision = state['refinement_session']['revisions'][candidate]
    diff = revision.get('change_report', {})
    for neighbor, relations in diff.get('neighbor_reasons', {}).items():
        if ids.intersection(relations.get('world_near_ids', [])):
            neighbors.add(neighbor)
    scope = ids | neighbors
    sources = _sources(state, record, scope)
    slots = {s for r in sources for s in r['source_slots']}
    evidence = state['refinement_session']['evidence'].get(candidate, {})
    crops = {i: rois for i, rois in evidence.get('baseline_rois', {}).items() if i in scope}
    slots.update(roi['slot'] for rois in crops.values() for roi in rois)
    slots = sorted(s for s in slots if 0 <= s < len(data.frames))
    audit = state.get('object_audit', {}).get(candidate, {})
    objects = audit.get('objects', {})
    provenance = dict(candidate=candidate, report=audit.get('placement', {}).get('report'), exceptions={},
                      hint_note=inventory_placement.HINT_NOTE)
    assigned = {i: dict(item, placement=_placement_entry(i, item['placement'], provenance))
                for i, item in coverage['assigned'].items()}
    placements = {i: _placement_entry(i, objects.get(i, {}).get('placement'), provenance, contact_scope=None)
                  for i in sorted(neighbors - ids)}
    packet = dict(candidate=candidate, selected=workflow['session']['selected'], coverage=dict(coverage, assigned=assigned),
                  roots=[r for r in record['objects'] if r['id'] in scope],
                  neighbor_placement=placements, placement_provenance=provenance,
                  source_inventory=sources, source_paths={str(s):data.frames[s]['path'] for s in slots},
                  reference=config.get('reference'), change_report=diff.get('report'),
                  cameras=config['cameras'], frames=config['frames'], source_views=str(out/'source_views.json'),
                  preparation_handoff=state.get('preparation_handoff'), authoring_frame=_authoring_frame(record, candidate),
                  shell_layout=record.get('shell_layout'),
                  appearance={k:v for k,v in config.items() if 'appearance' in k or k == 'lighting_policy'},
                  source_crops=crops, diagnostic_result=evidence.get('result'),
                  diagnostics='Use diagnose with exact object_ids, then query_object_evidence for X-ray, depth and crop paths.',
                  full_state=str(out/'agent_state.json'))
    scoped = [f for f in findings if f['kind'] in ('concern', 'omission') or f['id'] in scope]
    # Deliver a representative source view per assigned root; all slots remain addressable.
    representative = {}
    for row in sources:
        valid_slots = [s for s in row['source_slots'] if s in slots]
        if valid_slots:
            for i in ids.intersection(row['model_root_ids']):
                representative.setdefault(i, valid_slots[0])
    for i in ids.intersection(crops):
        valid_slots = [roi['slot'] for roi in crops[i] if roi['slot'] in slots]
        if valid_slots:
            representative.setdefault(i, valid_slots[0])
    return packet, scoped, [data.frames[s]['path'] for s in sorted(set(representative.values()))]


def usage(main, workers):
    if not workers:
        return main
    all_usage = [main, *workers.values()]
    result = dict(main=main, coverage_conversations=workers,
                  accounting_available=all(u.get('accounting_available') for u in all_usage))
    keys = ('calls', 'total_tokens', 'input_tokens', 'output_tokens', 'uncached_input_tokens',
            'cached_input_tokens', 'reasoning_output_tokens')
    measured = all(u.get('accounting_status') == 'measured' for u in all_usage)
    result['accounting_status'] = 'measured' if measured else 'reported' if result['accounting_available'] else 'partial'
    result['known_usage'] = {}
    for k in keys:
        known = [u.get(k, u.get('known_usage', {}).get(k, u.get('known_calls') if k == 'calls' else None))
                 for u in all_usage]
        if result['accounting_available'] and all(type(u.get(k)) is int for u in all_usage):
            result[k] = sum(known)
        if any(isinstance(v, int) for v in known):
            result['known_usage'][k] = sum(v for v in known if isinstance(v, int))
    return result

"""Candidate-specific coarse/fine review ledger; judgments always come from the author."""
import copy

from aha3d.video_input import agent_tools
from aha3d.video_input.geometry_support import feedback

OPERATIONS = ('inspect_coarse', 'review_coarse', 'inspect_objects', 'review_objects')
CHECKS = ('shape', 'placement', 'neighbors', 'source_alignment')
VERDICTS = ('supported', 'issue', 'uncertain')
POLICY_VERSION = 'depth_aware_group_pages_v4'
XRAY_POLICY = 'object_depth_aware_features_v3'

POLICY = '''COARSE-TO-FINE SCOPE ABLATION. Reuse the saved room and its exact shell; do not fit/rebuild walls.
One persistent author controls both phases. All declared non-shell semantic roots require individual
fine inspection, including mounted fixtures and props. A grouped root is an assembly: explicitly inspect
its visible components; do not call a group review an individual audit of every physical subpart.
First inspect_coarse across every fixed coverage slot, then review_coarse. Missing objects need not all
be discovered or completed at once. Full source/render pairs, native-raster tiles, depth residual and
no-hit coverage are complementary evidence, not automatic detections. Small missing objects may have
little whole-frame residual area. Use source identity/occlusion and other views; record uncertain cases.
In fine phase inspect_objects for every existing geometric furniture root in at least two useful source views,
then review_objects with your judgments. Do not skip apparently correct objects. Zero sampled X-ray
coverage does not support a positive verdict: request useful views, or retain uncertainty. Verified
non-geometric roots (actual light-only descendants, not fixture meshes) receive a metadata review;
do not request impossible mesh coverage for them. X-ray shows complete evaluated feature edges,
including hidden parts; it is not proof of observed hidden shape or contact. ICP proposes pose; it cannot fix
wrong shape. Inspect source/render/X-ray/neighbor context together, and jointly repair associated
shape, placement, penetration and support defects when justified. New missing objects can be added
without an impossible pre-edit X-ray; inspect them after saving.
Programmatic inspection packets provide collages; request them instead of writing image-stitch code.
inspect_coarse: {candidate,slots:[valid source slots],before?:candidate}.
review_coarse: {candidate,evidence_receipts:[delivered inspect_coarse receipts spanning coverage],
 findings:[{id,kind:"missing"|"shape_pose"|"uncertain",reason,slots:[...],source_boxes?:[...]}]}.
An empty findings list means no new coarse findings, not acceptance of every object.
inspect_objects: {candidate,object_ids:[stable parent furniture IDs],slots?:[valid source slots],
 source_boxes?:[{id,slot,bbox_xyxy:[x0,y0,x1,y1]}],before?:candidate,contexts?:["neighbor","full"],
 edge_angle_degrees?:25,targets?:[{id:local_target_id,root_id:stable_parent_id,
 object_names?:[exact mesh object names]}],display?:"joint"|"single"|"focus",focus?:local_target_id}.
Omit object_names to inspect a whole root. Exact object_names select only those parts, not a new root.
Default joint display is suitable for a small related group: select the object being checked and only
neighbors relevant to relative position, occlusion or contact. Do not group unrelated room objects.
When lines overlap, request focus (full target features plus faint neighbor contours) or single.
Use existing mesh-name evidence from check_placement/inspect_pose_contacts; do not guess names.
Subobject cards can reveal issues but do not certify the whole parent root. Positive parent review
still requires complete-root evidence in two useful views. A group is not an automatic acceptance.
Omit slots to select useful views automatically by visible area and complementary camera direction.
Default object pages match source/basic-color render/feature-Xray crops with readable labels.
Colors identify targets using the card labels. Solid lines are model-visible, dashed lines are model-hidden;
bold contours aid reading. The same requested target set keeps its colors across views and display modes.
Visibility describes evaluated model geometry, not hidden source geometry or contact proof.
Same-ROI signed depth is auxiliary for depth-sensitive repair. Request depth and constrained ICP
separately when needed; a lower screen-only error does not prove that the stand/base is correct.
Broader context is optional. Source_boxes may name a selected target and expand the shared crop.
If smooth geometry has no retained crease edges, lower edge_angle_degrees; 0 explicitly requests
full evaluated wireframe, including tessellation. Do not treat filtered-out edges as missing geometry.
review_objects: {candidate,objects:[{id,evidence_receipts:[delivered inspect_objects receipts],
 checks:{shape,placement,neighbors,source_alignment},reason:nonempty string}]}.
Each check is exactly supported, issue or uncertain. Issue/uncertain records findings, but only full-root
evidence completes a root inspection. Subset/faint-only findings leave that root pending and do not
unlock an edit of the entire assembly. No verdict approves quality automatically.
Review ledger entries are invalidated after geometry/contact/occlusion changes;
historical evidence is never relabeled as current. Per-object reviews do not replace regular whole-room
arguments.review (coverage, mandatory feedback, findings and local_checks).
Use edit_scope in BOTH arms to describe intended targets/neighbors and source measurements. This is
an intention declaration, not another planner or approval request. The arm policy below determines
whether additional furniture changes are rejected or tracked. Preserve materials where possible;
the compared containment/tracking mechanism covers geometry, transforms and visibility, not materials.
finish requires current complete coarse coverage and all current furniture roots reviewed supported.
stop_partial remains available for unresolved problems or incomplete inspection; it is not acceptance.
'''


def furniture(record, shell_ids):
    return {o['id'] for o in record['objects']} - set(shell_ids)


def ensure(state, candidate, record, shell_ids):
    ledgers = state.setdefault('object_audit', {})
    if candidate not in ledgers or ledgers[candidate].get('policy') != POLICY_VERSION:
        ledgers[candidate] = dict(candidate_id=record['candidate_id'], policy=POLICY_VERSION, phase='coarse',
            coarse=None, objects={i: dict(status='pending') for i in sorted(furniture(record, shell_ids))})
    return ledgers[candidate]


def summary(state, candidate=None):
    candidate = candidate or (state['candidates'][-1] if state['candidates'] else None)
    return {p: dict(phase=l['phase'], coarse_reviewed=l.get('coarse') is not None,
        objects={i: row['status'] for i, row in l['objects'].items()})
        for p, l in state.get('object_audit', {}).items() if p == candidate}


def validate_mutation(state, candidate, previous, request, shell_ids):
    ledger = ensure(state, candidate, previous, shell_ids)
    if not ledger.get('coarse'):
        raise ValueError('Inspect and review all coarse coverage views before editing; missing objects may remain explicit.')
    known = furniture(previous, shell_ids)
    targets = request.get('edit_scope', {}).get('targets', [])
    pending = [i for i in targets if i in known and ledger['objects'][i]['status'] == 'pending']
    if pending:
        raise ValueError('Inspect/review existing targets with current source/render/object-Xray before editing: ' + ', '.join(pending))


def transfer(state, before, after, record, shell_ids, changed, affected, declared_neighbors):
    old = state['object_audit'][before]
    current_ids = furniture(record, shell_ids)
    old_ids = set(old['objects'])
    dirty = set(changed) | set(affected) | set(declared_neighbors)
    ledger = dict(candidate_id=record['candidate_id'], policy=POLICY_VERSION, phase=old['phase'],
                  coarse=copy.deepcopy(old.get('coarse')), objects={})
    if current_ids != old_ids:
        ledger.update(phase='coarse', coarse=None)
    for identity in sorted(current_ids):
        if identity in dirty or identity not in old['objects']:
            ledger['objects'][identity] = dict(status='pending', invalidated_by=after)
        else:
            item = copy.deepcopy(old['objects'][identity])
            item['valid_for'] = after
            item['carry_forward'] = dict(parent=before,
                basis='Exact geometry/transform/visibility unchanged and outside conservative interaction envelope; not a new image judgment')
            ledger['objects'][identity] = item
    ledger['change_record'] = dict(parent=before, changed_ids=sorted(set(changed)),
        affected_ids=sorted(dirty & current_ids), removed_ids=sorted(old_ids-current_ids))
    state['object_audit'][after] = ledger


def validate_finish(state, candidate, required_ids=None):
    ledger = state.get('object_audit', {}).get(candidate)
    if not ledger or ledger.get('policy') != POLICY_VERSION or not ledger.get('coarse') or ledger['coarse']['candidate'] != candidate:
        raise ValueError('Finish needs fresh coarse source/render/tile/depth review of the final candidate.')
    bad = [i for i,row in ledger['objects'].items() if (required_ids is None and row['status']!='supported') or (required_ids is not None and i in required_ids and (row.get('status')=='pending' or not row.get('post_feedback_acknowledged',row.get('complete_root_inspected',False))))]
    if bad:
        raise ValueError('Fine review remains pending/issue/uncertain for: ' + ', '.join(bad) + '; review, repair or stop_partial explicitly.')


def validate_diagnostic_finish(state, candidate):
    """A read-only review may finish with findings, never with uninspected roots."""
    ledger = state.get('object_audit', {}).get(candidate)
    if (not ledger or ledger.get('policy') != POLICY_VERSION or not ledger.get('coarse')
            or ledger['coarse']['candidate'] != candidate):
        raise ValueError('Diagnostic completion requires current coarse review')
    pending = [identity for identity,row in ledger['objects'].items() if row['status'] not in VERDICTS]
    if pending:
        raise ValueError('Diagnostic review still has uninspected roots: ' + ', '.join(pending))


def run(operation, config, data, state, request, out, root, coverage, shell_ids, *, minimum_useful_views=2):
    path = request.get('candidate')
    if path not in state['candidates']:
        raise ValueError('Audit must select a saved candidate in this run')
    record = agent_tools.candidate(path, data)
    ensure(state, path, record, shell_ids)
    if operation in ('inspect_coarse', 'inspect_objects'):
        from . import panels
        if request.get('before') and request['before'] not in state['candidates']:
            raise ValueError('Before comparison must select this run\'s saved candidate')
        if operation == 'inspect_coarse':
            return panels.coarse(config, data, path, request['slots'], out, root,
                                 before=request.get('before'))
        ids = request['object_ids']
        if set(ids) - furniture(record, shell_ids):
            raise ValueError('Individual audit selects existing non-shell furniture IDs')
        return panels.objects(config, data, path, ids, request.get('slots'), out, root,
                              source_boxes=request.get('source_boxes'), before=request.get('before'),
                              contexts=request.get('contexts'), edge_angle_degrees=request.get('edge_angle_degrees'),
                              targets=request.get('targets'), display=request.get('display', 'joint'),
                              focus=request.get('focus'))
    staged = copy.deepcopy(state)
    ledger = staged['object_audit'][path]
    if operation == 'review_coarse':
        values = [feedback.received(state, p, record['candidate_id'], ('inspect_coarse',))
                  for p in request.get('evidence_receipts', [])]
        slots = {s for v in values for s in v['request']['slots']}
        if not set(coverage).issubset(slots):
            raise ValueError('Coarse review needs delivered collage packets for every fixed coverage slot')
        findings = request.get('findings')
        if not isinstance(findings, list):
            raise ValueError('review_coarse requires findings list (empty allowed)')
        for f in findings:
            if (not isinstance(f, dict) or not isinstance(f.get('id'), str) or not f['id']
                    or f.get('kind') not in ('missing', 'shape_pose', 'uncertain')
                    or not isinstance(f.get('reason'), str) or not f['reason'].strip()
                    or not f.get('slots') or set(f['slots']) - slots):
                raise ValueError('Each coarse finding needs stable id, kind, reason and reviewed source slots')
        for f in findings:
            key = 'coarse_' + f['id']
            existing = staged['concerns'].setdefault(key, dict(id=key, text=f['reason'],
                severity='blocking', origin='coarse', history=[]))
            existing.update(status='open', resolved_on=None)
            existing['history'].append(dict(candidate_id=record['candidate_id'], status='open',
                reason=f['reason'], evidence=request['evidence_receipts']))
        ledger.update(phase='fine', coarse=copy.deepcopy(request))
        result = dict(status='coarse_review_recorded', findings=findings,
                      note='Fine review is required for every non-shell root, including apparently correct objects.')
    elif operation == 'review_objects':
        rows = request.get('objects')
        if not isinstance(rows, list) or not rows or any(not isinstance(r, dict) for r in rows):
            raise ValueError('review_objects requires nonempty objects list')
        if len({r.get('id') for r in rows}) != len(rows):
            raise ValueError('Review distinct object IDs')
        for row in rows:
            identity = row.get('id'); checks = row.get('checks', {})
            if identity not in ledger['objects'] or not isinstance(checks, dict) or set(checks) != set(CHECKS) or any(v not in VERDICTS for v in checks.values()):
                raise ValueError('Each existing object needs all four checks: shape,placement,neighbors,source_alignment = supported|issue|uncertain')
            if not isinstance(row.get('reason'), str) or not row['reason'].strip():
                raise ValueError('Per-object evidence interpretation/reason is required')
            values = [feedback.received(state, p, record['candidate_id'], ('inspect_objects',))
                      for p in row.get('evidence_receipts', [])]
            if not values or any(identity not in v['request']['object_ids'] for v in values):
                raise ValueError('Per-object review needs delivered exact-object collage receipts')
            slots = {s for v in values for s in v['result'].get('per_object_slots', {}).get(
                identity, v['request'].get('slots', []))}
            status = 'issue' if 'issue' in checks.values() else 'uncertain' if 'uncertain' in checks.values() else 'supported'
            kinds = {v['result'].get('root_kinds', {}).get(identity, 'unknown') for v in values}
            kind = next(iter(kinds)) if len(kinds) == 1 else 'unknown'
            useful = set()
            for value in values:
                if value['result'].get('xray_policy') != XRAY_POLICY:
                    continue
                for slot, visibility in value['result'].get('object_visibility', {}).get(identity, {}).items():
                    if (visibility.get('evidence_valid') is True
                            and visibility.get('page_available') is True
                            and type(visibility.get('visible_samples')) is int
                            and visibility['visible_samples'] > 0 and int(slot) in slots):
                        useful.add(int(slot))
            if status == 'supported':
                if any(v['result'].get('xray_policy') != XRAY_POLICY for v in values):
                    raise ValueError('Positive review requires current depth-aware feature evidence; old receipts cannot qualify')
                if kind != 'non_geometric' and len(useful) < minimum_useful_views:
                    raise ValueError('Positive support needs available useful source evidence; retain issue/uncertain when unavailable.')
            full_root_page = any(value['result'].get('xray_policy') == XRAY_POLICY and any(
                coverage.get('page_available') is True and coverage.get('evidence_valid') is True
                for coverage in value['result'].get('object_visibility', {}).get(identity, {}).values())
                for value in values)
            prior = ledger['objects'][identity]
            already_inspected = prior.get('complete_root_inspected') is True and prior.get('valid_for') == path
            complete_root_inspected = full_root_page or kind == 'non_geometric' or already_inspected
            full_root_basis = set(prior.get('full_root_evidence_receipts', prior.get('evidence_receipts', []))) if already_inspected else set()
            for evidence_path, value in zip(row['evidence_receipts'], values):
                if value['result'].get('xray_policy') != XRAY_POLICY:
                    continue
                if kind == 'non_geometric' or any(
                        coverage.get('page_available') is True and coverage.get('evidence_valid') is True
                        for coverage in value['result'].get('object_visibility', {}).get(identity, {}).values()):
                    full_root_basis.add(evidence_path)
            review = dict(status=status, checks=checks, reason=row['reason'],
                reviewed_on=path, valid_for=path, evidence_receipts=row['evidence_receipts'], slots=sorted(slots),
                useful_slots=sorted(useful), root_kind=kind, complete_root_inspected=complete_root_inspected,
                full_root_evidence_receipts=sorted(full_root_basis))
            if not complete_root_inspected:
                ledger['objects'][identity] = dict(status='pending', complete_root_inspected=False,
                    partial_reviews=[*prior.get('partial_reviews', []), review],
                    reason='Selected-part/faint-only evidence does not inspect the entire root; request complete-root pages.')
            else:
                ledger['objects'][identity] = review
        result = dict(status='object_reviews_recorded', reviewed_ids=[r['id'] for r in rows],
                      pending_root_ids=[r['id'] for r in rows if ledger['objects'][r['id']]['status'] == 'pending'])
    else:
        raise ValueError('Unknown audit operation')
    state.clear(); state.update(staged)
    return dict(result, ledger=summary(state, path))

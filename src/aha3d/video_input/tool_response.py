"""Presentation-only summaries; saved receipts and explicit evidence queries stay intact."""
import sys

from aha3d.json_query import command

AUTOMATIC = frozenset(('create_scene', 'edit_scene', 'adopt_scene',
    'retry_candidate_verification', 'diagnose', 'diagnostic_choice', 'begin_refinement',
    'end_refinement', 'abort_refinement', 'inspect_coarse', 'check_placement'))
# Keep identifiers and actionable state, never repeat full geometry or producer catalogs.
FIELDS = ('status', 'reason', 'instruction', 'candidate', 'before', 'parent',
    'candidate_id', 'scene', 'scene_file', 'integrity', 'accepted', 'episode',
    'id', 'report', 'details', 'images', 'child_receipts', 'selected',
    'changed_ids', 'added_ids', 'removed_ids', 'modified_ids', 'affected_neighbors',
    'untracked', 'issue_count', 'counts', 'top_issues', 'detail_status',
    'selected_issue_count', 'selected_object_count', 'selected_ids', 'physics_proposals',
    'baseline', 'reason_closed', 'active_episode', 'root_ids', 'changes', 'impact_scope', 'diagnostic_decision',
    'requested_bundle', 'requested_checks', 'check_scope', 'evidence_receipt', 'selected_evidence', 'changed_objects', 'diagnostic_issue', 'edit_feedback')


def _metrics(metrics):
    """Only changes/availability by view; full numeric reports remain on demand."""
    if not isinstance(metrics, dict):
        return metrics
    out = {k: metrics[k] for k in ('status', 'reason', 'regressed_slots') if k in metrics}
    changes = []
    for row in metrics.get('depth', []):
        losses = row.get('losses') or {}
        delta = (losses.get('delta_after_minus_before') or {}).get('abs_rel')
        if delta is not None:
            changes.append(dict(slots=row.get('slots'), abs_rel_delta=delta))
    if changes:
        out['depth_changes'] = changes
    return out


def _result(value):
    # The runtime already reduced changed roots to same-ROI comparisons and attachment indices.
    if not isinstance(value, dict) or ('changed_objects' in value and 'feedback' not in value and 'diagnostics' not in value):
        return value
    out = {k: value[k] for k in FIELDS if k in value}
    for key in ('world_aabbs', 'neighbor_reasons', 'roots', 'findings', 'pages',
                'selected_issues', 'selected_objects', 'objects'):
        if key in value:
            out[key + '_count'] = len(value[key]) if value[key] is not None else 0
    if isinstance(value.get('objects'), list):
        from collections import Counter
        modalities = Counter()
        regressed, improved, worsened = [], [], []
        for row in value['objects']:
            if not isinstance(row, dict):
                continue
            metrics = _metrics(row.get('metrics', {})) or {}
            identity = row.get('id')
            if metrics.get('regressed_slots'):
                regressed.append(identity)
            changes = [r['abs_rel_delta'] for r in metrics.get('depth_changes', [])]
            if any(d < 0 for d in changes): improved.append(identity)
            if any(d > 0 for d in changes): worsened.append(identity)
            producers = row.get('producers', {})
            xray = row.get('xray', producers.get('xray', {}).get('status'))
            if xray is not None: modalities['xray:' + str(xray)] += 1
            for status in row.get('signed_depth', [d.get('status') for d in producers.get('signed_depth', [])]):
                modalities['depth:' + str(status)] += 1
        out['diagnostic_summary'] = dict(modality_counts=dict(modalities),
            rgb_regressed_objects=regressed, depth_improved_objects=improved,
            depth_worsened_objects=worsened,
            count_units=dict(xray='objects', depth='per-view producer results'),
            instruction='Counts and change flags only; inspect saved per-object metrics, views and details on demand. Improvement flags are not acceptance.')
    for key in ('feedback', 'diagnostics'):
        if key in value:
            nested = value[key]
            if 'impact_scope' in value and isinstance(nested, dict):
                # Forward the child summary once. The wrapper already carries the scope and indexed cards.
                summary = _result(nested.get('result', nested))
                for field in ('diagnostic_summary', 'diagnostic_issue', 'diagnostic_schedule', 'icp', 'edit_feedback'):
                    if field in summary and (field != 'edit_feedback' or field not in out):
                        out[field] = summary[field]
            else:
                out[key] = observation(nested) if isinstance(nested, dict) and 'receipt' in nested else _result(nested)
    for key in ('diagnostic_schedule', 'icp', 'placement', 'depth_priorities'):
        if isinstance(value.get(key), dict):
            out[key] = {k: v for k, v in value[key].items() if k in
                ('status', 'reason', 'details', 'report', 'plan', 'queue_count',
                 'granularity', 'object_count', 'automatic_application', 'interpretation',
                 'issue_count', 'counts', 'since_parent', 'top_issues',
                 'selected_issue_count', 'physics_proposals')}
    return out


def child_render_preview(receipt, path):
    """Return up to four requested slots with both images, in render/source order."""
    result = receipt['result']
    renders = {row['slot']: row['path'] for row in result['images']}
    sources = {row['slot']: row['path'] for row in result['source_images']}
    requested = receipt['request']['slots']
    slots = [slot for slot in requested if slot in renders and slot in sources][:4]
    images = [image for slot in slots for image in (renders[slot], sources[slot])]
    return images, dict(attached_slots=slots, remaining_slots=[s for s in requested if s not in slots],
        receipt=path, instruction='Attachments alternate render and source for each attached slot. '
        'Inspect /result/images and /result/source_images in the saved receipt for other paths by slot.')


def without_image_indices(result):
    """Material pages replace geometry cards for this turn, including forwarded child feedback."""
    out = dict(result)
    for key in ('selected_evidence', 'changed_objects'):
        if key in out:
            out[key] = [{k:v for k,v in r.items() if k not in ('image','images','image_kind','attachments')} for r in out[key]]
    for key in ('feedback','diagnostics','result'):
        if isinstance(out.get(key),dict):
            out[key] = without_image_indices(out[key])
    return out


def observation(value, *, coverage_child=False):
    """Compact only automatic responses, including previously saved large observations.

    Explicit query/read operations deliberately pass through unchanged. No files are
    written and no native state, image attachments or receipt identities are changed.
    """
    if not isinstance(value, dict) or value.get('operation') not in AUTOMATIC or not value.get('receipt'):
        return value
    path = str(value['receipt'])
    out = {k: v for k, v in value.items() if k != 'result'}
    out['result'] = _result(value.get('result'))
    if isinstance(out['result'], dict) and 'selected_evidence' in out['result']:
        out['result'] = dict(out['result'])
        out['result'].pop('images', None)
        out['result']['preview_note'] = ('Attachment indices are 1-based. Use the delivered diagnose receipt (evidence_receipt when forwarded) with '
            'query_object_evidence, object_ids, slots and fields ["catalog"] or ["images"] for other views.')
    if coverage_child and isinstance(out['result'], dict):
        # The workflow carries the assigned placement witnesses. The automatic
        # receipt also has the room-wide placement counts and examples on disk.
        result = dict(out['result'])
        result.pop('placement', None)
        out['result'] = result
        if (result.get('diagnostic_decision', {}).get('phase') == 'after_edit'
                and result.get('evidence_receipt')):
            for key in ('images', 'child_receipts'):
                result.pop(key, None)
            result['evidence_query'] = (
                'Attachment numbers are 1-based. Open query_object_evidence with this evidence_receipt, '
                'object_ids, slots and fields ["catalog"] or ["images"]. Select kinds comparison, change_xray, '
                'source, render, xray or depth and view_mode full or zoom. The catalog lists saved paths '
                'for native image tools. Original camera photos are indexed by slot in source_views.json.')
            return dict(operation=value['operation'], result=result)
    out['full_result'] = dict(receipt=path, json_pointer='/result',
        read_command=command(path, '/result', python=sys.executable) + ' --all --values',
        instruction='Summary only. Read any saved details or the full receipt as needed; explicit evidence queries return requested contents.')
    return out

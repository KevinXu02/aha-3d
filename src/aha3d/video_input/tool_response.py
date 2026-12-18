"""Bound automatic text. Explicit queries and the original receipts stay intact."""
import json
import sys
from collections import Counter
from aha3d.json_query import command

AUTOMATIC = {'create_scene', 'edit_scene', 'adopt_scene', 'retry_candidate_verification',
    'diagnose', 'diagnostic_choice', 'begin_refinement', 'end_refinement', 'abort_refinement',
    'inspect_coarse', 'check_placement', 'inspect_xray', 'compare_depth', 'render_views',
    'fit_shell', 'inspect_pose_contacts', 'read_source_view', 'propose_object_views',
    'apply_pose_fit', 'propose_pose_fit'}


def _contacts(feedback):
    rows = feedback.get('new_violations', []) + feedback.get('worsened_violations', [])
    worst = sorted(rows, key=lambda r: -abs(r.get('after_m') or 0))[:3]
    return dict(counts=feedback.get('summary'), report=feedback.get('report'),
                worst=[dict(pair=r.get('objects', [r.get('id'), r.get('after_target')]),
                            kind=r.get('kind'), mm=round(1000*r['after_m'], 2) if r.get('after_m') is not None else None)
                       for r in worst])


def brief(result, *, limit=12):
    out = {}
    def add(data):
        for key in ('candidate','scratch_candidate','status','reason','details','report','evidence_receipt',
                    'requested_bundle','requested_checks','diagnostic_issue','issue_count','counts','sign',
                    'pooled','losses','joint_coverage','coverage','notes','missing','bounds_world','contacts',
                    'support','top_issues','physics_proposals','instruction','rankings','selections','proposals','parts','changes','changed_objects','child_receipts', 'placement'):
            if key not in data or key in out:
                continue
            value = data[key]
            if isinstance(value, (dict,list)):
                out[key+'_count'] = len(value)
                value = dict(list(value.items())[:limit]) if isinstance(value,dict) else value[:limit]
                if len(json.dumps(value)) > 800:
                    continue
            out[key] = value
        if data.get('edit_feedback'):
            out['placement'] = _contacts(data['edit_feedback'])
        if data.get('diagnostic_decision'):
            out['decision'] = data['diagnostic_decision'].get('decision')
        if data.get('impact_scope'):
            scope = data['impact_scope']
            out['impact'] = scope.get('counts', {})
            out['impact_details'] = scope.get('details')
            out['changed'] = scope.get('actual_changed', [])[:limit]
        if data.get('diagnostic_schedule'):
            out['plan'] = data['diagnostic_schedule']['plan']
        if data.get('objects') and isinstance(data['objects'], list):
            out['object_count'] = len(data['objects'])
            if not data.get('sign'):
                out['diagnostic_summary'] = _summary(data['objects'])
            rgb = {r['id']:r['metrics']['rgb'] for r in data['objects'] if isinstance(r,dict)
                   and (r.get('metrics') or {}).get('rgb')}
            unavailable = [r['id'] for r in data['objects'] if isinstance(r,dict)
                           and (r.get('metrics') or {}).get('unavailable')]
            if unavailable:
                out['unavailable'] = unavailable[:limit]
            if rgb:
                out['rgb'] = dict(list(rgb.items())[:2])
        rows = data.get('rows') or data.get('signed_rows', {}).get('after')
        if rows and 'sign' in data:
            out.pop('changed_objects', None)
            out.pop('changes', None)
        if rows and 'rows' not in out:
            out['rows'] = [{k:r[k] for k in ('root','slot','p50_signed_mm','mae_mm','p90_mm','rays',
                'best_slots','low_support','low_ray_support','projected_only','change','delta_mae_mm','lost','gained','worst_regressed_slot',
                'dx_mm','dy_mm','dyaw_deg','scale_pct','pivot_world_m','improvement','note') if k in r}
                for r in rows[:limit]]
            out['omitted'] = data.get('omitted', 0)+len(rows)-len(out['rows'])
        for key in ('feedback','diagnostics','result'):
            if isinstance(data.get(key),dict):
                add(data[key])
    add(result)
    def size():
        return len(json.dumps(out, separators=(',',':')).encode())
    for key in ('instruction','changes','changed_objects','notes','coverage','proposals','rankings','support','contacts','top_issues','diagnostic_summary','rgb'):
        if size() > 3400:
            out.pop(key, None)
    while size() > 3400 and out.get('rows'):
        out['rows'].pop()
        out['omitted'] += 1
    if size() > 3400:
        return {k:out[k] for k in ('status','candidate','details','report','decision','placement','impact') if k in out}
    return out


def _summary(rows):
    counts = Counter()
    regressed, improved, worsened = [], [], []
    for row in rows:
        if not isinstance(row, dict):
            continue
        producers = row.get('producers', {})
        xray = row.get('xray', producers.get('xray', {}).get('status'))
        if xray:
            counts['xray:'+xray] += 1
        for status in row.get('signed_depth', [v['status'] for v in producers.get('signed_depth', [])]):
            counts['depth:'+status] += 1
        metrics = row.get('metrics') or {}
        if metrics.get('regressed_slots'):
            regressed.append(row['id'])
        changes = [((v.get('losses') or {}).get('delta_after_minus_before') or {}).get('abs_rel')
                   for v in metrics.get('depth', [])]
        if any(d and d < 0 for d in changes):
            improved.append(row['id'])
        if any(d and d > 0 for d in changes):
            worsened.append(row['id'])
    return dict(modality_counts=dict(counts), rgb_regressed_objects=regressed,
                depth_improved_objects=improved, depth_worsened_objects=worsened)


def observation(value, *, coverage_child=False):
    if not isinstance(value, dict) or value.get('operation') not in AUTOMATIC or not value.get('receipt'):
        return value
    path = str(value['receipt'])
    raw = value.get('result', {})
    result = brief(raw)
    packet = dict(receipt=path, operation=value['operation'], result=result)
    if 'sign' not in result and not coverage_child and not raw.get('impact_scope'):
        if 'changed_objects' in raw and not raw.get('feedback'):
            result = raw
        elif isinstance(raw.get('feedback'), dict) and raw['feedback'].get('objects'):
            result = dict(result, feedback=dict(diagnostic_summary=result.pop('diagnostic_summary', {})),
                          images=raw.get('images', []))
        extended = dict(packet, result=result, full_result=dict(
            read_command=command(path, '/result', python=sys.executable)+' --all --values'))
        if len(json.dumps(extended).encode()) <= 4000:
            return extended
    return packet

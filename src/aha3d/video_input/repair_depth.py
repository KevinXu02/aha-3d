"""Advisory paired depth on agent-selected views, without another model turn."""
from pathlib import Path
import subprocess

from aha3d.io import read, write
from . import agent_tools, adaptive_tools

EVIDENCE = ('inspect_objects', 'inspect_xray', 'compare_depth', 'render_views')
LIMITS = ('Auxiliary depth consistency, not automatic acceptance or rollback. Pi3X is predicted '
          'reference, not independent GT. Same rays/ROI before and after; lost coverage is reported '
          'separately. An ROI may include background and is not an object mask.')


def validate_views(data, views):
    if not isinstance(views, list) or not views:
        raise ValueError('depth_views requires nonempty [{slot,roi_xyxy?}]')
    if any(not isinstance(v, dict) or set(v) - {'slot', 'roi_xyxy'} for v in views):
        raise ValueError('Each depth view contains slot and optional native-raster roi_xyxy')
    adaptive_tools.selected_slots(data, [v.get('slot') for v in views])
    for v in views: adaptive_tools.validate_roi(v.get('roi_xyxy'), data.size)
    return [dict(slot=v['slot'], roi_xyxy=v.get('roi_xyxy')) for v in views]


def select(data, state, request):
    """Explicit edit override, otherwise latest inspected evidence for the exact parent.

    Only agent-issued operation receipts count: automatic feedback and uninspected
    suggest_views search pools cannot silently replace the agent's selected views.
    """
    if 'depth_views' in request:
        return dict(origin='edit_depth_views', views=validate_views(data, request['depth_views']))
    parent = request.get('candidate'); rejected = []
    for path in reversed(state.get('receipts', [])):
        if 'operations' not in Path(path).parts: continue
        try:
            value = read(path)
            args, result = value.get('request', {}), value.get('result', {})
            if value.get('operation') not in EVIDENCE or args.get('candidate') != parent: continue
            if result.get('status') not in (None, 'available', 'partial'): continue
            agent_tools.verify_receipt(path)
            rows = result.get('pages') or result.get('images', [])
            boxes = {}
            if isinstance(rows, list):
                for row in rows:
                    if not isinstance(row, dict) or row.get('slot') is None: continue
                    box = row.get('bbox_xyxy')
                    if box:
                        prev = boxes.get(row['slot'], box)
                        boxes[row['slot']] = [min(prev[0], box[0]), min(prev[1], box[1]),
                                             max(prev[2], box[2]), max(prev[3], box[3])]
            slots = list(boxes) or args.get('slots') or result.get('slots')
            if not slots: continue
            views = [dict(slot=s, roi_xyxy=boxes.get(s, args.get('roi_xyxy'))) for s in slots]
            return dict(origin='latest_inspected_parent_evidence', receipt=str(path),
                        views=validate_views(data, views), rejected_evidence=rejected)
        except (ValueError, KeyError, TypeError, OSError) as error:
            rejected.append(dict(receipt=str(path), reason=str(error)))
    return dict(origin='no_selected_parent_views', views=[], rejected_evidence=rejected)


def _losses(value):
    value = dict(value or {})
    for key in ('before', 'after'):
        if key in value:
            value[key] = dict(value[key])
            rmse = value[key].get('rmse')
            value[key]['mse'] = rmse ** 2 if rmse is not None else None
    if 'before' in value and 'after' in value:
        before, after = value['before'].get('mse'), value['after'].get('mse')
        value['delta_after_minus_before'] = dict(value.get('delta_after_minus_before', {}),
            mse=after - before if before is not None and after is not None else None)
    return value


def summarize(report):
    keys = ('status', 'reason', 'source_mode', 'depth_units', 'requested_slots', 'unavailable_slots',
            'roi_xyxy', 'loss_domain', 'coverage', 'joint_coverage')
    result = {key: report[key] for key in keys if key in report}
    result['losses'] = _losses(report.get('losses'))
    result['views'] = []
    for row in report.get('frames', []):
        losses = _losses(row.get('losses'))
        change = losses.get('delta_after_minus_before', {}).get('mse')
        counts = row['valid_counts']; total = row['sample_count']
        result['views'].append(dict(slot=row['slot'], source_frame=row['source_frame'], losses=losses,
            trend='unavailable' if change is None else 'worse' if change > 0 else 'better' if change < 0 else 'unchanged',
            coverage={key: count / total for key, count in counts.items()},
            coverage_delta_after_minus_before=(counts['after'] - counts['before']) / total,
            joint_valid_count=row['joint_valid_count'], joint_coverage=row['joint_valid_count'] / total))
    return result


def automatic(config, data, before, after, selection, out, root, executor=None, receipts=()):
    """Saved repair survives missing depth/failed diagnostics; no implicit edit or gate."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    result = dict(before=before, candidate=after, selection=selection, status='skipped',
                  limits=LIMITS, comparisons=[], reason='No selected parent views; provide depth_views on a repair')
    groups = {}
    for view in selection.get('views', []):
        groups.setdefault(tuple(view['roi_xyxy']) if view.get('roi_xyxy') else None, []).append(view['slot'])
    execute = executor or agent_tools.run
    for i, (roi, slots) in enumerate(groups.items()):
        request = dict(candidate=after, before=before, slots=slots, ranked=False)
        if roi: request['roi_xyxy'] = list(roi)
        try:
            reused = None
            for path in receipts:
                try:
                    value = read(path); args = value.get('request', {})
                except (ValueError, OSError):
                    continue
                if (value.get('operation') == 'compare_depth' and args.get('candidate') == after
                        and args.get('before') == before and args.get('slots') == slots
                        and args.get('roi_xyxy') == request.get('roi_xyxy')):
                    try: reused = (str(path), agent_tools.verify_receipt(path))
                    except (ValueError, KeyError, TypeError, OSError): continue
                    break
            if reused:
                path, receipt = reused
            else:
                folder = out / ('group_%02d' % i)
                receipt = execute('compare_depth', config, data, request, folder, root)
                path = str(folder / 'receipt.json')
            result['comparisons'].append(dict(receipt=path, reused=bool(reused), **summarize(receipt['result'])))
        except (ValueError, KeyError, TypeError, OSError, RuntimeError, subprocess.SubprocessError) as error:
            result['comparisons'].append(dict(status='unavailable', requested_slots=slots,
                roi_xyxy=list(roi) if roi else None, reason=str(error)))
    if groups:
        available = sum(c['status'] == 'available' for c in result['comparisons'])
        result['status'] = 'available' if available == len(groups) else 'partial' if available else 'unavailable'
        result.pop('reason')
    write(out / 'summary.json', result)
    return result

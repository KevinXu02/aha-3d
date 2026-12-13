"""Short, read-only or scratch operations for a running coverage worker."""
import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import mkdtemp

from aha3d.oss_config import geometry_feedback
from aha3d.io import read, write
from . import agent_tools, coverage_conversation, reconstruction_scripts as scripts, refinement_diagnostics
from .fixed_inputs import load_inputs


def _blender(config, name, spec, out, scene=None):
    path = out / (name + '.json')
    write(path, spec)
    job = scripts.launch(scripts.BUILTINS / (name + '.py'), path, out / name,
                         blender=config['runtime']['blender'], scene=scene)
    if job['returncode']:
        raise RuntimeError(f"{name} failed. See {job['log']}")
    return read(job['result'])


def inspect_objects(config, record, ids, out):
    page = _blender(config, 'scene_query', dict(root_ids=ids, fields=['bounds', 'transform'],
                    limit=sys.maxsize), out, scene=record['scene'])
    bounds = {}
    for part in page['objects']:
        lo, hi = part['bounds_world']
        item = bounds.setdefault(part['root_id'], dict(min=lo, max=hi, parts=0))
        item['parts'] += 1
        item['min'] = list(map(min, item['min'], lo))
        item['max'] = list(map(max, item['max'], hi))
    return dict(bounds_world=bounds, missing=sorted(set(ids)-bounds.keys()),
                parts=str(out/'scene_query/result.json'))


def check_contacts(config, candidate, ids, out):
    report = _blender(config, 'contact_report', dict(candidate=candidate, roots=ids), out)
    pairs = [{k: r[k] for k in ('code', 'endpoints', 'sampled_interior_depth_m') if k in r}
             for r in report['contacts']]
    support = {i: {k: row[k] for k in ('status','target','gap_m') if k in row}
               for i, row in report['support'].items()}
    return dict(contacts=pairs, support=support, missing=report['missing_roots'],
                discovery_issues=len(report['discovery_issues']), details=str(out/'contact_report/result.json'))


def measure_depth(config, data, candidate, ids, views, out, *, before=None):
    # Reuse the calibrated production ROI and common-ray comparison code. No host state is saved.
    request = dict(candidate=candidate, object_ids=ids, modalities=['signed_depth'], **views)
    if before:
        request.update(before=before, modalities=['xray', 'signed_depth', 'rgb'])
    elif 'slots' in views or len(views['per_object']) == len(ids):
        # With views resolved, only the CPU depth sampler is needed.
        config = dict(config, workbench_device='cpu')
    result = refinement_diagnostics.run(config, data, {}, request, out/'review', scripts.ROOT)['result']
    rows = {}
    for row in result['objects']:
        metrics = row['metrics']
        depth = []
        for view in metrics.get('depth', []):
            losses = view.get('losses') or {}
            values = {side: {k: loss[k] for k in ('mae','signed_bias','count') if k in loss}
                      for side, loss in losses.items() if side in ('before','after')}
            depth.append(dict(slots=view['slots'], **values) if values else
                         dict(slots=view['slots'], unavailable=view.get('reason') or view['status']))
        details = read(row['details'])
        rows[row['id']] = dict(depth=depth, roi=details.get('metric_roi_scopes', {}))
        if not depth:
            rows[row['id']]['unavailable'] = details['producers'].get('views', {}).get('reason', 'No usable depth views')
        if before:
            rows[row['id']].update(rgb_mse_delta={r['slot']:r.get('mse_delta') for r in metrics.get('rgb', [])},
                                   xray=row['xray'])
    return dict(objects=rows, images=result['images'], details=str(out/'review/diagnostics/result.json'))


def compare_candidate(config, data, candidate, record, script, ids, views, out):
    edit = dict(candidate=candidate, script_path=str(script.resolve()), edit_scope=dict(targets=ids))
    if 'slots' in views:
        edit['slots'] = views['slots']
    scratch = agent_tools.build(config, data, edit, out/'build', scripts.ROOT, previous=record)['candidate']
    result = measure_depth(config, data, scratch, ids, views, out, before=candidate)
    return dict(result, scratch_candidate=scratch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['inspect_objects','measure_depth','compare_candidate','check_contacts'])
    parser.add_argument('ids', nargs='*', help='Default to this worker’s assigned root IDs')
    parser.add_argument('--slots', nargs='+', type=int)
    parser.add_argument('--script', type=Path, help='Scratch build(ctx) script for compare_candidate')
    parser.add_argument('--candidate', type=Path, help='Override the active candidate, e.g. a scratch candidate.json')
    args = parser.parse_args()
    if bool(args.script) != (args.action == 'compare_candidate'):
        parser.error('Supply --script only and always for compare_candidate')
    context = Path(os.environ['AHA3D_WORKER_CONTEXT'])
    config = read(context)
    worker = context.parent.parent
    state = read(worker/'agent_state.json')
    candidate = str(args.candidate.resolve()) if args.candidate else state['active_candidate']
    ids = args.ids or state['coverage_assignment']
    data = load_inputs(config['frames'], config['cameras'])
    record = agent_tools.candidate(candidate, data)
    out = Path(mkdtemp(prefix=args.action + '_', dir=worker))
    if args.action == 'inspect_objects':
        result = inspect_objects(config, record, ids, out)
    elif args.action == 'check_contacts':
        result = check_contacts(config, candidate, ids, out)
    else:
        if args.slots:
            views = dict(slots=args.slots)
        else:
            # Reuse the worker's calibrated views instead of ranking the entire capture for each probe.
            assigned, _ = coverage_conversation.assignment_source_slots(config, state, data, record)
            count = geometry_feedback(config)['diagnostic_views_per_object']
            views = dict(per_object={i: dict(slots=assigned[i][:count]) for i in ids if assigned.get(i)})
        if args.action == 'measure_depth':
            result = measure_depth(config, data, candidate, ids, views, out)
        else:
            delivered = state.get('coverage_source_delivery', {}).get('decisions', {})
            config = dict(config, _worker_seen_sources=delivered.get('images', []))
            result = compare_candidate(config, data, candidate, record, args.script, ids, views, out)
    write(out/'result.json', dict(result, candidate=candidate, ids=ids, slots=args.slots))
    print(json.dumps(_brief(result), separators=(',', ':')))


def _brief(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, list):
        return [_brief(v) for v in value]
    if isinstance(value, dict):
        return {key: _brief(v) for key, v in value.items()}
    return value


if __name__ == '__main__':
    main()

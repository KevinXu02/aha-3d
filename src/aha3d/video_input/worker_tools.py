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
from .adaptive_tools import room_review, selected_slots


def _blender(config, name, spec, out, scene=None):
    path = out / (name + '.json')
    write(path, spec)
    job = scripts.launch(scripts.BUILTINS / (name + '.py'), path, out / name,
                         blender=config['runtime']['blender'], scene=scene)
    if job['returncode']:
        raise RuntimeError(f"{name} failed. See {job['log']}")
    return read(job['result'])


def inspect_bounds(config, record, ids, out):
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


def inspect_objects(config, data, candidate, ids, views, out, *, before=None, modalities=None):
    request = dict(candidate=candidate, object_ids=ids, before=before, **views)
    if modalities:
        request['modalities'] = modalities
    result = refinement_diagnostics.run(config, data, {}, request, out/'review', scripts.ROOT)['result']
    return dict(result, details=str(out/'review/diagnostics/result.json'))


def compare_candidate(config, data, candidate, record, script, ids, views, out, modalities):
    edit = dict(candidate=candidate, script_path=str(script.resolve()), edit_scope=dict(targets=ids))
    if 'slots' in views:
        edit['slots'] = views['slots']
    scratch = agent_tools.build(config, data, edit, out/'build', scripts.ROOT, previous=record)['candidate']
    result = inspect_objects(config, data, scratch, ids, views, out, before=candidate, modalities=modalities)
    return dict(result, before=candidate, scratch_candidate=scratch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['inspect_bounds','inspect_objects','measure_depth','compare_candidate','check_contacts','suggest_fit'])
    parser.add_argument('ids', nargs='*', help='Default to this worker’s assigned root IDs')
    parser.add_argument('--modalities', nargs='+', choices=['xray','signed_depth','rgb'])
    parser.add_argument('--slots', nargs='+', type=int)
    parser.add_argument('--script', type=Path, help='Scratch build(ctx) script for compare_candidate')
    parser.add_argument('--candidate', type=Path, help='Override the active candidate, e.g. a scratch candidate.json')
    args = parser.parse_args()
    if bool(args.script) != (args.action == 'compare_candidate'):
        parser.error('Supply --script only and always for compare_candidate')
    if args.slots and args.action not in ('inspect_objects', 'compare_candidate', 'measure_depth'):
        parser.error('--slots applies to inspect_objects, compare_candidate and measure_depth')
    if args.modalities and args.action not in ('inspect_objects', 'compare_candidate'):
        parser.error('--modalities applies to inspect_objects and compare_candidate')
    context = Path(os.environ['AHA3D_WORKER_CONTEXT'])
    config = read(context)
    worker = context.parent.parent
    state = read(worker/'agent_state.json')
    candidate = str(args.candidate.resolve()) if args.candidate else state['active_candidate']
    ids = args.ids or state['coverage_assignment']
    data = load_inputs(config['frames'], config['cameras'])
    record = agent_tools.candidate(candidate, data)
    out = Path(mkdtemp(prefix=args.action + '_', dir=worker))
    if args.action == 'inspect_bounds':
        result = inspect_bounds(config, record, ids, out)
    elif args.action == 'check_contacts':
        result = check_contacts(config, candidate, ids, out)
    elif args.action == 'suggest_fit':
        result = room_review(config, data, record, out).suggest_fit(ids)
    else:
        if args.slots:
            views = dict(slots=selected_slots(data, args.slots))
        else:
            # Reuse the worker's calibrated views instead of ranking the entire capture for each probe.
            assigned, _ = coverage_conversation.assignment_source_slots(config, state, data, record)
            count = geometry_feedback(config)['diagnostic_views_per_object']
            views = dict(per_object={i: dict(slots=assigned[i][:count]) for i in ids if assigned.get(i)})
        if args.action != 'compare_candidate':
            modes = ['signed_depth'] if args.action == 'measure_depth' else args.modalities
            result = inspect_objects(config, data, candidate, ids, views, out, modalities=modes)
        else:
            delivered = state.get('coverage_source_delivery', {}).get('decisions', {})
            config = dict(config, _worker_seen_sources=delivered.get('images', []))
            result = compare_candidate(config, data, candidate, record, args.script, ids, views, out, args.modalities)
    result.setdefault('candidate', candidate)
    write(out/'result.json', dict(result, ids=ids, slots=args.slots))
    from .tool_response import brief
    from aha3d.engine.evidence import pages
    message = brief(result)
    message.update(details=str(out/'result.json'), images=next(pages(result.get('images', [])), []),
                   image_count=len(result.get('images', [])))
    print(json.dumps(message, separators=(',', ':')))


if __name__ == '__main__':
    main()

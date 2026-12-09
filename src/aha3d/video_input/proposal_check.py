"""Self-check of a draft appearance proposal file, for the decision agent.

Runs, without applying anything, the checks the program runs on the same proposal and prints every failing
operation with its fix (aha3d.video_input.proposal_reference):

1. answer checks: the controller's validators of an answer (fixed.appearance.proposal_validator inside
   fixed_appearance.video_validator) and, for texture, fixed.texture_check on the stage input's inventory;
2. apply checks, per operation: the pixel-region conversion, mask normalization, source provenance and the
   recipe validation each keyframe group runs before Blender (appearance_refinement._apply);
3. the geometry preflight (texture_preflight_blender.py) in one CPU Blender process on the stage
   input scene: target lookup and planar_complete's plane from the operation's keyframe.

  PYTHONPATH=CODE/src PYTHON -m aha3d.video_input.proposal_check --work APPEARANCE_CONTROL --kind texture \
      --proposal DECISION/work/proposal.json [--correction-of texture_N | --after-failure N] [--out DIR]

Writes only to --out (default: the proposal's directory, selfcheck/). Exit 0: no problem; 1: problems; 2: error.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

from aha3d.io import read, write

ROOT = Path(__file__).resolve().parents[3]
PREFLIGHT = ROOT / 'src/aha3d/video_input/texture_preflight_blender.py'


def _context(work):
    work = Path(work).resolve()
    config, state = read(work / 'agent_config.json'), read(work / 'state.json')
    summary_path = work / 'fixed_summary.json'
    summary = read(summary_path) if summary_path.is_file() else {}
    frames = read(config['frames'])['frames']
    return work, config, state, summary, frames


def _scene(state, kind, override=None):
    """Stage input scene of KIND; before the lighting winner exists a lighting candidate stands in (same
    objects and material slots: lighting changes only lights, World and emitter strengths)."""
    if override:
        return 'given', str(Path(override).resolve())
    from aha3d.workflow import appearance_agent
    winners = state['agent'].get('winners', {})
    try:
        names = [appearance_agent.stage_input(state, kind)]
    except Exception:  # the lighting winner is not selected yet, or this stage already finished
        names = []
    if kind == 'texture':
        names.append(winners.get('lighting'))
    try:
        names.append(appearance_agent.stage_input(state, 'lighting'))
    except Exception:
        pass
    for name in [*names, 'original']:
        if name in state['candidates']:
            return name, state['candidates'][name]['scene']
    raise ValueError('No stage input scene found in state.json')


def _texture_inventory(work, config):
    """The stage input's object inventory texture_check uses (Stage.texture_inventory), read-only. A keyframe view
    with an inventory store saves it in stored form; read_inventory returns the full inventory either way."""
    from aha3d.appearance.inventory_store import read_inventory
    plan = read(config['keyframes'])
    view = work / 'views' / ('s%02d' % plan['lighting']['frames'][0]) / 'state.json'
    if not view.is_file():
        return None
    path = (read(view).get('baseline') or {}).get('inventory')
    return read_inventory(path) if path and Path(path).is_file() else None


def finding(stage, error, index=None, op=None):
    from aha3d.video_input.proposal_reference import fix_for
    row = dict(stage=stage, error=str(error)[:1200], fixes=fix_for(str(error)))
    if index is not None:
        op = op or {}
        source = op.get('source_texture') if isinstance(op.get('source_texture'), dict) else {}
        row.update(index=index, objects=op.get('objects'), source_material=op.get('source_material'),
                   mapping=source.get('mapping'), frame=op.get('frame'))
    return row


def answer_checks(text, kind, roots, frames, inventory, partial, *, object_inventory=None):
    """The controller's answer validation (exactly the validators a decision answer goes through)."""
    from aha3d.engine.appearance import proposal_validator
    from aha3d.video_input.fixed_appearance import video_validator
    inputs = SimpleNamespace(frames=frames)
    validate = video_validator(proposal_validator(kind, [] if partial else roots, allow_texture_skips=True),
                               inputs, inventory=inventory, object_inventory=object_inventory)
    try:
        checked = validate(dict(proposal_json=text))['proposal']
        rows = [finding('answer', row['error'], row['index'], row)
                for row in checked.get('invalid_material_operations', [])]
        if checked.get('missing_material_coverage'):
            rows.append(finding('answer', 'Main root material coverage missing: ' + str(checked['missing_material_coverage'])))
        return rows, checked
    except (ValueError, TypeError, KeyError) as exc:
        return [finding('answer', exc)], None


def texture_checks(proposal, inventory):
    from aha3d.engine import texture_check
    if inventory is None:
        return []
    ops = proposal.get('materials') or []
    return [finding('texture_check', p['message'], p['index'], ops[p['index']] if p['index'] < len(ops) else None)
            for p in texture_check.check(proposal, inventory)]


def _size(path, cache):
    if path not in cache:
        from PIL import Image
        with Image.open(path) as image:
            cache[path] = image.size
    return cache[path]


def apply_checks(proposal, kind, frames, scene, first_slot):
    """Per operation: what a keyframe group runs before Blender (appearance.apply + appearance_refinement._apply)."""
    from aha3d.appearance.appearance import validate_recipe
    from aha3d.workflow import appearance_refinement as refinement
    from aha3d.workflow.appearance_v3 import validate_diagnostic_names
    rows, sizes = [], {}
    with tempfile.TemporaryDirectory(prefix='selfcheck-') as folder:
        observations = Path(folder) / 'observations.json'
        write(observations, dict(proposal, materials=[]))
        budget = dict(authorization='self-check', history='self-check', prior_attempts=0, pass_index=1, additional_passes=2)
        recipe = dict(schema_version=1, enabled=True, source_scene=str(scene), observations=str(observations), budget=budget)
        if kind == 'lighting':
            groups = proposal.get('light_groups') or []
            try:
                validate_diagnostic_names(groups)
                validate_recipe(dict(recipe, source_image=frames[first_slot]['path'], preserve_lighting=False, materials=[],
                                     light_groups=groups, diagnostics=[g.get('id') for g in groups] + ['combined']))
            except (ValueError, TypeError, KeyError) as exc:
                rows.append(finding('apply', exc))
            return rows
        for index, original in enumerate(proposal.get('materials') or []):
            op = copy.deepcopy(original)
            try:
                if 'polyhaven' in op:
                    continue  # resolved to a downloaded bundle only when applied
                slot = op.pop('frame', None)
                photo = frames[slot]['path'] if isinstance(op.get('source_texture'), dict) else frames[first_slot]['path']
                if isinstance(op.get('source_texture'), dict):
                    op['source_texture']['image'] = photo
                elif 'source_texture' in op:
                    raise ValueError('source_texture must be an object')
                size = _size(photo, sizes)
                ops, _ = refinement.pixel_regions_to_bounds([op], size)
                ops, _ = refinement.normalize_masks(ops, size)
                ops, _ = refinement.normalize_source_provenance(ops, photo, budget['authorization'])
                validate_recipe(dict(recipe, source_image=photo, preserve_lighting=True, materials=ops, light_groups=[],
                                     diagnostics=[], skip_failed_operations=True))
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                rows.append(finding('apply', exc, index, original))
    return rows


def preflight(proposal, frames, scene, blender, out):
    """The committed geometry preflight in one CPU Blender process: {index: error} and seconds."""
    ops = proposal.get('materials') or []
    spec = dict(out=str(out / 'preflight.json'), operations=[
        dict(index=i, frame=frames[op['frame']]['timeline_frame'] if isinstance(op.get('source_texture'), dict)
             and type(op.get('frame')) is int and 0 <= op['frame'] < len(frames) else None,
             op={k: v for k, v in op.items() if k != 'frame'}) for i, op in enumerate(ops)])
    write(out / 'preflight_spec.json', spec)
    (out / 'preflight.json').unlink(missing_ok=True)
    command = [blender, '-b', str(scene), '-t', '8', '--python-exit-code', '1', '--python', str(PREFLIGHT), '--',
               str(out / 'preflight_spec.json')]
    started = time.monotonic()
    with open(out / 'preflight.log', 'w') as stream:
        code = subprocess.run(command, cwd=str(ROOT), stdout=stream, stderr=subprocess.STDOUT, timeout=1800,
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(ROOT / 'src'))).returncode
    seconds = time.monotonic() - started
    if code or not (out / 'preflight.json').is_file():
        raise RuntimeError('preflight exited %d; see %s' % (code, out / 'preflight.log'))
    return read(out / 'preflight.json'), seconds


def run(work, proposal_path, *, kind=None, correction_of=None, after_failure=None, scene=None, out=None,
        blender=None, use_blender=True):
    """The self-check report (also written to OUT/selfcheck.json)."""
    from aha3d.video_input.appearance_decisions import merge_failed, object_roots
    work, config, state, summary, frames = _context(work)
    proposal_path = Path(proposal_path).resolve()
    out = Path(out).resolve() if out else proposal_path.parent / 'selfcheck'
    out.mkdir(parents=True, exist_ok=True)
    report = dict(proposal=str(proposal_path), work=str(work), out=str(out), findings=[], operations=None)
    text = proposal_path.read_text()
    try:
        proposal = json.loads(text)
    except ValueError as exc:
        report['findings'].append(finding('json', 'proposal_json is not valid JSON: %s' % exc))
        return _finish(report, out)
    if not isinstance(proposal, dict):
        report['findings'].append(finding('json', 'The proposal file must hold one JSON object'))
        return _finish(report, out)
    kind = kind or ('lighting' if proposal.get('light_groups') and not proposal.get('materials') else 'texture')
    inventory = read(summary['compact_inventory']) if summary.get('compact_inventory') else None
    if after_failure:
        failed = read(work / 'fixed' / ('texture_%d_proposal.json' % int(after_failure)))
        proposal, report['merge'] = merge_failed(failed, proposal, object_roots(inventory))
        text = json.dumps(proposal)
        write(out / 'merged_proposal.json', proposal)
        report['merged_proposal'] = str(out / 'merged_proposal.json')
    roots = summary.get('roots') or []
    stage_name, scene_path = _scene(state, kind, scene)
    report.update(kind=kind, stage_input=stage_name, scene=scene_path,
                  operations=len(proposal.get('materials') or []), light_groups=len(proposal.get('light_groups') or []),
                  mode='correction of %s' % correction_of if correction_of else
                  'merged with failed apply texture_%s' % after_failure if after_failure else 'full proposal')
    incumbent = correction_of or proposal.get('correction_of')
    check_texture = kind == 'texture' and config.get('texture_check', True)
    texture_inventory = _texture_inventory(work, config) if check_texture else None
    rows, checked = answer_checks(text, kind, roots, frames, inventory, bool(incumbent),
                                  object_inventory=(texture_inventory or {}).get('objects'))
    report['findings'] += rows
    target = checked or proposal
    if check_texture:
        report['findings'] += texture_checks(target, texture_inventory)
    plan = read(config['keyframes'])
    report['findings'] += apply_checks(target, kind, frames, scene_path, plan['lighting']['frames'][0])
    if kind == 'texture' and use_blender and target.get('materials'):
        blender = blender or config['runtime']['blender']
        try:
            errors, seconds = preflight(target, frames, scene_path, blender, out)
            report['preflight_seconds'] = round(seconds, 1)
            ops = target['materials']
            report['findings'] += [finding('preflight', e, int(i), ops[int(i)]) for i, e in
                                   sorted(errors.items(), key=lambda x: int(x[0]))]
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            report['preflight_error'] = str(exc)
    return _finish(report, out)


def _finish(report, out):
    report['ok'] = not report['findings'] and not report.get('preflight_error')
    write(out / 'selfcheck.json', report)
    return report


LABELS = dict(json='JSON', answer='ANSWER CHECK', texture_check='TEXTURE CHECK', apply='APPLY CHECK',
              preflight='GEOMETRY PREFLIGHT')


def render(report):
    lines = ['SELF-CHECK %s (%s; %s operations, %s light groups; stage input %s)' % (
        report['proposal'], report.get('mode', ''), report.get('operations'), report.get('light_groups'),
        report.get('stage_input'))]
    if report.get('merge'):
        merge = report['merge']
        lines.append('merged with the failed proposal: redone roots %s; kept %d, dropped %s, trimmed %s, added %d -> %s' % (
            merge['redone_roots'], merge['kept_operations'], merge['dropped_operations'], merge['trimmed_operations'],
            merge['added_operations'], report.get('merged_proposal')))
    if 'preflight_seconds' in report:
        lines.append('geometry preflight ran in %.1f s' % report['preflight_seconds'])
    if report.get('preflight_error'):
        lines.append('GEOMETRY PREFLIGHT COULD NOT RUN: ' + report['preflight_error'])
    for row in report['findings']:
        head = LABELS.get(row['stage'], row['stage'])
        if 'index' in row:
            head += ' materials[%d] objects=%s source_material=%s mapping=%s frame=%s' % (
                row['index'], json.dumps(row.get('objects')), json.dumps(row.get('source_material')), row.get('mapping'),
                row.get('frame'))
        lines.append(head)
        lines.append('  error: ' + row['error'])
        for fix in row['fixes']:
            lines.append('  fix: ' + fix)
    lines.append('RESULT: ' + ('OK, no problem found' if report['ok'] else '%d problem(s); fix them before answering' %
                               (len(report['findings']) + bool(report.get('preflight_error')))))
    lines.append('report: %s' % (Path(report['out']) / 'selfcheck.json'))
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--work', required=True, help='the appearance_control directory of the run')
    parser.add_argument('--proposal', required=True, help='draft proposal JSON file')
    parser.add_argument('--kind', choices=('texture', 'lighting'))
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--correction-of', help='a partial correction of this texture candidate (redone roots only)')
    group.add_argument('--after-failure', type=int, help='a correction after failed texture apply N: merged with its proposal')
    parser.add_argument('--scene', help='stage input scene override')
    parser.add_argument('--out', help='output directory (default: PROPOSAL_DIR/selfcheck)')
    parser.add_argument('--blender', help='Blender executable (default: the run configuration)')
    parser.add_argument('--no-blender', action='store_true', help='skip the geometry preflight')
    args = parser.parse_args(argv)
    try:
        report = run(args.work, args.proposal, kind=args.kind, correction_of=args.correction_of,
                     after_failure=args.after_failure, scene=args.scene, out=args.out, blender=args.blender,
                     use_blender=not args.no_blender)
    except (OSError, ValueError, KeyError) as exc:
        print('SELF-CHECK ERROR: %s: %s' % (type(exc).__name__, exc))
        return 2
    print(render(report))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())

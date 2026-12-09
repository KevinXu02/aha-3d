"""Compare an original parent with the final saved candidate, without rendering.

This is a geometry/pose/visibility ledger input, not a fidelity or appearance
check. Both arms call the same CPU-only producer with the same source views.
"""
from collections.abc import Mapping
import os
from pathlib import Path
import subprocess

from aha3d.io import file_record, read, write
from aha3d.video_input import adaptive_tools, agent_tools
from aha3d.video_input.geometry_support.feedback import coverage_slots

HERE = Path(__file__).resolve().parent


def _candidate(value, data):
    path = None
    if isinstance(value, Mapping):
        record = dict(value)
        if (record.get('source') != data.binding
                or file_record(record['scene']) != record['scene_file']
                or file_record(record['camera']) != record['camera_file']):
            raise ValueError('Change comparison candidate source/scene/camera changed')
    else:
        path = str(Path(value).resolve())
        record = agent_tools.candidate(path, data)
    if not isinstance(record.get('candidate_id'), str) or not record['candidate_id']:
        raise ValueError('Change comparison needs a saved candidate ID')
    return dict(candidate=path, candidate_file=file_record(path) if path else None,
                candidate_id=record['candidate_id'], scene=str(Path(record['scene']).resolve()),
                scene_file=file_record(record['scene']), camera=str(Path(record['camera']).resolve()),
                camera_file=file_record(record['camera']))


def _unchanged_inputs(records):
    for record in records:
        for field in ('scene', 'camera', 'candidate'):
            if record.get(field) and file_record(record[field]) != record[field + '_file']:
                raise ValueError('Comparison input changed while reading: ' + record[field])


def compare(config, data, before_candidate, after_candidate, out, root, shell_ids, slots=None):
    """Return actual original-parent -> final-candidate changes and neighbors.

    ``changed_ids`` includes additions/removals; ``modified_ids`` is their
    intersection-only counterpart. Neighbor tests use the union of world
    proximity and projected overlap, deliberately allowing over-invalidation.
    A changed/missing protected shell raises after preserving the full report.
    Use a distinct output for every comparison, including failed attempts.
    """
    before, after = _candidate(before_candidate, data), _candidate(after_candidate, data)
    shell_ids = list(shell_ids)
    if (any(not isinstance(i, str) or not i for i in shell_ids)
            or len(set(shell_ids)) != len(shell_ids)):
        raise ValueError('Provide distinct protected shell IDs')
    slots = coverage_slots(data, config) if slots is None else slots
    slots = adaptive_tools.selected_slots(data, slots)
    margin = float(config.get('scope_change_neighbor_margin', 0.10))
    pixels = float(config.get('scope_change_projection_margin_px', 2.0))
    if not (0 <= margin < float('inf') and 0 <= pixels < float('inf')):
        raise ValueError('Neighbor margins must be finite and nonnegative')
    root, out = Path(root).resolve(), Path(out).resolve()
    request = dict(before=before, after=after, shell_ids=sorted(shell_ids), size=list(data.size),
                   views=adaptive_tools.views(data, slots), world_margin=margin,
                   projection_margin_px=pixels, source=data.binding,
                   producer=dict(path=str(HERE / 'changes_blender.py'),
                                 file=file_record(HERE / 'changes_blender.py')),
                   geometry_producer=dict(path=str(HERE / 'shell_runner.py'),
                       file=file_record(HERE / 'shell_runner.py')))
    report_path = out / 'worker.json'
    if out.exists():
        if not (out / 'request.json').is_file() or read(out / 'request.json') != request:
            raise ValueError('Change comparison output belongs to another binding; use a distinct output')
        if not report_path.is_file():
            raise ValueError('Incomplete change comparison preserved; use a distinct output')
    else:
        out.mkdir(parents=True, exist_ok=False)
        write(out / 'request.json', request)
        runtime = config['runtime']
        command = [str(runtime['blender']), '--background', '--factory-startup',
                   '-t', str(runtime.get('threads', 4)), '--disable-autoexec',
                   '--python-exit-code', '1', '-P', str(HERE / 'changes_blender.py'),
                   '--', str(out / 'request.json'), str(out)]
        log = out / 'blender.log'
        write(out / 'launch.json', dict(command=command, mode='CPU-only; no GPU lock',
                                       CUDA_VISIBLE_DEVICES=''))
        from aha3d.video_input.geometry_review import process
        process(command,log,timeout=config.get('blender_timeout',2400),
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(root/'src')))
        if not report_path.is_file():
            raise RuntimeError('Change comparison produced no report; see ' + str(log))
    _unchanged_inputs((before, after))
    result = read(report_path)
    if not result['ownership_valid']:
        raise ValueError('Unowned renderable geometry changed: %s; report %s' %
                         (result['changed_unowned_objects'], report_path))
    if not result['shell_unchanged']:
        raise ValueError('Protected shell changed or missing: %s; report %s' %
                         (result['changed_shell_ids'], report_path))
    compact = {key: value for key, value in result.items() if key != 'projected_bboxes'}
    return dict(compact, report=str(report_path), request=str(out / 'request.json'))

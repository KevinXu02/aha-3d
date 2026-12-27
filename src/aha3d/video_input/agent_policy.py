"""Explicit shell and refinement policies for the shared geometry controller."""
from pathlib import Path

from aha3d.io import file_record, read, write
from aha3d.oss_config import DEFAULT_HARNESS, DEFAULT_PARALLEL_WORKERS

MUTATIONS = frozenset(('create_scene', 'edit_scene', 'apply_pose_fit', 'adopt_scene'))
OBJECT_COVERAGE_LEVELS = ('all', 'main')


def object_coverage(config):
    """Object detail scope: 'all' (all visible small objects) or 'main' (major/obvious furniture)."""
    level = config.get('object_coverage', 'all')
    if level not in OBJECT_COVERAGE_LEVELS:
        raise ValueError('object_coverage must be one of: ' + ', '.join(OBJECT_COVERAGE_LEVELS))
    return level


def geometry_model(config):
    """Model owning construction, inspection and refinement."""
    model = config.get('model')
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise ValueError('Geometry model must be a nonempty model ID')
    return model


def preparation_settings(config):
    """Inventory and shell fitting use the same agent settings."""
    model = geometry_model(config)
    harness = config.get('harness', DEFAULT_HARNESS)
    shell = shell_options(config) or {}
    selected_harness = shell.get('harness', harness)
    selected = shell.get('model', model if selected_harness == harness else None)
    if selected is not None and (not isinstance(selected, str) or not selected.strip()):
        raise ValueError('Preparation model must be a nonempty model ID')
    if config.get('geometry_agent_mode') == 'shared' and (selected_harness, selected) != (harness, model):
        raise ValueError('Shared preparation and geometry require the same harness and model')
    return dict(config, harness=selected_harness, shell_model=selected)


def supplied_images(state):
    """Only completed turns in this conversation establish prior image delivery."""
    if not state.get('thread'):
        return set()
    return {row['path'] for call in state['calls'] if call['status'] in ('validated', 'rejected')
            if call.get('session_id', state['thread']) == state['thread'] for row in call['images']}


def shell_options(config):
    options = config.get('shell_stage')
    if options is None:
        return None
    if not isinstance(options, dict) or type(options.get('enabled')) is not bool:
        raise ValueError('shell_stage requires an explicit boolean enabled')
    if not options['enabled'] and options.get('record'):
        raise ValueError('Disabled shell_stage cannot use a shell record')
    return options


def prepare_shell(config, data, out, root, thread=None):
    options = shell_options(config)
    if not options or not options['enabled']:
        return None
    if config.get('reference_source', 'pi3x') != 'pi3x':
        raise ValueError('Agent shell preparation requires predicted Pi3X reference, never evaluation sensor depth')
    if not config.get('reference'):
        raise ValueError('shell_stage requires the saved predicted reference')
    from aha3d.video_input import shell_fit
    from aha3d.video_input.geometry_support import structure
    base = preparation_settings(config)
    cached = options.get('record')
    if cached:
        path = Path(cached).resolve()
        binding = read(path.parent / 'binding.json')
        shell_fit.check_shell_inputs(config, data, binding)
        record = read(path)
        if not Path(record['path']).resolve().is_relative_to(path.parent):
            raise ValueError('Cached shell layout leaves its bound preparation directory')
        structure.check_corrections(structure.accepted_layout(record), config)
        write(Path(out) / 'cache_reuse.json', dict(record=str(path), record_file=file_record(path),
            preparation_binding=str(path.parent / 'binding.json'),
            binding_file=file_record(path.parent / 'binding.json'),
            source=data.binding, reference=binding['reference'], prepared_model=binding.get('model'),
            prepared_effort=binding.get('effort'), requested_model=base['shell_model'],
            requested_effort=structure.effort(config, 'd0_shell_review_00' if binding.get('mode') == 'prepared_shell_repair'
                                              else 'd0_shell_layout'),
            prepared_review_effort=binding.get('review_effort', binding.get('effort')),
            requested_review_effort=structure.effort(config, 'd0_shell_review_00'),
            policy='Explicit reviewed cache reuse; no new shell model call'))
        return record
    if options.get('repair_seed'):
        from aha3d.video_input.geometry_support import structure_repair
        base['_shell_decision_prefix'] = 'shell_agent_override_01_'
        return structure_repair.run(base, data, out, root, seed=options['repair_seed'], thread=thread)

    attempts = options.get('recovery_attempts', 0)
    if type(attempts) is not int or not 0 <= attempts <= 2:
        raise ValueError('Shell recovery_attempts must be 0, 1 or 2')
    findings = []
    for attempt in range(attempts + 1):
        directory = Path(out) if attempt == 0 else Path(out) / ('recovery_%02d' % attempt)
        current = base if attempt == 0 else dict(base,
            structure_recovery_findings=findings, structure_seed=None, structure_mask_seed=None,
            structure_layout_seed=None, _shell_decision_prefix='shell_recovery_%02d_' % attempt)
        try:
            return structure.prepare(current, data, directory, root, thread=thread)
        except ValueError:
            status = directory / 'shell_validation/result.json'
            if attempt == attempts or not status.exists() or read(status).get('status') != 'blocked':
                raise
            record = read(status)
            decision = read(record['decision'])
            findings.append(dict(attempt=attempt, status=str(status),
                findings=decision['findings'], limitations=decision.get('limitations', [])))
            write(Path(out) / 'recovery_history.json', findings)
    raise RuntimeError('Unreachable shell recovery state')


def refinement_limit(config):
    limit=config.get('max_refinement_rounds')
    if limit is not None and (type(limit) is not int or limit<0):
        raise ValueError('max_refinement_rounds is a nonnegative episode limit')
    return limit


def at_cap(config,state):
    from . import refinement_session as session
    s=session.initialize(state);limit=refinement_limit(config)
    return bool(state.get('candidates')) and limit is not None and s['active_episode'] is None and len(s['episodes'])>=limit


def prompt(config,state, *, material_return=False):
    boundary = ("Stop at the target room's shell and doorway, archway and window planes, including openings, frames, "
                "glazing and room-side fixtures but excluding objects and architecture beyond unless explicitly requested.")
    if state.get('coverage_assignment'):
        return f'\n{boundary} For existing objects, edit only assigned nonstructural roots. Record inventory corrections in disposition reasons.'
    scope = ('Model every visible object. Before closing, scan matched RGB by region for omissions under furniture, '
             'on tops, shelves, walls and floors. Register and repair missed items.' if object_coverage(config)=='all'
             else 'Focus on structure, major furniture, appliances and fixtures.')
    mode = (f"Choose up to {config.get('parallel_workers', DEFAULT_PARALLEL_WORKERS)} zones. "
            'Handle one directly or dispatch and check merged seams.' if config.get('coverage_mode')=='parallel'
            else 'Close assigned groups yourself with update_coverage.')
    rounds = 'Use remaining episodes for material feedback.' if material_return else 'Complete all configured episodes.'
    return f"\nObject coverage is {object_coverage(config)}. {boundary} {scope} {mode} {rounds} Round limit {config.get('max_refinement_rounds')}."

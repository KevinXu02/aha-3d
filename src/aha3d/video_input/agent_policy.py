"""Explicit shell and refinement policies for the shared geometry controller."""
from pathlib import Path

from aha3d.io import file_record, read, write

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
    model = config.get('model', 'gpt-6-astra')
    if not isinstance(model, str) or not model.strip():
        raise ValueError('Geometry model must be a nonempty model ID')
    return model


def preparation_model(config):
    model = geometry_model(config)
    shell = shell_options(config)
    selected = (shell.get('model') or model) if shell else model
    if not isinstance(selected, str) or not selected.strip():
        raise ValueError('Preparation model must be a nonempty model ID')
    if config.get('geometry_agent_mode', 'separate') == 'shared' and selected != model:
        raise ValueError('shell_stage.model must match geometry model in the shared conversation')
    return selected


def supplied_images(state):
    """Only completed turns in this conversation establish prior image delivery."""
    if not state.get('thread'):
        return set()
    return {row['path'] for call in state['calls'] if call['status'] in ('validated', 'rejected')
            for row in call['images']}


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
    from aha3d.video_input.geometry_support import structure
    cached = options.get('record')
    if cached:
        path = Path(cached).resolve()
        binding = read(path.parent / 'binding.json')
        expected = dict(path=config['reference'], file=file_record(config['reference']))
        if binding.get('source') != data.binding or binding.get('reference') != expected:
            raise ValueError('Cached shell source/reference binding differs')
        record = read(path)
        if not Path(record['path']).resolve().is_relative_to(path.parent):
            raise ValueError('Cached shell layout leaves its bound preparation directory')
        structure.check_corrections(structure.accepted_layout(record), config)
        write(Path(out) / 'cache_reuse.json', dict(record=str(path), record_file=file_record(path),
            preparation_binding=str(path.parent / 'binding.json'),
            binding_file=file_record(path.parent / 'binding.json'),
            source=data.binding, reference=expected, prepared_model=binding.get('model'),
            prepared_effort=binding.get('effort'), requested_model=preparation_model(config),
            requested_effort=structure.effort(config, 'd0_shell_review_00' if binding.get('mode') == 'prepared_shell_repair'
                                              else 'd0_shell_layout'),
            prepared_review_effort=binding.get('review_effort', binding.get('effort')),
            requested_review_effort=structure.effort(config, 'd0_shell_review_00'),
            policy='Explicit reviewed cache reuse; no new shell model call'))
        return record
    base = dict(config, shell_model=preparation_model(config))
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
    from . import refinement_session as session
    coverage = object_coverage(config)
    coverage_rule = (
        'Object coverage is all: reconstruct every visible physical object in the source views, '
        'including tabletop, shelf, wall and floor small objects, with no visible objects omitted. '
        'After closing the coverage queue and before ending the episode or calling finish, scan '
        'matched source and render previews by region, requesting close-up crops as needed. Check '
        'under desks/furniture, floor corners/clutter, and furniture/piano/desk tops — and add any '
        'evidenced missed small objects with update_inventory and edit_scene in the current episode. '
        if coverage == 'all' else
        'Object coverage is main: focus on room structure, architectural openings, major/obvious '
        'furniture, large appliances and prominent fixtures; skip incidental tiny clutter and minor '
        'tabletop/floor accessories. '
    )
    if (config.get('coverage_mode') == 'parallel' and config.get('object_coverage') == 'all'
            and not state.get('coverage_assignment')):
        coverage_rule += (
            'After coverage waves merge, review matched source and render views room-wide for omissions and seams '
            'before cleanup edits. Check distant backgrounds, floor corners, under furniture and furniture tops, '
            'requesting close-up crops as needed. Register all currently evidenced omissions together in one '
            'update_inventory call. For new observations, omit model_root_ids when the intended authored root '
            'has the same ID (default identity mapping). Supply explicit mappings only when IDs differ. '
            'Batch compatible additions and repairs into one edit_scene with a complete executable script and '
            'corresponding add_objects. Dispatch independent eligible groups through dispatch_coverage when available. '
            'After editing, call update_inventory again only if mappings, observations or uncertainties changed. '
            'Verify the resulting candidate and address any newly evidenced omissions or regressions before ending refinement. '
        )
    rounds = ('Use remaining episodes for material feedback if needed. ' if material_return else
              '' if state.get('coverage_assignment') or not config.get('max_refinement_rounds') else
              'Complete all configured rounds. After end_refinement, begin the next round on the retained candidate. '
              'Review the reopened coverage groups before closing the next episode. ')
    return ('\nReconstruct the observed room as closely as supported across source views. '
            'When rendering your own inspection images, limit the shorter side to 720 pixels. '
            + coverage_rule + rounds
            +('Use one persistent author with scripts and evidence tools; spawn no subagents yourself. Host-run dispatch_coverage '
              'workers handle batches, including seams and reopened roots. Direct group closure with update_coverage '
              'with dispositions and close:true is allowed when one open group or at most 15 unprocessed roots remain. '
              'After at least one group advances (or the queue is exhausted) and review is complete, '
              'a non-final episode may end with remaining coverage in the reason. '
              'Close or dispatch all remaining target groups before ending the final episode, or use stop_partial. ' if config.get('coverage_mode') == 'parallel' else
              'Use one persistent author with scripts and evidence tools; no subagents. Close coverage groups yourself with update_coverage. ')+
            'Recheck furniture silhouettes and dimensions against source/X-ray and signed depth even with good contact. '
            'Inspect RGB or depth regressions before marking a repair fixed. '
            'For dense groups on desks, counters or other furniture tops, inspect preview_compare on the best close-up view '
            'and contact_report for the group; fix or record deferred dispositions for severe penetrations, overhangs and gaps before calling update_coverage(close=true). '
            'Preserve frozen cameras/evaluation alignment. Workbench RGB and predicted depth '
            'are diagnostics, not official scores or GT. Select candidates explicitly and report '
            'remaining issues. Repair accounting: '+str(session.summary(state))+
            '; max_refinement_rounds='+str(config.get('max_refinement_rounds')))

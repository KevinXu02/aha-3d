"""Default appearance refinement: one closed-loop material/lighting agent (`default_appearance_agent`).

The agent reviews source photos and renders, applies texture and lighting proposals, and
selects the scene. The program fits per-material brightness gains and tests the joint result.
Lighting runs first, then texture, then the joint fit on the texture winner. Experimental config
`selection_metric: clip_only` shows the agent CLIP cosine only and keeps the joint fit when
whole-image CLIP cosine rises (the benchmark's n_clip is 1 - that cosine); LPIPS is not used.
`run --resume THREAD` starts the loop inside an existing (geometry author) thread.

  python -m aha3d.workflow.appearance_agent --work WORK status|apply|fit|compare|select|finalize ...
  python -m aha3d.workflow.appearance_agent run --config CONFIG --out OUT [--model M] [--resume THREAD]
"""
import argparse
import copy
import json
import os
from pathlib import Path

from aha3d.appearance.appearance import validate_color_lock, validate_procedural_operation
from aha3d.io import digest, now, read, signature, write
from aha3d.core import author_defaults, process as shared
from aha3d.preview_size import preview_size
from aha3d.workflow import appearance_refinement as base, appearance_selection as selection, appearance_v3 as v3

JOINT_RULE = ('joint_fit_0 replaces the texture winner only when its whole-image LPIPS is lower '
              'and its whole-image CLIP cosine is not lower')
PROFILE = dict(v3.PROFILE, id='default_appearance_agent', model='gpt-6.1-sol', reasoning_effort='high', control='single_agent',
               max_joint_passes=0, max_optimization_calls=3, joint_selection=JOINT_RULE)
STAGE = 'material_lighting'
STAGES = ('lighting', 'texture', 'joint')
METRICS = ('clip_lpips', 'clip_only')
CLIP_JOINT_RULE = 'joint_fit_0 replaces the texture winner only when its whole-image CLIP cosine is higher'
# Stages with agent proposals and selections; the joint winner comes from program_joint.
BUDGET = {kind: PROFILE['max_%s_passes' % kind] for kind in ('texture', 'lighting')}
MAX_APPLIES = PROFILE['max_optimization_calls']
# A pipeline retry may continue an interrupted agent thread this many times.
MAX_CONTINUATIONS = 2


class AgentError(ValueError):
    pass


def selection_metric(state):
    return (state.get('agent') or {}).get('selection_metric', 'clip_lpips')


def joint_rule(metric='clip_lpips'):
    return CLIP_JOINT_RULE if metric == 'clip_only' else JOINT_RULE


def _identity(root):
    identity = base.method_identity(root)
    identity['profile'] = dict(PROFILE)
    identity['method_signature'] = signature(dict(profile=identity['profile'], code=identity['code']))
    return identity


def _load(work):
    work = Path(work).resolve()
    config, state = read(work / 'agent_config.json'), read(work / 'state.json')
    root = Path(config['code_root'])
    if _identity(root) != state['identity']:
        raise AgentError('Frozen appearance code changed since init')
    base._assert_claim(config, work)
    return root, config, state


def _save(config, state):
    v3.save(config, state)


def _roots(root, config, state, name, scene):
    _, compact, _ = base._inventory(root, config, state, name, scene)
    return sorted(read(compact)['roots']), compact


def _candidate_images(root, config, state, name):
    item = state['candidates'][name]['item']
    inventory, _, _ = base._inventory(root, config, state, 'candidate_' + name, item['scene'])
    return base._images(config, inventory, item['render'], name)


def _metrics(root, config, state, options, incumbent):
    agent = state['agent']
    agent['compares'] = agent.get('compares', 0) + 1
    phase = 'agent_compare_%02d' % agent['compares']
    metric = v3.metric_packet(root, config, state, phase, options, incumbent)
    values = read(metric['path'])['values']
    clip_only = selection_metric(state) == 'clip_only'
    summary = {name: {region: [None if row.get('clip_cosine') is None else round(row['clip_cosine'], 4)] if clip_only else
                               [None if row.get('clip_cosine') is None else round(row['clip_cosine'], 4),
                                None if row.get('lpips') is None else round(row['lpips'], 4)]
                      for region, row in values[name].items() if row.get('available')} for name in options}
    agent['last_metrics'] = dict(phase=phase, options=options, incumbent=incumbent, path=metric['path'], sha256=metric['sha256'])
    return summary, metric


def _report(root, config, state, created, incumbent):
    options = list(dict.fromkeys([incumbent, *created]))
    summary, _ = _metrics(root, config, state, options, incumbent)
    return dict(incumbent=incumbent, candidates={name: dict(images=_candidate_images(root, config, state, name)[1:])
                                                 for name in created},
                metrics_clip_lpips=summary, note=('[clip_cosine higher better] per region (LPIPS not used in this run); '
                if selection_metric(state) == 'clip_only' else '[clip_cosine higher better, lpips lower better] per region; ') +
                '__full__ is the whole image. Open only images you have not seen yet.')


def stage_input(state, kind):
    winners = state['agent']['winners']
    index = STAGES.index(kind)
    for earlier in STAGES[:index]:
        if earlier not in winners:
            raise AgentError('Select the %s winner before %s work' % (earlier, kind))
    if kind in winners:
        raise AgentError(kind + ' winner already selected')
    return 'original' if index == 0 else winners[STAGES[index - 1]]


def check_apply_budget(state, kind):
    if kind not in BUDGET:
        raise AgentError('The joint stage takes no proposals; the program fits it after select texture (%s)' % joint_rule())
    applied = state['agent']['applied']
    if applied[kind] >= BUDGET[kind] or sum(applied.values()) >= MAX_APPLIES:
        raise AgentError('%s proposal allowance exhausted (%d per stage, %d total)' % (kind, BUDGET[kind], MAX_APPLIES))


def validate_proposal(proposal, kind, roots, *, allow_texture_skips=False):
    """The v3 checks on a model proposal, applied to the agent's proposal file."""
    if not isinstance(proposal, dict) or not str(proposal.get('observations', '')).strip():
        raise AgentError('Proposal needs concrete source observations')
    value = dict(proposal)
    local_skips = kind == 'texture' and allow_texture_skips
    for key in ('materials', 'light_groups', 'material_coverage', 'material_responses'):
        value.setdefault(key, [])
        if local_skips and key == 'material_coverage' and isinstance(value[key], list):
            coverage, skipped = [], list(value.get('invalid_material_coverage', []))
            for index, row in enumerate(value[key]):
                if (isinstance(row, dict) and isinstance(row.get('root'), str) and row['root'].strip()
                        and isinstance(row.get('reason'), str) and row['reason'].strip()):
                    coverage.append(row)
                else:
                    skipped.append(dict(index=index, error='material_coverage row requires a root and reason'))
            value[key] = coverage
            if skipped:
                value['invalid_material_coverage'] = skipped
        if not isinstance(value[key], list) or any(not isinstance(x, dict) for x in value[key]):
            raise AgentError(key + ' must be an array of objects')
    json.dumps(value, allow_nan=False)
    if kind == 'texture' and ((not value['materials'] and not local_skips) or value['light_groups'] or value['material_responses']):
        raise AgentError('Texture proposal requires materials only')
    if kind == 'lighting' and (value['materials'] or not value['light_groups'] or value['material_responses']):
        raise AgentError('Lighting proposal requires light groups only')
    for op in value['materials']:
        try:
            validate_color_lock(op)
            if 'procedural' in op:
                validate_procedural_operation(op)
        except ValueError as exc:
            raise AgentError(str(exc)) from exc
        spec = op.get('source_texture')
        if isinstance(spec, dict) and ('bounds' in spec or 'fill_bounds' in spec):
            raise AgentError('source_texture takes crop_px (box_repeat), mask_px and fill_crop_px (camera) as [x0,y0,x1,y1] '
                             'top-left source pixels, not bounds')
    covered = {x.get('root') for x in value['material_coverage'] if x.get('reason')}
    missing = sorted(set(roots) - covered)
    if missing:
        if not local_skips:
            raise AgentError('Main root material coverage missing: ' + str(missing))
        value['missing_material_coverage'] = missing
    elif local_skips and roots:
        value.pop('missing_material_coverage', None)
    v3.validate_diagnostic_names(value['light_groups'])
    return value


def _evidence(state, images, *, final=False):
    """Optional delivery telemetry; selection never requires image-tool receipts."""
    if final and state['agent'].get('final_review'):
        from aha3d.engine.decision import attached_evidence
        review = state['agent']['final_review']
        return attached_evidence(review['thread_id'], images, review['started_at'])
    attached = state['agent'].get('evidence') == 'attached'
    thread = state['agent'].get('thread') if attached else os.environ.get('CODEX_THREAD_ID') or state['agent'].get('thread')
    images = list(dict.fromkeys(map(str, images)))
    if attached:
        from aha3d.engine.decision import attached_evidence
        return attached_evidence(thread, images, state['agent'].get('started_at'))
    return shared.session_image_evidence(thread, images, state['agent'].get('started_at'))


def review_photo(config):
    """The photo shown to the model; fitting and scores always use config['source_image']."""
    photo = Path(config['work_dir']) / 'review_photo.png' if config.get('work_dir') else None
    return str(photo) if photo and photo.exists() else config['source_image']


def _started(work):
    return (Path(work) / 'state.json').exists() and bool(read(Path(work) / 'state.json').get('agent', {}).get('started_at'))


def init(config, out, root):
    config, out, root = copy.deepcopy(config), Path(out).resolve(), Path(root).resolve()
    work = Path(config.get('work_dir') or out / 'appearance_control').resolve()
    config.update(work_dir=str(work), code_root=str(root), source_image=str(Path(config['source_image']).resolve()),
                  source_scene=str(Path(config['source_scene']).resolve()),
                  publish_dir=str(Path(config.get('publish_dir') or out / 'stages' / STAGE).resolve()),
                  result_path=str(out / 'appearance_result.json'))
    base._assert_claim(config, work)
    base._assert_claim(config, config['publish_dir'])
    from aha3d.workflow.appearance_metrics import metrics_runtime
    config['appearance_metrics'] = metrics_runtime(config)
    # A failed setup (before the agent session started) is redone in place; cached
    # backend jobs keep their identity checks.
    if _started(work):
        raise AgentError('Agent session already started in ' + str(work) + '; continue it with run')
    if (work / 'agent_config.json').exists() and read(work / 'agent_config.json') != config:
        raise AgentError('Agent work exists with a different configuration; use a new output')
    metric = config.get('selection_metric', 'clip_lpips')
    if metric not in METRICS:
        raise AgentError('Unknown selection_metric %r; use one of %s' % (metric, list(METRICS)))
    (work / 'agent').mkdir(parents=True, exist_ok=True)
    write(work / 'agent_config.json', config)
    state = dict(schema_version=3, identity=_identity(root), inputs=v3._bindings([config['source_scene'], config['source_image']]),
                 config={k: v for k, v in config.items() if k != 'work_dir'}, calls=[], corrections=0, prior_provenance={},
                 created_at=now(), agent=dict(applied={k: 0 for k in BUDGET}, winners={}, selections={}, failures={},
                                                                    **({} if metric == 'clip_lpips' else dict(selection_metric=metric))))
    _save(config, state)
    inventory, compact, baseline = base._inventory(root, config, state, 'baseline', config['source_scene'], render=True)
    from PIL import Image
    with Image.open(config['source_image']) as image:
        base.validate_baseline(inventory, image.size, config.get('expected_render'))
        size = preview_size(*image.size, max_edge=2048)
        if size != image.size:
            image.draft('RGB', size)
            image.convert('RGB').resize(size, Image.Resampling.LANCZOS, reducing_gap=2).save(work / 'review_photo.png')
    state['baseline'] = dict(scene=config['source_scene'], render=str(baseline / 'render.png'), inventory=str(baseline / 'inventory.json'))
    selection.remember(state, 'original', state['baseline'], 'original', 'original')
    roots = sorted(read(compact)['roots'])
    state.update(selected_texture_id='original', object_material_choices={r: 'original' for r in roots})
    _save(config, state)
    return dict(work=str(work), compact_inventory=str(compact), roots=roots, source_image=config['source_image'],
                review_image=review_photo(config),
                baseline_render=state['baseline']['render'], baseline_images=_candidate_images(root, config, state, 'original')[2:])


def status(work):
    _, _, state = _load(work)
    agent = state['agent']
    return dict(applied=agent['applied'], budget=BUDGET, max_applies=MAX_APPLIES, winners=agent['winners'],
                candidates={k: dict(render=v['item']['render'], texture_id=v['texture_id']) for k, v in state['candidates'].items()},
                failures=agent['failures'], fit_failures=state.get('fit_failures', {}))


def apply(work, kind, proposal_path):
    root, config, state = _load(work)
    check_apply_budget(state, kind)
    start = stage_input(state, kind)
    source = state['candidates'][start]['item']['scene']
    roots, _ = _roots(root, config, state, kind + '_input_' + start, source)
    proposal = validate_proposal(read(proposal_path), kind, roots)
    number = state['agent']['applied'][kind] + 1
    # Invalid or failed applies count, as invalid paid proposals do in v3.
    state['agent']['applied'][kind] = number
    write(Path(config['work_dir']) / 'agent' / ('%s_%d_proposal.json' % (kind, number)), proposal)
    _save(config, state)
    try:
        v3.apply(root, config, state, kind, proposal, source, number)
    except (ValueError, shared.StageFailure) as exc:
        if 'still running' in str(exc):
            raise
        state = read(Path(config['work_dir']) / 'state.json')
        state['agent']['failures']['%s_%d' % (kind, number)] = v3.failure_text(exc, config, kind, number)
        _save(config, state)
        return dict(status='failed', kind=kind, number=number, error=state['agent']['failures']['%s_%d' % (kind, number)],
                    remaining=BUDGET[kind] - number)
    created = ['%s_%d' % (kind, number)]
    if kind == 'texture' and start != 'original':
        # Applied on the lighting winner, the texture candidate keeps its lights.
        state['candidates'][created[0]]['lighting_id'] = state['candidates'][start]['lighting_id']
    if kind == 'lighting':
        fitted = v3.fit_lighting(root, config, state, created[0], created[0] + '_fit')
        if fitted:
            created.append(fitted)
    _save(config, state)
    # The report advances the metric-packet counter; persist it with the report.
    result = dict(status='applied', **_report(root, config, state, created, start))
    recipe = state['candidates'][created[0]]['item'].get('recipe')
    if kind == 'texture' and recipe and Path(recipe).is_file():
        try:
            sheet = swatch_sheet(config, read(recipe), Path(config['work_dir']) / 'agent' / ('%s_swatches.jpg' % created[0]))
        except (OSError, ValueError) as exc:
            sheet, result['swatch_sheet_error'] = None, str(exc)
        if sheet:
            result['swatch_sheet'] = dict(image=sheet, note='Each numbered box is a photo region this apply actually '
                                          'cut and repeated; open it once and check every swatch shows its intended surface.')
    _save(config, state)
    return result


def swatch_sheet(config, recipe, out):
    """The photo with every cut region numbered, beside the swatches as the backend cut them."""
    from PIL import Image, ImageDraw
    from aha3d.appearance.source_texture import crop_pixel_bounds
    with Image.open(config['source_image']) as image:
        photo = image.convert('RGB')
    w, h = photo.size
    regions = []
    for op in recipe.get('materials', []):
        spec = op.get('source_texture') or {}
        label = ', '.join(map(str, op.get('objects') or [])) or str(op.get('source_material', ''))
        if spec.get('mapping') == 'box_repeat' and spec.get('bounds'):
            x0, y0, x1, y1 = crop_pixel_bounds((w, h), spec['bounds'])  # bottom-left whole pixels
            regions.append(('swatch', label, (x0, h - y1, x1, h - y0)))
        elif spec.get('mapping') == 'planar_complete' and spec.get('sample_patch'):
            regions.append(('patch', label, tuple(round(v) for v in spec['sample_patch'])))
    if not regions:
        return None
    sheet_width = 900
    board_size = sheet_width, max(1, round(h * sheet_width / w))
    sx, sy = board_size[0] / w, board_size[1] / h
    board = photo.resize(board_size, Image.Resampling.LANCZOS, reducing_gap=2)
    draw = ImageDraw.Draw(board)
    tiles = []
    for number, (kind, label, box) in enumerate(regions, 1):
        draw.rectangle([round(v * scale) for v, scale in zip(box, (sx, sy, sx, sy))], outline=(255, 40, 40), width=3)
        draw.text((round(box[0] * sx) + 4, round(box[1] * sy) + 2), str(number), fill=(255, 40, 40))
        tile = photo.crop(box)
        tile.thumbnail((sheet_width - 10, 120), Image.Resampling.LANCZOS)
        tiles.append((number, kind, label, tile))
    rows, row, width = [], [], 0
    for item in tiles:
        tw = max(item[3].width, 150) + 10
        if row and width + tw > sheet_width:
            rows.append(row)
            row, width = [], 0
        row.append(item)
        width += tw
    rows.append(row)
    sheet = Image.new('RGB', (sheet_width, board.height + 150 * len(rows)), 'white')
    sheet.paste(board, (0, 0))
    draw = ImageDraw.Draw(sheet)
    for r, items in enumerate(rows):
        x, y = 0, board.height + 150 * r + 4
        for number, kind, label, tile in items:
            sheet.paste(tile, (x, y + 22))
            draw.text((x, y), ('%d %s: %s' % (number, kind, label))[:40], fill=(0, 0, 0))
            x += max(tile.width, 150) + 10
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=85)
    return str(out)


def fit_candidate(work, kind, start):
    root, config, state = _load(work)
    if kind != 'lighting':
        raise AgentError('Only lighting is fitted on request; the program fits brightness gains after the second selection')
    incumbent = stage_input(state, 'lighting')
    if start not in state['candidates']:
        raise AgentError('Unknown candidate: ' + start)
    name = v3.fit_lighting(root, config, state, start, 'lighting_fit_0' if start == incumbent else start + '_fit')
    _save(config, state)
    if not name:
        return dict(status='fit_failed', reason=state.get('fit_failures', {}))
    result = dict(status='fitted', **_report(root, config, state, [name], incumbent))
    _save(config, state)
    return result


def compare(work, options, incumbent):
    root, config, state = _load(work)
    unknown = [o for o in [incumbent, *options] if o not in state['candidates']]
    if unknown:
        raise AgentError('Unknown candidates: ' + ', '.join(unknown))
    summary, _ = _metrics(root, config, state, list(dict.fromkeys([incumbent, *options])), incumbent)
    _save(config, state)
    return dict(metrics_clip_lpips=summary)


def ablate(work, candidate):
    """Per-object ablation of a texture candidate on the texture stage input: each changed root
    rendered alone in its region and scored on its own pixels (aha3d.workflow.appearance_ablation)."""
    from aha3d.workflow import appearance_ablation
    root, config, state = _load(work)
    result = appearance_ablation.ablate(root, config, state, candidate, stage_input(state, 'texture'))
    _save(config, state)
    return result


def compose(work, kind, choices):
    """Compose a per-root texture choice without selecting it, and score it with every whole
    candidate of the stage (the fixed loop compares the mix before the selection)."""
    root, config, state = _load(work)
    if kind != 'texture':
        raise AgentError('Only texture choices are composed per root')
    start = stage_input(state, kind)
    roots = sorted(state['object_material_choices'])
    allowed = {name for name in state['candidates']
               if name == start or (name.startswith(kind + '_') and name != 'texture_agent_mix')}
    if set(choices) != set(roots) or not set(choices.values()) <= allowed:
        raise AgentError('Texture choices must map every root %s to one of %s' % (roots, sorted(allowed)))
    name = v3.compose(root, config, state, choices, 'texture_agent_mix', onto=start)
    _save(config, state)
    metrics = compare(work, [name, *sorted(allowed - {name, start})], start)['metrics_clip_lpips']
    root, config, state = _load(work)
    return dict(name=name, candidates=sorted(allowed), metrics_clip_lpips=metrics,
                images=_candidate_images(root, config, state, name)[1:])


def program_joint(root, config, state):
    """Fit brightness gains on the texture winner and keep them when they pass the selection rule."""
    start, metric = stage_input(state, 'joint'), selection_metric(state)
    name = v3.fit_albedo(root, config, state, start, 'joint_fit_0')
    _save(config, state)
    chosen, report, metrics = start, None, None
    if name:
        report = _report(root, config, state, [name], start)
        metrics = state['agent']['last_metrics']
        values = read(metrics['path'])['values']
        a, b = (values[k].get('__full__') or {} for k in (start, name))
        used = ('clip_cosine',) if metric == 'clip_only' else ('lpips', 'clip_cosine')
        scored = all(isinstance(x.get(m), (int, float)) for x in (a, b) for m in used)
        if scored and (b['clip_cosine'] > a['clip_cosine'] if metric == 'clip_only' else
                       b['lpips'] < a['lpips'] and b['clip_cosine'] >= a['clip_cosine']):
            chosen = name
        kept = 'kept the fit' if chosen == name else 'kept the texture winner'
        if not scored:
            reason = 'kept the texture winner: whole-image scores unavailable'
        elif metric == 'clip_only':
            reason = '%s: CLIP cosine %.4f -> %.4f' % (kept, a['clip_cosine'], b['clip_cosine'])
        else:
            reason = '%s: LPIPS %.4f -> %.4f, CLIP cosine %.4f -> %.4f' % (kept, a['lpips'], b['lpips'], a['clip_cosine'],
                                                                        b['clip_cosine'])
    else:
        reason = 'kept the texture winner: fit failed (%s)' % state.get('fit_failures', {}).get('joint_fit_0', 'unknown')
    state['selected_joint_id'] = chosen
    state['joint'] = copy.deepcopy(state['candidates'][chosen]['item'])
    state['agent']['winners']['joint'] = chosen
    state['agent']['selections']['joint'] = dict(selected=chosen, choices=None, reason=reason, rule=joint_rule(metric), metrics=metrics,
                                                 evidence=None, at=now())
    _save(config, state)
    result = dict(selected=chosen, reason=reason, metrics_clip_lpips=report['metrics_clip_lpips'] if report else None)
    if chosen != start:
        # A final option: finalize checks that its render was opened.
        result.update(images=report['candidates'][name]['images'], note='Open the joint_fit_0 render before finalize.')
    return result


def select(work, kind, chosen, reason, choices=None):
    if kind not in BUDGET:
        raise AgentError('The program selects the joint stage itself once texture and lighting are selected')
    root, config, state = _load(work)
    start = stage_input(state, kind)
    # A texture stage after lighting cannot pick 'original': that would drop the selected lights.
    allowed = {name for name in state['candidates'] if name == start or name.startswith(kind + '_')}
    targets = set(choices.values()) if choices else {chosen}
    if not targets <= allowed:
        raise AgentError('Choose among %s candidates: %s' % (kind, sorted(allowed)))
    evidence = _evidence(state, [review_photo(config), *[state['candidates'][t]['item']['render'] for t in sorted(targets)]])
    if kind == 'texture':
        roots = sorted(state['object_material_choices'])
        choices = choices or {r: chosen for r in roots}
        if set(choices) != set(roots):
            raise AgentError('Texture choices must name every root: ' + str(roots))
        chosen = v3.compose(root, config, state, choices, 'texture_agent_mix', onto=start)
        state['object_material_choices'] = choices
    state['selected_%s_id' % kind] = chosen
    if kind == 'texture':
        # Texture content identity: the chosen ID unless the stage kept its lighting-winner input.
        state['selected_texture_id'] = state['candidates'][chosen]['texture_id']
    state[kind] = copy.deepcopy(state['candidates'][chosen]['item'])
    state['agent']['winners'][kind] = chosen
    state['agent']['selections'][kind] = dict(selected=chosen, choices=choices, reason=reason, metrics=state['agent'].get('last_metrics'),
                                              evidence=evidence, at=now())
    _save(config, state)
    result = dict(status='selected', kind=kind, selected=chosen, next='texture' if kind == 'lighting' else 'finalize')
    if kind == 'texture':
        try:
            result['joint'] = program_joint(root, config, state)
        except (ValueError, shared.StageFailure) as exc:
            if 'still running' in str(exc):
                raise
            result['joint'] = dict(error=str(exc)[:2000], note='finalize retries the program joint fit')
    return result


def final_options(state):
    """v3.stage_winners in this run's stage order: distinct stage winners, or only the joint winner when
    it kept its input (the second selection already compared those). Eligible ones keep the texture content."""
    winners, candidates = state['agent']['winners'], state['candidates']
    joint = winners['joint']
    options = [joint] if joint == winners['texture'] else list(dict.fromkeys(winners[k] for k in STAGES))
    # The fixed loop's optional transparency step adds its candidate (made from the joint winner).
    transparency = (state['agent'].get('transparency') or {}).get('candidate')
    if transparency:
        options.append(transparency)
    content = candidates[winners['texture']]['texture_id']
    eligible = [name for name in options if candidates[name]['texture_id'] == content
                and not candidates[name].get('reference_only')]
    return options, eligible


def finalize(work, chosen, reason, limitations):
    root, config, state = _load(work)
    if 'texture' in state['agent']['winners'] and 'joint' not in state['agent']['winners']:
        program_joint(root, config, state)
    winners = state['agent']['winners']
    if set(winners) != set(STAGES):
        raise AgentError('Select texture, lighting and joint winners first')
    options, eligible = final_options(state)
    if chosen not in eligible:
        raise AgentError('Final choice must be one of the eligible stage winners: ' + str(eligible))
    evidence = _evidence(state, [review_photo(config), *[state['candidates'][o]['item']['render'] for o in options]], final=True)
    review = dict(observations=reason, selection=dict(selected_id=chosen, reason=reason, options=options), limitations=limitations,
                  tool_image_review=evidence, review_binding=v3._bindings([review_photo(config),
                  *[state['candidates'][o]['item']['render'] for o in options]]))
    item = state['candidates'][chosen]['item']
    exported = base._export(root, config, state, item, review)
    receipt = dict(phase='final_selection', options=options, eligible_candidates=eligible, selected_id=chosen, reason=reason,
                   candidate_bindings={o: state['candidates'][o]['files'] for o in options}, review_sha256=signature(review))
    write(Path(config['work_dir']) / 'selections' / 'final_selection.json', receipt)
    result = base._publish(config['publish_dir'], STAGE, state, item, dict(
        **exported, control='single closed-loop agent', baseline=state['baseline'], selected_state=state['candidates'][chosen],
        candidates=state['candidates'], stage_winners=dict(winners), stage_order=list(STAGES),
        selection_metric=selection_metric(state),
        agent_selections=state['agent']['selections'],
        agent_failures=state['agent']['failures'], object_material_choices=state['object_material_choices'],
        limitations=limitations, final_review=dict(status='completed', fallback={}), review_fallbacks={},
        fit_failures=state.get('fit_failures', {}), final_selection=v3._bindings([Path(config['work_dir']) / 'selections/final_selection.json'])[0],
        usage=dict(note='Single agent thread; run() adds its measured usage after the thread ends')))
    write(config['result_path'], result)
    return dict(status='finalized', selected=chosen, result=config['result_path'])


def rules(config, state, compact):
    """The v3 locks, operation vocabulary and review rubric, without its per-phase framing."""
    text = v3._prompt('agent', compact, [], config, state)
    return text[text.index('Geometry, nonlight transforms'):text.index('Stage feedback')]


def command_alias(code_root, python, work):
    """Shell value for `A="..."; $A status`: an expanded variable cannot carry a leading
    VAR=value assignment (bash would run "PYTHONPATH=..." as a program), so use env."""
    parts = ['env', 'PYTHONPATH=%s' % (Path(code_root) / 'src'), str(python), '-m', 'aha3d.workflow.appearance_agent',
             '--work', str(work)]
    if any(not part or any(c.isspace() or c in '"$`\\' for c in part) for part in parts):
        raise AgentError('Agent command paths must not contain whitespace or shell quoting characters')
    return ' '.join(parts)


def agent_prompt(summary, config, state, python):
    command = command_alias(config['code_root'], python, summary['work'])
    first, second = STAGES[:2]
    metric = selection_metric(state)
    metric_note = '' if metric == 'clip_lpips' else '''METRICS: this run reports only CLIP cosine (higher better; the benchmark's n_clip is
1 - whole-image CLIP cosine). LPIPS is not reported or used: wherever the shared rules below
mention LPIPS, judge with CLIP cosine and the actual images.
'''
    return f'''APPEARANCE REFINEMENT AGENT. Refine the materials and lighting of ONE saved static scene
against its source photograph as ONE closed-loop agent: inspect, propose, apply, look at the
actual result, then keep, correct or reject it. Work only through these commands (each prints
compact JSON) and view_image; read no repository docs or code, no benchmark GT or predictions.

  A="{command}"
  $A status
  $A fetch_material ASSET_ID [--resolution 1k]
  $A apply texture|lighting PROPOSAL.json   (write proposals under {summary['work']}/agent/)
  $A fit lighting --from ID    program-fitted light intensities (no allowance)
  $A compare --incumbent ID --options ID [ID ...]
  $A select texture|lighting --id ID --reason TEXT [--choices '{{"root":"ID",...}}']
  $A finalize --id ID --reason TEXT [--limitation TEXT ...]

Order: {first} -> select {first} -> {second} -> select {second} -> finalize. {first.capitalize()} proposals
apply to the original scene; {second} to the {first} winner. Texture work keeps the selected lights. Allowance: texture {BUDGET['texture']} applies,
lighting {BUDGET['lighting']} (the program adds <id>_fit), at most {MAX_APPLIES} applies in total; failed applies count.
Texture selection may choose per root with --choices (every root, values the lighting winner ID or texture_N);
the program composes and checks it. Each later proposal is a complete replacement relative to its
stage input. A stage may keep its input when no candidate is better.
There are no joint proposals: select {second} also runs the joint stage itself ({joint_rule(metric)}) and
prints its result; ignore the joint-phase proposal rules below. This allowance replaces the
shared rules' joint and call counts.
{metric_note}
Images: open the photo and the baseline render and crops once now (tools.view_image, then
image(result.image_url); batch opens in one exec cell). Afterwards open only NEW renders and crops
printed by commands; never reopen an image already seen. select/finalize verify that the photo and
the chosen renders were opened in this session.

Photo coordinates: every image coordinate, in the inventory and in proposals, is top-left source
pixels [x0,y0,x1,y1] (y down from the top edge); box_repeat crops use crop_px, camera masks
mask_px. A texture apply also prints swatch_sheet: open it once to confirm each cut region.
Proposal JSON: {{"observations": text, "materials": [...], "light_groups": [...],
"material_responses": [...], "material_coverage": [{{"root","action","reason"}} for EVERY root]}}.
Roots: {json.dumps(summary['roots'])}. The shared rules below name model-output fields with a
_json suffix and review JSON formats; in proposal files use the plain keys above, and record
review reasoning in select/finalize --reason.
A texture operation may use an explicit Poly Haven texture ID, for example
polyhaven={{"id":"ASSET_ID","resolution":"1k"}}. Optional tile_m=[width,height] is in metres
and rotation is in degrees. Inspect the rendered result for agreement with the source.
{rules(config, state, summary['compact_inventory'])}
Start: photo {summary.get('review_image') or summary['source_image']}; baseline render {summary['baseline_render']};
baseline crops {json.dumps(summary['baseline_images'])}; compact inventory {summary['compact_inventory']}.
Finish with finalize, then reply with one line naming the final candidate.
''' + config.get('agent_prompt_suffix', author_defaults.AGENT_RECIPE)


CONTINUE = '''The previous appearance agent session stopped before finalize ({reason}). This is the SAME
thread and work folder: run $A status, keep every applied proposal, selection and allowance, do
not repeat completed work, and finish the remaining steps through finalize.
'''


def _usage(logs):
    calls = []
    for log in logs:
        events = []
        for line in Path(log).read_text(errors='replace').splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
        calls.append(dict(phase=Path(log).stem, usage=base.usage_from_events(events)))
    return base.summarize_usage(calls)


def run(config, out, root, *, model=None, effort=None, disable=author_defaults.UNUSED_FEATURES, resume=None,
        timeout=6 * 3600):
    """Run (or continue after an interruption) the agent; the default profile is GPT-6.1 Sol, high effort."""
    root, out = Path(root).resolve(), Path(out).resolve()
    model, effort = model or config.get('model') or PROFILE['model'], effort or config.get('reasoning_effort') or PROFILE['reasoning_effort']
    result_path = out / 'appearance_result.json'
    if result_path.exists():
        return read(result_path)
    work = Path(config.get('work_dir') or out / 'appearance_control').resolve()
    logs = sorted(out.glob('agent*.jsonl'))
    flags = [part for feature in disable for part in ('--disable', feature)]
    common = ['-c', 'approval_policy="never"', '--sandbox', 'danger-full-access']
    effort_flag = ['-c', 'model_reasoning_effort="%s"' % effort]
    if _started(work):
        # Continue the recorded thread: never restart the paid loop or reset its allowance.
        config, state = read(work / 'agent_config.json'), read(work / 'state.json')
        thread = state['agent'].get('thread') or next((t for log in logs for t in _thread_ids(log)), None)
        if not thread or len(logs) > MAX_CONTINUATIONS:
            raise AgentError('Interrupted agent work cannot continue (no thread or continuations exhausted); use a new output')
        log = out / ('agent_continue_%02d.jsonl' % len(logs))
        prompt = agent_prompt_command(config) + CONTINUE.format(reason='process exit before finalize')
        command = ['codex', 'exec', *flags, '-C', str(root), *common, 'resume', '--skip-git-repo-check', '--model', model,
                   *effort_flag, '--json', '--output-last-message', str(out / 'agent_last_message.txt'), thread, '-']
    else:
        summary = init(config, out, root)
        config, state = read(work / 'agent_config.json'), read(work / 'state.json')
        state['agent'].update(started_at=now(), thread=resume, model=model, resumed_from=resume)
        _save(config, state)
        prompt = agent_prompt(summary, config, state, config['runtime']['python'])
        (work / 'agent_prompt.md').write_text(prompt)
        log = out / 'agent.jsonl'
        if resume:
            command = ['codex', 'exec', *flags, '-C', config['project_root'], *common, 'resume', '--model', model, *effort_flag,
                       '--json', '--output-last-message', str(out / 'agent_last_message.txt'), resume, '-']
        else:
            # The frozen code snapshot is not a Git checkout.
            command = ['codex', 'exec', *flags, '--model', model, *effort_flag, *common, '--json', '--skip-git-repo-check',
                       '-C', str(root), '--output-last-message', str(out / 'agent_last_message.txt'), '-']
    # The agent itself needs no GPU; its backend and metric jobs take their own GPU slots.
    env = {'PYTHONPATH': str(root / 'src')}
    for key in ('HF_HOME', 'TORCH_HOME'):
        if config['appearance_metrics'].get(key):
            env[key] = config['appearance_metrics'][key]
    try:
        shared.execute_process(command, log, cwd=str(root), timeout=timeout, prompt=prompt, env=env)
    except shared.StageFailure:
        # A thread that already finalized keeps its validated result.
        if not result_path.exists():
            raise
    finally:
        state = read(work / 'state.json')
        if not state['agent'].get('thread'):
            state['agent']['thread'] = next(iter(_thread_ids(log)), None)
            _save(config, state)
    if not result_path.exists():
        raise AgentError('Agent ended without finalize; see ' + str(log))
    result = read(result_path)
    result['usage'] = _usage(sorted(out.glob('agent*.jsonl')))
    write(result_path, result)
    return result


def _thread_ids(log):
    from aha3d.core.token_usage import thread_ids
    return thread_ids(log) if Path(log).exists() else []


def agent_prompt_command(config):
    return 'A="%s"\n' % command_alias(config['code_root'], config['runtime']['python'], config['work_dir'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--work', type=Path)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('status')
    fmat = commands.add_parser('fetch_material'); fmat.add_argument('id')
    fmat.add_argument('--resolution', choices=['1k', '2k', '4k'], default='1k')
    a = commands.add_parser('apply'); a.add_argument('kind', choices=tuple(BUDGET)); a.add_argument('proposal', type=Path)
    f = commands.add_parser('fit'); f.add_argument('kind', choices=('lighting',)); f.add_argument('--from', dest='start', required=True)
    c = commands.add_parser('compare'); c.add_argument('--incumbent', required=True); c.add_argument('--options', nargs='+', required=True)
    s = commands.add_parser('select'); s.add_argument('kind', choices=tuple(BUDGET)); s.add_argument('--id', required=True)
    s.add_argument('--reason', required=True); s.add_argument('--choices')
    z = commands.add_parser('finalize'); z.add_argument('--id', required=True); z.add_argument('--reason', required=True)
    z.add_argument('--limitation', action='append', default=[])
    r = commands.add_parser('run'); r.add_argument('--config', type=Path, required=True); r.add_argument('--out', type=Path, required=True)
    r.add_argument('--model', default=PROFILE['model']); r.add_argument('--disable', action='append')
    r.add_argument('--keep-features', action='store_true', help='disable no Codex features (experiments only)')
    r.add_argument('--resume')
    args = parser.parse_args(argv)
    try:
        if args.command == 'run':
            disable = () if args.keep_features else (args.disable or author_defaults.UNUSED_FEATURES)
            result = run(read(args.config), args.out, Path(__file__).resolve().parents[3], model=args.model,
                         disable=disable, resume=args.resume)
            result = dict(status='finalized', export_artifacts=result['export_artifacts'])
        elif args.command == 'fetch_material':
            from aha3d.materials.workflow import cache_path
            from aha3d.materials.polyhaven import Library
            _, config, _ = _load(args.work)
            result = dict(bundle=Library(cache_path(config)).fetch(args.id, args.resolution))
        elif args.command == 'status':
            result = status(args.work)
        elif args.command == 'apply':
            result = apply(args.work, args.kind, args.proposal)
        elif args.command == 'fit':
            result = fit_candidate(args.work, args.kind, args.start)
        elif args.command == 'compare':
            result = compare(args.work, args.options, args.incumbent)
        elif args.command == 'select':
            result = select(args.work, args.kind, args.id, args.reason, json.loads(args.choices) if args.choices else None)
        else:
            result = finalize(args.work, args.id, args.reason, args.limitation)
    except AgentError as exc:
        print(json.dumps(dict(status='rejected', error=str(exc))))
        return 2
    print(json.dumps(result, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

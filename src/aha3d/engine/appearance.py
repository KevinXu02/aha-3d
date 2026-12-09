"""Lighting and texture decisions for one source photograph.

The program fits, renders and scores proposals. The author selects candidates and an
independent final reviewer inspects the selected materials and lighting.
"""
import json
from pathlib import Path

from aha3d.engine import texture_check
from aha3d.engine.decision import NO_TOOLS, STRING, Thread, array, strict_object
from aha3d.io import file_record, now, read, write
from aha3d.workflow import appearance_agent as agent
from aha3d.workflow import appearance_refinement as base
from aha3d.workflow import appearance_transparency as tp

PROFILE_ID = 'default_appearance_fixed'
MODEL = agent.PROFILE['model']

RULES = '''FIXED APPEARANCE STAGE ({model} HIGH). Refine the materials and lighting of ONE saved static
scene against its source photograph. A program runs the stage: it applies your proposals through the
shared appearance backend, fits light intensities, renders candidates, computes bound CLIP/LPIPS
metrics, composes per-root texture choices, runs the joint brightness fit and exports. You decide at
fixed points; every turn returns one JSON answer.

STAGES AND ALLOWANCE: {first} -> select {first} -> {second} -> select {second} -> program joint fit ->
final review. {first} proposals apply to the original scene; {second} proposals to the {first}
winner. Texture work keeps the selected lights. Texture: {texture} applies (one initial plus one optional correction); lighting:
{lighting} apply (the program adds <id>_fit, and lighting_fit_0 = the input lights refitted); at most
{total} applies in total; failed applies count. Each proposal is a complete replacement relative to
its stage input. A stage may keep its input when no candidate is better. There are no joint
proposals: {joint}. Ignore the shared rules' joint-phase proposal rules and call counts.
{metric}
ANSWER FIELDS. proposal_json: a proposal {{"observations": text, "materials": [...], "light_groups": [...],
"material_responses": [], "material_coverage": [{{"root", "action", "reason"}} for EVERY root]}}.
review_json: a compact verdict map {{"candidate": "better|tie|worse: one short clause"}} covering every
candidate against the incumbent (it replaces the shared rules' long comparison records; keep each clause
short). choices_json: ONLY a per-root texture choice {{"root": "candidate", ...}} naming every root,
else "". The shared rules' other *_json field names and review formats do not apply here. Photo coordinates are top-left source pixels [x0,y0,x1,y1]
(y down); box_repeat crops use crop_px, camera masks mask_px.
Roots: {roots}
{rules}'''

START = '''REQUEST d1_{first}_proposal. Attached: 1 the source photo; 2 the baseline render (original scene);
then the baseline photo/render crop sheets. COMPACT INVENTORY (roots, materials, lights, projected
regions): {inventory}{prefit}
Return proposal_json = your complete {first} proposal for the original scene, and notes.'''

PREFIT = '''
The program already refitted the input lights: after the baseline images, the render of lighting_fit_0 (the
original lights and world with intensities fitted to the photo, nothing else changed), then its photo/render
crop sheets. METRICS (per candidate and region {metric_note}; __full__ = whole image): {metrics}
lighting_fit_0 light groups as applied: {groups}
Your proposal still applies to the original scene. Start from the original lights or from these fitted
intensities (copy the values you keep). The program fits one intensity scale per light group after your
proposal again (<id>_fit), so use it for what intensities alone cannot fix: colour, position, direction,
size, adding or removing sources. lighting_fit_0 remains a candidate.'''

GUARDS = '''
TEXTURE CHECKS (program): photo pixels of other objects (and, on floor and wall planes, pixels outside the
photo's floor/wall segmentation) are masked out of camera projections and planar completions; masked
pixels are filled from the target's own pixels or completed from the sample patch. A box_repeat crop may
come from the target or from another object of the same material, but not mostly from the room's floor/walls
(for a floor/wall target it must lie on that surface); a planar sample_patch must lie at least {patch:.0%} on
the surface. box_repeat tile sizes are measured from the crop on the 3D surface it lies on (a flat crop is
also perspective-corrected; no scale is needed), cropped to whole pattern periods with cross-faded seams, and
covers every face of the material keeping the photographed direction. Every photo region is shrunk by an edge
margin (about 0.3% of the photo's larger side) before its pixels are used. An entry that fails a check is skipped and the other entries are applied; the review lists skipped
entries.'''

MIX_NOTE = '''
The program records whole-image scores of the assembled per-root texture choices for diagnostics.'''

ABLATION_NOTE = '''
PER-OBJECT TEXTURE SCORES: after each texture apply the program renders every object the candidate changed ALONE
on the stage input (all other objects unchanged), only in that object's region, and scores only the object's own
visible pixels (other pixels gray; square-padded so CLIP sees the whole object). Decide each object's texture from
its own before/after scores and its own crops; whole-image and rectangle scores mix several objects. Per-root
choices are final.'''

ABLATION = '''
PER-OBJECT ABLATION for {candidate} (object alone on {incumbent}; own pixels only; [clip_cosine higher better, lpips
lower better]; before = {incumbent}, after = {candidate}): {scores}
Objects {candidate} did not change: {unchanged}. Attached after the candidate images: the ablation sheets
(per object: photo | before | after).'''

REVIEW = '''REQUEST {name}. {applied}
Attached, for each new candidate: its full render, then its photo/render crop sheets{swatch}.
METRICS (per candidate and region {metric_note}; __full__ = whole image; incumbent = stage input
{incumbent}): {metrics}
Candidates for {kind}: {allowed}.
{task}'''

SELECT = '''Select the {kind} winner: action "select", select_id one of the candidates{choices}, review_json (the
compact verdict map), reason (the source match and any metric/visual disagreement, at most three sentences),
limitations of the winner.'''

CHOICES = ''', or choices_json = {"root": "candidate", ...} naming EVERY root for a per-root choice
(select_id then names the main candidate)'''

NEXT = '''
Also return proposal_json = your complete {next} proposal; it applies to the {kind} winner you select.'''

CORRECT = '''Either action "correct" with proposal_json = ONE complete corrected {kind} proposal (it replaces the
earlier one relative to the same stage input; {left} apply left), or the selection below.
'''

RETRY = '''REQUEST {name}. The {kind} apply {number} failed: {error}
Return proposal_json = a corrected complete {kind} proposal ({left} apply left after this one), and notes.'''

FINAL = '''REQUEST final_review. The program selected the {second} winner{composed} and ran the joint
brightness fit: {joint}{transparency}
Attached to this review: the source photo and full renders of the final options ({options}){sheets}.
The final candidate must keep the selected texture content; eligible: {eligible}. The program's {rule}
picked {default}. Return select_id (one of the eligible options; normally {default}), reason, and
limitations (real unresolved appearance issues of the final candidate).'''

TRANSPARENCY = '''REQUEST {name}. TRANSPARENT AND REFLECTIVE SURFACES (program step on the joint winner {start}).
The program found surfaces that may be glass, mirrors, sheer fabric or a view to the outside (photo glass/mirror
segmentation, see-through shaders or names): {surfaces}
Attached: the surface sheet (per surface id: photo crop | current render crop, same bounds).
Classify each surface from the PHOTO: clear_glass (see-through glass), frosted_glass (glass that diffuses the view),
tinted_glass, sheer_fabric (thin curtain or blind that light and the view show through), mirror, window_view (the
surface IS the outdoor view seen through a window or opening), opaque (anything else, kept as it is). For glass,
outdoor = true when the outdoors is seen through it in the photo (the program then shows the photo's view on a plane
just behind the glass). For tinted_glass give tint = linear RGB. The program tries two or three settings per class
on each surface alone (only its region rendered, scored on its own pixels) and keeps the best one or the surface as
it is. Return classes_json = {{"s1": {{"class": "...", "outdoor": true|false, "tint": [r,g,b] (tinted only),
"reason": "short"}}, ...}} naming every surface.'''

TRANSPARENCY_DONE = '''
Then the transparency step (program) worked on {start}: classes {classes}; own-pixel choices {chosen}; it made
{candidate} (whole-image [clip_cosine, lpips]: {metrics}), the default final option below. Attached after the renders:
its trial sheets (per surface: photo | keep | presets, chosen marked *).'''

CLASSES_SCHEMA = strict_object(dict(classes_json=STRING))

PROPOSAL = strict_object(dict(proposal_json=STRING, notes=STRING))
DECISION = strict_object(dict(action=dict(type='string', enum=['select', 'correct']), select_id=STRING,
                              choices_json=STRING, review_json=STRING, proposal_json=STRING, reason=STRING,
                              limitations=array(STRING), notes=STRING))
FINAL_SCHEMA = strict_object(dict(select_id=STRING, reason=STRING, limitations=array(STRING), notes=STRING))


def proposal_validator(kind, roots, *, allow_texture_skips=False):
    def validate(value):
        try:
            proposal = json.loads(value['proposal_json'])
        except ValueError as exc:
            raise ValueError('proposal_json is not valid JSON: %s' % exc) from exc
        return dict(value, proposal=agent.validate_proposal(proposal, kind, roots, allow_texture_skips=allow_texture_skips))
    return validate


def parse_choices(value):
    """Per-root choices from choices_json; the shared rubric's review formats are accepted there too.

    A whole-state review ({"selected_id", "comparisons"}) is review content, not choices; a per-root
    object review ({"objects": [{"root", "selected_id"}]}) becomes the per-root choice map.
    """
    text = value['choices_json'].strip()
    if not text:
        return None
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ValueError('choices_json is not valid JSON: %s' % exc) from exc
    if isinstance(data, dict) and isinstance(data.get('objects'), list):
        return {o.get('root'): o.get('selected_id') for o in data['objects'] if isinstance(o, dict)}
    if isinstance(data, dict) and ('selected_id' in data or 'comparisons' in data):
        return None
    return data


def decision_validator(kind, allowed, roots, *, can_correct, next_kind=None, partial_correction=False, partial_choices=False,
                       allow_texture_skips=False):
    """partial_correction: a correction lists only the roots it redoes (material_coverage only for those).
    partial_choices: choices_json may name some roots; the program fills the rest (after a partial correction)."""
    def validate(value):
        if value['action'] == 'correct':
            if not can_correct:
                raise ValueError('No %s correction is left; select a candidate' % kind)
            return proposal_validator(kind, [] if partial_correction else roots, allow_texture_skips=allow_texture_skips)(value)
        if value['select_id'] not in allowed:
            raise ValueError('select_id must be one of %s' % allowed)
        choices = parse_choices(value)
        if choices is not None:
            if kind != 'texture':
                raise ValueError('Per-root choices apply to the texture stage only; leave choices_json empty')
            named = isinstance(choices, dict) and (set(choices) <= set(roots) if partial_choices else set(choices) == set(roots))
            if not named or not set(choices.values()) <= set(allowed):
                raise ValueError('choices_json must map %s root %s to one of %s' % ('only known' if partial_choices else 'EVERY', roots, allowed))
        value = dict(value, choices=choices)
        return proposal_validator(next_kind, roots, allow_texture_skips=allow_texture_skips)(value) if next_kind else value
    return validate


def final_validator(eligible):
    def validate(value):
        if value['select_id'] not in eligible:
            raise ValueError('select_id must be one of %s' % eligible)
        return value
    return validate


class Stage:
    def __init__(self, config, out, root, thread=None, model=None, effort=None):
        self.out, self.root = Path(out).resolve(), Path(root).resolve()
        self.work = Path(config.get('work_dir') or self.out / 'appearance_control').resolve()
        self.config_in = dict(config, skip_failed_operations=config.get('skip_failed_operations', True))
        self.model = model or config.get('model') or MODEL
        self.effort = effort or config.get('reasoning_effort') or agent.PROFILE['reasoning_effort']
        self.ablation = bool(config.get('texture_ablation'))
        # Whole-image check of a composed per-root texture mix (experiment option `mixcheck`, off by default).
        self.mix_check = bool(config.get('texture_mix_check')) and not self.ablation
        self.transparency = bool(config.get('transparency', True))
        self.texture_check = bool(config.get('texture_check', True))
        self.thread = thread
        self.step = 0

    # ---------- plumbing ----------
    def start(self):
        marker = self.work / 'fixed' / 'summary.json'
        if marker.exists():
            self.summary = read(marker)
        else:
            if (self.work / 'state.json').exists() and read(self.work / 'state.json').get('agent', {}).get('started_at'):
                raise agent.AgentError('Appearance work was started by another controller in ' + str(self.work))
            self.summary = agent.init(self.config_in, self.out, self.root)
            config, state = read(self.work / 'agent_config.json'), read(self.work / 'state.json')
            state['agent'].update(started_at=now(), model=self.model, control='fixed_program', evidence='attached')
            agent._save(config, state)
            write(marker, self.summary)
        self.thread = self.thread or Thread(self.work / 'decisions', model=self.model, effort=self.effort,
            transport=self.config_in.get('decision_transport', 'app-server'),
            deadline_unix=self.config_in.get('appearance_deadline_unix'),
            max_answer_chars=self.config_in.get('appearance_max_answer_chars', 32768))

    def state(self):
        return read(self.work / 'state.json')

    def name(self, label):
        self.step += 1
        return 'd%d_%s' % (self.step, label)

    def ask(self, name, prompt, schema, images=(), validate=None):
        """One decision turn; images already attached earlier in the thread are not sent again."""
        if self.texture_check and validate is not None:
            validate = self.texture_validator(name, validate)
        sent = {str(Path(i['path']).resolve()): i.get('file')
                for call in self.thread.state['calls'] for i in call['images']}
        fresh, seen = [], set()
        for path in images:
            key = str(Path(path).resolve())
            if key not in seen and sent.get(key) != file_record(path):
                fresh.append(path)
                seen.add(key)
        config = read(self.work / 'agent_config.json')
        answer = self.thread.ask(name, prompt, schema, images=fresh, validate=validate)
        state = self.state()
        if state['agent'].get('thread') != self.thread.thread_id:
            # select/finalize verify the attached images of this thread.
            state['agent']['thread'] = self.thread.thread_id
            agent._save(config, state)
        return answer

    def texture_inventory(self):
        """The stage input's full inventory (the baseline scene's; lighting changes no object or material), or None."""
        if not hasattr(self, '_texture_inventory'):
            path = Path(self.summary['compact_inventory']).parent / 'result' / 'inventory.json'
            self._texture_inventory = base.read_inventory(path) if path.is_file() else None
        return self._texture_inventory

    def texture_validator(self, name, validate, *, advisory=False):
        """Check the texture proposal of an answer after the stage validator (aha3d.engine.texture_check). First
        answer with problems: back through the correction turn (no apply spent). Last answer: drop only the failing
        operations instead of rejecting the decision."""
        calls = []
        def log(entry):
            path = self.work / 'fixed' / 'texture_check.json'
            data = read(path) if path.exists() else {}
            data.setdefault(name, []).append(entry)
            write(path, data)
        def check(value):
            calls.append(1)
            checked = validate(value)
            proposal = checked.get('proposal') if isinstance(checked, dict) else None
            if not isinstance(proposal, dict) or not proposal.get('materials') or proposal.get('light_groups'):
                return checked
            inventory = self.texture_inventory()
            if inventory is None:
                return checked
            problems = texture_check.check(proposal, inventory)
            if not problems:
                log(dict(attempt=len(calls), action='passed', operations=len(proposal['materials'])))
                return checked
            if advisory:
                log(dict(attempt=len(calls), action='deferred to per-target apply', problems=problems))
                return dict(checked, proposal=dict(proposal, texture_check_findings=problems))
            if len(calls) == 1:
                log(dict(attempt=1, action='sent back', problems=problems))
                raise ValueError(texture_check.message(problems))
            kept = texture_check.without(proposal, problems)
            if not kept['materials']:
                log(dict(attempt=len(calls), action='kept (every operation fails)', problems=problems))
                return checked
            log(dict(attempt=len(calls), action='dropped', problems=problems, kept=len(kept['materials'])))
            return dict(checked, proposal=kept)
        return check

    def recorded(self, label, function):
        """Program steps run once; a restarted controller reuses their recorded results."""
        path = self.work / 'fixed' / (label + '.json')
        if path.exists():
            return read(path)
        result = function()
        write(path, result)
        return result

    def left(self, kind):
        applied = self.state()['agent']['applied']
        return min(agent.BUDGET[kind] - applied[kind], agent.MAX_APPLIES - sum(applied.values()))

    def fit_input_lights(self):
        """lighting_fit_0: the input lights refitted to the photo (no allowance), run once."""
        return self.recorded('fit_input_lights', lambda: agent.fit_candidate(
            self.work, 'lighting', agent.stage_input(self.state(), 'lighting')))

    def prefit_text(self, fit):
        if fit.get('status') != 'fitted':
            return '\nThe program could not refit the input lights: %s' % json.dumps(fit.get('reason'))
        recipe = read(self.state()['candidates']['lighting_fit_0']['item']['recipe'])
        return PREFIT.format(metric_note=self.metric_note,
                             metrics=json.dumps(fit['metrics_clip_lpips'], separators=(',', ':')),
                             groups=json.dumps(recipe['light_groups'], separators=(',', ':')))

    # ---------- the stage ----------
    def rules(self):
        config, state = read(self.work / 'agent_config.json'), self.state()
        order = agent.STAGES
        metric = '' if agent.selection_metric(state) == 'clip_lpips' else (
            'METRICS: this run reports only CLIP cosine (higher better); judge with CLIP cosine and the images '
            'wherever the shared rules mention LPIPS.\n')
        guards = base.texture_guard_settings(config)
        if guards:
            from aha3d.appearance.texture_guards import validate
            guards = validate(guards)
        return NO_TOOLS + '\n\n' + RULES.format(
            model=self.model, first=order[0], second=order[1],
            texture=agent.BUDGET['texture'], lighting=agent.BUDGET['lighting'], total=agent.MAX_APPLIES,
            joint=agent.joint_rule(agent.selection_metric(state)), metric=metric,
            roots=json.dumps(self.summary['roots']), rules=agent.rules(config, state, self.summary['compact_inventory'])) + (
            GUARDS.format(patch=guards['min_patch_on_target']) if guards else '') + (
            ABLATION_NOTE if self.ablation else MIX_NOTE if self.mix_check else '')

    def skipped_text(self, names):
        """Entries the program skipped in the new candidates (texture guards), for the review."""
        state, lines = self.state(), []
        for name in names:
            report = state['candidates'].get(name, {}).get('item', {}).get('report')
            for entry in (read(report).get('skipped_operations') or []) if report else []:
                lines.append('%s entry %d (%s / %s): %s' % (name, entry['index'], ', '.join(entry['objects'] or []),
                                                           entry['source_material'], entry['error'][:240]))
        return (' The program skipped these entries, which failed its checks, and applied the rest: ' +
                '; '.join(lines) + '.') if lines else ''

    def run(self):
        result_path = self.out / 'appearance_result.json'
        if result_path.exists():
            return read(result_path)
        self.start()
        state = self.state()
        order, roots = agent.STAGES, self.summary['roots']
        self.metric_note = ('[clip_cosine] higher better' if agent.selection_metric(state) == 'clip_only'
                            else '[clip_cosine higher better, lpips lower better]')
        first = order[0]
        images = [self.summary.get('review_image') or self.summary['source_image'], self.summary['baseline_render'], *self.summary['baseline_images']]
        fit = self.fit_input_lights()
        prefit = self.prefit_text(fit)
        images += [p for c in fit.get('candidates', {}).values() for p in c['images']]
        answer = self.ask(self.name('%s_proposal' % first), self.rules() + '\n\n' + START.format(
            first=first, inventory=json.dumps(read(self.summary['compact_inventory']), separators=(',', ':')), prefit=prefit),
            PROPOSAL, images=images, validate=proposal_validator(first, roots))
        proposal, limitations = answer['proposal'], []
        for index, kind in enumerate(order[:2]):
            decision = self.stage(kind, proposal, order[1] if index == 0 else None, roots)
            limitations = decision['limitations']
            proposal = decision.get('proposal') if index == 0 else None
        return self.finish(limitations)

    def stage(self, kind, proposal, next_kind, roots):
        """Apply, review and select one stage; returns the selecting decision (with the next proposal)."""
        start = agent.stage_input(self.state(), kind)
        attempts, shown = 0, set()
        while True:
            report, new = {}, []
            if proposal is not None:
                attempts += 1
                report = self.recorded('apply_%s_%d' % (kind, attempts),
                                       lambda: agent.apply(self.work, kind, self.proposal_file(kind, attempts, proposal)))
                proposal = None
                if report.get('status') == 'failed' and self.left(kind) > 0:
                    name = self.name('%s_retry' % kind)
                    retry = self.ask(name, RETRY.format(name=name, kind=kind, number=attempts, error=report['error'],
                                                        left=self.left(kind) - 1), PROPOSAL,
                                     validate=proposal_validator(kind, roots))
                    proposal = retry['proposal']
                    continue
                if report.get('status') == 'applied':
                    new = list(report['candidates'])
            earlier = ''
            if kind == 'lighting':
                fit = self.fit_input_lights()
                if fit.get('status') == 'fitted' and 'lighting_fit_0' not in shown:
                    report = dict(report, metrics_clip_lpips=dict(report.get('metrics_clip_lpips', {}), **fit['metrics_clip_lpips']))
                    shown.update(fit['candidates'])
                    earlier = ' lighting_fit_0 (the refitted input lights) was attached to the first request.'
            shown.update(new)
            state = self.state()
            allowed = sorted({start, *[n for n in state['candidates'] if n.startswith(kind + '_')]})
            left = self.left(kind)
            task = (CORRECT.format(kind=kind, left=left) if left > 0 else '') + SELECT.format(
                kind=kind, choices=CHOICES if kind == 'texture' else '') + (NEXT.format(next=next_kind, kind=kind) if next_kind else '')
            applied = ('The program applied %s and rendered the result.' % ', '.join(new) if new else
                       'No new %s candidate: %s' % (kind, report.get('error', 'the apply failed'))) + earlier + (
                self.skipped_text(new) if kind == 'texture' else '')
            images = [p for n in new for p in report['candidates'][n]['images']] + (
                [report['swatch_sheet']['image']] if report.get('swatch_sheet') else [])
            metrics = report.get('metrics_clip_lpips', {})
            if kind == 'texture' and self.ablation and new:
                ablation, images, scored = self.ablation_text(new, start, images)
                applied += ablation
                if scored:
                    # Rectangle crops of the full candidate mix several objects: keep the whole image only.
                    metrics = {n: {'__full__': v['__full__']} for n, v in metrics.items() if isinstance(v, dict) and '__full__' in v}
            name = self.name('%s_review' % kind)
            decision = self.ask(name, REVIEW.format(
                name=name, applied=applied, swatch=' and the swatch sheet of this texture apply' if report.get('swatch_sheet') else '',
                metric_note=self.metric_note, incumbent=start, metrics=json.dumps(metrics, separators=(',', ':')),
                kind=kind, allowed=allowed, task=task), DECISION, images=images,
                validate=decision_validator(kind, allowed, roots, can_correct=left > 0, next_kind=next_kind))
            if decision['action'] == 'correct':
                proposal = decision['proposal']
                continue
            if kind == 'texture' and self.mix_check and decision['choices'] and len(set(decision['choices'].values())) > 1:
                self.check_mix(decision)
            self.recorded('select_%s' % kind, lambda: agent.select(self.work, kind, decision['select_id'], decision['reason'],
                                                                     decision['choices']))
            return decision

    def ablation_text(self, names, start, images):
        """Per-object ablation of each new texture candidate (run once, reused on restart): the
        review text block and the images with the ablation sheets appended."""
        blocks, failures, images = [], [], list(images)
        for name in names:
            try:
                result = self.recorded('ablate_' + name, lambda name=name: agent.ablate(self.work, name))
            except Exception as exc:  # the review still has the whole-image and rectangle scores
                failures.append('\nPer-object ablation of %s failed: %s' % (name, str(exc)[:300]))
                continue
            blocks.append(ABLATION.format(candidate=name, incumbent=start, scores=json.dumps(result['scores'], separators=(',', ':')),
                                          unchanged=result['unchanged']))
            images += result['sheets']
        return ''.join(blocks + failures), images, bool(blocks)

    def check_mix(self, decision):
        """Save diagnostic scores for the selected mix and its donor candidates."""
        mix = self.recorded('compose_texture_mix', lambda: agent.compose(self.work, 'texture', decision['choices']))
        scores = {name: region['__full__'] for name, region in mix['metrics_clip_lpips'].items()
                  if isinstance(region, dict) and region.get('__full__')}
        write(self.work / 'fixed' / 'mix_check.json', dict(selected=mix['name'], whole_frame=scores))

    def proposal_file(self, kind, number, proposal):
        path = self.work / 'agent' / ('%s_fixed_%d.json' % (kind, number))
        write(path, proposal)
        return path

    def transparent(self):
        """Transparency step on the joint winner (config `transparency`), recorded once in
        fixed/transparency.json. A failure is recorded and leaves the joint winner as the default."""
        path = self.work / 'fixed' / 'transparency.json'
        if path.exists():
            return read(path)
        root, config, state = agent._load(self.work)
        start = state['agent']['winners']['joint']
        record = dict(start=start, candidate=None)
        try:
            found = self.recorded('transparency_survey', lambda: tp.survey(root, config, state, start))
            surfaces = found['candidates']
            record.update(candidates=surfaces, surface_map=found['surface_map'], segmentation=found['segmentation_file'])
            if surfaces:
                sheet = tp.sheet(config['source_image'], state['candidates'][start]['item']['render'], surfaces,
                                 self.work / 'transparency' / 'surfaces.png')
                listed = [dict(id=s['id'], root=s['root'], material=s['material'], objects=s['objects'][:4], bbox_px=s['bbox_px'],
                               visible=round(s['fraction'], 4), glass=s['glass'], mirror=s['mirror'], found_by=s['why'],
                               shader={k: v for k, v in s['shader'].items() if v is not None}) for s in surfaces]
                ids = [s['id'] for s in surfaces]

                def validate(value):
                    try:
                        classes = json.loads(value['classes_json'])
                    except ValueError as exc:
                        raise ValueError('classes_json is not valid JSON: %s' % exc) from exc
                    return dict(value, classes=tp.validate_classes(classes, ids))
                name = self.name('transparency_classes')
                answer = self.ask(name, TRANSPARENCY.format(name=name, start=start, surfaces=json.dumps(listed, separators=(',', ':'))),
                                  CLASSES_SCHEMA, images=[sheet], validate=validate)
                classes, chosen, applied, rounds = answer['classes'], {}, [], []
                record['classes'] = classes
                for number in (1, 2):
                    group = [s for s in surfaces if tp.ROUND.get(classes[s['id']]['class']) == number]
                    if not group:
                        continue
                    root, config, state = agent._load(self.work)
                    picked, info = tp.trial_round(root, config, state, start, number, group, classes, list(applied), found['surface_map'])
                    chosen.update(picked)
                    applied += info.get('ops', [])
                    if info:
                        rounds.append(dict(number=number, trials=info['trials'], sheets=tp.trial_sheets(
                            info['packet'], picked, self.work / 'transparency' / ('round_%d' % number))))
                record.update(chosen=chosen, operations=applied, rounds=rounds,
                              trial_sheets=[p for r in rounds for p in r['sheets']])
                if applied:
                    root, config, state = agent._load(self.work)
                    item, layers = tp.apply(root, config, state, start, applied)
                    agent._save(config, state)
                    report = agent._report(root, config, state, ['transparency_1'], start)
                    agent._save(config, state)
                    record.update(candidate='transparency_1', item=item, exterior_layers=layers,
                                  metrics_clip_lpips={k: v.get('__full__') for k, v in report['metrics_clip_lpips'].items()})
        except Exception as exc:  # the stage still finishes with the joint winner
            record.update(candidate=None, error='%s: %s' % (type(exc).__name__, str(exc)[:2000]))
        root, config, state = agent._load(self.work)
        state['agent']['transparency'] = dict(candidate=record['candidate'], start=start)
        agent._save(config, state)
        write(path, record)
        return record

    def finish(self, limitations):
        root, config, state = agent._load(self.work)
        if 'joint' not in state['agent']['winners']:
            agent.program_joint(root, config, state)
            root, config, state = agent._load(self.work)
        record, note, trials = {}, '', []
        if self.transparency:
            record = self.transparent()
            root, config, state = agent._load(self.work)
            if record.get('candidate'):
                note = TRANSPARENCY_DONE.format(start=record['start'], classes=json.dumps(
                    {k: v['class'] for k, v in record['classes'].items()}, separators=(',', ':')),
                    chosen=json.dumps({k: v['choice'] for k, v in record['chosen'].items()}, separators=(',', ':')),
                    candidate=record['candidate'], metrics=json.dumps(record['metrics_clip_lpips'], separators=(',', ':')))
                trials = record['trial_sheets']
            elif record.get('error'):
                note = '\nThe transparency step failed and changed nothing: %s' % record['error'][:300]
        options, eligible = agent.final_options(state)
        default = record.get('candidate') or state['agent']['winners']['joint']
        joint = state['agent']['selections'].get('joint', {})
        renders = [state['candidates'][o]['item']['render'] for o in options]
        sheets = [p for o in options for p in agent._candidate_images(root, config, state, o)[2:]]
        composed = ' (composed per-root texture mix)' if state['agent']['winners'].get('texture') == 'texture_agent_mix' else ''
        from aha3d.engine import final_review
        final, review = final_review.run(self, config, state, FINAL.format(
            second=agent.STAGES[1], composed=composed, joint=joint.get('reason', ''), transparency=note, options=', '.join(options),
            sheets=', then their photo/render crop sheets' if sheets else '', eligible=eligible, default=default,
            rule='transparency step' if record.get('candidate') else 'joint rule'),
            FINAL_SCHEMA, [agent.review_photo(config), *renders, *sheets, *trials], eligible, final_validator(eligible))
        state['agent']['final_review'] = {k: review[k] for k in ('thread_id', 'started_at', 'packet', 'answer')}
        agent._save(config, state)
        result = agent.finalize(self.work, final['select_id'], final['reason'], final['limitations'] or limitations)
        published = read(result['result'])
        published.update(control='fixed program loop with independent final review', profile=PROFILE_ID,
                         decisions=str(self.thread.path), usage=final_review.combined_usage(self.thread, review), final_default=default,
                         final_review_conversation={k:v for k,v in review.items() if k not in ('response_usage', 'usage')},
                         transparency=str(self.work / 'fixed' / 'transparency.json') if self.transparency else None)
        write(result['result'], published)
        return published

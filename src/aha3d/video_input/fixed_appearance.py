"""The video appearance controller: lighting then texture decisions over the multi-view appearance operations.

The agent decides; the program applies, renders, compares, fits and selects (video_input/appearance.py holds
the operations). Prompts carry a bounded summary of the inventory and keyframe plan; context that does not
fit is staged in files the agent reads, never truncated.
"""
import copy
import fnmatch
import json
import math
from pathlib import Path

from aha3d.oss_config import DEFAULT_APPEARANCE_MODEL
from aha3d.io import file_record, now, read, signature, write, write_frozen
from aha3d.engine.decision import NO_TOOLS
from aha3d.engine.appearance import PROPOSAL, DECISION, proposal_validator, decision_validator
from aha3d.engine.appearance_trim import compact_materials, emissive
from aha3d.engine.improved import CheckedThread
from aha3d.engine.texture_check import matching_material_roots
from aha3d.video_input import appearance as backend
from aha3d.video_input import appearance_decisions as decisions
from aha3d.video_input.fixed_inputs import load_inputs
from aha3d.video_input.proposal_reference import MATERIAL_ROUTING, PROCEDURAL_GUIDANCE


def fresh_images(thread, images):
    sent = {str(Path(im['path']).resolve()): im.get('file')
            for call in thread.state['calls'] if call.get('status') == 'validated' for im in call.get('images', [])}
    fresh = []
    for path in images:
        key = str(Path(path).resolve())
        record = file_record(path)
        if sent.get(key) != record:
            sent[key] = record
            fresh.append(key)
    return fresh

def video_validator(validate, inputs, *, inventory=None, object_inventory=None):
    """Preserve valid decisions and record defects local to a texture proposal."""
    def target_check(op):
        if not inventory:
            return
        names = op['objects']
        matching = [data for root, data in inventory.get('roots', {}).items()
                    if any(fnmatch.fnmatchcase(root, name) for name in names)]
        available = {slot['material'] for data in matching for objects in data.get('views', {}).values()
                     for obj in objects for slot in obj.get('materials', []) if slot.get('material')}
        if (len(matching) == len(names) and available and not any(fnmatch.fnmatchcase(name, op['source_material']) for name in available)
                and not (object_inventory and matching_material_roots(object_inventory, [op]))):
            raise ValueError('source_material %r does not exist on %s; available visible slots: %s' %
                             (op['source_material'], names, sorted(available)))

    def check(value):
        value = dict(value)
        encoded = bool(value.get('proposal_json'))
        try:
            proposal = json.loads(value['proposal_json']) if encoded else value.get('proposal')
        except ValueError:
            return validate(value)
        if isinstance(proposal, dict) and not proposal.get('light_groups'):
            proposal = backend.prepare_texture_proposal(proposal, inputs.frames, target_check)
            if encoded:
                value['proposal_json'] = json.dumps(proposal)
            else:
                value['proposal'] = proposal
        return validate(value)
    return check


def recorded(work, name, operation):
    path = Path(work) / 'fixed' / (name + '.json')
    if path.exists():
        receipt = read(path)
        if receipt['status'] != 'complete':
            raise ValueError('Program step incomplete/interrupted: %s; inspect its saved outputs before recovery' % path)
        return receipt['result']
    write(path, dict(status='running', started_at=now()))
    result = operation()
    write(path, dict(status='complete', result=result, finished_at=now()))
    return result


INLINE_CONTEXT_CHARS = 32000
REFERENCE_ASSETS = Path(__file__).with_name('assets')

BASE_RULES = '''FIXED VIDEO APPEARANCE. Refine one scene across all calibrated views. Geometry, non-light transforms,
cameras, visibility, render/raster/seed/color settings, exposure, white balance and timing are locked.

proposal_json encodes one object with the plain keys observations (nonempty concrete source observations),
materials, light_groups, material_responses and material_coverage (arrays). Include a material_coverage
entry {"root":"exact root","action":"keep or change","reason":"source evidence"} for every root in a full
proposal. Lighting fills only light_groups and texture fills only materials, besides observations and coverage.
The allowance is two lighting applies, two texture applies and four total. Supply the next stage's proposal
on review-time selection when requested. review_json is a compact {"candidate":"better|tie|worse: finding"}
map. For texture selection, choices_json maps reviewed roots to eligible candidates. Omitted roots retain their
incumbents. The program publishes the assembled materials after independent gain checks. It records invalid material entries
and applies the valid entries.

LIGHTING. Propose sources, positions, directions, colors and sizes. The program fits group intensities
(lighting_N_fit or lighting_fit_0 for the stage input). In fitted lighting review, judge only fitted intensities.
Keep existing window area lights at positive starting energy so the multiplicative fit can estimate or remove their contribution.
size applies to AREA lights only. POINT and SPOT reject size. Use spot_size and spot_blend for SPOT.
Light-group IDs render, combined, neutral and window_only are reserved.

SELECTION. Use scores alongside the actual photographs, renders and findings. CLIP cosine is higher better,
LPIPS is lower better. Leave missing scores unscored. Explain disagreements between metrics and visual findings.
Review each material root independently for identity, color, pattern and source-inconsistent artifacts.
Better promotes, tie or uncertainty retains the incumbent, worse rejects.
'''

COVERAGE_RULE = '''
COVER EVERY USABLE OBJECT. Each visible root shown unoccluded at roughly 40x40 source pixels or more gets
a procedural finish, source texture or photo-matched parameters in a full texture proposal. Mark a root keep only with a
concrete obstacle such as insufficient visibility or size in all keyframes, occlusion, window glazing, emission or a failed photo attempt.
'''

LIGHTING_RULES = '''
Use the Blender 5.2 Cycles AgX lighting chart as a continuous color-temperature reference to match the color cast on white plaster (interpolate between swatches rather than snapping to extreme endpoints).
Keep each distinct window opening, direct sun beam, room bounce, and hallway/fixture source in its own independent light group so the intensity fit can calibrate each window and localized patch separately.
'''

COLOR_OVERRIDE = '''
Automatic RGB fitting handles normal surfaces by default. Never set lock_color=true on large matte or satin structural surfaces (floors, walls, ceilings).
Only if review shows a failed fit on a small, occluded, backlit or strongly reflective outlier, use Python to inspect or measure the photo and propose explicit color, roughness and scale_m with lock_color=true to preserve your values during later fits.
'''

TEXTURE_RULES = '''
TEXTURE. Use parameters, procedural or source_texture.
In the Blender 5.2 Cycles AgX material chart, read linear RGB brightness from Row 1. Use the lighter swatches for light curtains, fabrics and walls.
Match highlight width to Row 2 to choose gloss, satin or matte and roughness.
Match Row 3 with fabric_weave and translucency 0.08..0.20 for medium backlit drapes, sheer for open voile, and procedural glass with finish="gloss" for all clear drinking glasses, domes, bottles and vases.
For source_texture, set frame=SLOT on the material operation alongside objects and source_material.
Use the exact inventory material slot name and the frame slot's native top-left source pixels.
Projected boxes guide crop selection. Confirm correspondence in the photos.
- box_repeat: use crop_px for a flat, genuinely repeating finish. Choose a square-on, resolved source patch.
For natural slabs and dressed stone walls use photo-calibrated procedural stone. Preserve a well-covered unique
vein with planar_complete. Finish existing staggered backsplash tile faces with glazed ceramic.
- planar_complete: cover one coplanar surface per operation with source_surface_polygon, occluder_polygons and sample_patch.
- camera: use mask_px and fill_crop_px for small or curved objects. Judge the projection in other views.
Leave delight to the program.
The texture candidate shows the authored patterns with any gains accepted per root. Judge its pattern and finish.
Check held-out views for seams and bands where the modeled pattern shows through.
Never revert a visibly textured wood floor (planks or herringbone parquet) to an untextured solid-color lighting/original candidate during review, even if a flat average color scores slightly lower LPIPS; always keep the better textured floor candidate.
''' + COLOR_OVERRIDE + PROCEDURAL_GUIDANCE + '\n' + MATERIAL_ROUTING + '\n' + COVERAGE_RULE


def summarize_plan(plan):
    lighting = plan.get('lighting', {})
    return dict(lighting={k: copy.deepcopy(lighting.get(k, [])) for k in ('frames', 'held_out')},
                policy=plan.get('policy', 'Fit named keyframes; additional checking views are diagnostics'))


def _union(boxes):
    boxes = [b for b in boxes if isinstance(b, (list, tuple)) and len(b) == 4 and
             all(isinstance(v, (int, float)) and math.isfinite(v) for v in b) and b[2] > b[0] and b[3] > b[1]]
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)] if boxes else None


def summarize_inventory(inventory, plan=None, bounds=None):
    """One root/view row, exact visible slot/material identities, no part listings."""
    roots = {}
    for identity, source in inventory.get('roots', {}).items():
        selected = (plan or {}).get('texture', {}).get(identity, {})
        root = dict(keyframes=copy.deepcopy(source.get('keyframes', selected.get('frames', []))),
                    held_out=copy.deepcopy(source.get('held_out', selected.get('held_out'))), views={})
        for slot, parts in source.get('views', {}).items():
            slots = {(p.get('slot'), p.get('material')) for part in parts for p in part.get('materials', [])
                     if p.get('material')}
            row = dict(bbox_px=_union([part.get('bbox_px') for part in parts]),
                       material_slots=[dict(slot=slot_id, material=name) for slot_id, name in
                                       sorted(slots, key=lambda x: (str(x[0]), x[1]))])
            selected_boxes = [r['bbox_px'] for r in selected.get('rows', []) if
                              str(r.get('slot')) == str(slot) and r.get('bbox_px')]
            if selected_boxes:
                row['keyframe_bbox_px'] = _union(selected_boxes)
            root['views'][str(slot)] = row
        # Preserve supplied source-photo boxes separately from projected bounds.
        if source.get('photo_boxes') is not None:
            root['photo_boxes'] = copy.deepcopy(source['photo_boxes'])
        for key in ('bbox_min', 'bbox_max', 'semantic_class', 'size'):
            value = (bounds or {}).get(identity, {}).get(key, source.get(key))
            if value is not None:
                root[key] = copy.deepcopy(value)
        roots[identity] = root
    return dict(roots=roots, materials=compact_materials(inventory.get('materials', {})),
                lighting_inventory=copy.deepcopy(inventory.get('lighting_inventory')),
                lighting_keyframes=copy.deepcopy(inventory.get('lighting_keyframes', [])),
                lighting_held_out=copy.deepcopy(inventory.get('lighting_held_out', [])),
                coordinate_conventions=inventory.get('coordinate_conventions'))


def world_bounds(config):
    """Use the exact selected geometry receipt; unavailable bounds stay explicit."""
    source = Path(config['source_scene']).resolve()
    if config.get('window_screens'):
        screens = read(config['window_screens'])
        if Path(screens['scene']).resolve() != source or screens['scene_file'] != file_record(source):
            raise ValueError('Window-screen geometry differs from the appearance source')
        source = Path(screens['source_scene']).resolve()
    publication = source.with_suffix('.publication.json')
    if publication.is_file():
        saved = read(publication)
        if file_record(source) != saved['output']:
            raise ValueError('Published geometry changed')
        source = (source.parent / saved['input']['source']).resolve()
        if not source.is_file():
            return dict(status='unavailable', roots={}, reason='Selected geometry build directory is unavailable')
        if file_record(source) != saved['input']['source_file']:
            raise ValueError('Selected geometry version changed')
    else:
        return dict(status='unavailable', roots={}, reason='No bound selected geometry summary available')
    summary_path = source.with_name('scene_summary.json')
    if summary_path.is_file():
        summary = read(summary_path)
    else:
        summary_path = source.with_name('saved_inspection.json')
        if not summary_path.is_file():
            return dict(status='unavailable', roots={}, reason='Selected geometry summary is missing')
        record = read(summary_path)
        if Path(record['scene']).resolve() != source or record['scene_file'] != file_record(source):
            raise ValueError('Selected geometry inspection differs from its source')
        summary = record['summary']
    rows = list(summary.get('roots', []))
    rows += [row for view in summary.get('views', []) for row in view.get('roots', [])]
    roots = {}
    for row in rows:
        if row.get('bbox_min') is None or row.get('bbox_max') is None:
            continue
        value = {k: copy.deepcopy(row[k]) for k in ('bbox_min', 'bbox_max', 'semantic_class', 'size') if k in row}
        if row['id'] in roots and roots[row['id']] != value:
            raise ValueError('World bounds vary between views of the same static root: ' + row['id'])
        roots[row['id']] = value
    return dict(status='available' if roots else 'unavailable', roots=roots,
                summary=str(summary_path), summary_file=file_record(summary_path),
                reason=None if roots else 'Selected geometry summary contains no world bounds')


class Stage:
    window_note = ''  # window_screens.summary for the prompts; set in __init__ when the step ran

    def __init__(self, config, out, root, thread=None):
        work = Path(config.get('work_dir') or Path(out)/'appearance_control').resolve()
        supplied = None
        if config.get('mode') != 'fast_analytical':
            supplied = thread if thread is not None else CheckedThread(work/'decisions',
                model=config.get('model') or DEFAULT_APPEARANCE_MODEL, effort=config.get('reasoning_effort') or 'high',
                transport='app-server', deadline_unix=config.get('appearance_deadline_unix'),
                timeout=config.get('appearance_decision_timeout', 3600),
                max_answer_chars=config.get('appearance_max_answer_chars'))
        try:
            self._init(config, out, root, supplied)
        except BaseException:
            if supplied is not None and thread is None:
                supplied.close()
            raise
        # Appearance-only instructions sent once per thread, file proposals, manifests and failure packets.
        if supplied is not None:
            decisions.configure(supplied, config, root, work)
        self._pending_material_context = None
        self._pending_texture_sheets = []

    def _init(self, config, out, root, thread):
        config = dict(config, mode=config.get('mode', 'full'), skip_failed_operations=config.get("skip_failed_operations", True))
        self.out, self.root = Path(out).resolve(), Path(root).resolve()
        self.work = Path(config.get('work_dir') or self.out / 'appearance_control').resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.inputs = load_inputs(config['frames'], config['cameras'])
        from aha3d.code_identity import appearance_code
        binding = dict(config=signature(config), inputs=self.inputs.binding, source_scene=file_record(config['source_scene']),
                       keyframes=file_record(config['keyframes']), code=appearance_code(Path(__file__).resolve().parents[3]))
        path = self.out / 'fixed_binding.json'
        if path.exists() and read(path) != binding: raise ValueError('Fixed appearance binding differs; use a new output')
        write_frozen(path, binding)
        normalized = self.out / 'observations.json'
        write_frozen(normalized, dict(self.inputs.manifest, frames=self.inputs.frames))
        config = dict(config, frames=str(normalized))
        if not (self.work / 'fixed_summary.json').exists():
            summary = backend.init(config, self.out, self.root)
            write(self.work / 'fixed_summary.json', summary)
        self.config = read(self.work / 'agent_config.json')
        self.window_note = ''
        if config.get('window_screens'):
            from aha3d.video_input.window_screens import summary
            self.window_note = summary(read(config['window_screens']))
        self.summary = read(self.work / 'fixed_summary.json')
        self.model = config.get('model') or DEFAULT_APPEARANCE_MODEL
        self.effort = config.get('reasoning_effort') or 'high'
        self.thread = thread
        state = self.state()
        state['agent'].update(control='fixed_video',
                              started_at=state['agent'].get('started_at') or now(), model=self.model, reasoning_effort=self.effort)
        backend._save(self.config, state)

    def state(self): return read(self.work / 'state.json')
    def once(self, name, operation): return recorded(self.work, name, operation)

    def validate(self, validate):
        return video_validator(validate, self.inputs, inventory=read(self.summary['compact_inventory']))

    def merged_after_failure(self, validate, failed, roots):
        """VALIDATE a correction listing only its redone roots, then return the failed proposal with those roots
        replaced (appearance_decisions.merge_failed), validated again as a complete proposal."""
        from aha3d.video_input.appearance_decisions import merge_failed, object_roots
        def check(value):
            value = validate(value)
            if value.get('action') != 'correct':
                return value
            merged, record = merge_failed(failed, value['proposal'], object_roots(read(self.summary['compact_inventory'])))
            # Complete coverage again, unless the failed proposal was itself a partial correction (correction_of kept).
            complete = proposal_validator('texture', [] if merged.get('correction_of') else roots, allow_texture_skips=True)
            skipped = merged.get('invalid_material_operations', []) + value['proposal'].get('invalid_material_operations', [])
            if skipped:
                merged['invalid_material_operations'] = skipped
            merged = self.validate(complete)(dict(proposal_json=json.dumps(merged)))['proposal']
            return dict(value, proposal=merged, failure_delta=record)
        return check

    def texture_inventory(self, keys=None):
        plan = backend._plan(self.config)
        _, state = backend.view_state(self.root, self.config, self.state(), plan['lighting']['frames'][0])
        return backend.read_inventory(state['baseline']['inventory'], keys)

    def _ask(self, name, prompt, schema, images=(), validate=None):
        if self.config.get('texture_check', True) and validate is not None:
            from aha3d.engine.appearance import Stage as PhotoStage
            validate = PhotoStage.texture_validator(self, name, validate, advisory=True)
        from aha3d.video_input import prefetch
        answer = prefetch.decision_wait(self, name, lambda: self.thread.ask(
            name, NO_TOOLS + '\n' + prompt, schema, images=fresh_images(self.thread, images), validate=validate))
        state = self.state(); state['agent']['thread'] = self.thread.thread_id
        backend._save(self.config, state)
        return answer

    def _context_file(self, name, text):
        """Keep complete, versioned context files without replacing prior requests."""
        folder = self.work/'fixed/context'; folder.mkdir(parents=True, exist_ok=True)
        path = folder/name
        version = 0
        while path.exists() and path.read_text() != text:
            version += 1
            path = folder/('%s.%03d%s' % (Path(name).stem, version, Path(name).suffix))
        if not path.exists():
            temporary = path.with_name('.'+path.name+'.tmp')
            temporary.write_text(text); temporary.replace(path)
        return str(path.resolve())

    def _stage_if_needed(self, prompt, section):
        limit = INLINE_CONTEXT_CHARS
        if len(NO_TOOLS+'\n'+prompt) <= limit:
            return prompt
        # Stage the exact request plus the complete underlying source data. The
        # existing compact representation is still used for requests that fit.
        context = copy.deepcopy(getattr(self, '_context_bundle', {}))
        context.update(frames=read(self.config['frames']), cameras=read(self.config['cameras']))
        bundle = self._context_file('complete_inventory.json', json.dumps(context, indent=2)+'\n')
        request = self._context_file(section+'.txt', prompt)
        index = dict(roots=list(context.get('inventory', {}).get('roots', {})),
            materials=list(context.get('source_inventory', {}).get('materials', {})),
            frame_slots=list(range(len(context['frames']['frames']))))
        reference = ('REQUIRED STAGED APPEARANCE CONTEXT. Before making this proposal or selection, use the enabled '
            'local file/script tools to read the COMPLETE request at '+request+' and its COMPLETE inventory/source '
            'context at '+bundle+'. This required read supersedes earlier no-tools wording. Parse/read in pieces '
            'if tool output is truncated; do not treat a partial preview as the full context. All roots, material '
            'slots, frame fields and rules are retained in these files. Follow the original request and unchanged '
            'structured controller response schema.\nCOMPLETE ID INDEX: ')
        inline = reference+json.dumps(index, separators=(',', ':'))
        if len(NO_TOOLS+'\n'+inline) <= limit:
            return inline
        index_path = self._context_file(section+'_index.json', json.dumps(index, indent=2)+'\n')
        return reference+'Read the complete index file '+index_path+'; no IDs are omitted.'

    def rules(self):
        # The prompt carries a bounded inventory summary, never the giant original inventory.
        self._pending_material_context = None
        plan = backend._plan(self.config)
        bounds = world_bounds(self.config)
        original_inventory = read(self.summary['compact_inventory'])
        inventory = summarize_inventory(original_inventory, plan, bounds['roots'])
        self._context_bundle = dict(plan=plan, inventory=inventory, source_inventory=original_inventory, bounds=bounds)
        compact_plan = summarize_plan(plan)
        prefix = BASE_RULES + '\nKEYFRAME PLAN:\n' + json.dumps(compact_plan, separators=(',', ':'))
        prefix += '\nWORLD BOUNDS: ' + ('Exact selected geometry summary.' if bounds['status'] == 'available' else bounds['reason'])
        prefix += self.window_note
        # The first lighting review also requests the first texture proposal.
        lighting = dict(lighting_inventory=inventory['lighting_inventory'],
                        emissive_materials={name: inventory['materials'][name]
                            for name in emissive(original_inventory.get('materials', {}))},
                        roots={name: {k:v for k,v in row.items() if k in
                               ('bbox_min','bbox_max','semantic_class','size')} for name,row in inventory['roots'].items()})
        prompt = prefix + '\nLIGHTING INVENTORY:\n' + json.dumps(lighting, separators=(',', ':')) + \
                 '\nExact material slots, source boxes and frame slots follow with the first texture proposal request.\n'
        from .material_context import material_reference
        self._pending_material_context = material_reference(self) + TEXTURE_RULES
        prompt = self._stage_if_needed(prompt, 'initial_rules')
        write(self.work/'fixed/compact_context.json', dict(plan=compact_plan, inventory=inventory,
            bounds=bounds, deferred_materials=True, first_request_chars=len(prompt),
            deferred_material_chars=len(self._pending_material_context),
            source_inventory_file=file_record(self.summary['compact_inventory'])))
        return prompt

    def ask(self, name, prompt, schema, images=(), validate=None):
        lighting_review = name.startswith('d_lighting_review_')
        pending_context = getattr(self, '_pending_material_context', None) if lighting_review else None
        pending_sheets = getattr(self, '_pending_texture_sheets', ()) if lighting_review else ()
        if pending_context:
            prompt += pending_context
        if pending_sheets:
            images = [*images, *pending_sheets]
        if name == 'd_lighting_review_1' and pending_context:
            images = [*images, REFERENCE_ASSETS / 'material_ref_chart.jpg']
        elif name == 'd1_lighting_proposal':
            images = [*images, REFERENCE_ASSETS / 'lighting_ref_chart.jpg']
            prompt += LIGHTING_RULES
        if name in ('d1_lighting_proposal', 'd1_texture_proposal'):
            record = next((c for c in self.thread.state['calls'] if c['name'] == name), None)
            resume_proposal = (record and record['status'] == 'retry_authorized'
                               and read(Path(record['directory']) / 'schema.json') == decisions.file_schema(schema))
            if not resume_proposal:
                schema = DECISION
                prompt += ('\nFor this initial proposal, set action="correct", select_id="", choices_json="", '
                           'review_json="{}", reason="", and limitations=[].')
        prompt = self._stage_if_needed(prompt, name)
        # Manifest, proposal_path schema and file loader.
        prompt, schema, validate = decisions.prepare(self, name, prompt, schema, validate)
        answer = decisions.receive(self, name, self._ask(name, prompt, schema, images=images, validate=validate))
        if pending_context:
            self._pending_material_context = None
        if pending_sheets:
            self._pending_texture_sheets = []
        return answer

    def lighting_evidence(self):
        images = []
        self._pending_texture_sheets = []
        for path in self.summary['baseline_sheets']:
            if 'texture_photos' in Path(path).parent.name:
                self._pending_texture_sheets.append(path)
            else:
                images.append(path)
        fit = self.once('lighting_prefit', lambda: backend.fit_candidate(self.work, 'lighting', 'original'))
        if fit.get('sheets'):
            images = [p for p in images if 'baseline_lighting' not in Path(p).parent.name]
        images += fit.get('sheets', [])
        return images

    def run_fast(self, result_path):
        state = self.state()
        if 'texture' not in state['agent']['winners']:
            seed = self.once('analytical_seed', lambda: backend.analytical_seed(self.root, self.config, state))
            reason = 'Geometry lighting with an interior fill when needed'
            state = self.state()
            state['agent']['winners'].update(lighting=seed, texture=seed)
            state['agent']['selections'].update(
                lighting=dict(selected=seed, reason=reason),
                texture=dict(selected=seed, status='not_applicable', reason='Geometry materials retained for albedo fitting'))
            backend._save(self.config, state)
        self.fit_joint()
        return self.publish(result_path, [])

    def run(self):
        result_path = self.out / 'appearance_result.json'
        if result_path.exists():
            result = read(result_path)
            if file_record(result['scene']) != result['scene_file']: raise ValueError('Final appearance scene changed')
            result.update(control='fixed_video', model=self.model, reasoning_effort=self.effort, source_fidelity='unaccepted')
            if 'profile' in result: result['profile'] = dict(result['profile'], id='video_appearance_fixed')
            write(result_path, result)
            return result
        if self.config.get('mode') == 'fast_analytical':
            return self.run_fast(result_path)
        roots = self.summary['roots']
        rules = self.rules()
        images = self.lighting_evidence()
        proposal = self.ask('d1_lighting_proposal', rules + '\nPropose the first lighting candidate in proposal_json.',
                            PROPOSAL, images=images,
                            validate=self.validate(proposal_validator('lighting', roots, allow_texture_skips=True)))['proposal']
        for kind in backend.STAGES[:2]:
            next_kind = 'texture' if kind == 'lighting' else None
            selected_decision = self.work / 'fixed' / ('decision_' + kind + '.json')
            if kind in self.state()['agent']['winners']:
                proposal = read(selected_decision).get('proposal')
                continue
            attempt = 0
            while True:
                attempt += 1
                proposal_path = self.work / 'fixed' / ('%s_%d_proposal.json' % (kind, attempt))
                write(proposal_path, proposal)
                applied = self.once('apply_%s_%d' % (kind, attempt), lambda: backend.apply(self.work, kind, proposal_path))
                state = self.state(); start = stage_input = backend.image_agent.stage_input(state, kind)
                # A texture correction lists only the roots it redoes, applied to the stage input; the others keep
                # the texture candidate it corrects (the one just applied).
                corrected = 'texture_%d' % state['agent']['applied']['texture']
                partial_correction = kind == 'texture' and corrected in state['candidates']
                # A failed apply made no candidate: a correction lists only the roots it redoes and is merged
                # into the failed proposal, which is applied whole to the stage input.
                failed_delta = kind == 'texture' and not partial_correction and applied.get('status') == 'failed'
                allowed = sorted({start, *[n for n in state['candidates'] if n.startswith(kind + '_')]})
                if kind == 'lighting':
                    # Only program-fitted intensities are rendered for review and selectable.
                    allowed = backend.fitted_lighting(state) or [start]
                    start = backend.lighting_incumbent(state)
                elif kind == 'texture':
                    # Review the brightness fit when it produced a texture candidate.
                    allowed = sorted({start, *backend.texture_review(state)})
                report = self.once('compare_%s_%d' % (kind, attempt), lambda: backend.compare(self.work, allowed, start))
                left = min(backend.BUDGET[kind] - state['agent']['applied'][kind],
                           backend.MAX_APPLIES - sum(state['agent']['applied'].values()))
                prompt = ('Review %s evidence. Applied result: %s\nMetrics: %s\nAllowed: %s. ' %
                          (kind, json.dumps(applied), json.dumps(report.get('metrics_clip_lpips')), allowed))
                if left and partial_correction:
                    prompt += ('You may correct once: action=correct and proposal_json lists ONLY the operations of the roots you '
                               'redo. Each redone root gets exactly those operations, applied to the stage input %s; every root you do '
                               'not name keeps its texture from %s and is neither re-applied nor re-rendered, so do not repeat '
                               'unchanged operations, and give material_coverage only for the redone roots. '
                               % (stage_input, backend.reviewed_texture(state, corrected)))
                elif left and failed_delta:
                    prompt += ('You may correct once: action=correct and proposal_json lists ONLY the operations of the roots you '
                               'redo. The program merges them into the failed proposal %s: each redone root gets exactly your '
                               'operations, every other root keeps its operations from that proposal (an operation there that also '
                               'names a redone root keeps only its other objects), and the merged proposal is applied to the '
                               'stage input %s. Give material_coverage only for the redone roots. ' % (proposal_path, stage_input))
                else:
                    prompt += ('You may correct once; action=correct and proposal_json supplies the replacement. ' if left else 'No applies remain. ')
                if kind == 'lighting' and left > 0:
                    prompt += ('If you still see a clearly missing major light source or dark region, such as a dark hallway or '
                               'missing window sun patch, use action: "correct" before advancing to textures. ')
                partial = backend.redone(state, allowed) if kind == 'texture' else []
                if partial:
                    prompt += ('%s. This comparison shows only those redone roots, plus the whole lighting keyframes; the other roots '
                               'were compared before. A root left out of choices_json retains its own incumbent. ' % '; '.join(
                                   '%s is %s with only the roots its correction redid replaced (%s)' % (
                                       n, state['candidates'][n]['provenance'].get('corrects', 'the corrected candidate'),
                                       ', '.join(backend.redone_roots(state, n))) for n in partial))
                if kind == 'texture':
                    prompt += ('Otherwise action=select. Give choices_json for each reviewed root you select. '
                               'Use an allowed ID for select_id and record findings in review_json. ')
                    if left:
                        prompt += COLOR_OVERRIDE
                else:
                    prompt += 'Otherwise action=select, select_id gives the lighting winner, review_json records findings.'
                if next_kind: prompt += ' On selection also supply the next %s proposal in proposal_json.' % next_kind
                else: prompt += ' On selection leave proposal_json empty.'
                validate = self.validate(decision_validator(kind, allowed, roots, can_correct=left > 0, next_kind=next_kind,
                                                            partial_correction=partial_correction or failed_delta,
                                                            partial_choices=kind == 'texture', allow_texture_skips=True))
                if failed_delta:
                    validate = self.merged_after_failure(validate, proposal, roots)
                decision = self.ask('d_%s_review_%d' % (kind, attempt), prompt, DECISION, images=report['sheets'],
                                    validate=validate)
                if decision['action'] == 'correct':
                    proposal = decision['proposal']
                    if partial_correction:
                        proposal = dict(proposal, correction_of=corrected)
                    continue
                write(selected_decision, decision)
                self.once('select_' + kind, lambda: backend.select(self.work, kind, decision['select_id'], decision['reason'], decision['choices']))
                proposal = decision.get('proposal'); break
        self.fit_joint()
        return self.publish(result_path, read(selected_decision).get('limitations') or [])

    def fit_joint(self):
        state = self.state()
        if 'joint' not in state['agent']['winners']:
            self.once('joint_retry', lambda: backend.program_joint(self.root, self.config, state))

    def publish(self, result_path, limitations):
        state = self.state()
        chosen = state['agent']['winners']['joint']
        selections = state['agent']['selections']
        reason = selections.get('joint', {}).get('reason') or 'Assembled per-root material winner'
        self.once('finalize', lambda: backend.finalize(self.work, reason, limitations))
        if self.thread is not None:
            self.thread.close()
        result = read(result_path)
        result.update(control='fixed_video', model=self.model, reasoning_effort=self.effort, source_fidelity='unaccepted',
                      accepted=False, formal_acceptance=False,
                      quality_review=dict(status='advisory', accepted=False),
                      decisions=str(self.work / 'decisions') if self.thread is not None else None)
        if 'profile' in result:
            result['profile'] = dict(result['profile'], id='video_appearance_fixed')
        result['final_review'] = dict(mode='per_root_publication', selected=chosen, reason=reason)
        result['usage'] = self.thread.usage() if self.thread is not None else dict(calls=0)
        write(result_path, result)
        return result


def run(config, out, root, thread=None):
    stage = Stage(dict(config, project_root=str(root)), out, root, thread=thread)
    try:
        return stage.run()
    finally:
        from aha3d.video_input import prefetch
        prefetch.close(stage)
        if stage.thread is not None:
            stage.thread.close()

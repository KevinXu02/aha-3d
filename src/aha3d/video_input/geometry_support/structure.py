"""Room-shell preparation and protected editable-scene authoring.

The source inventory contains architectural surfaces only. Furniture remains an
incremental authoring decision. Shell records use the existing {path, file} API.
"""
from itertools import count
import json
from pathlib import Path
import numpy as np

from aha3d import json_query
from aha3d.video_input import agent_policy, shell_review_context, wall_geometry

from aha3d.engine.decision import DecisionError, STRING, INTEGER, array, ask_payload, strict_object
from aha3d.engine.geometry import compile_script
from aha3d.engine.improved import CheckedThread
from aha3d.io import file_matches, file_record, lock, read, write, write_frozen
from aha3d.video_input import agent_tools, geometry_review_pages, object_context, shell_fit
from aha3d.video_input import adaptive_tools as atomic
from aha3d.engine.decision import BOOLEAN
PHOTO_BOX = strict_object(dict(slot=INTEGER, bbox_xyxy=array(INTEGER)))
OBJECT = strict_object(dict(id=STRING, semantic_class=STRING, name=STRING, furniture=BOOLEAN,
                            observation=STRING, photo_boxes=array(PHOTO_BOX)))
INVENTORY_SCHEMA = strict_object(dict(objects=array(OBJECT), uncertainties=array(STRING)))


def source_cameras(data, slots):
    return [dict(slot=s, source_frame=data.frames[s]['source_frame'], K=data.K(s).tolist(),
                 c2w=data.pose(s).tolist()) for s in slots]


def _stage_measurements(self):
    """Optional RGB-derived reference; the calibration world must already match."""
    import numpy as np
    path = self.config.get('reference')
    if not path: return dict(reference='No RGB-derived 3D reference supplied; reason from posed RGB')
    with np.load(path) as data:
        vertices = data['vertices']
        valid = np.isfinite(vertices).all(1)
        if 'measurement_valid' in data: valid &= data['measurement_valid'].astype(bool)
        if 'layer' in data: valid &= data['layer'] == 0
        points = vertices[valid]
        if not len(points): raise ValueError('RGB-derived reference has no valid static points')
        provided = self.config.get('reference_source') == 'provided_rgbd'
        return dict(reference=path, reference_source='provided_rgbd' if provided else 'pi3x',
                    bounds_percentile_2_98=np.percentile(points, [2, 98], axis=0).tolist(),
                    coordinate_requirement='Reference must already be in the source camera world; ' +
                        ('supplied measured depth in metres; sensor holes and uncertainty retained' if provided else 'inferred geometry, not measured depth'))

from aha3d.video_input.fixed_selection import overview, overview_views, select_views
from . import structure_patches

MODEL = 'gpt-6.1-sol'
HERE = Path(__file__).resolve().parent


def effort(config, name):
    shell = config.get('shell_stage') or {}
    if name.startswith(('structure_patch_review', 'd0_shell_review_')):
        review = shell.get('review_reasoning_effort')
        if review is not None:
            return review
        override = shell.get('reasoning_effort')
        if override is not None:
            return 'low' if override == 'low' else 'medium'
        base = config.get('reasoning_effort', 'high')
        return 'low' if base == 'low' else 'medium'
    override = shell.get('reasoning_effort')
    if override is not None:
        return override
    return config.get('reasoning_effort', 'high')


class Stage:
    def __init__(self, config, data, out, root, thread):
        self.config, self.data = config, data
        self.out, self.root, self.thread = out, root, thread

    def ask(self, name, prompt, schema, images=(), validate=None, **unused):
        if self.config.get('structure_corrections'):
            prompt += ('\nBLOCKING USER STRUCTURAL CORRECTIONS: '+json.dumps(self.config['structure_corrections'])+
                       '\nPreserve these observed parts, shared corners and distinct faces. Do not merge an '
                       'intermediate face into its neighbor. Use confirmed multiview geometry; do not assume '
                       'a conventional 45-degree chamfer, require every fold to be nonorthogonal, or invent '
                       'an angle from one image.')
        if self.config.get('structure_recovery_findings'):
            prompt += ('\nREJECTED SHELL: ' + json.dumps(self.config['structure_recovery_findings']) +
                '\nReassess the implicated architectural planes with fresh, spatially separated source patches. '
                'Do not reuse a rejected plane or approve it to pass the gate. Fitted predictions are uncertain; '
                'exclude foreground boards/cabinets and wrong-plane masks. Rebuild supported topology and '
                'refit from the new evidence; report remaining uncertainty while correcting the room.')
        prompt += getattr(self,'extra_prompt','')
        # Allow one new renamed call and recover any retries saved by earlier runs.
        base = self.config.get('_shell_decision_prefix', '') + name
        errors = []
        for attempt in count():
            call = base if attempt == 0 else base + '_format_retry_%02d' % attempt
            prior = next((c for c in self.thread.state.get('calls', []) if c['name'] == call), None)
            if attempt >= 2 and prior is None:
                break
            if prior and prior.get('status') == 'rejected':
                errors.extend(a.get('rejected', '') for a in prior.get('attempts', []) if a.get('rejected'))
                continue
            correction = ('\nRepair the prior answer format in this same context: ' + json.dumps(errors) +
                '. Correct only the reported input issue; continue using the same source evidence.') if errors else ''
            try:
                return ask_payload(self.thread, call, prompt + correction, schema,
                    images=() if errors else images, validate=validate, model=self.config.get('shell_model', MODEL),
                    effort=effort(self.config, name))
            except DecisionError:
                failed = next((c for c in self.thread.state.get('calls', []) if c['name'] == call), None)
                if not failed or failed.get('status') != 'rejected': raise
                errors.extend(a.get('rejected', '') for a in failed.get('attempts', []) if a.get('rejected'))
        raise DecisionError(f'Decision {base} rejected after format retry: ' + (errors[-1] if errors else 'invalid answer'))

    measurements = _stage_measurements


def accepted_layout(record):
    layout = shell_fit.load(record)
    path = layout.get('validation')
    advisory=layout.get('quality_policy')=='advisory'
    status = read(path).get('status') if path else None
    allowed = ('accepted', 'partial') if advisory else ('accepted',)
    if status not in allowed:
        raise ValueError(f'Shell validation status {status!r} must be one of {allowed} under the current quality policy')
    support = layout.get('numeric_support') or {}
    if not support.get('path') or not file_matches(support['path'], support.get('file'), required=True):
        raise ValueError(f"Accepted shell numerical evidence binding is missing or changed: {support.get('path')}")
    return layout


def seed_inventory(config, data, out):
    """Reuse source declarations only; old masks/layout/decision threads are excluded."""
    source = config.get('structure_seed')
    if not source:
        return None
    source = Path(source).resolve()
    binding = read(source/'binding.json')
    shell_fit.check_shell_inputs(config, data, binding)
    inventory = read(source/'structure_inventory.json')
    plan = read(source/'selection/selection.json')
    if sorted(plan['available']) != list(range(len(data.frames))):
        raise ValueError('Structural seed source-slot cohort differs')
    object_context.validate_objects(inventory['objects'], data)
    if any(o.get('furniture') or not shell_fit.kind(o['semantic_class']) for o in inventory['objects']):
        raise ValueError('Structural seed includes nonstructural objects')
    return dict(source=str(source), inventory=inventory, plan=plan,
                files={name:file_record(source/name) for name in
                       ('binding.json','structure_inventory.json','selection/selection.json')})


def correction_slots(config, data):
    slots=sorted({s for c in config.get('structure_corrections',[]) if isinstance(c,dict)
                  for s in c.get('required_review_slots',[])})
    if any(type(s) is not int or not 0<=s<len(data.frames) for s in slots):
        raise ValueError('Structural correction source slots are outside the input cohort')
    return slots


def check_corrections(layout,config):
    parts={p['id']:p for p in layout['parts']}
    def measured(identity):
        part = parts.get(identity)
        return (part and part['kind'] == 'wall' and not wall_geometry.is_polyline(part)
                and part['plane_source'] in ('multiview_depth', 'perpendicular_depth'))

    for identity in config.get('preserve_measured_plane_ids', []):
        if not measured(identity) or parts[identity]['plane_source'] != 'multiview_depth':
            raise ValueError('Preserving a measured plane requires a fitted straight wall: ' + identity)
    for correction in config.get('structure_corrections',[]):
        if not isinstance(correction,dict): continue
        for identity in correction.get('required_part_ids',[]):
            if identity not in parts:
                raise ValueError('User correction requires structural part '+identity)
        for identity in correction.get('required_fitted_part_ids',[]):
            if not measured(identity):
                raise ValueError('User correction requires a confirmed measured plane: '+identity)
        for key in ('distinct_wall_pairs','nonorthogonal_wall_pairs'):
            for a,b in correction.get(key,[]):
                if a not in parts or b not in parts or parts[a]['kind']!='wall' or parts[b]['kind']!='wall':
                    raise ValueError('User correction needs both distinct wall IDs '+a+', '+b)
                for identity in (a,b):
                    if wall_geometry.total_length(parts[identity]['xy'])<1e-4:
                        raise ValueError('User-corrected wall collapsed: '+identity)
                left, right = parts[a], parts[b]
                if wall_geometry.is_polyline(left) or wall_geometry.is_polyline(right):
                    joins = [(i,j) for i in (0,-1) for j in (0,-1) if left['xy'][i] == right['xy'][j]]
                    if len(joins) != 1:
                        raise ValueError(f'Need one unambiguous shared endpoint for {a} and {b}')
                    normals = [wall_geometry.inward_normals(p['xy'], p.get('normal'))[i]
                               for p,i in zip((left,right), joins[0])]
                else:
                    normals = [left['normal'], right['normal']]
                cosine = abs(float(np.dot(*normals)))
                if key=='distinct_wall_pairs' and cosine>=.99995:
                    raise ValueError('User-corrected angled wall was flattened into its neighbor: '+a+', '+b)
                if key=='nonorthogonal_wall_pairs' and cosine<=.01:
                    raise ValueError('User-corrected angled wall became an ordinary right angle: '+a+', '+b)


def patch_pages(contributing, out):
    from PIL import Image, ImageDraw, ImageFont
    from aha3d.engine.evidence import display, pages
    def sheets():
        tiles = []
        def pack():
            path = out/f'pair_{tiles[0][0]:03d}.jpg'
            if not path.exists():
                font = ImageFont.load_default(size=17)
                width = max(max(im.width, int(font.getlength(key)) + 16) for _, key, im in tiles)
                sheet = Image.new('RGB', (width, sum(im.height+28 for _,_,im in tiles)), '#141c25')
                y = 0
                for _, key, im in tiles:
                    ImageDraw.Draw(sheet).text((8,y+3), key, font=font)
                    sheet.paste(im, (0,y+28))
                    y += im.height+28
                display(sheet, path, overlay=True)
            return dict(path=str(path), keys=[key for _,key,_ in tiles])
        for i,(key,v) in enumerate(contributing.items()):
            with Image.open(v['patch_card']) as src:
                tile = src.convert('RGB')
            # Three labelled source/overlay pairs fit without downsampling the labels.
            tile.thumbnail((960, 1280 // 3 - 28), Image.Resampling.LANCZOS)
            if len(tiles) == 3:
                yield pack()
                tiles = []
            tiles.append((i, key, tile))
        if tiles:
            yield pack()
    yield from pages(sheets())


def review_patches(stage, index, out):
    patches = {f"{o['id']}:{v['slot']}":v for o in index['objects'] for v in o['views']}
    contributing = {key:v for key,v in patches.items() if v['mask_status']=='accepted' and v.get('points')}
    schema = strict_object(dict(reviewed_patches=array(STRING), rejected_patches=array(
        strict_object(dict(id=STRING,slot=INTEGER,reason=STRING))), findings=array(STRING),limitations=array(STRING)))
    answer = dict(reviewed_patches=[], rejected_patches=[], findings=[], limitations=[])
    for i, page in enumerate(patch_pages(contributing, out), 1):
        keys = [k for sheet in page for k in sheet['keys']]
        def validate(value):
            reviewed = set(value['reviewed_patches'])
            rejected = [f"{p['id']}:{p['slot']}" for p in value['rejected_patches']]
            if reviewed-set(keys) or set(rejected)-reviewed or len(set(rejected))!=len(rejected):
                raise ValueError('Review only this page and reject only distinct reviewed keys.')
            return value
        value = stage.ask(f'structure_patch_review_{i:03d}',
            'Inspect each source beside its marked patch. Green retained, orange excluded, yellow declared. '
            'Reject foreground furniture, doors or wrong planes even with strong numerical support. '
            'Record only inspected keys and any uncertainty. Page keys '+json.dumps(keys),
            schema, images=[r['path'] for r in page], validate=validate)
        validate(value)
        for field in answer:
            answer[field].extend(value[field])
    answer['reviewed_patches'] = list(dict.fromkeys(answer['reviewed_patches']))
    missing = sorted(contributing.keys()-set(answer['reviewed_patches']))
    if missing:
        answer['limitations'].append('Contributing patches omitted from review: '+', '.join(missing))
    if not contributing:
        answer['limitations'].append('No accepted patches with points for source review.')
    for rejection in answer['rejected_patches']:
        view=patches[f"{rejection['id']}:{rejection['slot']}"]
        view['mask_status']='rejected by source review: '+rejection['reason']
    write(out/'patch_review.json',answer)
    write(out/'reviewed_index.json',index)
    structure_patches.publish_context(index,out)
    return index,answer


def prepare(config, data, out, root, thread=None):
    """Prepare only architecture from source RGB plus saved predicted geometry."""
    if config.get('structure_layout_seed'):
        from .structure_repair import run
        return run(config,data,out,root,seed=config['structure_layout_seed'],thread=thread)
    root, out = Path(root).resolve(), Path(out).resolve()
    model = config.get('shell_model', MODEL)
    config = dict(config, project_root=str(root), model=model, author_model=model,
                  evidence_limits='log_only')
    if not config.get('reference'):
        raise ValueError('Structural fitting needs a saved camera-aligned reference')
    object_context.validate_reference(data, config['reference'])
    out.mkdir(parents=True, exist_ok=True)
    seed = seed_inventory(config, data, out)
    hints = config.get('_source_inventory_hints')
    reuse_views = bool(hints and thread is not None and isinstance(hints.get('conversation_id'), str)
                       and hints['conversation_id'] == thread.state.get('thread'))
    binding = dict(shell_fit.shell_inputs(config, data),
                   structure_recovery_findings=config.get('structure_recovery_findings', []),
                   model=model, effort=effort(config, 'structure_inventory'), review_effort=effort(config, 'structure_patch_review'),
                   save_raw_candidates=(config.get('shell_stage') or {}).get('save_raw_candidates', False),
                   model_budget=config.get('model_budget'),
                   geometry_review_mode=config.get('geometry_review_mode','advisory'), structure_views=config.get('structure_views', 8),
                   structure_corrections=config.get('structure_corrections',[]),
                   preserve_measured_plane_ids=config.get('preserve_measured_plane_ids',[]),
                   structure_mask_seed=(dict(path=str(Path(config['structure_mask_seed']).resolve()),
                       binding_file=file_record(Path(config['structure_mask_seed'])/'binding.json'))
                       if config.get('structure_mask_seed') else None),
                   structure_seed=dict(path=seed['source'],files=seed['files']) if seed else None,
                   source_inventory_hints=hints,
                   producer={p.name: file_record(p) for p in (Path(__file__),Path(structure_patches.__file__),
                             HERE/'structure_repair.py',Path(shell_fit.__file__),Path(wall_geometry.__file__),
                             Path(shell_review_context.__file__),Path(json_query.__file__))})
    bound = out / 'binding.json'
    write_frozen(bound, binding)
    if seed:
        for path,value in ((out/'structure_inventory.json',seed['inventory']),
                           (out/'selection/selection.json',seed['plan'])):
            # A resumed preparation may have requested further views. Never
            # overwrite its own saved selection with the original seed again.
            if not path.exists(): write(path,value)
        write(out/'seed_reuse.json',dict(source=seed['source'],files=seed['files'],
              policy='Source inventory/native view selection only; no scene, masks, layout or model thread reused'))
    with lock(out / '.prepare.lock'):
        saved = out / 'shell_record.json'
        if saved.exists():
            record = read(saved)
            accepted_layout(record)
            return record
        reviewer = thread or CheckedThread(out / 'decisions', model=model, effort=config.get('reasoning_effort', 'high'), transport='app-server',
            budget=config.get('model_budget'), deadline_unix=config.get('geometry_deadline_unix'))
        from aha3d.video_input.reconstruction_scripts import configure_thread
        configure_thread(reviewer, config, root, role='shell')
        stage = Stage(config, data, out, root, reviewer)
        try:
            plan_path = out / 'selection/selection.json'
            if plan_path.exists():
                plan = read(plan_path)
            else:
                slots = select_views(data, config.get('structure_views', 8),
                                     report_path=out / 'selection/quality.json')
                plan = dict(initial=slots, selected=slots.copy(), available=list(range(len(data.frames))))
                write(plan_path, plan)
            inventory_path = out / 'structure_inventory.json'
            supplied = set(plan.get('displayed_slots', []))
            if inventory_path.exists():
                inventory = read(inventory_path)
            else:
                supplied = set(hints.get('supplied_slots', [])) if reuse_views else set()
                new_slots = [slot for slot in plan['initial'] if slot not in supplied]
                small = [] if reuse_views else overview_views(data, min(24, len(data.frames)))
                sheets = [overview(data, small[i:i+12], out / ('overview_%02d.jpg' % i))
                          for i in range(0, len(small), 12)]
                cameras = out/'selection/source_cameras.json'
                write(cameras, source_cameras(data, range(len(data.frames))))
                density = out/'selection/patch_coverage.json'
                write(density, structure_patches.patch_coverage(config['reference'], data))
                prompt = (
                    'Focus on primary architectural surfaces: main walls, floor, ceiling and structural columns. '
                    'Use furniture=false and semantic_class wall/floor/ceiling/column. Use one ID per physical '
                    'wall. Keep distinct structural folds, substantial returns, protruding corner pilasters and '
                    'boxed wall jogs (~8+ cm deep), deep recessed openings that shape the room, and '
                    'user-required corrections. Do not split window headers, sills, narrow mullions '
                    'or shallow door/window trim and reveals into separate walls. Openings are cut later with '
                    'shell_opening using start/end arc lengths from the first interior vertex. '
                    'Straight walls have two endpoints. A curved wall has 3+ ordered vertices and one ID. '
                    'Give one large unobstructed interior patch per slot, excluding foreground objects. '
                    f'Consult {density} for eligible point counts and XY extent per cell (4 rows by 6 columns, '
                    'top left first). These are upper bounds before masking. Aim well above 32 points after '
                    'edge trimming and masking, with wall span above 0.275 m. Widen sparse patches along '
                    'the same surface or choose another view. Use one ceiling ID per continuous pitch. Prefer '
                    '2–3 well-separated cameras per surface from the initial selection (default 8), spanning '
                    'the arc for curved walls. Request extra slots only if a primary wall or corner is absent '
                    'or cannot be resolved there. Record uncertainty without inventing structure. Overview thumbnails '
                    'are for navigation: inspect native views with the provided tools or request additional views. '
                    'Pi3X points are predicted geometric evidence, not independent ground truth. '
                    'Native size: %s. Native slots: %s. Cameras: %s' % (
                        data.size, plan['initial'], cameras))

                if hints:
                    prompt = ('Continue the existing source inventory; do not identify the room from scratch. '
                        'Use its structural IDs/observations as hypotheses. Complete the missing photo_boxes, '
                        'split conflated planes/segments, and add missing or uncertain structure as evidence requires. '
                        'Retain source IDs where appropriate; explain identity/plane changes in observations. '
                        'These hints have NO boxes/masks and must not be treated as fitted support. '
                        'Return the complete fitting objects table after these additions; no exhaustive furniture re-inventory is needed.\n'
                        + json.dumps(hints, separators=(',', ':')) + '\n' + prompt)
                if reuse_views:
                    prompt += ("\nReuse this same conversation's source overview and supplied previews when sufficient. "
                        'Only newly selected slots are attached now. Request any slot, including a supplied slot, or use native image tools '
                        'whenever reinspection is useful; there is no view/ack prerequisite.')

                def validate(value):
                    object_context.validate_objects(value['objects'], data)
                    for obj in value['objects']:
                        if obj.get('furniture') or not shell_fit.kind(obj['semantic_class']):
                            raise ValueError('The preparation inventory must contain structure only')
                    return value

                def deliver(requested):
                    plan['selected'] = list(dict.fromkeys([*plan['selected'], *requested]))
                    write(plan_path, plan)
                    return ([(s, data.frames[s]['path']) for s in requested],
                            'Cameras '+str(cameras))

                guidance, previews = shell_fit.prior_context(stage)
                sheets.extend(previews)
                inventory = geometry_review_pages.with_view_requests(
                    stage.ask, 'structure_inventory', prompt + guidance, INVENTORY_SCHEMA,
                    [*sheets, *[data.frames[s]['path'] for s in new_slots]],
                    out=out / 'selection/inventory_requests', count=len(data.frames), shown=supplied,
                    initial_slots=[None]*len(sheets)+new_slots, supplied=supplied,
                    deliver=deliver, validate=validate)
                plan['displayed_slots'] = sorted(supplied)
                write(plan_path, plan)
                write(inventory_path, inventory)
            context = out / 'object_context'
            if (context / 'index.json').exists():
                index = read(context / 'index.json')
                if {o['id'] for o in index['objects']} != {o['id'] for o in inventory['objects']}:
                    raise ValueError('Saved structural context differs from the declared inventory')
            else:
                masks = structure_patches.run_masks(config, data, inventory['objects'], out / 'masks')
                index = structure_patches.build_context(config, data, inventory['objects'], masks, context)
            # Report weak predicted support without preventing RGB-based authoring.
            reviewed = context/'reviewed_index.json'
            patch_review = None
            if reviewed.exists():
                index = read(reviewed)
                patch_review = read(context/'patch_review.json')
            clouds, evidence = structure_patches.evidence_state(index)
            if patch_review is None:
                structure_patches.record_support(index, out/'pre_review_support', clouds, evidence)
            required_slots=correction_slots(config,data)
            plan['selected']=list(dict.fromkeys([*plan['selected'],*required_slots]))
            if seed:
                items = [(s,data.frames[s]['path']) for s in plan['selected']]
                for n,page in enumerate(geometry_review_pages.source_pages(items,out/'seed')):
                    stage.ask(f'structure_seed_sources_{n:03d}',
                        'Identify architectural surfaces and uncertain boundaries in source slots '+
                        json.dumps([r['slot'] for r in page])+'. Inventory '+str(inventory_path),
                        strict_object(dict(observation=STRING)),images=[r['path'] for r in page])
                    supplied.update(r['slot'] for r in page)
            plan['displayed_slots'] = sorted(supplied)
            write(plan_path, plan)
            if patch_review is None:
                index, patch_review = review_patches(stage, index, context)
                if patch_review['rejected_patches']:
                    clouds, evidence = structure_patches.evidence_state(index)
            support = structure_patches.record_support(index, out, clouds, evidence)
            # Existing implementation resolves measured planes, reviews native camera
            # previews, requests extra source views, and reports predicted-plane conflicts.
            from .structure_repair import fit_policy
            with fit_policy(config,data,support['evidence']):
                record = shell_fit.prepare(stage, plan, stage.measurements(), clouds, evidence)
            layout=shell_fit.load(record)
            check_corrections(layout,config)
            path=Path(record['path'])
            layout['numeric_support']=dict(path=str(out/'numeric_support.json'),file=file_record(out/'numeric_support.json'))
            layout['patch_review']=dict(path=str(context/'patch_review.json'),file=file_record(context/'patch_review.json'))
            layout['structure_corrections']=config.get('structure_corrections',[])
            layout['limitations']=list(dict.fromkeys([*layout['limitations'],*patch_review['limitations'],
                *(['Unconfirmed structural planes remain photo hypotheses: '+', '.join(support['unsupported_ids'])]
                  if support['unsupported_ids'] else [])]))
            write(path,layout); record=dict(path=str(path),file=file_record(path))
            accepted_layout(record)
            write(saved, record)
            return record
        finally:
            write(out / 'usage.json', reviewer.usage())
            if thread is None:
                reviewer.close()


def merged_objects(objects, layout):
    """Install exact structural declarations without requiring furniture inventory."""
    if not isinstance(objects, list):
        raise ValueError('objects must be a list of objects')
    parts = {p['id']: p for p in layout['parts']}
    result = {p['id']: dict(id=p['id'], semantic_class=p['kind'], name=p['id'].replace('_', ' '))
              for p in layout['parts']}
    seen = set()
    for obj in objects:
        if not isinstance(obj, dict):
            raise ValueError('Each root declaration must be an object')
        identity = obj.get('id')
        if not isinstance(identity, str):
            raise ValueError('Use distinct stable lower_snake_case root IDs')
        if identity in seen:
            raise ValueError('Duplicate declared root: ' + identity)
        seen.add(identity)
        semantic_class = obj.get('semantic_class')
        if not isinstance(semantic_class, str):
            raise ValueError('Each root needs semantic_class and name')
        kind = shell_fit.kind(semantic_class)
        if identity in parts and kind != parts[identity]['kind']:
            raise ValueError('Cannot relabel a locked structural root: ' + identity)
        if kind and identity not in parts:
            raise ValueError('New structural root requires reopening shell preparation: ' + identity)
        result[identity] = obj
    return agent_tools.validate_objects(list(result.values()))


def build(config, data, request, out, root, previous=None, *, shell):
    """Save a new candidate using protected shell geometry, including native edits."""
    root, out = Path(root).resolve(), Path(out).resolve()
    # Resume/material return may retain the original configuration; the current
    # candidate's accepted revision is the shell authority for this edit.
    shell = (previous or {}).get('shell_layout') or shell
    layout = accepted_layout(shell)
    from . import aperture_stage
    aperture_record = (previous or {}).get('aperture_manifest') or config.get('common_apertures')
    aperture_payload = None
    if aperture_record:
        if previous and previous.get('aperture_manifest') != aperture_record:
            raise ValueError('Migrate the saved parent to the accepted common aperture set first')
        aperture_payload = aperture_stage.load_reviewed(aperture_record, data.binding, shell)
    if previous:
        if previous.get('shell_layout') != shell or not previous.get('shell_state'):
            raise ValueError('Parent must be created with the same accepted shell and protected shell state')
        for key in ('scene', 'camera'):
            if file_record(previous[key]) != previous[key + '_file']:
                raise ValueError('Parent ' + key + ' changed')
        if previous['source'] != data.binding:
            raise ValueError('Parent source binding differs')
    if 'objects' in request:
        if 'add_objects' in request or 'update_objects' in request:
            raise ValueError('Supply either objects or incremental add_objects/update_objects, not both')
        declarations = request['objects']
    elif previous:
        declarations = agent_tools.resolve_edit_objects(previous, request)
    else:
        if 'add_objects' in request or 'update_objects' in request:
            raise ValueError('add_objects and update_objects require an existing parent candidate')
        declarations = []
    objects = merged_objects(declarations, layout)
    from aha3d.video_input.reconstruction_scripts import build_source
    script = compile_script(build_source(request))
    out.mkdir(parents=True, exist_ok=True)
    slots = atomic.selected_slots(data, request.get('slots', [0]))
    script_path = out / 'author.py'
    script_path.write_text(script)
    spec = dict(frames=str(data.frames_path), cameras=str(data.cameras_path), size=list(data.size),
                slots=slots, version=previous['candidate_id'] if previous else 'initial',
                project_root=str(root), build_only=True,
                expected_roots=[o['id'] for o in objects], render_samples=config.get('render_samples', 16),
                shell_layout=shell)
    if aperture_record:
        spec['aperture_manifest'] = aperture_record
    if previous:
        spec.update(source_scene=previous['scene'], source_camera=previous['camera'],
                    shell_state=previous['shell_state'])
    if 'allowed_modified_ids' in request:
        allowed = request['allowed_modified_ids']
        if not isinstance(allowed, list) or any(not isinstance(i, str) for i in allowed):
            raise ValueError('allowed_modified_ids must be a list of stable root IDs')
        spec['allowed_modified_ids'] = sorted(set(allowed))
    agent_tools.build_artifacts(config, data, request, out, HERE / 'shell_runner.py', spec, objects, previous)
    folder = out / 'built'
    saved = agent_tools.save_candidate(folder / 'room.blend', folder / 'camera.json', objects, data, out,
                                       previous['candidate_id'] if previous else None)
    record = read(saved)
    state = folder / 'shell_state.json'
    record.update(shell_layout=shell, shell_state=dict(path=str(state), file=file_record(state)))
    if previous and previous.get('structural_revision'):
        record['structural_revision'] = previous['structural_revision']
    if aperture_record:
        aperture_stage.validate_locked_state(read(state), aperture_payload)
        record['aperture_manifest'] = aperture_record
    write(saved, record)
    return dict(status='saved', candidate=saved, root_ids=[o['id'] for o in objects], shell_layout=shell,
                changed_ids=read(folder / 'edit_guard.json')['changed_ids'],
                camera_deviation=read(folder / 'scene_summary.json')['camera_deviation'],
                review='Unreviewed. Request exact-candidate native render views, including door/window cuts.')

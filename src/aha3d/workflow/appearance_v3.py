"""Shared three-stage appearance fitting with measured, native visual selection.

Historical state is optional. A new scene creates the same candidate history from
its original saved room; benchmark adapters only provide inputs and runtime paths.
"""
import copy, json, re, shutil
from pathlib import Path
from aha3d.io import digest,read,write
from aha3d.core import process as shared
from aha3d.workflow import appearance_refinement as base, appearance_selection as selection
from aha3d.workflow import appearance_fit as fit
from aha3d.workflow.appearance_metrics import crop_regions,image_binding,validate_packet

# Lighting runs one proposal: the program fits its intensities, and a second round gave no gain.
PROFILE=dict(base.PROFILE,id='default_appearance_v3',planned_model_calls=None,
    max_optimization_calls=5,max_corrections=2,max_texture_passes=2,max_lighting_passes=1,max_joint_passes=2)
STAGES=('texture_refinement','lighting_refinement','joint_appearance_refinement','appearance_review')
USAGE_KEYS=base.USAGE_KEYS
ProposalValidationError=base.ProposalValidationError
_bindings=base._bindings
usage_from_events=base.usage_from_events


def validate_diagnostic_names(groups):
    for group in groups:
        if group.get('id') in {'render','combined','neutral','window_only'}:
            raise ValueError('Light group ID is reserved for canonical artifacts/diagnostic states')


def _prompt(phase,inventory,images,config,state):
    request=state.get('selection_requests',{}).get(phase,{})
    kind=phase.split('_')[0]
    # Reuse the established texture/light operation vocabulary, without v2 selection/budget rules.
    vocabulary=base._prompt('texture',inventory,[],config,{}).split('Texture phase:')[1].split('For every review/selection phase')[0]
    return f'''You are the source-appearance author/reviewer, {codex_call(config)['model']} HIGH. PHASE={phase}.
Read compact inventory {inventory} and the metric packet path in the request. Read no other
files, benchmark GT, competitor predictions, code or historical reports. No shell exploration,
agents, edits or Blender. Use tools.view_image for EVERY listed image and return EVERY
successful tool image to yourself via image(result.image_url). Actual native image evidence
is verified. Inspect full source/render images and every labeled source/render crop. Batch
independent image opens; no arbitrary tool-batch cap. Files alone are not visual evidence.
Geometry, nonlight transforms, cameras, visibility, render/raster/seed/color/exposure/white
balance and timing are LOCKED. Retain historical acceptance limitations. No human stages.
Every visible exact root must appear in material_coverage_json with root,action,reason.
Texture phase:{vocabulary}
Light size applies to AREA lights only; POINT/SPOT lights reject size (use spot_size/spot_blend for SPOT).
One planar_complete operation covers ONE coplanar surface: if a material spans several planes
(e.g. two walls or panel faces), list only that plane's objects or use separate operations;
otherwise the backend fails with 'Multiple ambiguous dominant planes'.
Joint phase: materials_json="[]". material_responses_json is an array of exact bindings
{{"root":"root","source_material":"slot material","material_family":"dielectric|metal",
"brightness_gain":1.0,"roughness_delta":0.0,"metallic_delta":0.0,"reason":"source discrepancy"}}.
Gain 0.01..100 is a single linear RGB multiplier (overall brightness only). Roughness/metallic offsets -0.15..0.15;
dielectric metallic_delta=0. Preserve image pixels, source sampling, UV/mapping, pattern,
normal/bump/displacement, slots and coverage. Shared materials are isolated automatically.
Joint requires exactly one top-level Principled BSDF per targeted material, no animated dependencies.
Dielectric targets must already have unlinked zero metallic; linked/nonzero metallic cannot be relabeled dielectric.
Joint may include light_groups using the lighting vocabulary. Light group IDs render, combined, neutral and window_only are RESERVED; choose other IDs. Proposals are complete replacements
relative to the fixed stage input, never incremental changes relative to the latest attempt.
Other phases return material_responses_json="[]". Reviews return ALL parameter arrays empty.
Light-group IDs cannot be render, combined, neutral or window_only (reserved output states).
Joint material-response-only proposals may use light_groups_json="[]" to preserve all existing lighting.
Program fits use no model call. After each lighting proposal the driver fits one intensity scale
per light group to the photograph (bounded linear least squares) and adds candidate <id>_fit;
lighting_fit_0 rescales the stage input lights. Propose light structure (which sources, position,
direction, colour, size); exact power need not be tuned by eye. joint_fit_0 applies fitted
per-material brightness gains (one multiplier per material, robust fit of non-diffuse + gain x diffuse to the photo, 0.01..100). The driver de-lights
planar_complete/box_repeat source textures only where the current render's broad shading agrees
with the photograph, otherwise photographed pixels are used; never set delight yourself.

Selection is score-assisted, not score-only: read bound CLIP cosine (higher better) and LPIPS
(lower better), current-best deltas, then inspect actual images. No universal score weights or
cutoffs. Explain disagreements between metrics and visual judgment. Missing scores are unavailable,
not zero and not wins. Main material/color/pattern identity, direction/scale and room-wide
illumination matter more than limited seams. Minor regressions alone DO NOT veto a major gain.
Only serious source-inconsistent artifacts can veto; describe location, extent and severity.
A small lampshade region cannot automatically veto fixing severe whole-room overexposure.
Every verdict is relative to the supplied current best, not automatically original/latest.
better promotes, tie/uncertain retains current best, worse rejects. If a better eligible option
exists choose the best one; all options remain visible, no score top-k filtering.
Each comparison has candidate_id,verdict,reason,regressions (strings),artifact_veto (boolean),
metric_rationale (metric values/deltas and any disagreement),main_features,artifact_severity.
Incumbent is tie with empty regressions. decision.reason explains the selected source match.
Whole-state review selection_json={{"selected_id":"ID","reason":"...","comparisons":[...]}}.
Object review (request.mode=objects): selection_json={{"objects":[{{"root":"exact root",
"selected_id":"ID","reason":"...","comparisons":[...]}}]}} for EVERY requested root;
compare EVERY option per root to request.incumbents[root]. Object choices are independent
and final; the driver composes them once without a separate verification review.
Hidden/unreviewable roots retain incumbent and document uncertainty. Full-view/neighbors/coupled
reflections also matter.
Final selection compares only the stage winners (texture, lighting and joint results);
choose ONLY eligible_candidates retaining T_best content, including stage two when joint is worse.

Texture and joint: one initial plus one optional correction. Lighting: one proposal, whose
intensities the program fits. At most five optimization calls. Invalid paid
proposals count. Reviews and final selection are outside optimization allowance;
all charged review tokens count in totals. correction_needed reports real unresolved appearance
issues, even after exhaustion. No further proposals during any review. Do not claim formal acceptance.
Optimization returns selection_json="{{}}" and concrete complete source-driven changes.
Stage feedback (previous review/failure and best lineage): {json.dumps(state.get('prompt_feedback',{}).get(phase,{}))}
Exact selection/metric request: {json.dumps(request)}
inspected_images must include EVERY exact path below:
{json.dumps(images)}
'''


CAPACITY='at capacity'


def codex_call(config):
    """Optional experiment routing of model calls; absent means the production profile."""
    value=config.get('codex_call',{})
    unknown=set(value)-{'model','attach_images','disable'}
    if unknown:raise ValueError('Unsupported codex_call keys: '+', '.join(sorted(unknown)))
    return dict(model=value.get('model',PROFILE['model']),attach=value.get('attach_images',True),disable=tuple(value.get('disable',())))


def save(config,state):write(Path(config['work_dir'])/'state.json',state)


def metric_packet(root,config,state,phase,options,incumbent,incumbents=None):
    from PIL import Image
    with Image.open(config['source_image']) as im:size=im.size
    packet=dict(source=image_binding(config['source_image']),
        candidates={name:image_binding(state['candidates'][name]['item']['render']) for name in options},
        regions=crop_regions(base.read_inventory(state['baseline']['inventory'],('objects',)),size),incumbent=incumbent,incumbents=incumbents or {},
        preprocessing={'policy':'rgb_native_crop_no_mask'})
    validate_packet(packet);runtime=config['appearance_metrics']
    from aha3d.workflow.metric_cache import packet_paths, attempt_log
    cached=packet_paths(config['work_dir'],packet,runtime)
    path,out,runtime_path=Path(cached['path']),Path(cached['out']),Path(cached['runtime'])
    folder=path.parent
    if not out.exists():
        env={'PYTHONPATH':str(Path(root)/'src')}
        for key in ('HF_HOME','TORCH_HOME'):
            if runtime.get(key):env[key]=runtime[key]
        command=[runtime['python'],'-m','aha3d.workflow.appearance_metrics','--packet',str(path),
            '--runtime',str(runtime_path),'--out',str(out)]
        from aha3d.runtime import gpu_choices,gpu_env,gpu_slot
        with gpu_slot(config.get('gpu_lock'),gpu_choices(config['runtime'])) as gpu:
            shared.execute_process(command,attempt_log(folder),cwd=root,timeout=3600,env=env|gpu_env(gpu))
    value=read(out)
    if value['packet']!=packet:raise ValueError('Cached score input mismatch')
    return dict(path=str(out),sha256=digest(out))


# Integrity failures (concurrent writer, changed inputs) still stop the case.
REVIEW_INTEGRITY=('still running','inputs changed','input mismatch','Partial paid cache','request changed')


def compose(root,config,state,choices,name,onto='original',options=None):
    """Transfer per-root saved materials onto the stage input `onto` (the recipe's 'original' slot):
    the original scene, or a lighting winner whose lights every chosen candidate shares. OPTIONS: extra
    recipe settings of appearance_mix_blender (e.g. reuse_source_images)."""
    used=set(choices.values())
    if not used or used == {onto}:
        return onto
    if len(used)==1:
        donor=next(iter(used))
        changes=state['candidates'][donor].get('material_changes',{})
        if changes.get('start')==onto and set(changes['roots']) <= set(choices):
            return donor
    if onto!='original' and 'original' in used:raise ValueError('Choices on '+onto+' cannot use original materials')
    label=lambda key:'original' if key==onto else key
    source=config['source_scene'] if onto=='original' else state['candidates'][onto]['item']['scene']
    path=Path(config['work_dir'])/'recipes'/(name+'.json')
    recipe=dict(schema_version=1,source_scene=source,source_image=config['source_image'],
        choices={r:label(key) for r,key in choices.items()},materials=[],candidates={label(key):dict(scene=state['candidates'][key]['item']['scene'],
        sha256=digest(state['candidates'][key]['item']['scene'])) for key in sorted(used|{onto})},**(options or {}))
    if path.exists() and read(path)!=recipe:raise ValueError('Composition choices changed')
    write(path,recipe)
    out=base._backend(root,config,state,name,'appearance_mix_blender',source,['--spec',path])
    report=read(out/'appearance.json')
    if not report.get('source_transfer_verified'):raise ValueError('Composition lacks exact saved surface transfer proof')
    item=dict(scene=str(out/'scene.blend'),render=str(out/'render.png'),report=str(out/'appearance.json'),recipe=str(path))
    lights='original' if onto=='original' else state['candidates'][onto]['lighting_id']
    selection.remember(state,name,item,name,lights);state.setdefault('object_compositions',{})[name]=choices.copy();save(config,state)
    return name


def _run_joint(root,config,state,name,source,observations,responses,groups,diagnostics,budget):
    from aha3d.appearance.appearance import validate_joint_recipe
    directory=Path(config['work_dir'])/'recipes'
    recipe=dict(schema_version=3,enabled=True,phase='joint',source_scene=source,source_image=config['source_image'],
        observations=str(observations),material_responses=responses,light_groups=groups,diagnostics=diagnostics,budget=budget)
    skipped=[]
    recipe=validate_joint_recipe(recipe,skipped=skipped);path=directory/f'{name}.json'
    if path.exists() and read(path)!=recipe:raise ValueError('Joint recipe changed')
    write(path,recipe)
    out=base._backend(root,config,state,name,'appearance_joint_blender',source,['--spec',path])
    report=read(out/'appearance.json')
    for key in ('geometry_camera_invariance','joint_content_invariance'):
        p=report.get(key,{})
        if not p.get('verified') or not p.get('before_sha256') or len({p.get(k) for k in ('before_sha256','after_sha256','reopened_sha256')})!=1:raise ValueError('Joint lock failed: '+key)
    item=dict(scene=str(out/'scene.blend'),render=str(out/'render.png'),report=str(out/'appearance.json'),recipe=str(path))
    if skipped:
        item['skipped_responses']=skipped
    selection.remember(state,name,item,state['selected_texture_id'],name);save(config,state)
    return item


def pixel_bounds(config,proposal,number):
    """Prepare swatch crops, camera masks and planar polygons before the de-lighting gate."""
    from PIL import Image
    from aha3d.appearance.texture_completion import validate_completion_polygons

    def convert(operations, size):
        for op in operations:
            spec = op.get('source_texture')
            if isinstance(spec, dict) and spec.get('mapping') == 'planar_complete':
                # Recipe normalization clips vertices to the raster later.
                validate_completion_polygons(spec, allow_negative=True)
        return base.pixel_regions_to_bounds(operations, size)

    with Image.open(config['source_image']) as im:size=im.size
    operations = proposal.get('materials', [])
    if not config.get('isolate_material_operations'):
        try:
            materials, records = convert(operations, size)
        except ValueError as exc:
            raise base.ProposalValidationError(str(exc)) from exc
        result = dict(proposal, materials=materials)
    else:
        materials, records, indices, skipped = [], [], [], []
        for index, op in enumerate(operations):
            try:
                converted, receipt = convert([op], size)
            except (ValueError, TypeError, KeyError) as exc:
                skipped.append(base.skipped_material(index, op, exc))
                continue
            materials.extend(converted)
            records.extend(dict(row, operation=index) for row in receipt)
            indices.append(index)
        result = dict(proposal, materials=materials, operation_indices=indices, proposal_skips=skipped)
    if records:
        write(Path(config['work_dir'])/'recipes'/f'texture_{number}_pixel_bounds.json',records)
    return result


def apply(root,config,state,kind,proposal,source,number):
    validate_diagnostic_names(proposal.get('light_groups',[]))
    if kind=='texture':proposal=gate_delight(config,state,pixel_bounds(config,proposal,number),source,number)
    if kind!='joint':return base._apply(root,config,state,kind,proposal,source,number)
    directory=Path(config['work_dir'])/'recipes';observations=directory/f'joint_{number}_observations.json';write(observations,proposal)
    item=_run_joint(root,config,state,f'joint_{number}',source,observations,proposal['material_responses'],proposal['light_groups'],
        [g['id'] for g in proposal['light_groups']]+['combined'],
        dict(authorization='Authorized shared three-stage appearance pipeline',prior_attempts=config.get('prior_attempts',0),
             pass_index=number,additional_passes=2,history='All earlier paid calls retained; two reserved calls per stage'))
    state['joint_passes']=number;save(config,state);return item


def _scene_render(state,scene):
    """The saved render of the input scene. A view's candidates may lack a render (views that were never
    rendered for that candidate); those are skipped, and no render is a ValueError the de-lighting gate reports."""
    target=Path(scene).resolve()
    for candidate in state['candidates'].values():
        item=candidate.get('item') or {}
        if item.get('render') and item.get('scene') and Path(item['scene']).resolve()==target:return item['render']
    raise ValueError('No saved render for appearance input scene')


def gate_delight(config,state,proposal,source,number):
    """Decide de-lighting per source texture from the stage input render; the model never sets it.

    Experiment config delight_policy 'always' de-lights every planar/box texture and records
    what the gate would have decided (gate_apply)."""
    import numpy as np
    from PIL import Image
    proposal=copy.deepcopy(proposal);records=[]
    # camera projections: the swatch that tiles their unseen faces (fill_delight), judged on its patch or the projected region
    specs=[(index,op) for index,op in enumerate(proposal.get('materials',[])) if isinstance(op,dict)
           and isinstance(op.get('source_texture'),dict) and op['source_texture'].get('mapping','camera') in ('planar_complete','box_repeat','camera')]
    if not specs:return proposal
    try:
        photo,_,_=fit.load_source(config['source_image'])
        render_path=_scene_render(state,source)
        with Image.open(render_path) as image:render=np.asarray(image.convert('RGB'),dtype=np.float64)/255.
    except (OSError,ValueError) as exc:
        photo=render=None;render_path=None;unavailable='gate unavailable: '+str(exc)
    # full-image luminance once for all surfaces of this photograph
    luminance=(fit.broad_luminance(photo),fit.broad_luminance(render)) if photo is not None and photo.shape==render.shape else None
    for index,op in specs:
        spec=op['source_texture'];mapping=spec.get('mapping','camera');key='fill_delight' if mapping=='camera' else 'delight'
        if photo is None:decision=dict(apply=False,reason=unavailable)
        else:
            try:
                mask=(fit.polygon_mask(spec,photo.shape[:2]) if mapping=='planar_complete' else
                      fit.bounds_mask(spec.get('fill_bounds') or spec.get('bounds',[0,0,1,1]),photo.shape[:2]) if mapping=='camera' else
                      fit.bounds_mask(spec['bounds'],photo.shape[:2]))
                decision=fit.delight_gate(photo,render,mask,luminance=luminance)
            except (KeyError,TypeError,ValueError) as exc:decision=dict(apply=False,reason='gate unavailable: '+str(exc))
        if config.get('delight_policy','gate')=='always':
            decision=dict(decision,apply=True,gate_apply=decision['apply'],reason='policy always; gate: '+str(decision.get('reason','')))
        records.append(dict(operation=index,objects=op.get('objects'),source_material=op.get('source_material'),
                            mapping=mapping,field=key,proposed_value=spec.get(key),**decision))
        spec[key]=decision['apply']
    write(Path(config['work_dir'])/'recipes'/f'texture_{number}_delight_gate.json',
          dict(source_scene=str(source),stage_render=render_path,policy=config.get('delight_policy','gate'),records=records))
    return proposal


def _fit_failed(config,state,name,exc):
    if 'still running' in str(exc):raise exc
    state.setdefault('fit_failures',{})[name]=str(exc);save(config,state);return None


def fit_lighting(root,config,state,start,name):
    """Rescale saved light groups of start to the photograph; an extra candidate, no model call."""
    import numpy as np
    from aha3d.appearance.appearance import validate_recipe
    if name in state['candidates']:return name
    if name in state.get('fit_failures',{}):return None
    work=Path(config['work_dir'])/'fits'/name;source=state['candidates'][start]['item']['scene']
    try:
        spec=work/'basis_spec.json';write(spec,dict(mode='lights',resolution_percentage=50))
        out=base._backend(root,config,state,name+'_basis','appearance_basis_blender',source,['--spec',spec])
        manifest=read(out/'manifest.json');fixed=np.load(out/manifest['fixed'])
        bases=[np.load(out/e['file']) if e['file'] else np.zeros_like(fixed) for e in manifest['elements']]
        srgb,_,clipped=fit.load_source(config['source_image'],fixed.shape[:2])
        weights,report=fit.fit_light_weights(bases,fixed,srgb,~clipped)
        report.update(start=start,basis=str(out),elements=[dict(key=e['key'],kind=e['kind'],emitting=e['active'],weight=float(w))
                                                          for e,w in zip(manifest['elements'],weights)])
        write(work/'fit.json',report);fit.save_preview(work/'predicted.png',fit.predicted_image(bases,fixed,weights))
        if report['after']['srgb_rmse']>=.995*report['before']['srgb_rmse']:raise ValueError('Light fit does not reduce display error')
        recipe=validate_recipe(dict(schema_version=1,enabled=True,source_scene=source,source_image=config['source_image'],
            observations=str(work/'fit.json'),preserve_lighting=False,materials=[],diagnostics=[],
            light_groups=fit.lighting_recipe_groups(manifest,weights),
            budget=dict(authorization='Deterministic light-intensity fit; no model call',prior_attempts=config.get('prior_attempts',0),
                        pass_index=1,additional_passes=1,history='Program-fitted group intensities of saved lights in '+start)))
        validate_diagnostic_names(recipe['light_groups'])
        path=Path(config['work_dir'])/'recipes'/(name+'.json')
        if path.exists() and read(path)!=recipe:raise ValueError('Fitted lighting recipe changed')
        write(path,recipe)
        out=base._backend(root,config,state,name,'appearance_blender',source,['--spec',path])
        result=read(out/'appearance.json')
        material,geometry=result.get('lighting_material_invariance') or {},result.get('geometry_camera_invariance') or {}
        if not material.get('verified') or not material.get('before_sha256') or material['before_sha256']!=material.get('reopened_sha256'):
            raise ValueError('Fitted lighting changed surface materials')
        if not geometry.get('verified') or len({geometry.get(k) for k in ('before_sha256','after_sha256','reopened_sha256')})!=1:
            raise ValueError('Fitted lighting changed geometry or camera')
    except Exception as exc:
        return _fit_failed(config,state,name,exc)
    item=dict(scene=str(out/'scene.blend'),render=str(out/'render.png'),report=str(out/'appearance.json'),recipe=str(path))
    selection.remember(state,name,item,state['selected_texture_id'],name);save(config,state)
    return name


def fit_albedo(root,config,state,start,name):
    """Per-material brightness gains from diffuse passes, applied through the joint backend."""
    import numpy as np
    if name in state['candidates']:return name
    if name in state.get('fit_failures',{}):return None
    work=Path(config['work_dir'])/'fits'/name;source=state['candidates'][start]['item']['scene']
    try:
        spec=work/'passes_spec.json';write(spec,dict(mode='passes',resolution_percentage=50,samples=64))
        out=base._backend(root,config,state,name+'_passes','appearance_basis_blender',source,['--spec',spec])
        manifest=read(out/'manifest.json');passes={k:np.load(out/f) for k,f in manifest['files'].items()}
        objects,materials=np.rint(passes['object_index']),np.rint(passes['material_index'])
        # Numbered instances of one material family on a root share a gain (no plank striping).
        labels=np.zeros(objects.shape,dtype=np.int32);targets=[];families={}
        for target in manifest['targets']:
            key=(target['root'],fit.family_key(target['material']));label=families.setdefault(key,len(families)+1)
            labels[(objects==target['root_index'])&(materials==target['material_index'])]=label
            targets.append(dict(target,label=label))
        srgb,_,clipped=fit.load_source(config['source_image'],labels.shape)
        gains=fit.albedo_gains(passes,labels,srgb,~clipped,[dict(label=l,root=k[0],material=k[1]) for k,l in families.items()])
        responses=fit.joint_responses(gains,targets)
        write(work/'fit.json',dict(start=start,passes=str(out),gains=list(gains.values()),skipped=manifest['skipped'],responses=responses))
        if not responses:raise ValueError('No visible material needs a brightness gain beyond tolerance')
        _run_joint(root,config,state,name,source,work/'fit.json',responses,[],['combined'],
            dict(authorization='Deterministic albedo gain fit; no model call',prior_attempts=config.get('prior_attempts',0),
                 pass_index=1,additional_passes=1,history='Program-fitted brightness gains on '+start))
    except Exception as exc:
        return _fit_failed(config,state,name,exc)
    return name


def failure_text(exc,config,kind,number):
    """Readable failure for the correction prompt; the model cannot read backend logs."""
    text=str(exc)
    if isinstance(exc,shared.StageFailure):
        logs=sorted((Path(config['work_dir'])/'backend'/f'{kind}_{number}').glob('attempt_*/process.log'))
        lines=logs[-1].read_text(errors='replace').splitlines() if logs else []
        # Blender ends every failed script with a generic 'Error: script failed' line.
        errors=[line.strip() for line in lines if re.match(r'^[A-Za-z_.]*(Error|Exception): ',line.strip())
                and not line.strip().startswith('Error: script failed')]
        if errors:text=errors[-1]
    return text[:2000]



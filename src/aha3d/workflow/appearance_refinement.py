"""One frozen, bounded source-texture and physical-lighting production workflow.

Benchmark wrappers provide inputs only. All authoring, native image review,
recovery, saved-state checks and export run through this module.
"""
import copy
import json
import math
import os
from pathlib import Path
import shutil
import time

from aha3d.io import digest, read, signature, write
from aha3d.core import process as shared
from aha3d.appearance.inventory_store import read_inventory
from aha3d.video_input.proposal_reference import MATERIAL_ROUTING, PROCEDURAL_GUIDANCE
from aha3d.workflow import appearance_selection as selection

PROFILE = dict(id='default_appearance_v2', model='gpt-6-astra', reasoning_effort='high',
    planned_model_calls=5, max_model_calls=None, max_optimization_calls=3, max_corrections=1,
    max_texture_passes=2, max_lighting_passes=2, atlas_resolution=1024,
    render_max_lsb=2, render_max_changed_fraction=.001)
STAGES = ('texture_refinement', 'lighting_refinement', 'appearance_review')
USAGE_KEYS = ('input_tokens', 'cached_input_tokens', 'uncached_input_tokens',
              'output_tokens', 'reasoning_output_tokens')


class ProposalValidationError(ValueError):
    pass


def is_review_phase(phase):
    return phase in ('review', 'final_review', 'final_selection') or phase.startswith(('texture_review', 'lighting_review', 'texture_objects'))


def usage_from_events(events):
    usages = [e['usage'] for e in events if e.get('type') == 'turn.completed' and e.get('usage')]
    result = {key: None for key in USAGE_KEYS}
    if usages:
        for key in ('input_tokens','cached_input_tokens','output_tokens','reasoning_output_tokens'):
            values = [u.get(key) for u in usages]
            if all(type(v) is int for v in values): result[key] = sum(values)
        if result['input_tokens'] is not None and result['cached_input_tokens'] is not None:
            result['uncached_input_tokens'] = result['input_tokens']-result['cached_input_tokens']
    return result


def summarize_usage(calls):
    result = dict(calls=len(calls), unknown_calls=sum(c.get('usage', {}).get('input_tokens') is None for c in calls),
                  scope='Measured production model subprocesses only; development/coordinator conversation excluded',
                  cached_input_is_subset=True, reasoning_output_is_subset=True)
    for key in USAGE_KEYS:
        values = [c.get('usage', {}).get(key) for c in calls]
        result[key] = sum(values) if all(type(v) is int for v in values) else None
        result['known_'+key] = sum(v for v in values if type(v) is int)
    result['by_phase'] = {}
    for phase in sorted({c.get('phase','unknown') for c in calls}):
        group = [c for c in calls if c.get('phase','unknown') == phase]
        result['by_phase'][phase] = {key: (sum(c['usage'][key] for c in group)
            if all(type(c.get('usage', {}).get(key)) is int for c in group) else None) for key in USAGE_KEYS}
    for kind in ('optimization', 'review'):
        group = [c for c in calls if c.get('budget_class', 'review' if is_review_phase(c.get('phase','')) else 'optimization') == kind]
        result[kind+'_calls'] = len(group)
        result[kind+'_usage'] = {key: (sum(c['usage'][key] for c in group)
            if all(type(c.get('usage', {}).get(key)) is int for c in group) else None) for key in USAGE_KEYS}
    return result


def bounds_to_pixels(bounds, size):
    """Normalized bottom-left bounds as a top-left pixel box [x0,y0,x1,y1]."""
    w, h = size
    return [round(bounds[0]*w, 1), round((1-bounds[3])*h, 1), round(bounds[2]*w, 1), round((1-bounds[1])*h, 1)]


def compact_inventory(inventory):
    """Model-facing inventory; every image coordinate is in top-left source pixels."""
    camera = (inventory.get('renderer') or {}).get('camera') or {}
    size = (camera.get('width_px', camera.get('width')), camera.get('height_px', camera.get('height')))
    roots = {}
    for name, obj in inventory['objects'].items():
        if not obj.get('projected_bounds') or obj.get('type') not in ('MESH','CURVE','SURFACE','FONT','META'): continue
        root = obj.get('root') or name
        entry = dict(object=name, type=obj['type'], materials=obj.get('materials', []))
        if all(isinstance(v, (int, float)) and v > 0 for v in size):
            entry['bbox_px'] = bounds_to_pixels(obj['projected_bounds'], size)
        else:
            entry['projected_bounds'] = obj['projected_bounds']
        roots.setdefault(root, []).append(entry)
    materials = {}
    for name, graph in inventory.get('materials', {}).items():
        nodes = graph.get('graph',graph).get('nodes', [])
        if isinstance(nodes,dict):
            types=inventory.get('material_node_types',{}).get(name,{})
            nodes=[dict(node,name=node_name,type=types.get(node_name,node.get('type',node.get('properties',{}).get('type'))))
                   for node_name,node in nodes.items() if isinstance(node,dict)]
        if not isinstance(nodes,list): nodes=[]
        materials[name] = [dict(type=n.get('type'), name=n.get('name'),
            parameters={k:v for k,v in n.get('inputs', {}).items() if k in
                ('Base Color','Roughness','Metallic','IOR','Transmission Weight','Emission Color','Emission Strength','Strength')})
            for n in nodes if n.get('type') in ('BSDF_PRINCIPLED','EMISSION','BUMP')]
    return dict(roots=roots, materials=materials, lighting_inventory=inventory.get('lighting_inventory', {}),
                camera=inventory.get('camera'), renderer=inventory.get('renderer'),
                coordinate_conventions=PIXEL_CONVENTION)


PIXEL_CONVENTION = ('Every image coordinate (object bbox_px, crop_px, mask_px, fill_crop_px, planar polygons and sample_patch) '
                    'is TOP-LEFT SOURCE PIXELS: x to the right, y DOWN from the top edge of the photo')
PIXEL_REGIONS = {'box_repeat': 'crop_px', 'camera': 'mask_px'}
# extra pixel rectangles per mapping, converted to their own normalized field
PIXEL_EXTRA_REGIONS = {'camera': (('fill_crop_px', 'fill_bounds'),)}


def pixel_regions_to_bounds(operations, size):
    """Proposals give swatch crops and camera masks as top-left source pixels; the
    backend keeps normalized bottom-left bounds. Conversion is recorded as provenance."""
    result, records = copy.deepcopy(operations), []
    w, h = size
    for index, op in enumerate(result):
        spec = op.get('source_texture')
        if not isinstance(spec, dict):
            continue
        mapping = spec.get('mapping', 'camera')
        pairs = ((PIXEL_REGIONS[mapping], 'bounds'),) if mapping in PIXEL_REGIONS else ()
        for key, target in pairs + PIXEL_EXTRA_REGIONS.get(mapping, ()):
            if key not in spec:
                continue
            if target in spec:
                raise ValueError(f'source_texture gives both {key} and {target}; give only {key} in top-left source pixels')
            box = spec.pop(key)
            if (not isinstance(box, list) or len(box) != 4
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)):
                raise ValueError(f'source_texture {key} must be [x0,y0,x1,y1] top-left source pixels')
            x0, y0, x1, y1 = min(w, max(0, box[0])), min(h, max(0, box[1])), min(w, max(0, box[2])), min(h, max(0, box[3]))
            if x1 - x0 < 2 or y1 - y0 < 2:
                raise ValueError(f'source_texture {key} must cover at least 2x2 source pixels inside the photo (x0<x1, y0<y1)')
            spec[target] = [x0 / w, 1 - y1 / h, x1 / w, 1 - y0 / h]
            records.append(dict(operation=index, field=key, original=box, clipped=[x0, y0, x1, y1], bounds=spec[target],
                                target=target, policy='top-left source pixels converted to normalized bottom-left backend bounds'))
    return result, records


def normalize_masks(operations, size):
    """Clamp image-boundary coordinates, retaining every original value as provenance."""
    result, records = copy.deepcopy(operations), []
    w,h = size
    for index, op in enumerate(result):
        spec = op.get('source_texture', {})
        if spec.get('mapping') != 'planar_complete': continue
        original = copy.deepcopy(spec)
        for key in ('source_surface_polygon','occluder_polygons'):
            polygons = [spec.get(key, [])] if key == 'source_surface_polygon' else spec.get(key, [])
            for polygon in polygons:
                for point in polygon:
                    if len(point) != 2 or any(type(x) not in (int,float) or not math.isfinite(x) for x in point):
                        raise ValueError('Mask coordinates must be finite 2D pixel points')
                    point[:] = [min(w,max(0,point[0])),min(h,max(0,point[1]))]
        patch = spec.get('sample_patch')
        if patch and len(patch)==4:
            spec['sample_patch'] = [min(w,max(0,patch[0])),min(h,max(0,patch[1])),
                                    min(w,max(0,patch[2])),min(h,max(0,patch[3]))]
        spec.setdefault('atlas_resolution', PROFILE['atlas_resolution'])
        if spec != original:
            records.append(dict(operation=index, policy='clip source annotation to raster boundary; fixed atlas profile',
                                original=original, normalized=copy.deepcopy(spec)))
    return result, records


def normalize_source_provenance(operations, source_image, authorization):
    """Derive absent documentation only; never change supplied metadata or appearance controls."""
    if not isinstance(authorization,str) or not authorization.strip():
        raise ValueError('Source provenance requires recorded task authorization')
    result, records = copy.deepcopy(operations), []
    caveat='Source RGB contains captured illumination and may include shadows, reflections and occlusion; it is not independently measured albedo. Reuse retains this ambiguity.'
    for index, op in enumerate(result):
        spec=op.get('source_texture')
        if not isinstance(spec,dict):continue
        if not isinstance(spec.get('image'),str) or not Path(spec['image']).is_file() or Path(spec['image']).resolve()!=Path(source_image).resolve():
            raise ValueError('source_texture image must be the recorded source_image')
        for field,value,basis in (('authorization',authorization,'recorded_recipe_budget_authorization'),
                                  ('baked_lighting',caveat,'generic_source_photo_illumination_caveat')):
            if field in spec:continue
            spec[field]=value
            records.append(dict(operation=index,field=field,original=dict(present=False),derived=value,
                                basis=basis,derived_by='appearance_refinement_driver'))
    return result, records


def render_equivalence(reviewed, exported, reviewed_state, exported_state):
    """Narrow 8-bit rounding allowance, only after independent exact saved-state proof."""
    from PIL import Image
    import numpy as np
    required=('immutable_sha256','saved_appearance_sha256','surface_assignments_sha256')
    if any(not reviewed_state.get(k) or reviewed_state[k] != exported_state.get(k) for k in required):
        raise ValueError('Independent render comparison requires identical immutable, material/image/light and UV state')
    with Image.open(reviewed) as a, Image.open(exported) as b:
        if a.size != b.size or a.mode != b.mode: raise ValueError('Export render raster format changed')
        if any(a.info.get(k) != b.info.get(k) for k in ('icc_profile','srgb','gamma','chromaticity','transparency')):
            raise ValueError('Export render color semantics changed')
        av,bv=np.asarray(a),np.asarray(b)
        if av.dtype != np.uint8 or bv.dtype != np.uint8: raise ValueError('Rounding allowance requires 8-bit raster')
        delta=np.abs(av.astype('int16')-bv.astype('int16'))
        changed=np.any(delta!=0,axis=-1) if delta.ndim==3 else delta!=0
        count=int(changed.sum());fraction=count/changed.size;maximum=int(delta.max())
        if maximum>PROFILE['render_max_lsb'] or fraction>PROFILE['render_max_changed_fraction']:
            raise ValueError('Export rerender exceeds common bounded rounding policy')
        return dict(equivalent=True,pixels_equal=count==0,color_semantics_equal=True,changed_pixels=count,
            changed_pixel_fraction=fraction,max_channel_lsb=maximum,size=list(a.size),mode=a.mode,
            policy={k:PROFILE[k] for k in ('render_max_lsb','render_max_changed_fraction')},
            exact_state_proof={k:reviewed_state[k] for k in required},
            reviewed=dict(path=str(reviewed),sha256=digest(reviewed)),exported=dict(path=str(exported),sha256=digest(exported)))


def validate_baseline(inventory, image_size, expected=None):
    controls=inventory['renderer'];camera=controls['camera']
    size=(camera.get('width_px',camera.get('width')),camera.get('height_px',camera.get('height')))
    if size != tuple(image_size):
        raise ValueError('Source image must have the exact authored baseline camera raster before appearance fitting')
    if not expected:return
    engine=expected.get('engine','auto');mode=expected.get('mode','material')
    wanted_engine=controls['engine'] if engine=='auto' and mode=='preserve' else {
        'auto':'BLENDER_EEVEE','cycles':'CYCLES','eevee':'BLENDER_EEVEE','workbench':'BLENDER_WORKBENCH'}[engine]
    wanted_engine=wanted_engine.replace('BLENDER_EEVEE_NEXT','BLENDER_EEVEE')
    actual_engine=controls['engine'].replace('BLENDER_EEVEE_NEXT','BLENDER_EEVEE')
    checks=dict(engine=(actual_engine,wanted_engine),width=(size[0],expected['width']),height=(size[1],expected['height']),
                samples=(controls['samples'],expected['samples']),seed=(controls['seed'],expected.get('seed',0)))
    for key,default in [('view_transform','AgX'),('look','None'),('exposure',0.)]:
        checks[key]=(controls.get(key),expected.get(key,controls.get(key) if mode=='preserve' else default))
    checks.update(output=(controls.get('output'),dict(format='PNG',mode='RGB',depth='8')),
                  film_transparent=(controls.get('film_transparent'),False),resolution_percentage=(controls.get('resolution_percentage'),100))
    saved=inventory.get('immutable_state',{});render=saved.get('render_properties',{})
    for key in ('use_border','use_motion_blur'):
        if key in render:checks[key]=(render[key],False)
    if actual_engine=='CYCLES':
        checks['denoising']=(controls.get('denoising'),True)
        checks['device']=(controls.get('device'),'GPU')
    eevee=saved.get('eevee_properties') or {}
    if actual_engine=='BLENDER_EEVEE' and 'use_raytracing' in eevee:checks['use_raytracing']=(eevee['use_raytracing'],False)
    if mode=='material' and any(controls.get('material_overrides',{}).values()):checks['material_overrides']=(controls['material_overrides'],None)
    mismatches={k:v for k,v in checks.items() if v[0]!=v[1]}
    if mismatches:
        raise ValueError('Requested final rendering differs from authored baseline; configure the room before geometry/camera review, then rerun appearance: '+str(mismatches))


def method_identity(root):
    root=Path(root)
    from aha3d.code_identity import appearance_code
    code=appearance_code(root)
    return dict(profile=dict(PROFILE), code_sha256=signature(code),
                method_signature=signature(dict(profile=PROFILE,code=code)), code=code)


def _bindings(paths):
    return [dict(path=str(Path(p).resolve()),sha256=digest(p)) for p in paths]


def _assert_claim(config, output):
    return None


def backend_identity(config, state, name, operation, source, extra=()):
    """The cache directory and identity of _backend job NAME (also used to record a job's output produced
    elsewhere, e.g. several keyframe views rendered by one process)."""
    directory=Path(config['work_dir'])/'backend'/name
    inputs=shared.backend_files([source,*[x for x in extra if not str(x).startswith('--') and Path(x).is_file()]])
    from aha3d.blender.gpu_execution import POLICY
    identity=dict(inputs=inputs,method_signature=state['identity']['method_signature'],operation=operation,
                  arguments=list(map(str,extra)),runtime=config['runtime'],execution_policy=POLICY)
    return directory,identity


def run_gpu_blender(root, config, command, log, receipt, timeout=3600):
    """Run a Cycles Blender COMMAND on a GPU of the runtime, with the GPU override of gpu_execution.prepare_command
    (its receipt RECEIPT). With job places (default 3 per GPU) the process takes the GPU lock only while it renders.
    On a CPU-only runtime (runtime.cpu_only) it renders on the CPU as the scene is saved, in a CPU job place."""
    env={'PYTHONPATH':str(Path(root)/'src')}
    from aha3d.runtime import gpu_choices,gpu_env,gpu_job_place,gpu_render_lock,gpu_slot
    gpus=gpu_choices(config['runtime'])
    if not gpus:
        with gpu_job_place(config.get('gpu_lock'),gpus,0) as gpu:
            return shared.execute_process(command,log,cwd=root,timeout=timeout,env=env|gpu_env(gpu))
    from aha3d.blender.gpu_execution import prepare_command
    command=prepare_command(command,receipt)
    places=int(config.get('gpu_job_places',config['runtime'].get('gpu_job_places',3)))
    if places>1:
        # The job takes the GPU lock only while it renders; up to `places` jobs of a GPU prepare meanwhile.
        with gpu_job_place(config['gpu_lock'],gpus,places) as gpu:
            return shared.execute_process(command,log,cwd=root,timeout=timeout,
                env=env|gpu_env(gpu)|{'AHA3D_RENDER_LOCK':gpu_render_lock(config['gpu_lock'],gpu)})
    with gpu_slot(config['gpu_lock'],gpus) as gpu:
        return shared.execute_process(command,log,cwd=root,timeout=timeout,env=env|gpu_env(gpu))


def _backend(root, config, state, name, operation, source, extra=()):
    directory,identity=backend_identity(config,state,name,operation,source,extra)
    directory.mkdir(parents=True,exist_ok=True)
    selected=directory/'selected.json'
    if selected.exists():
        cached=read(selected)
        if cached['identity'] != identity: raise ValueError('Cached backend inputs/config changed: '+name)
        shared.verify_files(cached['files']);return Path(cached['out'])
    for receipt in directory.glob('attempt_*/process.log.process.json'):
        process=read(receipt)
        if 'returncode' not in process:
            try: os.kill(process['pid'],0)
            except ProcessLookupError: pass
            else: raise ValueError('Previous backend producer still running: '+str(receipt))
    number=len(list(directory.glob('attempt_*')))+1
    if number>3: raise ValueError('Technical backend attempt budget exhausted: '+name)
    # Keep saved renderer properties for evidence binding; execute Cycles on
    # the admitted GPU even when an older source scene records device=CPU.
    from aha3d.runtime import cpu_only
    is_cpu=cpu_only(config['runtime'])
    if not config.get('gpu_lock') and not is_cpu:
        raise ValueError('Appearance rendering requires the shared GPU lock')
    attempt=directory/f'attempt_{number:02d}';attempt.mkdir();out=attempt/'result'
    command=[config['runtime']['blender'],'-b',str(source),'-t','8','--python-exit-code','1',
             '--python',str(Path(root)/'src/aha3d/appearance'/(operation+'.py')),'--','--out',str(out),*map(str,extra)]
    log=attempt/'process.log'
    try:
        run_gpu_blender(root,config,command,log,attempt/'gpu_execution.json')
    except shared.StageFailure:
        if is_cpu or number==3:
            raise
        try:
            output=log.read_text(encoding='utf-8',errors='replace').lower()
        except OSError:
            output=''
        if ('failed to retain cuda context (unknown cuda error value)' not in output
                and 'cuda-capable device(s) is/are busy or unavailable' not in output):
            raise
        time.sleep(30)
        return _backend(root,config,state,name,operation,source,extra)
    files=shared.backend_files(p for p in out.rglob('*') if p.is_file())
    if not files: raise ValueError('Backend produced no artifacts')
    write(selected,dict(out=str(out),identity=identity,files=files));return out


FINISH_GUIDANCE = """Inspect the same surface in two views and use highlight width to choose finish
(gloss, satin or matte) and roughness. Preserve both when correcting color or texture. Look for highlights
on glazed ceramic, varnished or lacquered wood, painted enamel doors and trim, exposed metal and screen
glass. Use satin or gloss and low metallic for reflective painted enamel. For smooth photo-textured lacquer,
set bump_strength: 0."""


def _prompt(phase, inventory, images, config, state):
    if phase.startswith('texture_objects'):
        return _texture_objects_prompt(phase,inventory,images,config,state)
    correction_context=''
    if phase in ('texture_correction','lighting_correction'):
        kind=phase.split('_')[0]
        context=state.get(kind+'_validation_correction') or state.get(kind+'_quality_correction') or {}
        correction_context='Correct ONLY '+kind+' using a COMPLETE replacement proposal against the ORIGINAL group input inventory, not incremental edits to the rejected scene. Preserve valid changes. Return no operations for the other group. Recorded proposal, source observations and failure: '+json.dumps(context)
    selection_context=''
    if is_review_phase(phase):
        selection_context='Exact selection packet (candidate IDs, fixed incumbent, saved state/component identities and image paths): '+json.dumps(state.get('selection_requests',{}).get(phase,{}))
        if phase=='final_selection' and state.get('object_texture_complete'):
            selection_context+=' Approved per-object material choices are LOCKED: '+json.dumps(state['object_material_choices'])+'. Choose only eligible_candidates from the packet, which retain that complete material state. All other versions are comparison references; choosing one wholesale would erase independent object improvements. Record any remaining object/material problems honestly without discarding unrelated good materials.'
    return f'''You author or review ONE frozen production scene using gpt-6-astra high, read-only.
PHASE={phase}. Validation correction phases follow the corresponding texture/lighting phase schema. Read ONLY compact inventory {inventory} and listed images. No other
files, benchmark scores/GT, historical reports, shell exploration, agents, Blender,
code edits or generated image substitutes. Maximum 4 tool batches: use native
view_image for EVERY listed path, return each image() to yourself, then answer.
Native successful image outputs are checked. Inspect all labeled main-root crops.
Camera, geometry, nonlight transforms/visibility, render samples/seed/color/exposure,
resolution, timing are LOCKED. No lighting compensation through materials or exposure.
Account for EVERY visible root in material_coverage_json as a JSON array of
{{"root":"exact root","action":"changed or preserved","reason":"source observation"}}.
Source photographed shading is ambiguous; record baked illumination and occlusion limitations.
Texture phase: nonempty materials_json, light_groups_json="[]". Each operation is
{{objects:[exact root/object names],source_material:"exact slot name",reason:"source discrepancy",
parameters:{{color:[linear R,G,B],roughness:0..1,metallic:0..1,bump_strength:0..1}}}}
OR replace parameters with procedural, source_texture or bundle:"existing PBR bundle path".
{MATERIAL_ROUTING}
{PROCEDURAL_GUIDANCE}
{FINISH_GUIDANCE}
For planar photo completion use source_texture={{image:"{config['source_image']}",
mapping:"planar_complete",strength:0..1,authorization:"user authorized source texture completion",
baked_lighting:"actual ambiguity",source_surface_polygon:[[x,y],...],occluder_polygons:[[[x,y],...]],
sample_patch:[x0,y0,x1,y1],atlas_resolution:1024}}. {PIXEL_CONVENTION}.
Polygon describes source surface, occluders explicitly exclude furniture/decor; select a clean
sample rectangle wholly within surface and outside occluders. Add whole_object:true when the target's
surface is modeled as many coloured pieces or layers (a rug, poster, board or tiled panel whose pattern
geometry uses several material slots or pieces): one planar_complete then covers every mesh under the named
roots and every material slot on that plane (faces within 3 mm count as one surface, whichever way they
face) with the photo, so give one operation for the object, not one per slot. Completion inferred pixels are
labeled. For nonplanar safe surfaces use mapping:"camera", mask_px:[x0,y0,x1,y1] (the photo
region to project; omit for the whole photo; keep it off other objects that overlap the target in the photo,
such as a bin cut by the photo edge: where the model places them differently, their pixels land on the
target); omit planar fields. Faces the photo does not show (outside
the region, facing away or hidden) are tiled with a clean swatch of the SAME photo, never left with the
modeled colour: give fill_crop_px:[x0,y0,x1,y1], a clean evenly lit patch of this surface's pattern in
that photo (like a box_repeat crop), or omit it and the program picks the largest clean evenly lit patch
of the target it can see there. Or mapping:"box_repeat" with crop_px:[x0,y0,x1,y1] (a clean swatch wholly on
the intended surface, also top-left pixels): the program rectifies a flat crop, measures the tile
size on the 3D surface, crops it to whole pattern periods with cross-faded seams and repeats it over
EVERY face of the material, hidden faces included, keeping the photographed pattern direction on
each face; omit scale. Every photo region (crop, polygon, sample patch) is shrunk by an edge margin
(about 0.3% of the photo's larger side) before use, so keep it inside the surface with that margin.
Optional auto_region:true on a planar_complete or box_repeat operation (your choice per operation; default
off): the program replaces your sample_patch or crop with the largest clean, sharp and evenly lit rectangle
of that same flat surface in the frame (sun patches, glare, cast shadows and blown-out pixels excluded) when
it is larger, so the repeat is sparser. Use it only for a large flat surface whose texture looks the same
everywhere (wood floor, plain or evenly textured wall, plain wood tabletop) when your own patch is small.
Never use it where the look changes across the surface (a rug with borders or medallions, upholstery with
seams and folds, striped bedding, panelled or printed surfaces) or on small or curved objects: the larger
region would repeat those features. Leave it off when unsure.
Never give bounds. Preserve glass/emitters. Use parameters when projection would paint silhouettes.
Make coherent changes to all important furniture/material surfaces, not just one wall.
Lighting phase: materials_json="[]"; light_groups_json contains actual lights/world/explicit
emitter strengths ONLY. Bind EVERY existing light exactly once and actual world Background.
Group window, environment and each fixture independently with source-evidenced reasons.
Group {{id:"window",kind:"window",reason:"observed evidence",lights:[{{object:"exact light",
energy:W,color:[0..1,0..1,0..1],size:metres,position:[x,y,z],target:[x,y,z]}}]}};
world group {{id:"environment",kind:"environment",reason:"fill evidence",world:{{node:"Background",strength:0.2}}}};
fixture emission {{material:"name",node:"exact existing emissive node",socket:"Strength or Emission Strength",strength:1}} in emissions.
Retain fixture geometry in all on/off states. New actual light only when source-evidenced:
create:true,evidence:"concrete source evidence",type:"AREA/POINT/SPOT/SUN",position,energy.
Do not edit non-emissive sockets, UVs, textures or arbitrary material parameters in lighting.
For every review/selection phase, return empty materials/light_groups arrays. Compare EVERY
saved candidate to the source, full image and all main-root crops, and compare it to the
packet's incumbent. Texture reviews hold original lights fixed; lighting reviews hold the
selected texture fixed. Final_selection compares ALL complete saved states, original included.
selection_json is a JSON object {{"selected_id":"exact candidate ID","reason":"why best across
all candidates against photograph","comparisons":[{{"candidate_id":"ID","verdict":"better|worse|tie|uncertain",
"reason":"concrete source and incumbent differences by main region","regressions":[]}}]}}.
Every candidate appears exactly once. Incumbent is tie with no new regressions. Promote only
a CLEARLY better source match without new main-region regressions; preserve incumbent on
ties, uncertainty or worse results. Select the best safe candidate; initial and earlier
versions are eligible. Evaluate material detail AND lighting; attractive imagery or aggregate
scores do not establish source fidelity. List regressions relative to incumbent separately
from source residuals. Report remaining geometry/material/light mismatches honestly.
correction_needed describes real remaining appearance work, even after allowance exhaustion;
it is not acceptance. Final_selection performs selection only, never another correction.
Proposal phases return selection_json="{{}}". Corrections use the same single parameter group.
Budget: two initial optimization proposals and at most ONE shared correction (three proposal
calls total), at most two texture and two lighting passes. Independent review and final
selection NEVER consume optimization allowance and must run after it is exhausted.
All review calls/tokens are measured separately and included in actual total usage.
Return JSON schema fields. observations must describe actual visible differences; limitations
retain geometry discrepancies honestly, never claim formal acceptance. inspected_images must
list every exact image path below. These are actual source/render images and crop contact sheets:
{json.dumps(images,indent=2)}
{correction_context}
{selection_context}
'''


def _texture_objects_prompt(phase, inventory, images, config, state):
    request=state['selection_requests'][phase]
    return f'''Review actual saved TEXTURES independently for EACH exact object root using gpt-6-astra high.
PHASE={phase}. Read ONLY compact inventory {inventory} and the listed source/render images.
Use native view_image for EVERY listed path and return every successful image() to yourself,
at most 4 tool batches. No other files, shell exploration, agents, code, Blender, scores or GT.
Geometry, camera, original lighting, render settings and exposure are fixed. Inspect full
photographs AND every labeled root crop. Do not discard a better floor because a sofa worsened.
Select each root's best material version independently, including original and earlier versions.
Preserve ALL original material slots of a root when its new texture is worse or uncertain;
other roots keep their own good changes. This is a component choice, not an image collage.
The driver assembles a real Blender scene and checks the combined appearance afterwards.
For verification phases inspect the ACTUAL composed render, and roll back only roots whose
own changed materials regress. A residual already present in original is not a new regression.
Photographic shading/reflections can be baked into RGB. Hidden surfaces and coupled reflections
are uncertain; document them rather than claiming measured reflectance or formal acceptance.
Return materials_json="[]", light_groups_json="[]". material_coverage_json accounts for EVERY
inventory root as {{"root":"exact root","action":"preserved","reason":"source observation"}}.
selection_json is {{"objects":[{{"root":"exact root","selected_id":"saved candidate ID",
"reason":"best source match for THIS root","comparisons":[{{"candidate_id":"ID",
"verdict":"better|worse|tie|uncertain","reason":"concrete differences for this root",
"regressions":[]}}]}}]}}. Include every requested root exactly once and every candidate exactly
once for EACH root. original is the incumbent, tie with no new regressions. Promote only a
clearly better root WITHOUT new local regressions. Keep original on ties/uncertainty/worse.
Do not copy a global verdict across roots: a candidate can be better for floor and worse for sofa.
correction_needed reports real remaining problems; no new optimization proposal is permitted.
Reviews and deterministic assembly do not consume optimization allowance. All actual review
calls and tokens are still measured. observations/limitations retain concrete unresolved issues.
inspected_images must list every exact image path. Request: {json.dumps(request)}
Images: {json.dumps(images)}
'''


def inventory_args(config, render=False):
    """Arguments of the source_texture_blender inventory job of CONFIG (part of its backend identity). A config
    with `inventory_store` (video keyframe views) keeps the scene-wide sections in that store (inventory_store)."""
    store=config.get('inventory_store')
    return ['--inventory']+(['--render-baseline'] if render else [])+(['--store',str(store)] if store else [])


def _inventory(root, config, state, name, scene, render=False):
    out=_backend(root,config,state,name,'source_texture_blender',scene,inventory_args(config,render))
    data=read_inventory(out/'inventory.json');compact=out.parent/'compact_inventory.json'
    compact_data=compact_inventory(data)
    if compact.exists() and read(compact)!=compact_data: raise ValueError('Compact inventory changed')
    write(compact,compact_data)
    return data,compact,out


def _images(config, inventory, render, name, extra=()):
    from PIL import Image
    with Image.open(config['source_image']) as image: width,height=image.size
    case=dict(source_image=config['source_image'],width=width,height=height)
    crops=shared._crops(case,inventory,render,Path(config['work_dir'])/'crops'/name)
    return list(dict.fromkeys(map(str,[config['source_image'],*extra,render,*crops])))


def texture_guard_settings(config):
    """Recipe texture guards from config `texture_guards` (true, or an object of overrides). The
    floor/wall segmentation of a reference bundle beside the source photo is used when present."""
    value=config.get('texture_guards')
    if not value:return None
    settings=dict(value) if isinstance(value,dict) else {}
    if 'class_masks' not in settings:
        masks=Path(config['source_image']).parent/'reference_01'/'masks'/'masks.npz'
        settings['class_masks']=str(masks) if masks.is_file() else None
    return settings


def skipped_material(index, op, error):
    return dict(index=index, objects=op.get('objects'), source_material=op.get('source_material'), error=str(error))


def _apply(root, config, state, kind, proposal, source, number):
    from PIL import Image
    from aha3d.appearance.appearance import validate_material_operation, validate_recipe
    if not 1 <= number <= PROFILE['max_'+kind+'_passes']:
        raise ValueError('Appearance pass allowance exhausted: '+kind)
    for input_key,value in (('source_scene',source),('source_image',config['source_image'])):
        if not Path(value).is_file():raise ValueError('Missing local appearance input: '+input_key)
    with Image.open(config['source_image']) as image:size=image.size
    directory=Path(config['work_dir'])/'recipes';directory.mkdir(parents=True,exist_ok=True)
    try:
        json.dumps(proposal,allow_nan=False)
        materials=proposal['materials'] if kind=='texture' else []
        if not isinstance(materials,list) or any(not isinstance(op,dict) for op in materials):
            raise ValueError('Material operations must be objects in an array')
        from aha3d.materials.workflow import resolve_operations

        def normalize(ops):
            ops = resolve_operations(config, ops)
            if any('source_texture' in op and not isinstance(op['source_texture'], dict) for op in ops):
                raise ValueError('source_texture must be an object')
            ops, converted = pixel_regions_to_bounds(ops, size)
            ops, masks = normalize_masks(ops, size)
            return ops, converted + masks

        isolate = kind == 'texture' and config.get('isolate_material_operations')
        skipped, indices = list(proposal.get('proposal_skips', [])), []
        authorization = 'Default new-scene source texture and physical lighting refinement authorized'
        if isolate:
            operations, materials, normalization, provenance = materials, [], [], []
            for index, op in zip(proposal['operation_indices'], operations, strict=True):
                try:
                    normalized, records = normalize([op])
                    normalized, source_records = normalize_source_provenance(normalized, config['source_image'], authorization)
                    validate_material_operation(normalized[0], config['source_image'])
                except (ValueError, TypeError, KeyError, IndexError) as exc:
                    skipped.append(skipped_material(index, op, exc))
                    continue
                materials.extend(normalized)
                normalization.extend(dict(record, operation=index) for record in records)
                provenance.extend(dict(record, operation=index) for record in source_records)
                indices.append(index)
            if not materials:
                raise ValueError('Every material operation failed validation: ' + '; '.join(row['error'] for row in skipped))
        else:
            materials, normalization = normalize(materials)
        groups=[] if kind=='texture' else proposal['light_groups']
        diagnostics=[] if kind=='texture' or config.get('skip_lighting_diagnostics') else [g['id'] for g in groups]+['combined']
    except (ValueError,TypeError,KeyError,IndexError) as exc:
        raise ProposalValidationError(str(exc)) from exc
    observations=directory/f'{kind}_{number}_observations.json';write(observations,proposal)
    write(directory/f'{kind}_{number}_normalization.json',normalization)
    recipe=dict(schema_version=1,enabled=True,source_scene=str(source),source_image=config['source_image'],
        observations=str(observations),preserve_lighting=kind=='texture',materials=materials,light_groups=groups,
        diagnostics=diagnostics,
        budget=dict(authorization=authorization,
                    history=('Prior reconstruction findings and paid calls retained; two reserved calls per texture, lighting and joint stage'
                             if config.get('profile','default_appearance_v3')=='default_appearance_v3' else
                             'Prior reconstruction findings retained; shared one correction across texture and lighting'),
                    prior_attempts=config.get('prior_attempts',0),pass_index=number,additional_passes=2))
    if kind=='texture' and texture_guard_settings(config):recipe['texture_guards']=texture_guard_settings(config)
    if kind=='texture' and (isolate or config.get('skip_failed_operations')):recipe['skip_failed_operations']=True
    if not isolate:
        try:
            recipe['materials'],provenance=normalize_source_provenance(recipe['materials'],recipe['source_image'],authorization)
        except ValueError as exc:
            raise ProposalValidationError(str(exc)) from exc
    write(directory/f'{kind}_{number}_source_provenance.json',dict(source_image=recipe['source_image'],task=config.get('task'),task_scope=config.get('scope'),records=provenance))
    for input_key in ('source_scene','source_image','observations'):
        if not Path(recipe[input_key]).is_file():
            raise ValueError('Missing local appearance input: '+input_key)
    try:
        recipe=validate_recipe(recipe)
    except (ValueError,TypeError,KeyError) as exc:
        raise ProposalValidationError(str(exc)) from exc
    path=directory/f'{kind}_{number}.json'
    if path.exists() and read(path)!=recipe: raise ValueError('Immutable recipe changed')
    write(path,recipe)
    # apply_backend_args: extra backend options of a video keyframe group (aha3d.video_input.appearance apply_group);
    # the image pipeline never sets them.
    extra=['--spec',path,*map(str,config.get('apply_backend_args',()))]
    out=_backend(root,config,state,f'{kind}_{number}','appearance_blender',source,extra)
    report=read(out/'appearance.json')
    key='material_only_invariance' if kind=='texture' else 'geometry_camera_invariance'
    proof=report.get(key) or {}
    if kind=='lighting':
        material_proof=report.get('lighting_material_invariance') or {}
        if not material_proof.get('verified') or not material_proof.get('before_sha256') or material_proof['before_sha256']!=material_proof.get('reopened_sha256'):
            raise ValueError('Lighting stage changed unbound surface materials/UVs/textures')
    if not proof.get('verified') or not proof.get('before_sha256') or len({proof.get(k) for k in ('before_sha256','after_sha256','reopened_sha256')})!=1:
        raise ValueError('Saved stage did not prove '+key)
    state[kind+'_passes']=number
    item=dict(scene=str(out/'scene.blend'),render=str(out/'render.png'),report=str(out/'appearance.json'),recipe=str(path))
    if isolate and skipped:
        item.update(proposal_skips=skipped, operation_indices=indices)
    if '--no-render' in extra:item.pop('render')
    candidate_id=f'{kind}_{number}'
    selection.remember(state,candidate_id,item,candidate_id if kind=='texture' else state['selected_texture_id'],
        'original' if kind=='texture' else candidate_id)
    state[kind]=item;write(Path(config['work_dir'])/'state.json',state);return item


def _publish(out, stage, state, item, extra=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for key,name in [('scene','scene.blend'),('render','render.png')]:
        source=Path(item[key]);target=out/name
        if source.resolve()==target.resolve():continue
        if target.exists() and not __import__('filecmp').cmp(target,source,shallow=False): raise ValueError('Canonical stage output already differs: '+str(target))
        if not target.exists():shutil.copyfile(source,target)
    result=dict(schema_version=1,stage=stage,identity=state['identity'],
        artifacts={k:dict(path=str(out/n),sha256=digest(out/n)) for k,n in [('scene','scene.blend'),('render','render.png')]},
        lineage=copy.deepcopy(item),usage=summarize_usage(state['calls']),
        texture_passes=state.get('texture_passes',0),lighting_passes=state.get('lighting_passes',0),
        corrections=state.get('corrections',0),status='author-reviewed diagnostic; source fidelity acceptance remains separate')
    result.update(extra or {});write(out/'appearance_refinement.json',result);return result


def _export(root, config, state, item, review):
    original=read_inventory(state['baseline']['inventory'])
    verified,_,_= _inventory(root,config,state,'verify_final',item['scene'])
    if original['geometry_camera_sha256']!=verified['geometry_camera_sha256']:
        raise ValueError('Independent final reopen changed geometry/camera/render state')
    furniture=Path(config['work_dir'])/'furniture_ids.json'
    if config.get('furniture_ids'):
        ids=read(config['furniture_ids'])
    else:
        ids=sorted({root for name,o in original['objects'].items()
                    if o.get('type') in {'MESH','CURVE','SURFACE','FONT','META'}
                    for root in o.get('owning_roots') or (o.get('root') or name,)})
    if furniture.exists() and read(furniture)!=ids: raise ValueError('Furniture export selection changed')
    write(furniture,ids)
    exported=_backend(root,config,state,'export','source_texture_blender',item['scene'],['--export','--furniture-ids',furniture])
    export_inventory,_,_= _inventory(root,config,state,'verify_export',exported/'scene.blend')
    equivalence=render_equivalence(item['render'],exported/'render.png',verified,export_inventory)
    artifacts=shared.export_artifacts(exported)
    # The scored/delivered comparison raster is the actual reviewed one, explicitly bound.
    artifacts['render']=dict(path=item['render'],sha256=digest(item['render']))
    from aha3d.workflow.photometric_fit import comparison
    photometric=comparison(config['source_image'],item['render'],Path(config['work_dir'])/'photometric_fit',
                           root=root,config=config)
    return dict(export_artifacts=artifacts,render_equivalence=equivalence,
        photometric_comparison=photometric,
        verification=dict(path=str(Path(config['work_dir'])/'backend/verify_export/selected.json'),
                          geometry_camera_sha256=verified['geometry_camera_sha256']),
        visual_review=review,export_limitations=read(exported/'export.json').get('source_texture_export',{}))

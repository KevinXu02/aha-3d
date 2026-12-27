"""Source-only aperture preparation and exact saved-furniture migration.

Standalone revision: never imported by the frozen first-matrix controller.
Pixel observations use the native raster and OpenCV camera convention used by
Inputs and shell_validation. A ray/plane measurement is conditional on that
estimated camera and fixed plane; it is not independent depth or semantic proof.
"""
from collections import defaultdict
from itertools import combinations
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from aha3d.io import file_record, read, write
from aha3d.video_input import wall_geometry

EDGES = ('start', 'end', 'bottom', 'top')
DECLARATION_PROMPT = '''Identify source-visible door, passage and window apertures
in the accepted fixed wall planes. Door leaves, frames, glazing and curtains are
separate furniture/fixtures, not opaque wall infill. Do not change any wall plane,
endpoint, floor, ceiling, or Office intermediate wall face. Use full native RGB
and existing source-only door/window contexts; no scan, sensor GT or metrics.
For each rectangular opening provide visible FINISHED CLEAR-OPENING / REVEAL
boundary pixel samples in at least two translated camera views. Hidden rough
construction cuts behind trim are not observable and are not requested. The
visible inside frame/reveal edge that bounds the clear opening is valid evidence;
outer decorative trim, the swung door leaf, furniture, reflections and corridor
rear walls are not the aperture boundary. start/end are inner arc lengths from xy[0] along
the straight (2 points) or curved (3+ points) wall in listed order. Declare edge_planes for each boundary: front
for the source-facing fitted wall plane, back only for a visibly supported
stationary rear reveal edge at the modeled wall thickness. Do not use a swung
leaf, corridor wall or invented pixel to force a bound. Projection uses the
unchanged front/back wall planes; modeled thickness is conditional, not measured
by this operation. Document edge identity, frame occlusion and projection uncertainty. Do not call hidden rough cuts measured.
Missing/occluded CLEAR edges are unknown: omit their samples and report them in
unresolved rather than guess. bottom_at_wall_floor is only for a visibly
floor-reaching door/passage. Include all observed openings, including windows;
an empty list does not prove a wall is closed. These are source annotations;
the program computes their world bounds and checks cross-view consistency.'''

_number = dict(type='number')
_pixel = dict(type='array', items=_number, minItems=2, maxItems=2)
_samples = dict(type='array', items=_pixel)
def _object(properties):
    return dict(type='object', properties=properties, required=list(properties), additionalProperties=False)
DECLARATION_SCHEMA = _object(dict(
    apertures=dict(type='array', items=_object(dict(
        id=dict(type='string'), wall_id=dict(type='string'),
        kind=dict(type='string', enum=['door', 'passage', 'window']),
        bottom_at_wall_floor=dict(type='boolean'),
        edge_planes=_object({e: dict(type='string', enum=['front','back']) for e in EDGES}),
        observations=dict(type='array', items=_object(dict(
            slot=dict(type='integer'), edges=_object({e: _samples for e in EDGES}))), minItems=2)))),
    unresolved=dict(type='array', items=dict(type='string')),
    limitations=dict(type='array', items=dict(type='string'))))
REVIEW_SCHEMA = _object(dict(
    decision=dict(type='string', enum=['accepted', 'blocked']),
    reviewed_slots=dict(type='array', items=dict(type='integer')),
    reviewed_aperture_ids=dict(type='array', items=dict(type='string')),
    findings=dict(type='array', items=dict(type='string')),
    limitations=dict(type='array', items=dict(type='string'))))
REVIEW_PROMPT = '''Review the exact aperture candidate against FULL source views,
source boundary overlays, neutral renders and wall-only X-rays. Green outlines
are front aperture boundaries, blue outlines are back boundaries when back-edge
support is used, and red samples must match their declared support plane.
Check front AND rear reveals in oblique views; a correct front outline alone
does not prove clear passage. Reject an unjustified front/back edge assignment. Check every
observed doorway/window, opening extent, sill/header and through visibility.
Fitted planes and all intermediate wall faces must remain fixed. Empty space
need not have corridor geometry invented behind it. A correct cut can still be
occluded by a door leaf/fixture: distinguish these causes. Numeric ray/plane
agreement does not prove wall identity, correct annotation or source fidelity.
Block missing, misplaced, oversized or opaque-filled openings; give targeted
IDs/views. Accept only this exact candidate, not a prior image or metric.
If surface_ownership is declared, inspect its native neutral renders in the
required review slots: the composite soffit must have a continuous painted
underside/fascia without duplicate-face black strips, holes or shifted outlines.
Any unresolved required aperture blocks the common stage. No independent GT
or evaluation metrics may enter this decision. This stage acceptance is not
whole-room/furniture completion.'''


def checked(record):
    if not isinstance(record, dict) or file_record(record['path']) != record['file']:
        raise ValueError('Artifact metadata changed: ' + str(record))
    return read(record['path'])


def record(path):
    return dict(path=str(Path(path).resolve()), file=file_record(path))


def canonical(openings):
    return {k: sorted({tuple(map(float, h)) for h in rows})
            for k, rows in sorted(openings.items()) if rows}


def _world_from_parts(layout):
    return np.asarray(layout.get('structural_frame', {}).get('world_from_parts', np.eye(4)))


def ray_plane(data, wall, slot, pixels, *, support_plane='front', layout=None):
    if type(slot) is not int or not 0 <= slot < len(data.frames):
        raise ValueError('Aperture slot outside native source cohort')
    pixels = np.asarray(pixels, float)
    if (pixels.ndim != 2 or pixels.shape[1] != 2 or not len(pixels)
            or not np.isfinite(pixels).all() or (pixels < 0).any()
            or (pixels >= np.asarray(data.size)).any()):
        raise ValueError('Aperture samples must lie in the original source raster')
    pose = np.linalg.solve(_world_from_parts(layout or {}), data.pose(slot))
    rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(data.K(slot)).T @ pose[:3, :3].T
    if support_plane not in ('front','back'):
        raise ValueError('Aperture edge support plane must be front or back')
    depth = float(wall['thickness']) if support_plane == 'back' else 0.0
    if not np.isfinite(depth) or (support_plane == 'back' and depth <= 0):
        raise ValueError('Back reveal needs a positive finite modeled wall thickness')
    xy = np.asarray(wall['xy'], float)
    arc = wall_geometry.arc_lengths(xy)
    surface = wall_geometry.exterior(xy, depth, normal=wall.get('normal')) if depth else xy
    segments = np.diff(surface, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    origin = pose[:3, 3]
    result = []
    for ray in rays:
        hits = []
        for i, length in enumerate(lengths):
            if length < 1e-12:  # Collapsed exterior miter has no surface to intersect.
                continue
            a, b = surface[i:i+2]
            n = segments[i, ::-1] * [-1, 1] / length
            denominator = ray[:2] @ n
            if abs(denominator) < 1e-12:
                continue
            distance = ((a - origin[:2]) @ n) / denominator
            point = origin + distance * ray
            fraction = (point[:2] - a) @ (b-a) / ((b-a) @ (b-a))
            if (distance > 0 and -1e-9 <= fraction <= 1+1e-9 and
                    wall['z'][0]-1e-9 <= point[2] <= wall['z'][1]+1e-9):
                hits.append((distance, i, fraction, point[2], denominator))
        if not hits:
            raise ValueError('Aperture ray misses the finite wall surface')
        nearest = min(h[0] for h in hits)
        # Segment order breaks shared-vertex ties, including roundoff.
        _, i, f, z, denom = next(h for h in hits if h[0] <= nearest + 1e-9)
        if abs(denom) / np.linalg.norm(ray) < .15:
            raise ValueError('Grazing source ray cannot constrain aperture bounds')
        result.append((arc[i] + np.clip(f, 0, 1) * (arc[i+1]-arc[i]), np.clip(z, *wall['z'])))
    return np.asarray(result)


def fit(data, layout, declarations, *, tolerance=.055, baseline=.11):
    """Fit only observed edge coordinates; no guessed angles or unseen bounds."""
    walls = {p['id']: p for p in layout['parts'] if p['kind'] == 'wall'}
    result, seen = [], set()
    if declarations.get('unresolved'):
        raise ValueError('Resolve required source apertures first: ' + '; '.join(declarations['unresolved']))
    for item in declarations['apertures']:
        identity = item['id']
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError('Aperture IDs must be distinct nonempty strings')
        seen.add(identity)
        wall = walls[item['wall_id']]
        if item['kind'] not in ('door', 'passage', 'window'):
            raise ValueError('Unknown aperture kind')
        if item['bottom_at_wall_floor'] and item['kind'] == 'window':
            raise ValueError('Window sill needs observed source support')
        edge_planes = item.get('edge_planes', {})
        if (not isinstance(edge_planes, dict) or set(edge_planes)-set(EDGES)
                or any(v not in ('front','back') for v in edge_planes.values())):
            raise ValueError('edge_planes maps known aperture edges to front or back')
        measurements = defaultdict(list)
        slots = []
        for view in item['observations']:
            slot = view['slot']
            if slot in slots:
                raise ValueError('Duplicate aperture observation slot')
            slots.append(slot)
            for edge, samples in view['edges'].items():
                if edge not in EDGES:
                    raise ValueError('Unknown aperture edge')
                if not samples:
                    continue
                support_plane = edge_planes.get(edge, 'front')
                uv = ray_plane(data, wall, slot, samples, support_plane=support_plane, layout=layout)
                values = uv[:, 0 if edge in ('start', 'end') else 1]
                measurements[edge].append(dict(slot=slot, median=float(np.median(values)),
                                                values=values.tolist(), pixels=samples,
                                                support_plane=support_plane,
                                                support_depth_scene_units=float(wall['thickness']) if support_plane=='back' else 0.0))
        bounds, diagnostics = [], {}
        for edge in EDGES:
            rows = measurements[edge]
            if edge == 'bottom' and item['bottom_at_wall_floor']:
                value = float(wall['z'][0])
                if any(np.max(np.abs(np.asarray(r['values'])-value)) > tolerance for r in rows):
                    raise ValueError(identity + ': observed sill contradicts wall floor')
                diagnostics[edge] = dict(source='explicit_floor_contact', views=rows)
            else:
                cameras = [data.pose(r['slot'])[:3, 3] for r in rows]
                if not any(np.linalg.norm(a-b) > baseline for a, b in combinations(cameras, 2)):
                    raise ValueError(identity + ': edge needs two translated source views: ' + edge)
                value = float(np.median([r['median'] for r in rows]))
                residual = max(np.max(np.abs(np.asarray(r['values'])-value)) for r in rows)
                if residual > tolerance:
                    raise ValueError(identity + ': source edge disagreement: ' + edge + ' residual=' + str(residual))
                diagnostics[edge] = dict(source='multiview_ray_fixed_plane', support_plane=edge_planes.get(edge,'front'),
                                        max_residual=float(residual), views=rows)
            bounds.append(value)
        start, end, bottom, top = bounds
        length = wall_geometry.total_length(wall['xy'])
        if not (0 <= start < end <= length and wall['z'][0] <= bottom < top <= wall['z'][1]):
            raise ValueError(identity + ': fitted aperture leaves the locked wall bounds')
        result.append(dict(id=identity, wall_id=item['wall_id'], kind=item['kind'], bounds=bounds,
                           slots=sorted(slots), edges=diagnostics, plane_source=wall.get('plane_source', 'unknown')))
    if not result:
        raise ValueError('Empty aperture set requires an explicit source-closure protocol; cannot infer closed walls')
    return dict(apertures=result, limitations=declarations.get('limitations', []),
                boundary_definition='source_visible_finished_clear_opening_or_reveal',
                tolerance_scene_units=tolerance, minimum_camera_baseline_scene_units=baseline,
                measurement='Visible finished boundary rays intersect explicitly declared unchanged front/back planes; back-plane support is conditional on modeled wall thickness, not independently measured thickness or hidden rough cuts; not independent depth')


def desired_openings(manifest):
    result = defaultdict(list)
    for item in manifest['apertures']:
        result[item['wall_id']].append(item['bounds'])
    return canonical(result)


def load_reviewed(manifest, source, shell):
    """Validate the accepted common set for continuation/build integration."""
    payload=checked(manifest)
    if payload['source']!=source or payload['shell']!=shell:
        raise ValueError('Aperture source/shell binding differs')
    validation=checked(payload['review'])
    if (validation['decision']['decision']!='accepted' or validation['apertures']!=payload['apertures']
            or validation.get('surface_ownership',[])!=payload.get('surface_ownership',[])):
        raise ValueError('Aperture set has not passed exact-candidate source review')
    reviewed_candidate=checked(validation['candidate'])
    packet=checked(validation['packet'])
    if packet['source']!=source or checked(packet['manifest'])['shell']!=shell:
        raise ValueError('Aperture accepted review belongs to another source/shell')
    if file_record(reviewed_candidate['scene'])!=reviewed_candidate['scene_file']:
        raise ValueError('Source-reviewed aperture preview scene changed')
    for image in packet['images']:
        if file_record(image['path'])!=image['file']:
            raise ValueError('Source-reviewed aperture evidence changed')
    from .clearance import validate_provenance
    validate_provenance(payload)
    return payload


def validate_locked_state(state, manifest):
    """Final-state invariant used after build/edit/ICP, not before author code."""
    if (state['shell_layout']!=manifest['shell'] or
            canonical(state['openings'])!=desired_openings(manifest) or
            state.get('surface_ownership',[])!=manifest.get('surface_ownership',[])):
        raise ValueError('Final structural apertures/ownership differ from the accepted common stage')


def source_packet(data, shell, slots, out):
    """Full native RGB and fixed-plane coordinates for a Sol-high declaration call."""
    from .structure import accepted_layout
    layout = accepted_layout(shell)
    slots = sorted(set(slots))
    if not slots or any(type(s) is not int or not 0 <= s < len(data.frames) for s in slots):
        raise ValueError('Provide native source slots spanning all known door/window groups')
    packet = dict(source=data.binding, shell=shell, slots=slots, prompt=DECLARATION_PROMPT,
                  schema=DECLARATION_SCHEMA, walls=[p for p in layout['parts'] if p['kind']=='wall'],
                  images=[dict(slot=s, **record(data.frames[s]['path'])) for s in slots],
                  cameras=[dict(slot=s, K=data.K(s).tolist(), c2w=data.pose(s).tolist()) for s in slots])
    write(Path(out)/'source_packet.json', packet)
    return packet


def overlays(data, layout, manifest, out):
    from PIL import Image, ImageDraw
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    walls = {p['id']: p for p in layout['parts']}
    rows = []
    for slot in sorted({s for item in manifest['apertures'] for s in item['slots']}):
        photo = Image.open(data.frames[slot]['path']).convert('RGB')
        draw = ImageDraw.Draw(photo)
        for item in manifest['apertures']:
            if slot not in item['slots']:
                continue
            wall = walls[item['wall_id']]
            left, right, bottom, top = item['bounds']
            arc = wall_geometry.arc_lengths(wall['xy'])
            cuts = [left, *(s for s in arc if left < s < right), right]
            skins = wall_geometry.interpolate(wall['xy'], wall['thickness'], cuts, normal=wall.get('normal'))
            transform = _world_from_parts(layout)
            pose = data.pose(slot)
            back = any(e.get('support_plane') == 'back' for e in item['edges'].values())
            for side, xy in enumerate(skins if back else skins[:1]):
                outline = np.array([(*p, bottom) for p in xy] + [(*p, top) for p in xy[::-1]] + [(*xy[0], bottom)])
                world = outline @ transform[:3,:3].T + transform[:3,3]
                local = (world-pose[:3,3]) @ pose[:3,:3]
                if np.any(local[:,2] <= 0):
                    raise ValueError('Aperture projection crosses behind an annotated camera')
                pixels = local @ data.K(slot).T
                pixels = pixels[:,:2] / pixels[:,2:]
                draw.line([tuple(p) for p in pixels], fill='#0080ff' if side else '#00ff80', width=4)
                if not side:
                    draw.text(tuple(pixels[0]), item['id']+' / '+item['wall_id'], fill='#ff0040')
            if back:
                draw.rectangle((5,5,600,34),fill='white')
                draw.text((10,10),'Green: front | Blue: back | Red: source samples',fill='black')
            for edge in item['edges'].values():
                for view in edge['views']:
                    if view['slot']==slot:
                        for x,y in view['pixels']:
                            draw.ellipse((x-5,y-5,x+5,y+5),outline='#ff0040',width=3)
        path=out/('slot_%06d.png'%slot); photo.save(path)
        rows.append(dict(slot=slot,**record(path)))
    return rows


def migrate(config, data, out, root, *, previous, manifest, reviewed=True):
    """Replace all cuts in a COPY; return an unreviewed standard saved candidate.

    reviewed=False is reserved for a shell-only preview before aperture review.
    Furniture continuation requires the source-reviewed common aperture record.
    """
    from .structure import accepted_layout
    from aha3d.video_input import agent_tools, geometry_review
    out=Path(out).resolve();root=Path(root).resolve()
    payload=checked(manifest);shell=payload['shell']; layout=accepted_layout(shell)
    if payload['source']!=data.binding:
        raise ValueError('Aperture source binding differs')
    if reviewed:
        load_reviewed(manifest,data.binding,shell)
    elif any(p['id'] not in {q['id'] for q in layout['parts']} for p in previous['objects']):
        raise ValueError('Unreviewed aperture preparation may only modify a shell-only candidate')
    if previous['source']!=data.binding or previous['shell_layout']!=shell:
        raise ValueError('Furniture parent uses a different source or shell')
    for key in ('scene','camera'):
        if file_record(previous[key])!=previous[key+'_file']:
            raise ValueError('Furniture parent changed: '+key)
    checked(previous['shell_state'])
    if (out/'candidate.json').exists():
        raise ValueError('Allocate a distinct migration output; do not overwrite a saved candidate')
    out.mkdir(parents=True,exist_ok=True)
    spec=dict(parent=previous,manifest=manifest,shell=shell,openings=desired_openings(payload),
              surface_ownership=payload.get('surface_ownership',[]))
    write(out/'migration.json',spec)
    geometry_review.process([config['runtime']['blender'],'-b','-t',str(config['runtime'].get('threads',4)),
        '--disable-autoexec','--python-exit-code','1','-P',Path(__file__),'--',
        '--worker',out/'migration.json','--out',out/'built'],out/'migration.log',
        timeout=config.get('blender_timeout',2400),env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(root/'src')))
    checked(manifest)
    state=read(out/'built/shell_state.json')
    validate_locked_state(state,payload)
    shutil.copy2(previous['camera'],out/'built/camera.json')
    path=agent_tools.save_candidate(out/'built/room.blend',out/'built/camera.json',previous['objects'],data,out,previous['candidate_id'])
    candidate=read(path);candidate.update(shell_layout=shell,shell_state=record(out/'built/shell_state.json'),
        aperture_manifest=manifest,aperture_migration=record(out/'built/migration_guard.json'))
    write(path,candidate)
    return dict(status='saved',candidate=path,review='Unreviewed migrated candidate; inspect source-matched renders before continuation')


def prepare(config, data, out, root, *, shell, declarations):
    from . import structure
    out=Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Aperture preparation needs a new distinct output directory')
    layout=structure.accepted_layout(shell)
    from . import aperture_topology
    payload=dict(fit(data,layout,declarations),source=data.binding,shell=shell,status='unreviewed',
                 declarations=declarations,producer=record(__file__),
                 topology_producer=record(aperture_topology.__file__),
                 surface_ownership=config.get('structure_surface_ownership',[]))
    write(out/'apertures.json',payload)
    write(out/'source_overlays.json',overlays(data,layout,payload,out/'overlays'))
    initial=structure.build(config,data,dict(script='def build(ctx):\n    pass\n',objects=[]),out/'base',root,shell=shell)
    result=migrate(config,data,out/'preview',root,previous=read(initial['candidate']),manifest=record(out/'apertures.json'),reviewed=False)
    write(out/'prepared.json',dict(manifest=record(out/'apertures.json'),candidate=record(result['candidate'])))
    return read(out/'prepared.json')


def review_packet(config, data, prepared, out, root):
    """Render exact candidate; packet can be passed to a fresh Sol-high review."""
    from aha3d.video_input import adaptive_tools as atomic
    out=Path(out).resolve()
    candidate=checked(prepared['candidate']);payload=checked(prepared['manifest'])
    if candidate['source']!=data.binding or payload['source']!=data.binding:
        raise ValueError('Aperture review source binding differs')
    if candidate.get('aperture_manifest')!=prepared['manifest']:
        raise ValueError('Review candidate did not apply this aperture manifest')
    if file_record(candidate['scene'])!=candidate['scene_file']:
        raise ValueError('Aperture preview scene changed')
    from .structure import correction_slots
    slots=sorted({s for item in payload['apertures'] for s in item['slots']} |
                 set(correction_slots(config,data)) | set(config.get('aperture_review_slots',[])))
    if any(type(s) is not int or not 0<=s<len(data.frames) for s in slots):
        raise ValueError('Aperture review slot outside native source cohort')
    out.mkdir(parents=True,exist_ok=True)
    (out/'xray').mkdir(exist_ok=True)
    atomic_record=dict(scene=dict(path=candidate['scene'],file=candidate['scene_file']))
    renders=atomic.render_views(config,data,atomic_record,slots,out/'render',style='clay',samples=8)
    xray=atomic.inspect_xray(config,data,atomic_record,dict(slots=slots,mode='object',
        object_ids=sorted({a['wall_id'] for a in payload['apertures']})),out/'xray')
    overlay_rows=read(Path(prepared['manifest']['path']).parent/'source_overlays.json')
    images=[dict(role='full_source',slot=s,**record(data.frames[s]['path'])) for s in slots]
    images += [dict(role='source_boundary_overlay',**row) for row in overlay_rows]
    images += [dict(role=role,slot=row['slot'],**record(row['path']))
               for role,rows in (('neutral',renders['images']),('wall_xray',xray['images'])) for row in rows]
    packet=dict(source=data.binding,candidate=prepared['candidate'],manifest=prepared['manifest'],
                slots=slots,images=images,prompt=REVIEW_PROMPT,schema=REVIEW_SCHEMA,
                apertures=payload['apertures'],surface_ownership=payload.get('surface_ownership',[]),
                limitations=payload['limitations'])
    write(out/'packet.json',packet)
    return record(out/'packet.json')


def accept_review(packet_record, decision, out):
    """Persist fresh structured verdict; blocked verdict cannot produce a record."""
    out=Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Aperture verdict needs a distinct output directory')
    packet=checked(packet_record);payload=checked(packet['manifest']);candidate=checked(packet['candidate'])
    if (set(decision['reviewed_slots'])!=set(packet['slots']) or
            set(decision['reviewed_aperture_ids'])!={a['id'] for a in payload['apertures']}):
        raise ValueError('Aperture review must acknowledge every exact source slot and aperture')
    for image in packet['images']:
        if file_record(image['path'])!=image['file']:
            raise ValueError('Aperture review image changed')
    if file_record(candidate['scene'])!=candidate['scene_file']:
        raise ValueError('Aperture reviewed scene changed')
    write(out/'decision.json',dict(decision=decision,packet=packet_record,
        candidate=packet['candidate'],apertures=payload['apertures'],
        surface_ownership=payload.get('surface_ownership',[])))
    if decision['decision']!='accepted':
        raise ValueError('Aperture source review blocked: '+'; '.join(decision['findings']))
    payload.update(status='source_reviewed',review=record(out/'decision.json'))
    write(out/'apertures.json',payload)
    return record(out/'apertures.json')


def worker(spec_path, out):
    """Blender-only migration: no arbitrary author script, assets or lighting pass."""
    import bpy
    from aha3d.video_input import shell_blender, shell_fit
    from aha3d.video_input.geometry_support.shell_runner import mesh_state, root_geometry
    spec=read(spec_path);parent=spec['parent'];layout=shell_fit.load(spec['shell'])
    checked(spec['manifest']);state=checked(parent['shell_state'])
    if state['shell_layout']!=spec['shell'] or parent['shell_layout']!=spec['shell']:
        raise ValueError('Parent shell state belongs to another fitted layout')
    if file_record(parent['scene'])!=parent['scene_file']:
        raise ValueError('Parent scene changed before aperture migration')
    bpy.ops.wm.open_mainfile(filepath=parent['scene'])
    shell=shell_blender.Shell.__new__(shell_blender.Shell)
    shell.scene=bpy.context.scene;shell.parts={p['id']:p for p in layout['parts']}
    shell.roots={};shell.meshes={}
    if set(state['objects'])!=set(shell.parts):
        raise ValueError('Saved structural IDs differ')
    for identity,expected in state['objects'].items():
        roots=[o for o in shell.scene.objects if o.get('instance_id')==identity]
        mesh=shell.scene.objects.get(expected['mesh_name'])
        if len(roots)!=1 or mesh is None or mesh.parent!=roots[0] or roots[0].name!=expected['root_name']:
            raise ValueError('Saved structural hierarchy changed: '+identity)
        shell.roots[identity]=roots[0];shell.meshes[identity]=mesh
    if mesh_state(shell)!=state['objects']:
        raise ValueError('Loaded shell differs from saved protected state')
    shell.states={i:(shell_blender._geometry(r),shell_blender._geometry(shell.meshes[i])) for i,r in shell.roots.items()}
    # Compare the final geometry AFTER finish. Only walls with changed opening
    # sets are allowed to differ; furniture and all other structural roots stay.
    before=root_geometry(shell.scene)
    roots_before={i:shell_blender._geometry(r) for i,r in shell.roots.items()}
    # Empty entries force old cut walls to be rebuilt closed when their old
    # rectangles are absent from the new common set; never silently union cuts.
    shell.openings=defaultdict(list,{wall:[] for wall in state['openings']})
    for wall,holes in spec['openings'].items():
        for hole in holes:
            shell.opening(wall,*hole)
    old=canonical(state['openings']);new=canonical(shell.openings)
    allowed={i for i in old.keys()|new.keys() if old.get(i)!=new.get(i)}
    desired=shell.openings
    try:
        shell.openings=defaultdict(list,{i:desired.get(i,[]) for i in allowed})
        shell.finish()
    finally:
        shell.openings=desired
    from aha3d.video_input.geometry_support.aperture_topology import apply as apply_topology
    topology=apply_topology(shell,spec.get('surface_ownership',[]))
    after=root_geometry(shell.scene)
    changed={i for i in before.keys()|after.keys() if before.get(i)!=after.get(i)}
    allowed.update(i for rule in spec.get('surface_ownership',[]) for i in (rule['container'],rule['inset']))
    if changed-allowed:
        raise ValueError('Aperture migration changed protected final geometry: '+str(sorted(changed-allowed)))
    if roots_before!={i:shell_blender._geometry(r) for i,r in shell.roots.items()}:
        raise ValueError('Aperture migration moved a structural root')
    if new!=canonical(spec['openings']):
        raise ValueError('Final openings differ from requested complete common set')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out/'room.blend'))
    write(out/'shell_state.json',dict(shell_layout=spec['shell'],objects=mesh_state(shell),openings=dict(shell.openings),
        surface_ownership=spec.get('surface_ownership',[]),
        policy='Complete source-reviewed aperture set; fitted planes and saved furniture protected'))
    write(out/'migration_guard.json',dict(changed_ids=sorted(changed),allowed_wall_ids=sorted(allowed),
        previous_openings=old,openings=new,final_geometry_checked=True,surface_ownership=topology,
        scope='Final evaluated per-root vertices, topology, world matrices and visibility; no hashes',
        planes='Exact unchanged accepted layout record; no plane refit or endpoint edits',
        furniture='All non-cut roots compared after Shell.finish; no author/asset/material/lighting operations'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else None)
    worker(args.worker,args.out)

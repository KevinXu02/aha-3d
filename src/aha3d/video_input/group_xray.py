"""Generic root/subobject X-ray evidence; RGB cameras only, no scene writes."""
from pathlib import Path
import os, sys, math, colorsys
from uuid import UUID
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from aha3d.io import read, write, file_record
from aha3d.core.image_grid import scaled_box
from aha3d.video_input.geometry_review import process

POLICY = 'object_gpu_depth_id_features_v5_gpu_strokes'
RANK_POLICY = 'selector_gpu_id_ranking_v2'
HERE = Path(__file__).resolve().parent
WHITE = (255, 255, 255, 245)
STYLE = 'object_colors_visibility_strokes_v3_bold_visible_contour'
PALETTE = ('#0072b2', '#d55e00', '#009e73', '#cc79a7', '#8870db', '#8a6500')
LEGEND = 'Color identifies target; solid: model-visible; dashed: model-hidden; bold: projected contour. Gray faint outlines: context only.'
AA = 3
LIMITS = 'Complete evaluated X-ray edges retained. GPU depth/ID lookup and raster silhouettes approximate model visibility; not source GT, contact or penetration proof. Relative optical-depth tolerance 0.002; nearest texels, no ID filtering or AA. Outside-crop samples do not create contours.'


def targets(record, object_ids, requested=None):
    available = {row['id'] for row in record.get('objects', record.get('roots', []))}
    if (not isinstance(object_ids, list) or not object_ids or len(set(object_ids)) != len(object_ids)
            or any(not isinstance(identity, str) or identity not in available for identity in object_ids)):
        raise ValueError('Provide existing distinct semantic object_ids')
    if requested is None:
        return [dict(id=identity, root_id=identity) for identity in object_ids]
    if not isinstance(requested, list) or not requested:
        raise ValueError('targets must be a nonempty list of {id,root_id,object_names?}')
    result = []
    for row in requested:
        if isinstance(row,dict) and 'root_ids' in row:
            ids=row['root_ids']
            if (set(row)-{'id','root_ids'} or not isinstance(row.get('id'),str) or not row['id'].strip()
                    or not isinstance(ids,list) or not ids or len(set(ids))!=len(ids) or set(ids)-set(object_ids)):
                raise ValueError('A diagnostic union needs id and distinct selected root_ids')
            result.append(dict(id=row['id'],root_ids=sorted(ids)))
            continue
        if (not isinstance(row, dict) or set(row) - {'id', 'root_id', 'object_names'}
                or not isinstance(row.get('id'), str) or not row['id'].strip()
                or row.get('root_id') not in object_ids):
            raise ValueError('Each target needs a local id and selected stable root_id')
        names = row.get('object_names')
        if 'object_names' in row and (not isinstance(names, list) or not names or len(set(names)) != len(names)
                or any(not isinstance(name, str) or not name for name in names)):
            raise ValueError('object_names must be distinct nonempty EXACT Blender names, not patterns')
        result.append(dict(id=row['id'], root_id=row['root_id'], **({'object_names': list(names)} if names is not None else {})))
    if len({row['id'] for row in result}) != len(result): raise ValueError('Distinct target IDs required')
    return result


def member_roots(target):
    return target.get('root_ids') or [target['root_id']]


def root_metadata_for_targets(chosen, metadata):
    result={}
    for target in chosen:
        value=metadata[target['id']]
        if 'root_ids' in target:
            result.update(value['root_metadata']['members'])
        else:
            result[target['root_id']]=value['root_metadata']
    return result


def _angle(config, request):
    angle = request.get('edge_angle_degrees', config.get('xray', {}).get('edge_angle_degrees', 25.))
    if type(angle) not in (int, float) or not math.isfinite(angle) or not 0 <= angle <= 180:
        raise ValueError('edge_angle_degrees must be finite numeric0..180')
    return float(angle)


def _raster_worker(config, record, out, spec):
    from aha3d import workbench_runtime
    from . import diagnostic_worker
    out=Path(out);out.mkdir(parents=True,exist_ok=False);write(out/'request.json',spec)
    runtime=config['runtime']
    # Explicit GPU initialization permits headless offscreen draws, no scene save.
    command=[str(runtime['blender']),'-b',record['scene']['path'],'-t',str(runtime.get('threads',4)),
        '--disable-autoexec','--python-exit-code','1','-P',str(HERE/'group_xray_blender.py'),
        '--',str(out/'request.json'),str(out)]
    config = dict(config, workbench_device='gpu')
    with diagnostic_worker.episode_worker(config) as session:
        if session is not None:
            result=session.request('group_xray',dict(scene=record['scene']['path'],spec=str(out/'request.json'),out=str(out)))
            binding=session.binding
            write(out/'gpu_execution.json',binding)
        else:
            binding=workbench_runtime.run(config,command,out/'blender.log',
                env=dict(os.environ,PYTHONPATH=str(HERE.parents[1])))
            result=read(out/'worker.json')
    workbench_runtime.verify(result,binding)
    if result.get('policy')!=spec['policy'] or not result.get('source_unchanged') or not result.get('GPU_used'):
        raise ValueError('GPU X-ray worker binding/source preservation differs')
    write(out/'worker.json',result)
    return result


def prepare_visibility(config,data,record,chosen,slots,out,*,per_target_slots=None,angle=25.):
    from . import adaptive_tools as atomic,gpu_visibility
    size, views = atomic.preview_views(data, slots, 100)
    spec=dict(operation='prepare',policy=gpu_visibility.POLICY,targets=chosen,size=list(size),
        views=views,edge_angle_degrees=angle,
        max_edges=config.get('xray',{}).get('max_edges',2_000_000),
        per_target_slots=per_target_slots or {t['id']:slots for t in chosen})
    result=_raster_worker(config,record,out,spec)
    result.update(manifest=str(Path(out)/'shared.json'),candidate_id=record['candidate_id'],
        source=data.binding,size=list(size),scene=record['scene'],scene_file=file_record(record['scene']['path']),views=spec['views'],
        targets=chosen,edge_angle_degrees=angle)
    # Bind only persistent producer outputs. Directory scans can capture NFS
    # tombstones or atomic-write temporaries that disappear before cache reuse.
    paths=[Path(out)/name for name in ('request.json','worker.json','gpu_execution.json')]
    for frame in result['frames']:
        paths.append(Path(frame['data']))
        paths.extend(Path(target['path']) for target in frame['targets'].values())
    result['files']={str(p):file_record(p) for p in dict.fromkeys(paths)}
    write(result['manifest'],result)
    return result


def _worker(config, record, out, spec):
    if spec['operation']=='rank':return _raster_worker(config,record,out,spec)
    from . import gpu_visibility
    shared=config.get('_gpu_visibility',{}).get(record['candidate_id'])
    needed={t['id']:t for t in spec['targets']}
    if shared is not None:
        if shared['scene']!=record['scene'] or shared['scene_file']!=file_record(record['scene']['path']) or shared['size']!=spec['size'] or shared['edge_angle_degrees']!=spec['edge_angle_degrees']:
            raise ValueError('Shared GPU visibility scene/raster/edges changed')
        available={t['id']:t for t in shared['targets']}
        if any(available.get(i)!=t for i,t in needed.items()):shared=None
    if shared is None:
        # Standalone inspect has the same bound view/scene inputs as the atlas path.
        shared=_raster_worker(config,record,Path(out).with_name(Path(out).name+'_raster'),dict(spec,operation='prepare'))
        shared['manifest']=str(Path(out).with_name(Path(out).name+'_raster')/'worker.json')
    else:
        for path,identity in shared['files'].items():
            if file_record(path)!=identity:raise ValueError('Shared GPU visibility artifact changed: '+path)
    result=gpu_visibility.inspect(shared,spec,out,config.get('_diagnostic_cache'),gpu_strokes=config.get('_diagnostic_worker') is not None)
    write(Path(out)/'request.json',spec)
    return result


def _base(config, data, record, request, out, policy, slots, options):
    from . import adaptive_tools as atomic
    options=dict(options,visibility_backend='gpu_depth_object_id_xray_v2_gpu_strokes',depth_relative_tolerance=.002)
    out, binding, cached = atomic._diagnostic_start(policy, data, record, slots, out, options)
    if cached is not None:
        from aha3d import workbench_runtime
        worker_path = out / 'visibility' / 'worker.json'
        shared_manifest = cached.get('shared_visibility')
        base_dir = Path(shared_manifest).parent if shared_manifest else worker_path.parent
        try:
            gpu_binding = read(base_dir / 'gpu_execution.json')
            nvml_uuid = gpu_binding.get('nvml_uuid') if isinstance(gpu_binding, dict) else None
            if (not isinstance(nvml_uuid, str) or not nvml_uuid.casefold().startswith('gpu-')
                    or type(gpu_binding.get('multi_gpu')) is not bool):
                raise ValueError('Invalid GPU execution binding')
            UUID(nvml_uuid[4:])
            worker = read(worker_path)
            for report in (worker, cached):
                if not isinstance(report, dict) or not isinstance(report.get('renderer'), dict):
                    raise ValueError('Missing GPU renderer evidence')
                workbench_runtime.verify(report, gpu_binding)
        except (OSError, ValueError) as error:
            raise ValueError(f'Cached X-ray GPU verification failed. Use a distinct output: {error}') from error
    return out, binding, cached


def rank(config, data, record, request, out):
    """Actual selected-part first-hit area; a bounded raster, all requested views."""
    from . import adaptive_tools as atomic
    from .view_quality import image_quality
    chosen = targets(record, request['object_ids'], request.get('targets'))
    slots = atomic.selected_slots(data, request.get('slots') or list(range(len(data.frames))))
    count = request.get('count', 2)
    if type(count) is not int or count < 1: raise ValueError('count must be a positive integer')
    longside = config.get('xray', {}).get('ranking_longside', 96)
    if type(longside) is not int or not 16 <= longside <= 256: raise ValueError('ranking_longside must be16..256')
    angle = _angle(config, request)
    from .depth_review import grid_size
    grid=list(grid_size(data.size)) if request.get('targets') is None else [max(1,round(v*longside/max(data.size))) for v in data.size]
    options = dict(targets=chosen, count=count, ranking_longside=longside, ranking_size=grid, edge_angle_degrees=angle)
    out, binding, cached = _base(config, data, record, request, out, RANK_POLICY, slots, options)
    if cached is not None: return cached
    worker = _worker(config, record, out / 'visibility', dict(operation='rank', policy=RANK_POLICY,
        targets=chosen, size=list(data.size), views=atomic.views(data, slots), edge_angle_degrees=angle,
        max_edges=config.get('xray', {}).get('max_edges', 2_000_000), ranking_size=grid))
    quality = {slot: image_quality(data.frames[slot]['path'])['quality_score'] for slot in slots}
    rows_by_target = {}
    for row in worker['rows']:
        rows_by_target.setdefault(row['id'], []).append(row)
    rankings, selections, unavailable = {}, {}, {}
    for target in chosen:
        identity = target['id']
        rows = []
        for row in rows_by_target.get(identity, ()):
            quality_score = quality[row['slot']]
            score = row['visible_samples'] * (.75 if row['clipped'] else 1.) * quality_score
            rows.append(dict(row, score=float(score), quality_score=quality_score))
        rows.sort(key=lambda row: (-row['score'], -row['visible_samples'], row['slot']))
        remaining = [row for row in rows if row['visible_samples'] > 0]; selected = []
        while remaining and len(selected) < count:
            def diverse(row):
                pose = data.pose(row['slot'])
                return all(np.linalg.norm(pose[:3, 3] - data.pose(slot)[:3, 3]) > .25 or pose[:3, 2] @ data.pose(slot)[:3, 2] < np.cos(np.deg2rad(12)) for slot in selected)
            row = next((row for row in remaining if diverse(row)), remaining[0])
            row['selection_reason'] = 'visible_area_quality_and_complementary_camera' if diverse(row) else 'next_visible_quality_fallback'
            selected.append(row['slot']); remaining.remove(row)
        for row in rows: row['selected'] = row['slot'] in selected
        rankings[identity], selections[identity] = rows, selected
        if not selected:
            kind=worker['target_metadata'][identity]['root_kind']
            unavailable[identity]=('Verified light-only assembly contains no geometric surface' if kind=='non_geometric' else
                'No geometric descendants; geometry evidence is missing' if kind=='missing_geometry' else
                'No sampled visible selected-part surface in requested cameras; coarse visibility may miss tiny parts. Select an explicit source view/ROI for diagnostic evidence.')
    metadata = worker['target_metadata']
    roots = root_metadata_for_targets(chosen,metadata)
    return atomic._diagnostic_finish(out, binding, dict(status='available', policy=RANK_POLICY,
        targets=chosen, target_metadata=metadata, selections=selections, rankings=rankings, unavailable=unavailable,
        root_kinds={identity: row['root_kind'] for identity, row in roots.items()}, root_metadata=roots,
        full_scene_sample_count=worker['full_scene_sample_count'], renderer=worker['renderer'], ranking_longside=longside, ranking_grid_wh=grid,
        selection_policy='Approximate actual selected-part first-hit area times source quality/boundary penalty; later views prefer>0.25 scene-unit translation or>12degree forward change. Tiny/subpixel parts may receive no hit; no visibility acceptance implied.'))


def shared_plan(data, plan, rankings):
    """Prefer two jointly visible useful views; retain per-target fallback honestly."""
    tables = {identity: {row['slot']: row for row in rankings.get(identity, []) if row.get('visible_samples', 0) > 0} for identity in plan}
    common = set.intersection(*(set(rows) for rows in tables.values())) if tables else set()
    if len(common) < 2:
        return plan, dict(mode='per_target_union', reason='Fewer than two views have sampled visible geometry for every selected target', common_visible_views=len(common))
    maxima = {identity: max(float(row.get('score', row['visible_samples'])) for row in table.values()) for identity, table in tables.items()}
    def score(slot):
        values = [float(table[slot].get('score', table[slot]['visible_samples'])) / max(maxima[identity], 1e-12) for identity, table in tables.items()]
        return min(values), sum(values), -slot
    remaining = sorted(common, key=score, reverse=True); chosen = [remaining.pop(0)]
    def diverse(slot):
        pose = data.pose(slot)
        return all(np.linalg.norm(pose[:3, 3] - data.pose(old)[:3, 3]) > .25 or pose[:3, 2] @ data.pose(old)[:3, 2] < np.cos(np.deg2rad(12)) for old in chosen)
    second = next((slot for slot in remaining if diverse(slot)), remaining[0]); complementary = diverse(second); chosen.append(second)
    return {identity: chosen for identity in plan}, dict(mode='two_shared_views', slots=chosen,
        reason='Maximize the weakest normalized selected-target visible-area/quality score, then prefer complementary camera',
        complementary_second=complementary, common_visible_views=len(common), approximate_sampling=True)

def contours(mask, visible):
    """Unit pixel-boundary segments (N,2,2): dashed hidden and solid front outlines."""
    mask = np.asarray(mask, bool); height, width = mask.shape
    # No outside-crop neighbor: clipping must not invent an outline.
    edge = np.zeros((height + 2, width + 2), bool); edge[1:-1, 1:-1] = ~mask
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = False
    sides = []  # (neighbor offset, start corner, end corner); rows/columns keep chains contiguous
    for (dy, dx), a, b, transpose in [((-1, 0), (0, 0), (1, 0), False), ((1, 0), (0, 1), (1, 1), False),
                                      ((0, -1), (0, 0), (0, 1), True), ((0, 1), (1, 0), (1, 1), True)]:
        found = mask & edge[1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
        if transpose: x, y = np.nonzero(found.T)
        else: y, x = np.nonzero(found)
        sides.append((y, x, a, b))
    hidden, front = [], []
    for y, x, a, b in sides:
        seen = np.asarray(visible, bool)[y, x]; dashed = ((x + y) // 6) % 2 == 0
        segment = np.stack([np.stack([x + a[0], y + a[1]], 1), np.stack([x + b[0], y + b[1]], 1)], 1)
        front.append(segment[seen]); hidden.append(segment[~seen & dashed])
    return np.concatenate(hidden).reshape(-1, 2, 2), np.concatenate(front).reshape(-1, 2, 2)


def polylines(segments, aa=AA):
    """Chain consecutive segments sharing an endpoint; PIL draws each pair separately."""
    segments = np.asarray(segments, np.float64).reshape(-1, 2, 2) * aa
    if not len(segments): return []
    ends = np.r_[np.nonzero(np.any(segments[1:, 0] != segments[:-1, 1], axis=1))[0] + 1, len(segments)]
    flat = np.insert(segments[:, 0], ends, segments[ends - 1, 1], axis=0).ravel().tolist()
    bounds = 2 * (np.r_[0, ends[:-1]] + np.arange(len(ends))); stops = 2 * (ends + np.arange(1, len(ends) + 1))
    return [flat[a:b] for a, b in zip(bounds.tolist(), stops.tolist())]

def target_colors(identities):
    """One mapping for the whole request, independent of view, focus or row order."""
    result = {}
    for i, identity in enumerate(sorted(set(identities))):
        color = PALETTE[i] if i < len(PALETTE) else '#%02x%02x%02x' % tuple(
            round(v * 255) for v in colorsys.hsv_to_rgb((i * .61803398875) % 1, .75, .7))
        result[identity] = color
    return result


def overlay(source, rows, full_targets, faint_targets, colors=None, *, stroke_scale=1.0):
    colors = target_colors(rows) if colors is None else colors
    aa = min(AA, max(1, 720 // min(source.size)))
    layer = Image.new('RGBA', (source.width * aa, source.height * aa))
    draw = ImageDraw.Draw(layer)
    full = []
    def lines(segments, color, width):
        stroke_width = max(1, round(width * aa * stroke_scale))
        for points in polylines(segments, aa):
            draw.line(points, fill=color, width=stroke_width)
    for name in faint_targets:
        with np.load(rows[name]['data']) as data:
            outline = np.concatenate(contours(data['silhouette'], data['visible_silhouette']))
        lines(outline, (245, 245, 245, 155), 3.)
        lines(outline, (95, 105, 115, 105), 1.5)
    for name in full_targets:
        with np.load(rows[name]['data']) as data:
            segments, classes, dash = data['segments'], data['classes'], data['dash']
            hidden_outline, visible_outline = contours(data['silhouette'], data['visible_silhouette'])
        full.append((colors[name], segments[(classes != 0) & dash], segments[classes == 0], hidden_outline, visible_outline))
    # Across the entire selected group, hidden strokes precede visible strokes.
    for hidden in (True, False):
        for color, hidden_edges, front_edges, hidden_outline, front_outline in full:
            edges = hidden_edges if hidden else front_edges
            outline = hidden_outline if hidden else front_outline
            lines(edges, WHITE, 3.2)
            lines(outline, WHITE, 5.2)
            lines(edges, color, 1.5)
            lines(outline, color, 3.2)
    return Image.alpha_composite(source.convert('RGBA'), layer.resize(source.size, Image.Resampling.LANCZOS)).convert('RGB')


def inspect(config, data, record, request, out):
    if config.get('_diagnostic_worker') is None and not (Path(out)/'binding.json').exists():
        from . import diagnostic_worker
        config=dict(config, workbench_device='gpu')
        with diagnostic_worker.start(config,Path(out).with_name(Path(out).name+'_gpu_worker')):
            return _inspect(config,data,record,request,out)
    return _inspect(config,data,record,request,out)


def _inspect(config, data, record, request, out):
    from . import adaptive_tools as atomic
    chosen = targets(record, request['object_ids'], request.get('targets'))
    colors = target_colors(target['id'] for target in chosen)
    display = request.get('display', 'joint'); focus = request.get('focus')
    if display not in ('joint', 'single', 'focus'): raise ValueError('display must be joint, single or focus')
    if display != 'joint':
        focus = focus or (chosen[0]['id'] if len(chosen) == 1 else None)
        if focus not in {row['id'] for row in chosen}: raise ValueError('single/focus requires a selected target focus')
    angle = _angle(config, request)
    selection = None
    if request.get('slots') is None:
        selection = rank(config, data, record, dict(object_ids=request['object_ids'], targets=chosen,
            count=2, edge_angle_degrees=angle), Path(out) / 'selection')
        plan = selection['selections']
        if display == 'joint': plan, selection['group_selection'] = shared_plan(data, plan, selection['rankings'])
        if display != 'joint': plan = {target['id']: plan[focus] for target in chosen}
        slots = sorted({slot for values in plan.values() for slot in values})
    else:
        slots = atomic.selected_slots(data, request['slots'])
        plan = request.get('per_target_slots') or {target['id']: slots for target in chosen}
    if set(plan) != {target['id'] for target in chosen}: raise ValueError('per_target_slots must bind every target')
    for values in plan.values():
        if values: atomic.selected_slots(data, values)
        if set(values) - set(slots): raise ValueError('Target slots must be contained in request slots')
    boxes = request.get('roi_boxes', [])
    if not isinstance(boxes, list): raise ValueError('roi_boxes must be a list of {slot,bbox_xyxy}')
    for row in boxes:
        if row.get('slot') not in slots: raise ValueError('ROI slot was not requested')
        atomic.validate_roi(row.get('bbox_xyxy'), data.size)
        if row.get('bbox_xyxy') is None: raise ValueError('Explicit ROI needs bbox_xyxy')
    if len({row['slot'] for row in boxes}) != len(boxes): raise ValueError('One shared ROI per slot')
    width = request.get('display_width', 576)
    maximum = config.get('xray', {}).get('max_edges', 2_000_000)
    if type(width) is not int or not 192 <= width <= 1536 or type(maximum) is not int or maximum < 1:
        raise ValueError('Invalid display_width or max_edges')
    options = dict(targets=chosen, per_target_slots=plan, display=display, focus=focus,
                   roi_boxes=boxes, display_width=width, edge_angle_degrees=angle, max_edges=maximum,
                   display_style=STYLE, target_colors=colors)
    out, binding, cached = _base(config, data, record, request, out, POLICY, slots, options)
    if cached is not None: return cached
    size, views = atomic.preview_views(data, slots, 100)
    preview_boxes = [dict(row, bbox_xyxy=list(scaled_box(row['bbox_xyxy'], data.size, size))) for row in boxes]
    worker = _worker(config, record, out / 'visibility', dict(operation='inspect', policy=POLICY,
        targets=chosen, size=list(size), views=views, per_target_slots=plan,
        edge_angle_degrees=angle, max_edges=maximum, roi_boxes=preview_boxes, display_width=width)) if slots else dict(
            rows=[], target_metadata=selection['target_metadata'], full_scene_sample_count=0)
    metadata = worker['target_metadata']; images, target_images = [], []
    visibility = {target['id']: {} for target in chosen}; roots = {}
    unavailable = {}
    roots.update(root_metadata_for_targets(chosen,metadata))
    for row in worker['rows']:
        identity = row['id']; kind = metadata[identity]['root_kind']
        visibility[identity][str(row['slot'])] = {key: row.get(key) for key in ('visible_samples', 'hidden_samples', 'sample_grid_wh', 'feature_edge_count', 'projected_edge_count', 'evidence_valid')}
        visibility[identity][str(row['slot'])].update(root_id=metadata[identity].get('root_id'),
            root_ids=metadata[identity].get('root_ids'),root_kind=kind, full_root=metadata[identity]['full_root'])
        if not row.get('evidence_valid'): unavailable[identity] = row.get('unavailable_reason') or 'Selected geometry unavailable'
    for slot in slots:
        rows = {row['id']: row for row in worker['rows'] if row['slot'] == slot and row.get('data')}
        if not rows: continue
        first = next(iter(rows.values())); box, shown = first['bbox_xyxy'], tuple(first['shown_size'])
        with Image.open(data.frames[slot]['path']) as picture:
            picture.draft('RGB', size)
            photo = picture.convert('RGB').resize(size, Image.Resampling.LANCZOS, reducing_gap=2)
        source = photo.crop(box).resize(shown, Image.Resampling.LANCZOS)
        session=config['_diagnostic_worker']
        import uuid
        scratch=session.scratch/uuid.uuid4().hex;scratch.mkdir()
        source_array=scratch/'source.npy';np.save(source_array,np.asarray(source))
        full = list(rows) if display == 'joint' else ([focus] if focus in rows else [])
        faint = [identity for identity in rows if identity not in full] if display == 'focus' else []
        panel_requests=[dict(full_targets=[identity],faint_targets=[],output=str(scratch/('target_%d.npy'%i)))
                        for i,identity in enumerate(rows)]
        reuse_group=len(full)==1 and not faint
        if full and not reuse_group:
            panel_requests.append(dict(full_targets=full,faint_targets=faint,output=str(scratch/'group.npy')))
        gpu_result=session.request('xray_overlay',dict(requests=[dict(frame=worker['gpu_frames'][str(slot)],
            source=str(source_array),box=box,shown=list(shown),target_ids=list(rows),panels=panel_requests,colors=colors)]))
        write(out/('gpu_strokes_%06d.json'%slot),dict(renderer=gpu_result['renderer'],
            stats=[v.get('stats') for v in gpu_result['outputs']]))
        worker['xray_renderer']=gpu_result['renderer']
        tiles = {}
        for (identity,row),panel_request in zip(rows.items(),panel_requests):
            tile=tiles[identity]=Image.fromarray(np.load(panel_request['output']))
            native = photo.copy(); native.paste(tile.resize((box[2] - box[0], box[3] - box[1]), Image.Resampling.LANCZOS), box[:2])
            path = out / ('slot_%06d_target_%02d.png' % (slot, next(i for i, target in enumerate(chosen) if target['id'] == identity)))
            native.save(path)
            target_images.append(dict(row, path=str(path), root_kind=metadata[identity]['root_kind'],
                full_root=metadata[identity]['full_root'], bbox_xyxy=list(scaled_box(row.get('projected_bbox_xyxy') or box, size, data.size)),
                source_size_wh=list(data.size), render_size_wh=list(size),
                native_camera_validated=True, edge_angle_degrees=angle,
                edge_mode='full_evaluated_wireframe' if angle == 0 else 'boundary_and_crease_edges',
                color=colors[identity], sample_path=row['data'], feature_edges_path=row['data']))
        full = list(rows) if display == 'joint' else ([focus] if focus in rows else [])
        faint = [identity for identity in rows if identity not in full] if display == 'focus' else []
        if not full or not any(rows[identity].get('evidence_valid') for identity in full): continue
        # One full target and no faint context is exactly the per-target tile drawn above.
        tile = tiles[full[0]] if reuse_group else Image.fromarray(np.load(scratch/'group.npy'))
        path = out / ('slot_%06d_group.png' % slot); tile.save(path)
        valid = [identity for identity in full if rows[identity].get('evidence_valid')]
        images.append(dict(slot=slot, source_frame=data.frames[slot]['source_frame'], path=str(path),
            id=full[0] if len(full) == 1 else None, target_ids=full, faint_outline_targets=faint,
            target_colors={identity: colors[identity] for identity in full}, display_style=STYLE,
            bbox_xyxy=list(scaled_box(box, size, data.size)), render_box_xyxy=box,
            source_size_wh=list(data.size), render_size_wh=list(size), shown_size=list(shown), raster='shared_roi_display', evidence_targets=valid))
    object_visibility = {root: {} for root in request['object_ids']}
    for target in chosen:
        if not metadata[target['id']]['full_root']: continue
        if display != 'joint' and target['id'] != focus: continue
        object_visibility[target['root_id']].update(visibility[target['id']])
    return atomic._diagnostic_finish(out, binding, dict(status='available' if images else 'metadata_only' if all(row['root_kind'] == 'non_geometric' for row in roots.values()) else 'unavailable', policy=POLICY,
        images=images, target_images=target_images, targets=chosen, target_metadata=metadata,
        target_visibility=visibility, object_visibility=object_visibility,
        object_ids=request['object_ids'], root_kinds={root: row['root_kind'] for root, row in roots.items()},
        root_metadata=roots, display=display, focus=focus, per_target_slots=plan,
        selections=plan, ranking_report=selection.get('report') if selection else None,
        group_selection=selection.get('group_selection') if selection else None,
        unavailable=unavailable, edge_angle_degrees=angle,
        edge_mode='full_evaluated_wireframe' if angle == 0 else 'boundary_and_crease_edges',
        full_scene_sample_count=worker['full_scene_sample_count'], renderer=worker.get('renderer'), xray_renderer=worker.get('xray_renderer'), shared_visibility=worker.get('shared_visibility'), legend=LEGEND,
        target_colors=colors, display_style=STYLE,
        source_preservation='Background saved input; no geometry/material/camera fitting or scene save', limits=LIMITS))


def card(source_path, model_path, evidence, out, title, before_path=None):
    """Readable source/base-color/Xray matched shared-ROI row, locator included."""
    box, shown = evidence['bbox_xyxy'], tuple(evidence['shown_size'])
    def tile(path):
        with Image.open(path) as image:
            region = evidence['render_box_xyxy'] if list(image.size) == evidence['render_size_wh'] else box
            return image.crop(region).convert('RGB').resize(shown, Image.Resampling.LANCZOS)
    panels = [('Source photo', tile(source_path))]
    if before_path: panels.append(('Before: base colors', tile(before_path)))
    panels.append(('Current: base colors', tile(model_path)))
    with Image.open(evidence['path']) as image: panels.append(('Model X-ray', image.convert('RGB')))
    if any(image.size != shown for _, image in panels): raise ValueError('Shared crop/display raster differs')
    width = max(576, shown[0]); gap = 12
    # Pillow's bundled font keeps this generic across configured installations.
    def font(size):
        try: return ImageFont.truetype('DejaVuSans.ttf', size)
        except OSError: return ImageFont.load_default(size=size)
    # Leave room for the source locator; wrap identity labels instead of shrinking them.
    colors = evidence.get('target_colors')
    if not colors: raise ValueError('X-ray card requires bound target colors; regenerate legacy evidence')
    page_width = width * len(panels) + gap * (len(panels) + 1)
    labels, x, y = [], 12, 78
    label_font = font(22)
    for identity in evidence['target_ids']:
        for part in [identity[i:i + 60] for i in range(0, len(identity), 60)]:
            length = int(label_font.getlength(part)) + 50
            if x > 12 and x + length > page_width - 112: x, y = 12, y + 32
            labels.append((x, y, part, colors[identity])); x += length
    panel_y = y + 38; header = panel_y + 32
    page = Image.new('RGB', (page_width, header + shown[1] + 12), '#edf1f5')
    draw = ImageDraw.Draw(page)
    draw.text((12, 8), title, font=font(26), fill='#182936')
    draw.text((12, 46), 'Object color | solid: model-visible | dashed: model-hidden | bold: contour | gray: context only', font=font(21), fill='#243541')
    for x, y, label, color in labels:
        draw.line([(x, y + 14), (x + 24, y + 14)], fill=color, width=5)
        draw.text((x + 32, y), label, font=label_font, fill=color)
    for i, (label, image) in enumerate(panels):
        x = gap + i * (width + gap); draw.text((x, panel_y), label, font=font(22), fill='#182936')
        page.paste(image, (x + (width - shown[0]) // 2, header))
    with Image.open(source_path) as picture:
        original_size = picture.size
        picture.thumbnail((84, 112), Image.Resampling.LANCZOS)
        locator = picture.convert('RGB')
    ratio = [locator.width / original_size[0], locator.height / original_size[1]] * 2
    ImageDraw.Draw(locator).rectangle([round(v * r) for v, r in zip(box, ratio)], outline='#ff583c', width=2)
    page.paste(locator, (page.width - 100, 8)); page.save(out, quality=94)
    return dict(path=str(out), title=title, panel_labels=[label for label, _ in panels],
                role='object_group_roi', bbox_xyxy=box, target_ids=evidence['target_ids'],
                target_colors=colors, display_style=evidence.get('display_style'), legend=LEGEND,
                faint_outline_targets=evidence.get('faint_outline_targets', []), native_pixels=False)

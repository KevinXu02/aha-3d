"""Structural visible-patch masks and numerical support, isolated from furniture.

A source box is an interior visible patch, not a complete wall instance box.
SAM3 text and box masks must agree INSIDE that patch. Nothing outside the patch
is lifted, and a bare rectangle is never an accepted fallback. Plane consistency
is predicted-reference evidence, not proof of wall identity or metric accuracy.
"""
from itertools import combinations
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src'))

from aha3d.io import file_record, read, write
from aha3d.video_input import object_context, shell_fit

CONTAINMENT = .90
MIN_PATCH_PIXELS = 32
TOLERANCE = .055  # Existing shell fitter tolerance, in the supplied scene units.


def patch_roi(size, box):
    w, h = size
    if not isinstance(box, (list, tuple)) or len(box) != 4 or any(type(v) is not int for v in box):
        raise ValueError('Structural bbox_xyxy requires four integer pixel coordinates')
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError(f'Structural patch requires ordered corners inside the {w}x{h} source raster')
    margin = max(1, min(8, int(.03 * min(x1-x0, y1-y0))))
    if x1-x0 <= 2*margin or y1-y0 <= 2*margin:
        raise ValueError('Structural patch is too small after its boundary margin')
    roi = np.zeros((h, w), bool)
    roi[y0+margin:y1-margin, x0+margin:x1-margin] = True
    return roi


def _patch_region(size, obj):
    box = obj.get('bbox_xyxy')
    try:
        return patch_roi(size, box), None
    except ValueError as error:
        return None, dict(id=obj['id'], kind=obj['kind'], declared_bbox_xyxy=box,
                          decision=f'rejected: {error}', raw_candidates=[],
                          text_candidates=0, box_candidates=0, best_text_coverage=0., best_box_coverage=0.)


def select_patch(text, boxed, roi):
    """Retain a supported subset; missing patch coverage is not contradiction.

    Input candidates have mask, score and optional phrase. Candidate differences
    outside the declared patch do not establish a different local surface.
    """
    count = np.count_nonzero(roi)
    if not count:
        raise ValueError('Empty structural patch')
    rows = np.flatnonzero(roi.any(axis=1))
    cols = np.flatnonzero(roi.any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    roi_crop = roi[y0:y1, x0:x1]
    best = None
    eligible = 0

    def coverage(item):
        mask = np.asarray(item['mask'], dtype=bool)
        if mask.shape != roi.shape:
            raise ValueError('SAM3 candidate raster differs from the native patch')
        cropped = mask[y0:y1, x0:x1] & roi_crop
        return cropped, np.count_nonzero(cropped)

    left = [(item, *coverage(item)) for item in text]
    right = [(item, *coverage(item)) for item in boxed]
    report = dict(text_candidates=len(left), box_candidates=len(right),
                  best_text_coverage=max((v[2] for v in left), default=0) / count,
                  best_box_coverage=max((v[2] for v in right), default=0) / count)
    for a, am, ac in left:
        for b, bm, bc in right:
            if min(ac, bc) < MIN_PATCH_PIXELS:
                continue
            pixels = np.count_nonzero(am & bm)
            containment = pixels / bc
            if pixels >= MIN_PATCH_PIXELS and containment >= CONTAINMENT:
                eligible += 1
                rank = (pixels/count, containment, float(a['score']) + float(b['score']))
                if best is None or rank > best[0]:  # Keep first text-major tie.
                    best = rank, a, b, am, bm, ac, bc, pixels
    if best is None:
        return None, dict(report, decision='rejected: no sufficient box-supported subset contained in semantic text mask'), None
    rank, a, b, am, bm, ac, bc, pixels = best
    full = np.zeros(roi.shape, dtype=bool)
    np.logical_and(am, bm, out=full[y0:y1, x0:x1])
    report.update(decision='accepted', patch_coverage=rank[0], box_in_text_fraction=rank[1],
                  prompt_patch_iou=pixels/(ac + bc - pixels), selected_text_coverage=ac/count,
                  selected_box_coverage=bc/count, partial_evidence=rank[0] < .95,
                  eligible_subsets=eligible, score=float(a['score']), box_score=float(b['score']),
                  phrase=a.get('phrase'))
    return full, report, (a, b)


def _savez_fast(path, arrays):
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for name, value in arrays.items():
                with archive.open(f'{name}.npy', 'w', force_zip64=True) as entry:
                    np.lib.format.write_array(entry, np.asanyarray(value), allow_pickle=False)
        temporary.replace(path)


def sam_batch(jobs_path):
    """GPU worker; root orchestration owns launch/admission, not the design agent."""
    import torch
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    def instances(result):
        masks = (result['masks'].detach() > .5).cpu().numpy()
        scores = result['scores'].detach().float().cpu().numpy().reshape(-1)
        for mask, score in zip(masks, scores):
            if mask.any():
                yield np.squeeze(mask), float(score)

    jobs = read(jobs_path)
    checkpoints = {j['checkpoint'] for j in jobs}
    if len(checkpoints) != 1:
        raise ValueError('One checkpoint is required for a structural batch')
    model = build_sam3_image_model(checkpoint_path=checkpoints.pop(), load_from_HF=False, device='cuda', compile=False)
    for job in jobs:
        image = Image.open(job['photo']).convert('RGB')
        w, h = image.size
        processor = Sam3Processor(model, confidence_threshold=.3)
        masks, raw, rows = {}, {}, []
        text_by_kind = {}
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            state = processor.set_image(image)
            for obj in read(job['objects']):
                roi, rejection = _patch_region(image.size, obj)
                if rejection:
                    rows.append(rejection)
                    print(json.dumps(rejection), flush=True)
                    continue
                text = text_by_kind.get(obj['kind'])
                if text is None:
                    text = []
                    # Canonical surface class avoids prompting for a named foreground
                    # whiteboard/cabinet embedded in a long wall description.
                    for phrase in (obj['kind'], obj['kind'] + ' surface'):
                        processor.reset_all_prompts(state)
                        for mask, score in instances(processor.set_text_prompt(prompt=phrase, state=state)):
                            text.append(dict(mask=mask, score=score, phrase=phrase))
                    text_by_kind[obj['kind']] = text
                processor.reset_all_prompts(state)
                x0, y0, x1, y1 = obj['bbox_xyxy']
                prompt = [(x0+x1)/2/w, (y0+y1)/2/h, (x1-x0)/w, (y1-y0)/h]
                boxed = [dict(mask=m, score=s) for m, s in instances(processor.add_geometric_prompt(prompt, True, state))]
                mask, row, _ = select_patch(text, boxed, roi)
                if job['save_raw_candidates']:
                    for mode, candidates in (('text', text), ('box', boxed)):
                        for i, candidate in enumerate(candidates):
                            raw[f"{obj['id']}__{mode}_{i:03d}"] = candidate['mask']
                row.update(id=obj['id'], declared_bbox_xyxy=obj['bbox_xyxy'], kind=obj['kind'],
                           raw_candidates=[dict(mode=mode, index=i, score=float(c['score']), phrase=c.get('phrase'))
                                           for mode, cs in (('text',text),('box',boxed)) for i,c in enumerate(cs)])
                if mask is not None:
                    masks[obj['id']] = mask
                    ys, xs = np.nonzero(mask)
                    row.update(box=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)], pixels=int(mask.sum()))
                rows.append(row)
                print(json.dumps({k:v for k,v in row.items() if k!='raw_candidates'}), flush=True)
        output = Path(job['out'])
        _savez_fast(output, masks)
        if job['save_raw_candidates']:
            _savez_fast(output.with_name('raw_candidates.npz'), raw)
        write(output.with_suffix('.json'), dict(photo=job['photo'], size=[w,h],
              method='structural_visible_patch_text_box_intersection',
              rule=dict(min_box_in_text_fraction=CONTAINMENT,min_intersection_pixels=MIN_PATCH_PIXELS,
                        missing_patch_pixels='unknown, never filled',outside_patch='excluded'), objects=rows))


def reselect_masks(config,data,objects,out):
    """CPU-only selection from immutable saved raw candidates; never invoke SAM3."""
    source=Path(config['structure_mask_seed']).resolve()
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    old=read(source/'binding.json')
    if old['source']!=data.binding or old['objects']!=objects:
        raise ValueError('Raw structural mask seed source or exact inventory differs')
    checkpoint=config['runtime']['sam3']['checkpoint']
    expected=dict(path=checkpoint,file=file_record(checkpoint))
    if old['checkpoint']!=expected:
        raise ValueError('Raw structural mask seed checkpoint metadata differs')
    grouped={}
    for obj in objects:
        surface=shell_fit.kind(obj['semantic_class'])
        if not surface or obj.get('furniture'): raise ValueError('Raw mask reselection requires structure only')
        for view in obj['photo_boxes']:
            grouped.setdefault(view['slot'],[]).append(dict(id=obj['id'],kind=surface,bbox_xyxy=view['bbox_xyxy']))
    sources={};records={str(source/'binding.json'):file_record(source/'binding.json')}
    for slot,wanted in sorted(grouped.items()):
        folder=source/f'slot_{slot:06d}';report_path=folder/'masks.json';objects_path=folder/'objects.json'
        report=read(report_path)
        if (Path(report['photo']).resolve()!=Path(data.frames[slot]['path']).resolve() or
                report['size']!=list(data.size) or read(objects_path)!=wanted):
            raise ValueError('Raw structural mask seed native photo, raster or patch declarations differ')
        raw=folder/'raw_candidates.npz'
        if not raw.is_file():
            record = report.get('raw_candidate_source') or {}
            raw = Path(record.get('path', ''))
            if not raw.is_file() or file_record(raw) != record.get('file'):
                raise ValueError('Raw structural candidates are missing or changed. Choose a valid raw seed '
                                 'or rerun SAM3 with shell_stage.save_raw_candidates=true.')
        for path in (report_path,objects_path,raw):records[str(path)]=file_record(path)
        sources[slot]=(wanted,report,raw)
    binding=dict(source=data.binding,objects=objects,checkpoint=expected,producer=file_record(__file__),
                 save_raw_candidates=False, raw_seed=dict(path=str(source),files=records),
                 method='cpu_partial_patch_reselection')
    bound=out/'binding.json'
    if bound.exists() and read(bound)!=binding:
        raise ValueError('Raw patch reselection binding changed; use a new output')
    write(bound,binding);result={}
    for slot,(wanted,report,raw_path) in sources.items():
        folder=out/f'slot_{slot:06d}';folder.mkdir(exist_ok=True)
        output=folder/'masks.npz';report_path=folder/'masks.json'
        complete=[output.exists(),report_path.exists()]
        if any(complete) and not all(complete):raise ValueError('Incomplete CPU patch reselection output: '+str(folder))
        if not all(complete):
            rows={r['id']:r for r in report['objects']};masks={};new_rows=[]
            if set(rows)!={r['id'] for r in wanted}:raise ValueError('Raw mask report has different structural IDs')
            with np.load(raw_path,allow_pickle=False) as archive:
                for obj in wanted:
                    row=rows[obj['id']]
                    if row['kind']!=obj['kind'] or row['declared_bbox_xyxy']!=obj['bbox_xyxy']:
                        raise ValueError('Raw mask object kind/patch changed')
                    candidates=dict(text=[],box=[])
                    expected_keys=set()
                    for item in row['raw_candidates']:
                        mode=item['mode'];key=f"{obj['id']}__{mode}_{item['index']:03d}"
                        if mode not in candidates or key in expected_keys or key not in archive.files:
                            raise ValueError('Invalid or missing raw structural candidate key: '+key)
                        expected_keys.add(key);mask=archive[key]
                        if mask.shape!=(data.size[1],data.size[0]) or (mask.dtype!=bool and not np.isin(mask,[0,1]).all()):
                            raise ValueError('Raw structural candidate raster/binary values differ')
                        candidates[mode].append(dict(mask=mask.astype(bool),score=item['score'],phrase=item.get('phrase')))
                    actual={k for k in archive.files if k.startswith(obj['id']+'__')}
                    if actual!=expected_keys:raise ValueError('Raw candidate arrays differ from saved candidate metadata')
                    roi, rejection = _patch_region(data.size, obj)
                    if rejection:
                        new_rows.append(dict(rejection, previous_decision=row['decision'], source_slot=slot))
                        continue
                    mask,selected,_=select_patch(candidates['text'],candidates['box'],roi)
                    selected.update(obj,declared_bbox_xyxy=obj['bbox_xyxy'],raw_candidates=row['raw_candidates'],
                                    previous_decision=row['decision'],source_slot=slot)
                    if mask is not None:
                        masks[obj['id']]=mask;ys,xs=np.nonzero(mask)
                        selected.update(box=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)],pixels=int(mask.sum()))
                    new_rows.append(selected)
            write(folder/'objects.json',wanted)
            _savez_fast(output, masks)
            write(report_path,dict(photo=report['photo'],size=report['size'],objects=new_rows,
                  method='cpu_partial_patch_reselection',raw_candidate_source=dict(path=str(raw_path),file=file_record(raw_path)),
                  source_report=dict(path=str(source/f'slot_{slot:06d}'/'masks.json'),file=records[str(source/f'slot_{slot:06d}'/'masks.json')]),
                  rule=dict(min_box_in_text_fraction=CONTAINMENT,min_intersection_pixels=MIN_PATCH_PIXELS,
                            missing_patch_pixels='unknown, never filled',outside_patch='excluded')))
        result[slot]=dict(npz=str(output),report=str(report_path))
    write(out/'reselection.json',dict(status='completed',source=str(source),source_files=records,
          slots=sorted(result),sam_calls=0,model_calls=0,policy='Raw RGB mask candidates reused; unsupported pixels remain unknown'))
    return result


def run_masks(config, data, objects, out):
    """Run the dedicated selector once; the ordinary object selector is unchanged."""
    if config.get('structure_mask_seed'):
        return reselect_masks(config,data,objects,out)
    from aha3d.runtime import cuda_job_slot, gpu_choices, gpu_env
    from aha3d.video_input.geometry_review import process
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
    sam = config['runtime']['sam3']
    save_raw = (config.get('shell_stage') or {}).get('save_raw_candidates', False)
    binding = dict(source=data.binding, objects=objects, save_raw_candidates=save_raw, checkpoint=dict(path=sam['checkpoint'],
                   file=file_record(sam['checkpoint'])), producer=file_record(__file__))
    bound = out / 'binding.json'
    if bound.exists() and read(bound) != binding:
        raise ValueError('Structural patch mask binding changed; use a new output')
    write(bound, binding)
    grouped = {}
    for obj in objects:
        surface = shell_fit.kind(obj['semantic_class'])
        if not surface or obj.get('furniture'):
            raise ValueError('Patch selection is restricted to architectural surfaces')
        for view in obj['photo_boxes']:
            grouped.setdefault(view['slot'], []).append(dict(id=obj['id'], kind=surface,
                                                           bbox_xyxy=view['bbox_xyxy']))
    jobs = []
    for slot, rows in sorted(grouped.items()):
        folder = out / ('slot_%06d' % slot); folder.mkdir(exist_ok=True)
        write(folder/'objects.json', rows)
        jobs.append(dict(slot=slot, photo=data.frames[slot]['path'], objects=str(folder/'objects.json'),
                         checkpoint=sam['checkpoint'], save_raw_candidates=save_raw, out=str(folder/'masks.npz')))
    pending = []
    for job in jobs:
        output = Path(job['out'])
        complete = [output.exists(), output.with_suffix('.json').exists()]
        if save_raw:
            complete.append(output.with_name('raw_candidates.npz').exists())
        if any(complete) and not all(complete):
            raise ValueError('Incomplete structural SAM3 output; preserve and inspect before retrying: '+str(output))
        if not all(complete):
            pending.append(job)
    if pending:
        jobfile = out/'sam3_jobs.json'; write(jobfile, pending)
        runtime = config['runtime']
        with cuda_job_slot(config.get('gpu_lock') or runtime.get('gpu_lock'), gpu_choices(runtime), places=1) as (gpu, _):
            process([sam['python'], '-I', Path(__file__), '--sam-batch', jobfile], out/'sam3.log',
                    timeout=config.get('object_context_sam_timeout', 1800), env=dict(os.environ, **gpu_env(gpu)))
        object_context.wait_for_masks(pending, timeout=config.get('output_visibility_timeout',45.))
    return {j['slot']: dict(npz=j['out'], report=str(Path(j['out']).with_suffix('.json'))) for j in jobs}


def filter_points(points, surface, camera, slot):
    """Prefer a local plane and test one continuous arc for nonplanar wall patches."""
    if len(points) < 32:
        return None, dict(status='insufficient_points', points=len(points))
    if surface == 'column':
        return np.ones(len(points),bool), dict(status='accepted_column_support_not_a_plane',points=len(points),
                                               retained_points=len(points),retained_fraction=1.)
    sample = points[np.random.default_rng(0).choice(len(points), min(768,len(points)), replace=False)]
    views = [(slot, np.asarray(camera), sample)]
    plane = shell_fit.fit_plane(views, surface, tolerance=TOLERANCE)
    if plane:
        residual = np.abs(points @ np.asarray(plane['normal']) - plane['offset'])
        keep = residual < TOLERANCE
        fraction = float(keep.mean())
    curve = None
    if surface == 'wall' and (not plane or fraction < .80):
        curve = shell_fit.fit_curve(views, TOLERANCE, local=True)
        if curve and not curve['sharp_fold_warning']:
            error = np.abs(np.linalg.norm(points[:, :2] - curve['center'], axis=1) - curve['radius'])
            arc = error < TOLERANCE
            if arc.mean() >= .80:
                return arc, dict(status='accepted_curved_wall', curve=curve, points=len(points),
                    retained_points=int(arc.sum()), retained_fraction=float(arc.mean()),
                    median_residual_scene_units=float(np.median(error)), tolerance_scene_units=TOLERANCE)
    if not plane:
        return None, dict(status='insufficient_local_plane_extent', points=len(points), curve=curve)
    report = dict(status='accepted' if fraction >= .80 else 'rejected_nonplanar_or_contaminated',
                  points=len(points), retained_points=int(keep.sum()), retained_fraction=fraction,
                  median_residual_scene_units=float(np.median(residual)), plane=plane,
                  tolerance_scene_units=TOLERANCE)
    if curve:
        report['curve'] = curve
    return (keep if fraction >= .80 else None), report


def point_card(photo, view, retained_yx, rejected_yx, proc_size, out):
    """Source crop beside exact accepted/rejected projected prediction samples."""
    from PIL import Image, ImageDraw
    w,h = photo.size; pw,ph = proc_size
    x0,y0,x1,y1 = view['declared_bbox_xyxy']
    margin = max(12, int(.12*max(x1-x0,y1-y0)))
    crop = [max(0,x0-margin),max(0,y0-margin),min(w,x1+margin),min(h,y1+margin)]
    base = photo.crop(crop)
    rgb = np.array(base)
    for points, color in ((rejected_yx, (235,75,45)), (retained_yx, (20,205,120))):
        y, x = np.floor((points.astype(float) + .5) * [h,w] / [ph,pw]).astype(int).T
        x -= crop[0]
        y -= crop[1]
        inside = (x >= 0) & (x < base.width) & (y >= 0) & (y < base.height)
        rgb[y[inside], x[inside]] = color
    marked = Image.fromarray(rgb)
    draw = ImageDraw.Draw(marked)
    draw.rectangle((x0-crop[0],y0-crop[1],x1-crop[0],y1-crop[1]),outline=(255,220,30),width=2)
    target_w=min(base.width,700); scale=target_w/base.width
    size=(target_w,max(1,round(base.height*scale)))
    sheet=Image.new('RGB',(2*size[0],size[1]+46),'#20262e')
    sheet.paste(base.resize(size),(0,46)); sheet.paste(marked.resize(size),(size[0],46))
    label=f"{view['patch_id']} | slot {view['slot']} | {view['patch_filter']['status']}"
    ImageDraw.Draw(sheet).text((5,4),label,fill='white')
    ImageDraw.Draw(sheet).text((5,24),'Source | green: retained prediction; orange: rejected; yellow: declared patch',fill='white')
    sheet.save(out)
    return str(out)


def _reference_samples(reference, data):
    with np.load(reference, allow_pickle=False) as z:
        xyz, pixels, frames = z['vertices'], z['pixel_yx'], z['frame_slot']
        extra = {k: z[k] for k in ('confidence', 'colors', 'non_edge') if k in z.files}
        valid = np.isfinite(xyz).all(axis=1)
        if 'measurement_valid' in z.files:
            valid &= z['measurement_valid'].astype(bool)
        if 'layer' in z.files:
            valid &= z['layer'] == 0
    if xyz.shape != (len(xyz), 3) or pixels.shape != (len(xyz), 2) or frames.shape != (len(xyz),):
        raise ValueError('Malformed reference point provenance')
    if np.any(frames < 0) or np.any(frames >= len(data.frames)):
        raise ValueError('Reference frame slots are outside the source frame list')
    return xyz, pixels, frames, valid, extra


def patch_coverage(reference, data):
    """Pre-mask upper bounds in a 6 by 4 grid on each calibrated source image."""
    xyz, pixels, frames, valid, extra = _reference_samples(reference, data)
    if 'non_edge' in extra:
        valid &= extra['non_edge'].astype(bool)
    size = np.asarray(data.cameras['processed_size_wh'][::-1])
    valid &= ((pixels >= 0) & (pixels < size)).all(1)
    y, x = ((pixels[valid] + .5) * [4, 6] / size).astype(int).T
    cells = frames[valid].astype(int) * 24 + y * 6 + x
    counts = np.bincount(cells, minlength=len(data.frames) * 24)
    xy = xyz[valid, :2]
    lo = np.full((len(counts), 2), np.inf)
    hi = np.full((len(counts), 2), -np.inf)
    np.minimum.at(lo, cells, xy)
    np.maximum.at(hi, cells, xy)
    span = np.linalg.norm(np.maximum(hi - lo, 0), axis=1)
    return [dict(slot=i, eligible_points=c.tolist(), xy_span_m=d.round(2).tolist())
            for i, (c, d) in enumerate(zip(counts.reshape(-1, 4, 6), span.reshape(-1, 4, 6)))]


def build_context(config, data, objects, mask_sources, out):
    """Lift structural masks one source raster at a time, in inventory order."""
    from PIL import Image

    objects = object_context.validate_objects(objects, data)
    reference = Path(config['reference']).resolve()
    validation = object_context.validate_reference(data, reference)
    out = Path(out).resolve()
    method = 'Structural mask lift with non-edge local plane or arc support'
    sources = {}
    mask_sources = {int(k): v for k, v in mask_sources.items()}
    entries, slots = [], {}
    for obj in objects:
        entry = dict(id=obj['id'], name=obj['name'], semantic_class=obj['semantic_class'],
                     observation=obj.get('observation', ''), furniture=False, views=[])
        entries.append(entry)
        for box in obj['photo_boxes']:
            slot = box['slot']
            frame = data.frames[slot]
            view = dict(patch_id=obj['id'], slot=slot, source_frame=frame['source_frame'],
                        photo=frame['path'], photo_file=frame['file'], declared_bbox_xyxy=box['bbox_xyxy'],
                        K=data.K(slot).tolist(), c2w=data.pose(slot).tolist(), mask_status='unavailable')
            entry['views'].append(view)
            slots.setdefault(slot, []).append((view, shell_fit.kind(obj['semantic_class'])))

    xyz, pixels, frames, valid, extra = _reference_samples(reference, data)
    proc_size = data.cameras['processed_size_wh']
    out.mkdir(parents=True, exist_ok=True)
    for slot, views in slots.items():
        source = object_context._load_masks(data, objects, {slot: mask_sources[slot]})[slot]
        sources[str(slot)] = dict(npz=source['npz'], report=source['report'],
                                  npz_file=file_record(source['npz']), report_file=file_record(source['report']))
        with Image.open(data.frames[slot]['path']) as image:
            photo = image.convert('RGB')
        indices = np.flatnonzero(valid & (frames == slot))
        yx = pixels[indices].astype(np.int64)
        inside = ((yx >= 0) & (yx < proc_size[::-1])).all(axis=1)
        indices = indices[inside]
        y, x = np.floor((yx[inside] + .5) * data.size[::-1] / proc_size[::-1]).astype(int).T
        for view, surface in views:
            identity = view['patch_id']
            row = source['rows'].get(identity, {})
            view.update(mask_status=row.get('decision', 'unavailable'),
                        mask_evidence={k:row[k] for k in ('score','box','pixels') if k in row})
            selected = retained = np.empty(0, dtype=int)
            if identity in source['masks']:
                view.update(mask_npz=source['npz'], mask_key=identity)
                selected = indices[source['masks'][identity][y, x]]
                eligible = selected[extra['non_edge'][selected].astype(bool)] if 'non_edge' in extra else selected
                keep, report = filter_points(xyz[eligible], surface, np.asarray(view['c2w'])[:3,3], slot)
                view['patch_filter'] = report
                if keep is None:
                    view['mask_status'] = 'rejected: ' + report['status']
                else:
                    retained = eligible[keep]
                    path = out / f'{identity}_{slot:06d}_points.npz'
                    _savez_fast(path, dict(reference_indices=retained, xyz=xyz[retained], pixel_yx=pixels[retained],
                                           **{k:v[retained] for k,v in extra.items()}))
                    view['points'] = str(path)
            else:
                view['patch_filter'] = dict(status='no_accepted_semantic_patch', mask_status=view['mask_status'])
            rejected = np.setdiff1d(selected, retained, assume_unique=True)
            view['patch_card'] = point_card(photo, view, pixels[retained], pixels[rejected], proc_size,
                                            out / f'{identity}_{slot:06d}_patch.jpg')
        del source
    write(out/'binding.json', dict(input_binding=data.binding, reference=str(reference),
          reference_file=file_record(reference), inventory=objects, mask_sources=sources,
          method=method, producer_file=file_record(__file__)))
    index = dict(schema_version=2, method=method, reference=str(reference), cameras=str(data.cameras_path),
                 units=data.cameras.get('units', 'unknown'), reference_validation=validation,
                 source_frame_count=len(data.frames), object_count=len(entries), objects=entries,
                 patch_cards=[v['patch_card'] for o in entries for v in o['views']])
    publish_context(index, out)
    return index


def publish_context(index, out):
    """Maintain the source-context receipt for on-demand queries and repair."""
    out = Path(out)
    write(out/'index.json', index)
    paths = {v[key] for o in index['objects'] for v in o['views']
             for key in ('points', 'patch_card', 'mask_npz') if v.get(key)}
    write(out/'receipt.json', dict(index_file=file_record(out/'index.json'),
          outputs={p:file_record(p) for p in sorted(paths)}, policy='Reviewed structural patch evidence'))


def evidence_state(index):
    clouds = {o['id']: shell_fit.observations(o) for o in index['objects']}
    return clouds, shell_fit.source_evidence(index, clouds)


def support_report(index, clouds, evidence):
    floors=[e for e in evidence if e['kind']=='floor' and e['plane'] and e['plane']['confirmed']]
    ceilings=[e for e in evidence if e['kind']=='ceiling' and e['plane'] and e['plane']['confirmed']]
    # A tilted plane's offset is not an elevation. Use the low end of its observed span.
    levels = [c['plane']['observed_xyz'][0][2] if c['plane']['normal'][2] < 1 else c['plane']['offset']
              for c in ceilings]
    heights = [z - f['plane']['offset'] for z in levels for f in floors if z > f['plane']['offset']]
    height=min(heights) if heights else None
    walls=[]
    for item in evidence:
        if item['kind']!='wall': continue
        obj=next(o for o in index['objects'] if o['id']==item['id'])
        cloud = clouds[item['id']]
        plane, curve = item['plane'], item['curve']
        curved = bool(curve and curve['confirmed'])
        row=dict(id=item['id'],confirmed=curved or bool(plane and plane['confirmed']),plane=plane,curve=curve,
                 patches=[dict(slot=v['slot'],status=v['mask_status'],filter=v.get('patch_filter')) for v in obj['views']])
        if curved:
            row.update(observed_arc_span=float(curve['radius'] * np.deg2rad(curve['sweep_degrees'])),
                       main_plane=False)
        elif plane and cloud:
            tangent=np.array([-plane['normal'][1],plane['normal'][0],0.])
            agreeing={v['slot'] for v in plane['views'] if v['inlier_fraction']>=.55}
            spans=[]; area=0.; accepted=[]; excluded=[]
            for slot,_,pts in cloud:
                inliers=np.abs(pts@np.asarray(plane['normal'])-plane['offset'])<TOLERANCE
                if slot not in agreeing or inliers.sum()<32:
                    excluded.append(dict(slot=slot,points=len(pts),global_plane_inliers=int(inliers.sum())))
                    continue
                retained=pts[inliers];accepted.append(retained)
                along=np.diff(np.quantile(retained@tangent,[.02,.98]))[0]
                vertical=np.diff(np.quantile(retained[:,2],[.02,.98]))[0]
                spans.append(dict(slot=slot,tangent_span=float(along),vertical_span=float(vertical)))
                area+=float(along*vertical)
            points=np.concatenate(accepted) if accepted else np.empty((0,3))
            extent=np.quantile(points@tangent,[.02,.98]) if len(points) else np.zeros(2)
            row.update(observed_tangent_span=float(extent[1]-extent[0]),patch_spans=spans,
                       observed_patch_area_sum=area,excluded_from_extent=excluded,
                       main_plane=bool(height and row['confirmed'] and extent[1]-extent[0]>=.30*height
                                       and area>=.02*height*height))
        else: row['main_plane']=False
        walls.append(row)
    anchors=[]
    for a,b in combinations([w for w in walls if w['main_plane']],2):
        cosine=abs(float(np.dot(a['plane']['normal'],b['plane']['normal'])))
        if cosine<=np.cos(np.deg2rad(25)):
            anchors.append(dict(ids=[a['id'],b['id']],angle_degrees=float(np.rad2deg(np.arccos(cosine)))))
    failures=[]
    if not floors: failures.append('No floor plane supported by two separated cameras')
    if not ceilings: failures.append('No ceiling plane supported by two separated cameras')
    if not height: failures.append('No consistent positive fitted floor-to-ceiling clearance')
    if not anchors: failures.append('Fewer than two nonparallel substantive wall planes have multiview support')
    return dict(status='passed' if not failures else 'blocked',failures=failures,
                units=index.get('units','source scene units; metric accuracy unknown'),tolerance_scene_units=TOLERANCE,
                fitted_clearance=height,confirmed_floor_ids=[e['id'] for e in floors],
                confirmed_ceiling_ids=[e['id'] for e in ceilings],anchor_pairs=anchors,walls=walls,
                unsupported_ids=[e['id'] for e in evidence if not any((e[k] or {}).get('confirmed') for k in ('plane', 'curve'))],
                deficient_anchor_ids=[w['id'] for w in walls if not w['main_plane']],
                main_plane_rule=dict(min_observed_tangent_span_over_clearance=.30,
                                     min_observed_patch_area_over_clearance_squared=.02,
                                     min_anchor_direction_degrees=25),
                evidence=evidence,policy='Numerical predicted-reference consistency only; RGB patch identity requires review')


def record_support(index, out, clouds, evidence):
    """Save predicted-reference quality, including deficiencies, for agent review."""
    report = support_report(index, clouds, evidence)
    write(Path(out)/'numeric_support.json', report)
    return report


if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1]!='--sam-batch':
        raise SystemExit('Usage: structure_patches.py --sam-batch JOBS_JSON')
    sam_batch(sys.argv[2])

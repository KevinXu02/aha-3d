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
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError('Structural patch lies outside the native source raster')
    margin = max(1, min(8, int(.03 * min(x1-x0, y1-y0))))
    if x1-x0 <= 2*margin or y1-y0 <= 2*margin:
        raise ValueError('Structural patch is too small after its boundary margin')
    roi = np.zeros((h, w), bool)
    roi[y0+margin:y1-margin, x0+margin:x1-margin] = True
    return roi


def select_patch(text, boxed, roi):
    """Retain a supported subset; missing patch coverage is not contradiction.

    Input candidates have mask, score and optional phrase. Candidate differences
    outside the declared patch do not establish a different local surface.
    """
    count = int(roi.sum())
    if not count:
        raise ValueError('Empty structural patch')
    pairs = []
    def coverage(item):
        mask = np.asarray(item['mask'], dtype=bool)
        if mask.shape != roi.shape:
            raise ValueError('SAM3 candidate raster differs from the native patch')
        return mask & roi, float((mask & roi).sum() / count)
    left = [(item, *coverage(item)) for item in text]
    right = [(item, *coverage(item)) for item in boxed]
    report = dict(text_candidates=len(left), box_candidates=len(right),
                  best_text_coverage=max([v[2] for v in left], default=0.),
                  best_box_coverage=max([v[2] for v in right], default=0.))
    for a, am, ac in left:
        for b, bm, bc in right:
            union = int((am | bm).sum())
            agree = float((am & bm).sum()/max(1, union))
            intersection = am & bm
            retained = float(intersection.sum()/count)
            containment=float(intersection.sum()/max(1,bm.sum()))
            if intersection.sum() >= MIN_PATCH_PIXELS and containment >= CONTAINMENT:
                pairs.append((retained,containment,float(a['score'])+float(b['score']),a,b,intersection,agree,ac,bc))
    if not pairs:
        return None, dict(report, decision='rejected: no sufficient box-supported subset contained in semantic text mask'), None
    pairs.sort(key=lambda row: row[:3], reverse=True)
    best = pairs[0]
    # Different ceiling tiles or floor pieces may be equally valid subsets of
    # one physical plane. Choose one; do not union, fill or reject them merely
    # because their extent differs. Geometry and source review remain required.
    return (best[5], dict(report, decision='accepted', patch_coverage=best[0],
                        box_in_text_fraction=best[1],prompt_patch_iou=best[6],
                        selected_text_coverage=best[7],selected_box_coverage=best[8],
                        partial_evidence=best[0]<.95,eligible_subsets=len(pairs),score=float(best[3]['score']),
                        box_score=float(best[4]['score']), phrase=best[3].get('phrase')),
                        (best[3], best[4]))


def sam_batch(jobs_path):
    """GPU worker; root orchestration owns launch/admission, not the design agent."""
    import torch
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model
    from aha3d.engine.object_masks import instances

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
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            state = processor.set_image(image)
            for obj in read(job['objects']):
                roi = patch_roi((w, h), obj['bbox_xyxy'])
                text = []
                # Canonical surface class avoids prompting for a named foreground
                # whiteboard/cabinet embedded in a long wall description.
                for phrase in (obj['kind'], obj['kind'] + ' surface'):
                    processor.reset_all_prompts(state)
                    for mask, score, _ in instances(processor.set_text_prompt(prompt=phrase, state=state)):
                        text.append(dict(mask=mask, score=score, phrase=phrase))
                processor.reset_all_prompts(state)
                x0, y0, x1, y1 = obj['bbox_xyxy']
                prompt = [(x0+x1)/2/w, (y0+y1)/2/h, (x1-x0)/w, (y1-y0)/h]
                boxed = [dict(mask=m, score=s) for m, s, _ in instances(processor.add_geometric_prompt(prompt, True, state))]
                mask, row, chosen = select_patch(text, boxed, roi)
                # Retain raw predicted masks even when rejected. No semantic claim
                # is inferred merely from their score, planarity or storage.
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
        np.savez_compressed(output, **masks)
        np.savez_compressed(output.with_name('raw_candidates.npz'), **raw)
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
        if not raw.exists():
            record=report.get('raw_candidate_source')
            if not record or file_record(record['path'])!=record['file']:
                raise ValueError('Raw structural candidates are missing or changed')
            raw=Path(record['path'])
        for path in (report_path,objects_path,raw):records[str(path)]=file_record(path)
        sources[slot]=(wanted,report,raw)
    binding=dict(source=data.binding,objects=objects,checkpoint=expected,producer=file_record(__file__),
                 raw_seed=dict(path=str(source),files=records),method='cpu_partial_patch_reselection')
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
                    mask,selected,_=select_patch(candidates['text'],candidates['box'],patch_roi(data.size,obj['bbox_xyxy']))
                    selected.update(obj,declared_bbox_xyxy=obj['bbox_xyxy'],raw_candidates=row['raw_candidates'],
                                    previous_decision=row['decision'],source_slot=slot)
                    if mask is not None:
                        masks[obj['id']]=mask;ys,xs=np.nonzero(mask)
                        selected.update(box=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)],pixels=int(mask.sum()))
                    new_rows.append(selected)
            write(folder/'objects.json',wanted)
            np.savez_compressed(output,**masks)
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
    from aha3d.runtime import gpu_choices, gpu_env, gpu_slot
    from aha3d.video_input.geometry_review import process
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
    sam = config['runtime']['sam3']
    binding = dict(source=data.binding, objects=objects, checkpoint=dict(path=sam['checkpoint'],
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
                         checkpoint=sam['checkpoint'], out=str(folder/'masks.npz')))
    pending = []
    for job in jobs:
        output = Path(job['out'])
        complete = [p.exists() for p in (output, output.with_suffix('.json'), output.with_name('raw_candidates.npz'))]
        if any(complete) and not all(complete):
            raise ValueError('Incomplete structural SAM3 output; preserve and inspect before retrying: '+str(output))
        if not all(complete):
            pending.append(job)
    if pending:
        jobfile = out/'sam3_jobs.json'; write(jobfile, pending)
        runtime = config['runtime']
        with gpu_slot(config.get('gpu_lock') or runtime.get('gpu_lock'), gpu_choices(runtime)) as gpu:
            process([sam['python'], '-I', Path(__file__), '--sam-batch', jobfile], out/'sam3.log',
                    timeout=config.get('object_context_sam_timeout', 1800), env=dict(os.environ, **gpu_env(gpu)))
        object_context.wait_for_masks(pending, timeout=config.get('output_visibility_timeout',45.))
    return {j['slot']: dict(npz=j['out'], report=str(Path(j['out']).with_suffix('.json'))) for j in jobs}


def filter_points(points, surface, camera, slot):
    """Reject contaminated patches using the unchanged existing plane fitter."""
    if len(points) < 32:
        return None, dict(status='insufficient_points', points=len(points))
    if surface == 'column':
        return np.ones(len(points),bool), dict(status='accepted_column_support_not_a_plane',points=len(points),
                                               retained_points=len(points),retained_fraction=1.)
    sample = points[np.random.default_rng(0).choice(len(points), min(768,len(points)), replace=False)]
    plane = shell_fit.fit_plane([(slot,np.asarray(camera),sample)], surface, tolerance=TOLERANCE)
    if plane is None:
        return None, dict(status='insufficient_local_plane_extent', points=len(points))
    residual = np.abs(points @ np.asarray(plane['normal']) - plane['offset'])
    keep = residual < TOLERANCE
    fraction = float(keep.mean())
    report = dict(status='accepted' if fraction >= .80 else 'rejected_nonplanar_or_contaminated',
                  points=len(points), retained_points=int(keep.sum()), retained_fraction=fraction,
                  median_residual_scene_units=float(np.median(residual)), plane=plane,
                  tolerance_scene_units=TOLERANCE)
    return (keep if fraction >= .80 else None), report


def point_card(view, retained_yx, rejected_yx, proc_size, out):
    """Source crop beside exact accepted/rejected projected prediction samples."""
    from PIL import Image, ImageDraw
    photo = Image.open(view['photo']).convert('RGB')
    w,h = photo.size; pw,ph = proc_size
    x0,y0,x1,y1 = view['declared_bbox_xyxy']
    margin = max(12, int(.12*max(x1-x0,y1-y0)))
    crop = [max(0,x0-margin),max(0,y0-margin),min(w,x1+margin),min(h,y1+margin)]
    base = photo.crop(crop); marked=base.copy(); draw=ImageDraw.Draw(marked)
    for points,color in ((rejected_yx,(235,75,45)),(retained_yx,(20,205,120))):
        for y,x in points:
            xx=(float(x)+.5)*w/pw-crop[0]; yy=(float(y)+.5)*h/ph-crop[1]
            if 0<=xx<base.width and 0<=yy<base.height:
                draw.point((xx,yy),fill=color)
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


def build_context(config, data, objects, mask_sources, out):
    """Keep original masks/lifts, publish a separate plane-filtered shell index."""
    out=Path(out).resolve(); out.mkdir(parents=True,exist_ok=True)
    raw = object_context.build(data,config['reference'],objects,mask_sources,out/'raw_context')
    index=json.loads(json.dumps(raw)); cards=[]
    for obj in index['objects']:
        for view in obj['views']:
            view['patch_id']=obj['id']; retained=np.empty((0,2)); rejected=np.empty((0,2))
            if view.get('points'):
                with np.load(view['points'],allow_pickle=False) as z:
                    fields={k:z[k] for k in z.files}
                points=fields['xyz']; eligible=np.isfinite(points).all(1)
                if 'non_edge' in fields: eligible &= fields['non_edge'].astype(bool)
                ids=np.flatnonzero(eligible)
                keep, report=filter_points(points[ids],shell_fit.kind(obj['semantic_class']),
                                          np.asarray(view['c2w'])[:3,3],view['slot'])
                accepted_ids=ids[keep] if keep is not None else np.array([],dtype=int)
                retained=fields['pixel_yx'][accepted_ids]
                rejected=fields['pixel_yx'][np.setdiff1d(np.arange(len(points)),accepted_ids)]
                view.update(unfiltered_points=view['points'],patch_filter=report)
                if keep is not None:
                    path=out/f"{obj['id']}_{view['slot']:06d}_points.npz"
                    np.savez_compressed(path,**{k:v[accepted_ids] for k,v in fields.items()})
                    view['points']=str(path)
                else:
                    view['mask_status']='rejected: '+report['status']
                    view.pop('points',None)
            else:
                view['patch_filter']=dict(status='no_accepted_semantic_patch', mask_status=view['mask_status'])
            view['patch_card']=point_card(view,retained,rejected,data.cameras['processed_size_wh'],
                                         out/f"{obj['id']}_{view['slot']:06d}_patch.jpg")
            cards.append(view['patch_card'])
        # Original furniture-oriented aggregate relations are not authoritative
        # after filtering individual structural observations.
        obj.update(aggregate_visible_geometry=None,aggregate_points_view=None,projected_candidates=[],spatial_relations=[],
                   aggregate_status='Use individual reviewed structural patches; no furniture aggregate is asserted')
    index.update(method='SAM3 patch-contained intersection, reference-valid non-edge points, local plane filtering',
                 patch_cards=cards, raw_context=str(out/'raw_context/index.json'))
    publish_context(index,out)
    return index


def publish_context(index,out):
    """Maintain the normal source-context receipt API for later on-demand queries."""
    out=Path(out)
    binding=read(out/'raw_context/binding.json')
    write(out/'binding.json',dict(binding,method=index['method']))
    write(out/'index.json',index)
    paths={v[key] for o in index['objects'] for v in o['views']
           for key in ('points','unfiltered_points','patch_card','crop','mask_crop','mask_npz') if v.get(key)}
    write(out/'receipt.json',dict(index_file=file_record(out/'index.json'),
          outputs={p:file_record(p) for p in sorted(paths)},policy='Reviewed structure patch points, not complete object shapes'))


def support_report(index):
    evidence=shell_fit.source_evidence(index)
    floors=[e for e in evidence if e['kind']=='floor' and e['plane'] and e['plane']['confirmed']]
    ceilings=[e for e in evidence if e['kind']=='ceiling' and e['plane'] and e['plane']['confirmed']]
    heights=[c['plane']['offset']-f['plane']['offset'] for c in ceilings for f in floors
             if c['plane']['offset']>f['plane']['offset']]
    height=min(heights) if heights else None
    walls=[]
    for item in evidence:
        if item['kind']!='wall': continue
        obj=next(o for o in index['objects'] if o['id']==item['id'])
        cloud=shell_fit.observations(obj); plane=item['plane']
        row=dict(id=item['id'],confirmed=bool(plane and plane['confirmed']),plane=plane,
                 patches=[dict(slot=v['slot'],status=v['mask_status'],filter=v.get('patch_filter')) for v in obj['views']])
        if plane and cloud:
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
                unsupported_ids=[e['id'] for e in evidence if not e['plane'] or not e['plane']['confirmed']],
                deficient_anchor_ids=[w['id'] for w in walls if not w['main_plane']],
                main_plane_rule=dict(min_observed_tangent_span_over_clearance=.30,
                                     min_observed_patch_area_over_clearance_squared=.02,
                                     min_anchor_direction_degrees=25),
                evidence=evidence,policy='Numerical predicted-reference consistency only; RGB patch identity requires review')


def record_support(index,out):
    """Save predicted-reference quality, including deficiencies, for agent review."""
    report=support_report(index); path=Path(out)/'numeric_support.json'; write(path,report)
    return report


if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[1]!='--sam-batch':
        raise SystemExit('Usage: structure_patches.py --sam-batch JOBS_JSON')
    sam_batch(sys.argv[2])

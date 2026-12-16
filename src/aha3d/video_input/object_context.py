"""Source-only per-instance evidence for fixed-video geometry.

The index keeps declared associations, accepted photo masks and source-indexed
Pi3X/RGB-D points separate. It never turns a partial visible surface into a
complete object or silently treats a proposed instance association as verified.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import time
from zipfile import BadZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from aha3d.preview_size import preview_size
from aha3d.io import file_record, file_matches, read, signature, write
from aha3d.video_input.frames import source_intrinsics

HERE = Path(__file__).resolve().parent


def wait_for_masks(jobs, *, timeout=45., poll=1.):
    """Wait for completed SAM3 output pairs to be readable on shared storage.

    Only call after a successful producer exit. Never restart a producer or
    silently accept missing/partially visible outputs.
    """
    if timeout < 0 or poll <= 0:
        raise ValueError('Invalid SAM3 output visibility timeout or poll interval')
    pending = {str(Path(job['out'])) for job in jobs}
    deadline = time.monotonic() + timeout
    while pending:
        for name in list(pending):
            path = Path(name); report = path.with_suffix('.json')
            try:
                if not path.is_file() or not report.is_file():
                    continue
                read(report)
                with np.load(path, allow_pickle=False) as masks:
                    masks.files
            except (OSError, ValueError, EOFError, BadZipFile):
                continue
            pending.remove(name)
        if not pending:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError('SAM3 producer succeeded but output pairs are not visible/readable: ' + ', '.join(sorted(pending)))
        time.sleep(min(poll, remaining))


def validate_objects(objects, data):
    if not isinstance(objects, list) or not objects:
        raise ValueError('Object inventory must be a nonempty list')
    ids = set()
    for obj in objects:
        if not isinstance(obj, dict):
            raise ValueError('Each object must be a dictionary with id, semantic_class, name and photo_boxes')
        identity = obj.get('id', '')
        if not isinstance(identity, str) or not re.fullmatch('[a-z][a-z0-9_]{0,63}', identity) or identity in ids:
            raise ValueError('Object IDs must be distinct stable lower_snake_case')
        ids.add(identity)
        if not isinstance(obj.get('semantic_class'), str) or not obj['semantic_class'].strip():
            raise ValueError('Each object needs a semantic class')
        if not isinstance(obj.get('name'), str) or not obj['name'].strip():
            raise ValueError('Each object needs a nonempty visual name')
        boxes = obj.get('photo_boxes')
        if not isinstance(boxes, list):
            raise ValueError('Object photo_boxes must be a list')
        seen = {}
        unique = []
        for record in boxes:
            if not isinstance(record, dict):
                raise ValueError('Each photo box must be a dictionary with slot and bbox_xyxy')
            slot = record.get('slot'); box = record.get('bbox_xyxy')
            if type(slot) is not int or not 0 <= slot < len(data.frames):
                raise ValueError('Object boxes require valid source slots')
            w, h = data.size
            if (not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box)
                    or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)):
                raise ValueError(f'{identity} slot {slot}: bbox_xyxy {box!r} needs four integer pixels '
                                 f'with 0 <= x0 < x1 <= {w} and 0 <= y0 < y1 <= {h}')
            if slot in seen:
                if box == seen[slot]:
                    continue
                raise ValueError('Multiple distinct patches in one slot need separate inventory IDs so SAM masks cannot overwrite each other')
            seen[slot] = box
            unique.append(record)
        obj['photo_boxes'] = unique
    return objects


def create_mask_jobs(data, objects, out, checkpoint):
    """Prepare one image-model batch for independently declared per-view boxes."""
    from aha3d.engine.improved import phrases
    out = Path(out); groups = {}
    for obj in objects:
        for view in obj['photo_boxes']:
            groups.setdefault(view['slot'], []).append(dict(id=obj['id'], phrases=phrases(obj),
                                                            bbox_xyxy=view['bbox_xyxy']))
    jobs = []
    for slot, rows in sorted(groups.items()):
        folder = out / ('slot_%06d' % slot); folder.mkdir(parents=True, exist_ok=True)
        row_path = folder / 'objects.json'
        if row_path.exists() and read(row_path) != rows:
            raise ValueError('Existing object mask request differs')
        write(row_path, rows)
        jobs.append(dict(slot=slot, photo=data.frames[slot]['path'], objects=str(row_path),
                         checkpoint=str(checkpoint), out=str(folder / 'masks.npz')))
    return jobs


def run_masks(config, data, objects, out):
    """Use the existing SAM3 selector in one serialized GPU batch; do not retry failures."""
    from aha3d.runtime import gpu_choices, gpu_env, gpu_slot
    from aha3d.video_input.geometry_review import process
    runtime = config['runtime']; sam = runtime.get('sam3')
    if not sam or not sam.get('python') or not sam.get('checkpoint'):
        raise ValueError('Object context needs runtime.sam3 python and checkpoint')
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(sam['checkpoint']).resolve(); stat = checkpoint.stat()
    binding_path = out / 'producer_binding.json'
    stamp = dict(path=str(checkpoint), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    prior = read(binding_path) if binding_path.exists() else None
    checkpoint_hash = (prior['checkpoint_file'] if prior and prior.get('checkpoint') == stamp
                       else file_record(checkpoint))
    binding = dict(checkpoint=stamp, checkpoint_file=checkpoint_hash, python=sam['python'],
        inputs=data.binding, objects=objects,
        producer_file=file_record(HERE.parent / 'engine/object_masks.py'))
    if prior and prior != binding:
        raise ValueError('SAM3 producer inputs or checkpoint changed; use a new output')
    write(binding_path, binding)
    jobs = create_mask_jobs(data, objects, out, sam['checkpoint'])
    pending = []
    for job in jobs:
        npz = Path(job['out']); report = npz.with_suffix('.json')
        if npz.exists() != report.exists():
            raise ValueError('Incomplete SAM3 result; inspect previous producer before resuming')
        if not npz.exists():
            pending.append({k: v for k, v in job.items() if k != 'slot'})
    if pending:
        jobs_path = out / 'sam3_jobs.json'
        if jobs_path.exists() and read(jobs_path) != pending:
            raise ValueError('Existing SAM3 batch differs; use a new output')
        write(jobs_path, pending)
        with gpu_slot(config.get('gpu_lock') or runtime.get('gpu_lock'), gpu_choices(runtime)) as gpu:
            process([sam['python'], '-I', HERE.parent / 'engine/object_masks.py', '--batch', jobs_path],
                    out / 'sam3.log', timeout=config.get('object_context_sam_timeout', 1800),
                    env=dict(os.environ, **gpu_env(gpu)))
        wait_for_masks(pending, timeout=config.get('output_visibility_timeout', 45.))
    return {j['slot']: dict(npz=j['out'], report=str(Path(j['out']).with_suffix('.json'))) for j in jobs}


def _stats(points):
    if not len(points):
        return None
    low, mid, high = np.percentile(points, [2, 50, 98], axis=0)
    return dict(visible_bounds_2_98=[low.round(4).tolist(), high.round(4).tolist()],
                visible_center_median=mid.round(4).tolist(),
                visible_extent_2_98=(high-low).round(4).tolist(), point_count=int(len(points)))


def _association_conflicts(views):
    """Detect clearly separated visible bounds; overlap does not prove identity."""
    conflicts = []
    valid = [(v['slot'], v['visible_geometry']) for v in views if v.get('visible_geometry')]
    for i, (slot_a, a) in enumerate(valid):
        for slot_b, b in valid[i+1:]:
            lo_a, hi_a = map(np.asarray, a['visible_bounds_2_98'])
            lo_b, hi_b = map(np.asarray, b['visible_bounds_2_98'])
            gap = np.maximum(0, np.maximum(lo_a-hi_b, lo_b-hi_a))
            distance = float(np.linalg.norm(gap))
            threshold = max(.05, .5 * max(float(np.linalg.norm(hi_a-lo_a)),
                                          float(np.linalg.norm(hi_b-lo_b))))
            if distance > threshold:
                conflicts.append(dict(slots=[slot_a,slot_b], separation=round(distance,4),
                                      threshold=round(threshold,4)))
    return conflicts


def _candidate_views(data, points, observed_slots):
    """Project observed points into every source frame without asserting visibility."""
    if len(points) > 4096:
        points = points[np.linspace(0, len(points)-1, 4096).astype(int)]
    result = []
    for slot, frame in enumerate(data.frames):
        pose = data.pose(slot); camera = (points - pose[:3,3]) @ pose[:3,:3]
        front = camera[:,2] > 1e-5; camera = camera[front]
        if not len(camera): continue
        k = data.K(slot); u = k[0,0] * camera[:,0] / camera[:,2] + k[0,2]
        v = k[1,1] * camera[:,1] / camera[:,2] + k[1,2]
        w, h = data.size; inside = (u>=0)&(u<w)&(v>=0)&(v<h)
        if np.count_nonzero(inside) < 3: continue
        u, v = u[inside], v[inside]
        result.append(dict(slot=slot, source_frame=frame['source_frame'], photo=frame['path'],
            photo_file=frame['file'],
            K=k.tolist(), c2w=pose.tolist(),
            projected_bbox_xyxy=[max(0,int(np.floor(u.min()))),max(0,int(np.floor(v.min()))),
                min(w,int(np.ceil(u.max()))+1),min(h,int(np.ceil(v.max()))+1)],
            projected_sample_points=int(len(u)),
            status='declared_view' if slot in observed_slots else 'projected_candidate; visibility and identity unverified'))
    return result


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _crop(photo, box, mask, k, folder, slot):
    """Save an untinted RGB crop and a separate binary mask with identical framing."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    with Image.open(photo) as source:
        w, h = source.size
        x0, y0, x1, y1 = box
        dx, dy = (x1-x0)*.18, (y1-y0)*.18
        area = (max(0, int(x0-dx)), max(0, int(y0-dy)), min(w, int(x1+dx)), min(h, int(y1+dy)))
        size = preview_size(area[2]-area[0], area[3]-area[1], max_edge=1000)
        result = source.resize(size, Image.Resampling.LANCZOS, box=area).convert('RGB')
        rgb = folder / ('slot_%06d_rgb.png' % slot); result.save(rgb)
    mask_path = None; touching = []; crop_coverage = None
    if mask is not None:
        for name, hit in (('left',mask[:,0].any()),('right',mask[:,-1].any()),
                          ('top',mask[0,:].any()),('bottom',mask[-1,:].any())):
            if hit: touching.append(name)
        crop_coverage = round(float(mask[area[1]:area[3],area[0]:area[2]].sum()/max(1,mask.sum())),5)
        m = Image.fromarray(mask[area[1]:area[3],area[0]:area[2]].astype(np.uint8) * 255)
        m = m.resize(result.size, Image.Resampling.NEAREST)
        mask_path = folder / ('slot_%06d_mask.png' % slot); m.save(mask_path)
    sx = result.width / (area[2]-area[0]); sy = result.height / (area[3]-area[1])
    kc = np.asarray(k, float).copy()
    kc[0,0] *= sx; kc[1,1] *= sy
    kc[0,2] = (kc[0,2]-area[0]+.5)*sx-.5
    kc[1,2] = (kc[1,2]-area[1]+.5)*sy-.5
    return dict(crop=str(rgb), mask_crop=str(mask_path) if mask_path else None,
        crop_xyxy=list(area), crop_size_wh=list(result.size), crop_intrinsics=kc.tolist(),
        crop_scale_xy=[sx,sy], mask_image_boundary=touching, mask_crop_coverage=crop_coverage,
        crop_policy='original decoded RGB, no tint; 18% margin, no padding')


def _points_image(points, target, colors=None, c2w=None, camera_label='', combined=False):
    """RGB observed points in world-axis/oblique views and source-camera XY."""
    points = np.asarray(points, float)
    if not len(points): return None
    if len(points) > 6000:
        chosen = np.linspace(0, len(points)-1, 6000).astype(int)
        points = points[chosen]
        if colors is not None: colors = np.asarray(colors)[chosen]
    colors = np.asarray(colors, dtype=np.uint8) if colors is not None else np.tile([70,205,225], (len(points),1))
    low, high = np.percentile(points, [2,98], axis=0)
    center = (low+high)/2; scale = 220/max(float(np.max(high-low)),1e-6)
    canvas = Image.new('RGB',(1300,315),(238,240,242)); draw = ImageDraw.Draw(canvas)
    views = [(0,1,2,'World X/Y'),(0,2,1,'World X/Z'),(1,2,0,'World Y/Z')]
    for column,(axis_x,axis_y,axis_depth,label) in enumerate(views):
        x0=column*260
        draw.text((x0+8,5),label,fill=(25,30,35),font=_font(15))
        draw.rectangle((x0+18,32,x0+242,256),outline=(90,100,110))
        xy = np.column_stack((x0+130+(points[:,axis_x]-center[axis_x])*scale,
                              144-(points[:,axis_y]-center[axis_y])*scale))
        for i in np.argsort(points[:,axis_depth]):
            x,y=xy[i]
            if x0+18 <= x <= x0+242 and 32 <= y <= 256:
                draw.point((int(x),int(y)),fill=tuple(map(int,colors[i])))
        draw.text((x0+8,265),'%s %.2f..%.2f' % ('XYZ'[axis_x],low[axis_x],high[axis_x]),fill=(25,30,35),font=_font(13))
        draw.text((x0+8,282),'%s %.2f..%.2f' % ('XYZ'[axis_y],low[axis_y],high[axis_y]),fill=(25,30,35),font=_font(13))
    # Fixed oblique view with depth sorting; it does not infer the object front.
    x0=780; draw.text((x0+8,5),'World oblique (RGB)',fill=(25,30,35),font=_font(15))
    draw.rectangle((x0+18,32,x0+242,256),outline=(90,100,110))
    horizontal=np.array([1,1,0])/np.sqrt(2); toward=np.array([1,-1,1])/np.sqrt(3)
    vertical=np.cross(toward,horizontal); shifted=points-center
    oblique=np.column_stack((x0+130+shifted@horizontal*scale*.8,144-shifted@vertical*scale*.8))
    for i in np.argsort(shifted@toward):
        x,y=oblique[i]
        if x0+18 <= x <= x0+242 and 32 <= y <= 256:
            draw.point((int(x),int(y)),fill=tuple(map(int,colors[i])))
    draw.text((x0+8,265),'Visible points only',fill=(25,30,35),font=_font(13))
    draw.text((x0+8,282),'Multiple views; identity unverified' if combined else 'Not complete object shape',
              fill=(25,30,35),font=_font(12))
    # Separate XY plan fits both the camera and the object at one common scale.
    x0=1040; draw.text((x0+8,5),'Camera + points: X/Y',fill=(25,30,35),font=_font(15))
    draw.rectangle((x0+18,32,x0+242,256),outline=(90,100,110))
    if c2w is not None:
        pose=np.asarray(c2w,float); camera=pose[:3,3]; lo=np.minimum(low[:2],camera[:2]); hi=np.maximum(high[:2],camera[:2])
        mid=(lo+hi)/2; zoom=190/max(float(np.max(hi-lo)),1e-6)
        xy=np.column_stack((x0+130+(points[:,0]-mid[0])*zoom,144-(points[:,1]-mid[1])*zoom))
        for x,y in xy:
            if x0+18<=x<=x0+242 and 32<=y<=256: draw.point((int(x),int(y)),fill=(100,170,190))
        cx=x0+130+(camera[0]-mid[0])*zoom;cy=144-(camera[1]-mid[1])*zoom
        forward=pose[:2,2]; forward=forward/max(float(np.linalg.norm(forward)),1e-9)
        draw.ellipse((cx-4,cy-4,cx+4,cy+4),fill=(210,75,20));draw.line((cx,cy,cx+forward[0]*25,cy-forward[1]*25),fill=(210,75,20),width=2)
        draw.text((x0+8,265),'Orange: %s camera' % camera_label,fill=(25,30,35),font=_font(13))
    draw.text((x0+8,282),'Units: predicted, uncalibrated',fill=(25,30,35),font=_font(13))
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True);canvas.save(target)
    return str(target)


def _depth_range(points_by_view):
    """A shared near/far scale across the observed views of one object."""
    depths = []
    for view, points, _ in points_by_view:
        pose = np.asarray(view['c2w'], float)
        z = ((points-pose[:3,3]) @ pose[:3,:3])[:,2]
        z = z[np.isfinite(z) & (z > 0)]
        if len(z): depths.append(z)
    if not depths: return None
    low, high = map(float,np.percentile(np.concatenate(depths),[2,98]))
    if high-low < 1e-6: high = low+1e-6
    return [low,high]


def _depth(view, points, pixels, proc_size, source_size, depth_range, folder, source_mask=None):
    """Save camera-Z color and float grids. Missing pixels stay unknown; no inpainting."""
    pw, ph = proc_size; source_w, source_h = source_size
    pose = np.asarray(view['c2w'],float)
    z = ((points-pose[:3,3]) @ pose[:3,:3])[:,2]
    yx = np.asarray(pixels,int)
    valid = (np.isfinite(z)&(z>0)&(yx[:,0]>=0)&(yx[:,0]<ph)&(yx[:,1]>=0)&(yx[:,1]<pw))
    if not valid.any(): return None
    flat = np.full(ph*pw,np.inf,dtype=np.float32)
    np.minimum.at(flat,yx[valid,0]*pw+yx[valid,1],z[valid].astype(np.float32))
    grid = flat.reshape(ph,pw)
    x0,y0,x1,y1=view['crop_xyxy']
    mask_pixels = None
    if source_mask is not None:
        # Keep the original numeric depth sampling and mask independently of RGB display size.
        mask_image = Image.fromarray(source_mask[y0:y1,x0:x1].astype(np.uint8))
        mask_image.thumbnail((1000, 1000), Image.Resampling.NEAREST)
        mask_pixels = np.asarray(mask_image) > 0
        cw, ch = mask_image.size
    else:
        cw, ch = view['crop_size_wh']
        if view.get('mask_crop'):
            with Image.open(view['mask_crop']) as saved:
                mask_pixels = np.asarray(saved.convert('L')) > 0
    xs=np.clip(np.floor((x0+(np.arange(cw)+.5)*(x1-x0)/cw)*pw/source_w).astype(int),0,pw-1)
    ys=np.clip(np.floor((y0+(np.arange(ch)+.5)*(y1-y0)/ch)*ph/source_h).astype(int),0,ph-1)
    sampled=grid[np.ix_(ys,xs)]; known=np.isfinite(sampled)
    if mask_pixels is not None:
        known &= mask_pixels
    numeric=sampled.copy();numeric[~known]=np.nan
    # Colorize only the display raster. The float data retains its sampling grid.
    shown = np.asarray(Image.fromarray(numeric).resize(view['crop_size_wh'], Image.Resampling.NEAREST))
    shown_mask = np.isfinite(shown)
    low,high=depth_range
    colors=np.zeros((*shown.shape,3),dtype=np.uint8);colors[:]=(30,32,36)
    anchors=np.array([[30,80,200],[35,200,215],[255,220,70],[230,65,30]],float)
    t=np.clip((shown[shown_mask]-low)/(high-low),0,1)*3;i=np.minimum(t.astype(int),2);frac=(t-i)[:,None]
    colors[shown_mask]=np.rint(anchors[i]*(1-frac)+anchors[i+1]*frac).astype(np.uint8)
    folder=Path(folder);slot=view['slot'];image_path=folder/('slot_%06d_depth.png' % slot)
    data_path=folder/('slot_%06d_depth.npz' % slot)
    Image.fromarray(colors).save(image_path)
    depth_k = np.array(view['crop_intrinsics'], float)
    for axis, extent in enumerate((cw, ch)):
        scale = extent / view['crop_size_wh'][axis]
        depth_k[axis,axis] *= scale
        depth_k[axis,2] = (depth_k[axis,2]+.5)*scale-.5
    np.savez_compressed(data_path, camera_z=numeric, valid=known, K=depth_k)
    return dict(depth_crop=str(image_path), depth_data=str(data_path), depth_size_wh=[cw, ch],
        depth_range_camera_z=[round(low,4),round(high,4)],
        depth_valid_fraction=round(float(known.mean()),4),
        depth_valid_fraction_of_mask=(round(float(known.sum()/max(1,mask_pixels.sum())),4) if mask_pixels is not None else None),
        depth_policy='Camera Z in predicted, uncalibrated units; blue near, red far; black unknown; 2-98% shared across this object views; nearest-pixel sampling; no inpainting')


def _evidence_card(view, folder):
    """Three aligned panels: original RGB, independent mask and camera depth."""
    with Image.open(view['crop']) as rgb: w,h=rgb.size
    gap=12; head=62; foot=76
    card=Image.new('RGB',(w*3+gap*4,h+head+foot),(238,240,242));draw=ImageDraw.Draw(card)
    labels=['Original RGB','SAM3 mask | white = object','Pi3X camera Z | black = unknown']
    for i,label in enumerate(labels):
        x=gap+i*(w+gap); draw.text((x,8),label,fill=(20,25,30),font=_font(18))
        path=(view['crop'],view.get('mask_crop'),view.get('depth_crop'))[i]
        if path:
            with Image.open(path) as panel: card.paste(panel.convert('RGB'),(x,head))
        else:
            draw.rectangle((x,head,x+w-1,head+h-1),fill=(35,38,42))
            draw.text((x+10,head+10),'UNAVAILABLE',fill='white',font=_font(18))
    draw.text((gap,head+h+8),'Frame %s | crop in source pixels %s' % (view['source_frame'],view['crop_xyxy']),fill=(20,25,30),font=_font(15))
    if view.get('mask_image_boundary'):
        draw.text((gap,head+h+29),'Mask touches source boundary: '+', '.join(view['mask_image_boundary']),fill=(145,55,20),font=_font(15))
    if view.get('depth_range_camera_z'):
        low,high=view['depth_range_camera_z'];x=gap+2*(w+gap)
        draw.text((x,head+h+8),'Shared camera-Z scale: %.3f near to %.3f far' % (low,high),fill=(20,25,30),font=_font(15))
        draw.text((x,head+h+28),'Predicted units, uncalibrated' ,fill=(20,25,30),font=_font(15))
        bar_y=head+h+50; bar_w=max(1,w-20)
        anchors=np.array([[30,80,200],[35,200,215],[255,220,70],[230,65,30]],float)
        for j in range(bar_w):
            t=j/max(1,bar_w-1)*3;i=min(int(t),2);color=np.rint(anchors[i]*(1-(t-i))+anchors[i+1]*(t-i)).astype(int)
            draw.line((x+j,bar_y,x+j,bar_y+10),fill=tuple(map(int,color)))
    target=Path(folder)/('slot_%06d_evidence.png' % view['slot']);card.save(target)
    return str(target)


def _load_masks(data, objects, mask_sources):
    wanted = {x['id']: x for x in objects}; result = {}
    for slot, paths in sorted(mask_sources.items()):
        slot = int(slot)
        if not 0 <= slot < len(data.frames): raise ValueError('Mask source slot out of range')
        report = read(paths['report']); expected = str(Path(data.frames[slot]['path']).resolve())
        if str(Path(report.get('photo', '')).resolve()) != expected or report.get('size') != list(data.size):
            raise ValueError('SAM3 mask report does not bind the exact source photograph/raster')
        rows = {r['id']: r for r in report.get('objects', [])}
        if len(rows) != len(report.get('objects', [])): raise ValueError('Duplicate mask report object IDs')
        masks = {}
        with np.load(paths['npz'], allow_pickle=False) as z:
            for identity in z.files:
                if identity not in wanted or identity not in rows or rows[identity].get('decision') != 'accepted':
                    raise ValueError('Mask array does not match an accepted declared object')
                raw_mask = z[identity]
                if raw_mask.dtype != bool and not np.isin(raw_mask, [0,1]).all():
                    raise ValueError('SAM3 mask is not a binary raster')
                mask = raw_mask.astype(bool)
                if mask.shape != (data.size[1], data.size[0]): raise ValueError('Mask raster mismatch')
                masks[identity] = mask
        for identity, row in rows.items():
            if identity in wanted and row.get('decision') == 'accepted' and identity not in masks:
                raise ValueError('Accepted SAM3 report is missing its mask array')
        result[slot] = dict(masks=masks, rows=rows, npz=str(Path(paths['npz']).resolve()),
                            report=str(Path(paths['report']).resolve()))
    return result


def validate_reference(data, reference):
    """Reject references without source-pixel provenance or a shared world basis."""
    with np.load(reference, allow_pickle=False) as z:
        required = {'vertices','pixel_yx','frame_slot','frame_indices','world_transform'}
        if not required.issubset(set(z.files)):
            raise ValueError('Reference lacks per-frame point/pixel provenance required for object context')
        if list(map(int, z['frame_indices'])) != [f['source_frame'] for f in data.frames]:
            raise ValueError('Reference frame identities do not match source frames')
        transform = data.cameras.get('world_transform')
        if transform is None or not np.allclose(z['world_transform'], transform, atol=1e-6, rtol=0):
            raise ValueError('Reference and cameras must share an explicitly bound world transform')
    result = dict(world_transform='matched', frames='matched', camera_producer='unavailable',
                  source_producer='unavailable')
    manifest = Path(reference).with_name('manifest.json')
    if manifest.exists():
        meta = read(manifest)
        camera_path = Path(meta.get('cameras', ''))
        if camera_path.is_file():
            source_camera = read(camera_path)
            if meta.get('cameras_file') and file_record(camera_path) != meta['cameras_file']:
                raise ValueError('Reference producer camera file changed')
            if (source_camera.get('processed_size_wh') != data.cameras.get('processed_size_wh') or
                    len(source_camera.get('frames', [])) != len(data.frames)):
                raise ValueError('Reference producer camera raster or frame count differs')
            for slot, (original, current) in enumerate(zip(source_camera['frames'],data.cameras['frames'])):
                # Use the same declared camera model as Inputs.K, not raw per-frame estimates.
                expected_k = np.asarray(source_intrinsics(source_camera, data.size, slot), float)
                if (original['source_frame'] != current['source_frame'] or
                        not np.allclose(original['c2w'],current['c2w'],atol=1e-6,rtol=0) or
                        not np.allclose(expected_k,data.K(slot),atol=1e-5,rtol=0)):
                    raise ValueError('Reference producer camera differs from object-index camera')
            result['camera_producer'] = 'matched'
        bundle = Path(meta.get('bundle', ''))
        inputs = bundle / 'inputs.json'
        if inputs.is_file():
            info = read(inputs)
            source = Path(info.get('source',''))
            if info.get('source_kind') in ('unposed_rgb_sequence','posed_rgb_sequence') and source.is_file():
                if info.get('source_file') and file_record(source) != info['source_file']:
                    raise ValueError('Reference producer source manifest changed')
                manifest_data = read(source)
                producer_frames = manifest_data.get('frames', [])
                if len(producer_frames) != len(data.frames):
                    raise ValueError('Reference producer photos differ from object-index photos')
                for original, current in zip(producer_frames, data.frames):
                    original_path = Path(original['path'])
                    if not original_path.is_absolute():
                        original_path = source.parent / original_path
                    if (original['source_frame'] != current['source_frame'] or
                            original_path.resolve() != Path(current['path']).resolve() or
                            not file_matches(original_path, original.get('file'))):
                        raise ValueError('Reference producer photos differ from object-index photos')
                result['source_producer'] = 'matched'
            elif info.get('source_file') and data.manifest.get('source_file'):
                if info['source_file'] != data.manifest['source_file']:
                    raise ValueError('Reference producer source video differs')
                result['source_producer'] = 'matched'
    return result


def build(data, reference, objects, mask_sources, out, *, reference_digest=None):
    """Build a source-bound index from masks and per-frame 3D point provenance.

    Caller owns output and supplies source-specific object identities. Multiview
    association is a hypothesis from those declarations, not a validated track.
    """
    objects = validate_objects(objects, data)
    reference = Path(reference).resolve(); out = Path(out).resolve()
    masks = _load_masks(data, objects, mask_sources)
    identity = dict(input_binding=data.binding, reference=str(reference),
                    reference_file=reference_digest or file_record(reference), inventory=objects,
                    mask_sources={str(k): dict(npz=v['npz'], report=v['report'],
                        npz_file=file_record(v['npz']), report_file=file_record(v['report'])) for k, v in masks.items()},
                    method='source_mask_point_lift_v2', producer_file=file_record(__file__))
    binding_path = out / 'binding.json'; index_path = out / 'index.json'
    if binding_path.exists() and read(binding_path) != identity:
        raise ValueError('Object context inputs changed; use a new output')
    if index_path.exists():
        if not binding_path.exists(): raise ValueError('Object context index lacks binding')
        receipt_path = out / 'receipt.json'
        if not receipt_path.exists(): raise ValueError('Object context index has no completed receipt')
        receipt = read(receipt_path)
        if file_record(index_path) != receipt.get('index_file'):
            raise ValueError('Object context index changed after completion')
        for path, expected in receipt.get('outputs', {}).items():
            if not Path(path).is_file() or file_record(path) != expected:
                raise ValueError('Object context output changed after completion: ' + path)
        return read(index_path)
    out.mkdir(parents=True, exist_ok=True); write(binding_path, identity)
    reference_validation = validate_reference(data, reference)
    with np.load(reference, allow_pickle=False) as z:
        xyz = z['vertices']; pixels = z['pixel_yx']; frame_slot = z['frame_slot']
        extra = {key:z[key] for key in ('confidence','colors','non_edge') if key in z.files}
        valid = np.isfinite(xyz).all(axis=1)
        if 'measurement_valid' in z: valid &= z['measurement_valid'].astype(bool)
        if 'layer' in z: valid &= z['layer'] == 0
    if xyz.ndim != 2 or xyz.shape[1] != 3 or pixels.shape != (len(xyz), 2) or frame_slot.shape != (len(xyz),):
        raise ValueError('Malformed reference point provenance')
    if np.any(frame_slot < 0) or np.any(frame_slot >= len(data.frames)):
        raise ValueError('Reference frame slots are outside the source frame list')
    proc_w, proc_h = map(int, data.cameras['processed_size_wh'])
    width, height = data.size
    used_slots = {view['slot'] for obj in objects for view in obj['photo_boxes']}
    frame_indices = {slot: np.flatnonzero((frame_slot == slot) & valid) for slot in used_slots}
    entries = []
    for obj in objects:
        entry = dict(id=obj['id'], name=obj['name'], semantic_class=obj['semantic_class'],
            observation=obj.get('observation',''), furniture=obj.get('furniture',False), views=[],
            association='model-declared hypothesis; cross-view identity is not independently verified',
            limitations=['Only visible valid points; not complete 3D object geometry.',
                'Point cloud, camera, absolute scale and 2D masks can be inaccurate.',
                'Object facing and unseen surfaces are unknown without separate evidence.'])
        point_sets = []; color_sets = []; depth_inputs = []
        for box in obj['photo_boxes']:
            slot = box['slot']; source = masks.get(slot); row = source['rows'].get(obj['id']) if source else None
            mask = source['masks'].get(obj['id']) if source else None
            view = dict(slot=slot, source_frame=data.frames[slot]['source_frame'],
                photo=data.frames[slot]['path'], photo_file=data.frames[slot]['file'],
                declared_bbox_xyxy=box['bbox_xyxy'], K=data.K(slot).tolist(), c2w=data.pose(slot).tolist(),
                mask_status=row.get('decision','unavailable') if row else 'unavailable',
                mask_npz=source['npz'] if source and mask is not None else None,
                mask_key=obj['id'] if mask is not None else None)
            if row: view['mask_evidence']={k:row[k] for k in ('score','best_iou','box_prompt_iou','box','pixels') if k in row}
            folder = out / 'objects' / obj['id']
            crop_box = list(box['bbox_xyxy'])
            if mask is not None and row and row.get('box'):
                crop_box = [min(crop_box[0],row['box'][0]),min(crop_box[1],row['box'][1]),
                            max(crop_box[2],row['box'][2]),max(crop_box[3],row['box'][3])]
            view.update(_crop(view['photo'], crop_box, mask, view['K'], folder, slot))
            if mask is not None:
                indexes = frame_indices[slot]
                yx = pixels[indexes].astype(np.int64)
                inside = (yx[:,0]>=0)&(yx[:,0]<proc_h)&(yx[:,1]>=0)&(yx[:,1]<proc_w)
                indexes, yx = indexes[inside], yx[inside]
                x = np.clip(np.floor((yx[:,1]+.5)*width/proc_w).astype(int), 0, width-1)
                y = np.clip(np.floor((yx[:,0]+.5)*height/proc_h).astype(int), 0, height-1)
                indexes = indexes[mask[y,x]]
                points = xyz[indexes]
                path = out / 'objects' / obj['id'] / ('slot_%06d_points.npz' % slot)
                fields = dict(reference_indices=indexes, xyz=points, pixel_yx=pixels[indexes])
                fields.update({key:value[indexes] for key,value in extra.items()})
                np.savez_compressed(path, **fields)
                point_colors = extra['colors'][indexes] if 'colors' in extra else None
                points_image = _points_image(points, folder / ('slot_%06d_points.png' % slot),
                                             colors=point_colors, c2w=view['c2w'],
                                             camera_label='frame %s' % view['source_frame'])
                view.update(points=str(path), points_view=points_image, visible_geometry=_stats(points))
                if len(points):
                    point_sets.append(points)
                    color_sets.append(point_colors if point_colors is not None else np.tile([70,205,225],(len(points),1)))
                    depth_inputs.append((view,points,pixels[indexes]))
            entry['views'].append(view)
        depth_range = _depth_range(depth_inputs)
        for view, points, yx in depth_inputs:
            depth = _depth(view, points, yx, (proc_w,proc_h), data.size, depth_range, out / 'objects' / obj['id'],
                           source_mask=masks[view['slot']]['masks'][obj['id']])
            if depth: view.update(depth)
        for view in entry['views']:
            view['evidence_card'] = _evidence_card(view, out / 'objects' / obj['id'])
        if point_sets:
            conflicts = _association_conflicts(entry['views'])
            entry['association_conflicts'] = conflicts
            combined = np.concatenate(point_sets, axis=0)
            entry['aggregate_visible_geometry'] = None if conflicts else _stats(combined)
            entry['aggregate_status'] = ('inconsistent 3D views; association requires review' if conflicts else
                'one source view only' if len(point_sets)==1 else
                'declared multiview association; not independently verified')
            entry['aggregate_points_view'] = (_points_image(combined,folder/'combined_points.png',
                colors=np.concatenate(color_sets,axis=0),c2w=entry['views'][0]['c2w'],
                camera_label='frame %s' % entry['views'][0]['source_frame'],combined=True)
                if len(point_sets)>1 and not conflicts else None)
            entry['projected_candidates'] = ([] if conflicts else
                _candidate_views(data, combined, {v['slot'] for v in entry['views']}))
        else:
            entry['aggregate_visible_geometry'] = None
            entry['aggregate_status'] = 'no accepted mask with valid reference points'
            entry['association_conflicts'] = []; entry['projected_candidates'] = []; entry['aggregate_points_view'] = None
        entries.append(entry)
    for obj in entries:
        obj['spatial_relations'] = []
        geom = obj['aggregate_visible_geometry']
        if not geom: continue
        a = np.asarray(geom['visible_center_median'])
        neighbors = []
        for other in entries:
            other_geom = other['aggregate_visible_geometry']
            if other['id'] == obj['id'] or not other_geom: continue
            distance = float(np.linalg.norm(a-np.asarray(other_geom['visible_center_median'])))
            neighbors.append((distance, other['id']))
        for distance, identity in sorted(neighbors)[:3]:
            obj['spatial_relations'].append(dict(type='nearest_visible_centroid_candidate', other=identity,
                distance_predicted_world=round(distance,4),
                status='hypothesis based on visible points; not physical contact or validated relation'))
    result = dict(schema_version=2, status='source observations; requires visual review',
        method='SAM3 accepted masks lifted by per-frame source pixel provenance',
        reference=str(reference), cameras=str(data.cameras_path), units=data.cameras.get('units','unknown'),
        reference_validation=reference_validation,
        source_frame_count=len(data.frames), scope='inventoried views plus projected candidates across source frames; no all-frame tracking',
        object_count=len(entries), objects=entries,
        limitations=['Geometry bounds describe observed points, not the complete object.',
                     'Cross-view identity is a model declaration and is not a verified track.',
                     'Projected candidates may be occluded or incorrect; they are not observed masks.',
                     'No object orientation or complete occluded shape is inferred.'])
    write(index_path, result)
    output_paths = [p for o in entries for v in o['views']
                    for p in (v.get('crop'),v.get('mask_crop'),v.get('depth_crop'),
                              v.get('depth_data'),v.get('evidence_card'),v.get('points'),v.get('points_view')) if p]
    output_paths += [o['aggregate_points_view'] for o in entries if o.get('aggregate_points_view')]
    write(out / 'receipt.json', dict(index_file=file_record(index_path),
        outputs={path:file_record(path) for path in output_paths}))
    return result


def query(index, text):
    """Exact object ID first, otherwise return all name/class matches without guessing."""
    path = Path(index).resolve() if isinstance(index, (str, Path)) else None
    value = read(path) if path else index
    key = text.strip().casefold()
    if not key: raise ValueError('Query cannot be empty')
    exact = [o for o in value['objects'] if o['id'].casefold() == key]
    matches = exact or [o for o in value['objects'] if key in o['id'].casefold() or
                        key in o['name'].casefold() or key in o['semantic_class'].casefold()]
    if path:
        receipt = read(path.parent / 'receipt.json'); binding = read(path.parent / 'binding.json')
        if file_record(path) != receipt['index_file']:
            raise ValueError('Object context index changed after completion')
        camera = Path(value['cameras'])
        if not camera.is_file() or file_record(camera) != binding['input_binding']['cameras_file']:
            raise ValueError('Object context camera changed after completion')
        for obj in matches:
            aggregate = obj.get('aggregate_points_view')
            if aggregate and (not Path(aggregate).is_file() or file_record(aggregate) != receipt['outputs'].get(aggregate)):
                raise ValueError('Object context output changed after completion: ' + aggregate)
            for view in obj['views']:
                if not Path(view['photo']).is_file() or file_record(view['photo']) != view['photo_file']:
                    raise ValueError('Object context source photo changed after completion')
                for key in ('crop','mask_crop','depth_crop','depth_data','evidence_card','points','points_view'):
                    output = view.get(key)
                    if output and (not Path(output).is_file() or file_record(output) != receipt['outputs'].get(output)):
                        raise ValueError('Object context output changed after completion: ' + output)
                source = binding['mask_sources'].get(str(view['slot']))
                if source and view.get('mask_npz'):
                    for item in ('npz','report'):
                        p = Path(source[item])
                        if not p.is_file() or file_record(p) != source[item+'_file']:
                            raise ValueError('Object context source mask changed after completion')
    return matches


def select_context_views(obj, limit=2):
    """Prefer confirmed masks and complementary camera positions around observed points."""
    views = list(obj.get('views', []))
    if not views or limit <= 0: return []
    def quality(view):
        mask = view.get('mask_status') == 'accepted'
        pixels = view.get('mask_evidence',{}).get('pixels',0) or 0
        return (10 if mask else 0) + math.log1p(max(0,pixels)) - (1 if view.get('mask_image_boundary') else 0)
    first = max(views,key=lambda v:(quality(v),-v['slot']))
    selected = [first]; remaining = [v for v in views if v is not first]
    geom = obj.get('aggregate_visible_geometry')
    center = np.asarray(geom['visible_center_median'],float) if geom else None
    def direction(view):
        if center is None: return None
        delta = np.asarray(view['c2w'],float)[:3,3]-center
        norm = float(np.linalg.norm(delta))
        return delta/norm if norm>1e-9 else None
    while remaining and len(selected)<limit:
        def rank(view):
            vector = direction(view); others = [direction(v) for v in selected]
            separation = min(((1-float(np.clip(vector@other,-1,1)))/2
                              for other in others if vector is not None and other is not None),default=0.)
            return (1 if view.get('mask_status')=='accepted' else 0,separation,quality(view),-view['slot'])
        chosen = max(remaining,key=rank); selected.append(chosen); remaining.remove(chosen)
    return selected


def compact(index):
    """Inventory for choosing records, without repeating every view's numeric geometry.

    The preceding inventory decision already contains source observations. Full
    precision, mask rejection reasons and candidate relations remain in query().
    """
    return [dict(id=o['id'], name=o['name'], semantic_class=o['semantic_class'],
        aggregate_visible_geometry=_prompt_geometry(o['aggregate_visible_geometry']),
        aggregate_status=o['aggregate_status'],
        association_conflict_slots=[c['slots'] for c in o['association_conflicts']],
        observed_slots=[v['slot'] for v in o['views']],
        accepted_mask_slots=[v['slot'] for v in o['views'] if v['mask_status']=='accepted'],
        projected_candidate_count=len(o['projected_candidates'])) for o in index['objects']]


def _prompt_geometry(geometry):
    if geometry is None: return None
    return dict(point_count=geometry['point_count'],
                visible_bounds_2_98=np.asarray(geometry['visible_bounds_2_98']).round(3).tolist())


def prompt_record(obj, views):
    """Evidence for the attached views; query() retains the complete original record.

    File identities and numeric depth arrays belong in the persisted index, not
    in a tool result that must fit alongside the author's cameras and schema.
    """
    return dict(id=obj['id'], name=obj['name'], semantic_class=obj['semantic_class'],
        observation=obj['observation'], aggregate_status=obj['aggregate_status'],
        aggregate_visible_geometry=_prompt_geometry(obj['aggregate_visible_geometry']),
        association_conflicts=obj['association_conflicts'], limitations=obj['limitations'],
        spatial_relations=[dict(other=r['other'], distance_predicted_world=r['distance_predicted_world'])
                           for r in obj['spatial_relations']],
        views=[dict(slot=v['slot'], source_frame=v['source_frame'],
                    mask_status=v['mask_status'], declared_bbox_xyxy=v['declared_bbox_xyxy'],
                    visible_geometry=_prompt_geometry(v.get('visible_geometry')),
                    K=v['K'], c2w=v['c2w'], crop_xyxy=v['crop_xyxy'],
                    crop_intrinsics=v['crop_intrinsics'], crop_size_wh=v['crop_size_wh'],
                    mask_image_boundary=v['mask_image_boundary'],
                    depth_range_camera_z=v.get('depth_range_camera_z'),
                    depth_valid_fraction_of_mask=v.get('depth_valid_fraction_of_mask')) for v in views])


def main():
    p = argparse.ArgumentParser(description='Query a source-only fixed-video object evidence index')
    p.add_argument('index'); p.add_argument('query')
    args = p.parse_args(); print(json.dumps(query(args.index, args.query), ensure_ascii=False, indent=2))


if __name__ == '__main__': main()

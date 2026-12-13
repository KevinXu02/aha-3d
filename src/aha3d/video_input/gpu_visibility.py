"""Host projection/cropping of GPU diagnostic depth/ID buffers; never eval depth."""
from pathlib import Path
import numpy as np
from aha3d.io import read,write,file_record

POLICY='gpu_depth_object_id_xray_v1'
DEPTH_REL_TOLERANCE=.002

def _project(edges, k, pose, near, far, size, shift=0., scale=1.):
    """All edges at once: near/far camera clip, projection, then raster clip to size."""
    camera = (np.asarray(edges) - pose[:3, 3]) @ pose[:3, :3]
    a, b = camera[:, 0], camera[:, 1]; d = b - a
    flat = np.abs(d[:, 2]) < 1e-12
    with np.errstate(divide='ignore', invalid='ignore'):
        u, v = (near - a[:, 2]) / d[:, 2], (far - a[:, 2]) / d[:, 2]
    lo = np.where(flat, 0., np.maximum(0., np.minimum(u, v)))
    hi = np.where(flat, 1., np.minimum(1., np.maximum(u, v)))
    keep = np.isfinite(camera).all(axis=(1, 2)) & np.where(flat, (near <= a[:, 2]) & (a[:, 2] <= far), lo <= hi)
    c0 = (a + lo[:, None] * d)[keep]
    c1 = np.where(flat[:, None], b, a + hi[:, None] * d)[keep]
    p0, p1 = c0 @ k.T, c1 @ k.T
    p0 = (p0[:, :2] / p0[:, 2:3] - shift) * scale; p1 = (p1[:, :2] / p1[:, 2:3] - shift) * scale
    delta = p1 - p0; lo = np.zeros(len(p0)); hi = np.ones(len(p0)); ok = np.ones(len(p0), bool)
    for axis, limit in enumerate(np.asarray(size) - 1):
        flat = np.abs(delta[:, axis]) < 1e-12
        ok &= ~flat | ((p0[:, axis] >= 0) & (p0[:, axis] <= limit))
        with np.errstate(divide='ignore', invalid='ignore'):
            u, v = -p0[:, axis] / delta[:, axis], (limit - p0[:, axis]) / delta[:, axis]
        lo = np.where(flat, lo, np.maximum(lo, np.minimum(u, v)))
        hi = np.where(flat, hi, np.minimum(hi, np.maximum(u, v)))
    ok &= lo <= hi
    return p0[ok], delta[ok], lo[ok], hi[ok], c0[ok, 2], c1[ok, 2]

def projected_box(edges, k, pose, size, near, far):
    if not len(edges): return None
    p0, delta, lo, hi, _, _ = _project(edges, k, pose, near, far, size)
    if not len(p0): return None
    points = np.concatenate([p0 + lo[:, None] * delta, p0 + hi[:, None] * delta])
    low = np.maximum(0, np.floor(points.min(0)).astype(int))
    high = np.minimum(size, np.ceil(points.max(0)).astype(int) + 1)
    return [int(v) for v in np.r_[low, high]] if np.all(high > low) else None



def edge_visibility(edges,k,pose,box,shown,depth,object_ids,selected,near,far):
    scale=np.asarray(shown)/(np.asarray(box[2:])-box[:2]);shift=np.asarray(box[:2])
    p0,delta,lo,hi,z0,z1=_project(np.asarray(edges).reshape(-1,2,3),k,pose,near,far,shown,shift,scale)
    length=np.linalg.norm(delta,axis=1)
    # Same pieces as linspace(lo, hi, n+1) per edge, flattened in edge order.
    n=np.maximum(1,np.ceil(length*(hi-lo)/.8)).astype(int)
    edge=np.repeat(np.arange(len(n)),n);j=np.arange(n.sum())-np.repeat(np.cumsum(n)-n,n)
    step=((hi-lo)/np.maximum(n,1))[edge]
    a=j*step+lo[edge];b=np.where(j+1==n[edge],hi[edge],(j+1)*step+lo[edge]);mid=(a+b)/2
    z=1/((1-mid)/z0[edge]+mid/z1[edge])
    origin=p0[edge];d=delta[edge]
    native=(origin+mid[:,None]*d)/scale+shift
    xy=np.floor(native).astype(int);xy=np.clip(xy,0,np.asarray(depth.shape[::-1])-1)
    observed=depth[xy[:,1],xy[:,0]];ids=object_ids[xy[:,1],xy[:,0]]
    hidden=(observed>0)&(observed<z-np.maximum(2e-4,DEPTH_REL_TOLERANCE*z))
    cls=np.where(hidden,np.where(np.isin(ids,selected),1,2),0).astype(np.uint8)
    seg=np.stack([origin+a[:,None]*d,origin+b[:,None]*d],axis=1).astype(np.float32).reshape(-1,2,2)
    on=((length[edge]*mid)//7).astype(int)%2==0
    return seg,cls,on,{name:int(np.count_nonzero(cls==i)) for i,name in enumerate(['visible','occluded_self','occluded_other'])}

def target_mask(saved,box,shown,object_ids,selected):
    width,height=shown;y,x=np.mgrid[:height,:width]
    scale=np.asarray(shown)/(np.asarray(box[2:])-box[:2])
    nx=np.floor(box[0]+(x+.5)/scale[0]).astype(int);ny=np.floor(box[1]+(y+.5)/scale[1]).astype(int)
    nx=np.clip(nx,0,object_ids.shape[1]-1);ny=np.clip(ny,0,object_ids.shape[0]-1)
    bounds=saved['bbox_xyxy'];mask=np.zeros((height,width),bool)
    valid=(nx>=bounds[0])&(nx<bounds[2])&(ny>=bounds[1])&(ny<bounds[3])
    with np.load(saved['path']) as archive:
        mask[valid]=archive['mask'][ny[valid]-bounds[1],nx[valid]-bounds[0]]
    return mask,mask&np.isin(object_ids[ny,nx],selected)

def inspect(shared,spec,out,cache=None, *, gpu_strokes=False):
    """Keep each original inspect cohort/crop; share only the immutable raster."""
    out=Path(out);out.mkdir(parents=True,exist_ok=False);rows=[]
    targets=spec['targets'];metadata=shared['target_metadata']
    by_slot={v['slot']:v for v in shared['frames']}
    for view in spec['views']:
        saved=by_slot[view['slot']]
        if saved['view']!=view:raise ValueError('GPU visibility camera changed')
        # The GPU stroke shader reads its own depth texture. Host-side coverage only needs object IDs.
        keys = ('object_ids',) if gpu_strokes else ('object_ids', 'depth')
        arrays = cache.setdefault(('gpu_visibility_frame', saved['data']), {}) if cache is not None else {}
        missing = [name for name in keys if name not in arrays]
        if missing:
            with np.load(saved['data']) as archive:
                for name in missing:
                    arr = archive[name]
                    arr.flags.writeable = False
                    arrays[name] = arr
        index = arrays['object_ids']
        k=np.asarray(view['K']);pose=np.asarray(view['c2w']);near,far=saved['near'],saved['far']
        active=[t for t in targets if view['slot'] in spec['per_target_slots'][t['id']]]
        edges={}
        for target in active:
            with np.load(saved['targets'][target['id']]['path']) as archive:edges[target['id']]=archive['world_edges']
        boxes={t['id']:projected_box(edges[t['id']],k,pose,spec['size'],near,far) for t in active}
        requested=next((r['bbox_xyxy'] for r in spec.get('roi_boxes',[]) if r['slot']==view['slot']),None)
        present=[b for b in boxes.values() if b is not None]+([requested] if requested else [])
        if not present:
            for target in active:rows.append(dict(id=target['id'],slot=view['slot'],unavailable_reason='No selected projected geometry or explicit source ROI',visible_samples=0,hidden_samples=0,evidence_valid=False))
            continue
        union=np.asarray(present);low,high=union[:,:2].min(0),union[:,2:].max(0);pad=np.maximum(4,np.ceil((high-low)*.08)).astype(int)
        box=[int(v) for v in np.r_[np.maximum(0,low-pad),np.minimum(spec['size'],high+pad)]]
        width, height = box[2] - box[0], box[3] - box[1]
        factor = min(spec['display_width'] / width, 680 / height)
        shown = [max(1, round(width * factor)), max(1, round(height * factor))]
        for target in active:
            identity=target['id'];array=edges[identity];part=saved['targets'][identity];selected=part['object_ids']
            mask,visible=target_mask(part,box,shown,index,selected)
            if gpu_strokes:
                projected_count=len(_project(array,k,pose,near,far,shown,np.asarray(box[:2]),np.asarray(shown)/(np.asarray(box[2:])-box[:2]))[0])
                counts={};path=Path(part['path'])
            else:
                segments,classes,dash,counts=edge_visibility(array,k,pose,box,shown,arrays['depth'],index,selected,near,far)
                projected_count=len(segments)
                path=out/('slot_%06d_target_%02d.npz'%(view['slot'],targets.index(target)))
                np.savez_compressed(path,segments=segments,classes=classes,dash=dash,silhouette=mask,visible_silhouette=visible,world_edges=array,K=k,c2w=pose)
            reason='No selected feature geometry projects into this view' if not projected_count else None
            rows.append(dict(id=identity,root_id=target.get('root_id'),root_ids=target.get('root_ids'),slot=view['slot'],source_frame=view['source_frame'],data=str(path),bbox_xyxy=box,projected_bbox_xyxy=boxes[identity],shown_size=shown,sample_grid_wh=shown,visible_samples=int(visible.sum()),hidden_samples=int((mask&~visible).sum()),feature_edge_count=len(array),projected_edge_count=projected_count,edge_piece_counts=counts,evidence_valid=metadata[identity]['root_kind']=='geometry' and projected_count>0,unavailable_reason=reason))
    result=dict(policy=spec['policy'],rows=rows,target_metadata={t['id']:metadata[t['id']] for t in targets},source_unchanged=True,scene_saved=False,GPU_used=True,renderer=shared['renderer'],full_scene_sample_count=len(spec['views']),shared_visibility=shared['manifest'],depth_relative_tolerance=DEPTH_REL_TOLERANCE)
    if gpu_strokes:
        result['gpu_frames']={str(v['slot']):by_slot[v['slot']] for v in spec['views']}
        result['line_backend']='gpu_shader'
    write(out/'worker.json',result)
    return result

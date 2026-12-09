"""Deterministic planar source-texture completion; inferred pixels are always labeled."""
import math
import numpy as np


def validate_completion_polygons(spec, *, allow_negative=False):
    def polygon(value):
        return (isinstance(value, list) and len(value) >= 3
                and all(isinstance(p, list) and len(p) == 2
                        and all(type(v) in (int, float) and math.isfinite(v) and (allow_negative or v >= 0) for v in p)
                        for p in value))
    if not polygon(spec.get('source_surface_polygon')):raise ValueError('source_surface_polygon requires source pixel vertices')
    if not isinstance(spec.get('occluder_polygons'),list) or not all(polygon(p) for p in spec['occluder_polygons']):raise ValueError('occluder_polygons must contain source pixel polygons')


def validate_completion_spec(spec):
    validate_completion_polygons(spec)
    patch=spec.get('sample_patch')
    if not isinstance(patch,list) or len(patch)!=4 or any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in patch) or patch[2]-patch[0]<2 or patch[3]-patch[1]<2:raise ValueError('sample_patch requires ordered source pixel rectangle')
    resolution=spec.get('atlas_resolution',1024)
    if type(resolution) is not int or not 128<=resolution<=2048:raise ValueError('atlas_resolution must be an integer in [128,2048]')


def transform_points(points,homography):
    points=np.asarray(points,dtype=float);flat=points.reshape((-1,2))
    projected=np.c_[flat,np.ones(len(flat))]@np.asarray(homography,dtype=float).T
    valid=np.isfinite(projected).all(axis=1)&(np.abs(projected[:,2])>1e-10)
    coords=np.full((len(flat),2),np.nan);coords[valid]=projected[valid,:2]/projected[valid,2,None]
    return coords.reshape(points.shape),valid.reshape(points.shape[:-1])


def inside_polygon(points,polygon):
    p=np.asarray(points);x,y=p[...,0],p[...,1];inside=np.zeros(x.shape,dtype=bool)
    previous=polygon[-1]
    for current in polygon:
        x0,y0=previous;x1,y1=current
        if abs(y1-y0)>1e-12:
            inside^=((y0>y)!=(y1>y))&(x<(x1-x0)*(y-y0)/(y1-y0)+x0)
        previous=current
    return inside


def observed_source(points,spec,size):
    w,h=size;p=np.asarray(points)
    mask=np.isfinite(p).all(axis=-1)&(p[...,0]>=0)&(p[...,0]<w)&(p[...,1]>=0)&(p[...,1]<h)
    mask&=inside_polygon(p,spec['source_surface_polygon'])
    for polygon in spec['occluder_polygons']:mask&=~inside_polygon(p,polygon)
    return mask


def rectified_patch(homography,rectangle):
    x0,y0,x1,y1=rectangle;inverse=np.linalg.inv(homography)
    corners,_=transform_points([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],inverse)
    center,valid=transform_points([(x0+x1)/2,(y0+y1)/2],inverse)
    if not valid or not np.isfinite(corners).all():raise ValueError('sample patch has invalid plane homography')
    half=np.minimum(center-corners.min(axis=0),corners.max(axis=0)-center)
    for _ in range(80):
        lo,hi=center-half,center+half
        q,ok=transform_points([[lo[0],lo[1]],[hi[0],lo[1]],[hi[0],hi[1]],[lo[0],hi[1]]],homography)
        if ok.all() and np.all(q>=[x0+.5,y0+.5]) and np.all(q<=[x1-.5,y1-.5]):
            if np.min(hi-lo)<1e-8:break
            return np.r_[lo,hi]
        half*=.95
    raise ValueError('sample patch cannot be rectified into a nonempty metric tile')


def source_region(spec,size,margin):
    """Top-left boolean photo mask of the annotated surface without occluders, shrunk by `margin`
    pixels (tile_frame.erode) so the rim of neighbouring objects is not observed."""
    from aha3d.appearance.tile_frame import erode
    w,h=size;x,y=np.meshgrid(np.arange(w)+.5,np.arange(h)+.5)
    return erode(observed_source(np.stack([x,y],axis=-1),spec,(w,h)),margin)


def auto_patch(source,observed,bounds,size,min_density=.25):
    """Optional auto_region: the largest atlas rectangle of observed texels photographed at least
    `min_density` (areal photo pixels per plane area) of the sharpest observed texels (90th
    percentile); [s0,t0,s1,t1] on the plane, or None."""
    from aha3d.appearance.tile_frame import erode,max_rectangle
    width,height=size;b=np.asarray(bounds,float);ds=(b[2]-b[0])/width;dt=(b[3]-b[1])/height
    gx=np.gradient(np.nan_to_num(source),axis=1)/ds;gy=-np.gradient(np.nan_to_num(source),axis=0)/dt
    density=np.abs(gx[...,0]*gy[...,1]-gx[...,1]*gy[...,0])
    if observed.sum()<64:return None
    valid=observed&(density>=min_density*np.percentile(density[observed],90))
    cut=max_rectangle(erode(valid,2))
    if cut is None:return None
    r0,c0,r1,c1=cut
    return np.r_[b[0]+c0*ds,b[3]-r1*dt,b[0]+c1*ds,b[3]-r0*dt]


def seamless_repeat(image,homography,patch,plane,texel):
    """Inferred colours and source indices from a seamless tile of the rectified sample patch.

    The patch is sampled on the plane at the finer of the atlas texel spacing and the photo's own
    pixel density there (nearest photo pixels, as the observations), cropped to a whole-period
    length and cross-faded in phase (tile_frame.seamless_tile), and repeated from its plane origin."""
    from aha3d.appearance.tile_frame import seamless_tile
    h,w=image.shape[:2];period=patch[2:]-patch[:2]
    corners,_=transform_points([[patch[0],patch[1]],[patch[2],patch[1]],[patch[2],patch[3]],[patch[0],patch[3]]],homography)
    area=.5*abs(sum(corners[k,0]*corners[(k+1)%4,1]-corners[(k+1)%4,0]*corners[k,1] for k in range(4)))
    density=math.sqrt(area/max(period[0]*period[1],1e-12))  # photo pixels per plane unit
    cols=min(1024,max(2,int(round(period[0]/texel[0])),int(round(period[0]*density))))
    rows=min(1024,max(2,int(round(period[1]/texel[1])),int(round(period[1]*density))))
    ps,pt=period[0]/cols,period[1]/rows
    s,t=np.meshgrid(patch[0]+(np.arange(cols)+.5)*ps,patch[3]-(np.arange(rows)+.5)*pt)  # row 0 = top (high t), as the atlas
    raw,valid=transform_points(np.stack([s,t],axis=-1),homography)
    if not valid.all():raise ValueError('Rectified sample patch contains invalid source pixels')
    idx=np.floor(raw).astype(np.int32);idx[...,0]=np.clip(idx[...,0],0,w-1);idx[...,1]=np.clip(idx[...,1],0,h-1)
    raster=image[idx[...,1],idx[...,0]]
    tile,info=seamless_tile(raster[...,:3])
    s0=patch[0]+info['x0']*ps;t_top=patch[3]-info['y0']*pt
    col=np.clip(np.floor(np.mod(plane[...,0]-s0,info['lx']*ps)/ps).astype(int),0,info['lx']-1)
    row=np.clip(np.floor(np.mod(t_top-plane[...,1],info['ly']*pt)/pt).astype(int),0,info['ly']-1)
    colors=np.concatenate([tile[row,col],np.ones(row.shape+(image.shape[2]-3,))],-1) if image.shape[2]>3 else tile[row,col]
    return colors.astype(image.dtype),idx[info['y0']+row,info['x0']+col],raw,dict(info,texel=[float(ps),float(pt)],tile_texels=[cols,rows])


def complete_atlas(image,homography,bounds,spec,allowed=None,min_patch_allowed=.9,edge_margin=None,seamless=True):
    """Top-left RGBA arrays; integer input is normalized to floating point [0, 1].

    Observations copy nearest source samples exactly after integer normalization, from the
    annotated surface shrunk by `edge_margin` photo pixels (default tile_frame.edge_margin_px;
    0 disables). `allowed` (texture guards: a top-left boolean source mask at any resolution)
    additionally excludes photo pixels of other objects from the observations; the sample patch
    must be at least `min_patch_allowed` inside it. seamless: the repeated tile is cropped to a
    whole period and cross-faded in phase (seamless_repeat); otherwise the rectified sample patch
    repeats as it is.

    auto_region (spec['auto_region'], the operation's choice) repeats the largest
    clean, well-resolved and evenly lit observed rectangle (tile_frame.even_light: no sun patch,
    glare, cast shadow or clipped pixel) instead of the proposed sample patch when it is larger.
    """
    validate_completion_spec(spec);image=np.asarray(image);h,w=image.shape[:2]
    auto_region=spec.get('auto_region',False)
    if image.ndim!=3 or image.shape[2]!=4:raise ValueError('Source image must have RGBA channels')
    if np.issubdtype(image.dtype,np.integer):
        if np.any(image<0):raise ValueError('Integer source pixels must be nonnegative')
        image=image.astype(np.float32)/np.iinfo(image.dtype).max
    if spec['sample_patch'][2]>w or spec['sample_patch'][3]>h:raise ValueError('sample patch exceeds source raster')
    # Verify the declared clean patch, not merely the inscribed subset used for repeating.
    x0,y0,x1,y1=spec['sample_patch'];sx,sy=np.meshgrid(np.linspace(x0+.5,x1-.5,32),np.linspace(y0+.5,y1-.5,32))
    if not observed_source(np.stack([sx,sy],axis=-1),spec,(w,h)).all():raise ValueError('sample patch overlaps an occluder or lies outside the annotated source surface')
    if allowed is not None:
        from aha3d.appearance.texture_guards import sample
        clean=float(sample(allowed,np.stack([sx,sy],axis=-1),(w,h)).mean())
        if clean<min_patch_allowed and not auto_region:raise ValueError('sample patch lies %.0f%% on other objects or outside the segmented surface'%(100*(1-clean)))
    b=np.asarray(bounds,float);extent=b[2:]-b[:2]
    if np.min(extent)<=0:raise ValueError('Planar atlas bounds must be nonempty')
    maximum=spec.get('atlas_resolution',1024);width=max(8,round(maximum*extent[0]/max(extent)));height=max(8,round(maximum*extent[1]/max(extent)))
    s,t=np.meshgrid(b[0]+(np.arange(width)+.5)/width*extent[0],b[3]-(np.arange(height)+.5)/height*extent[1]);plane=np.stack([s,t],axis=-1)
    source,valid=transform_points(plane,homography)
    # Homography depth must face the camera; H is normalized by the Blender producer.
    depth=plane[...,0]*homography[2][0]+plane[...,1]*homography[2][1]+homography[2][2]
    from aha3d.appearance.tile_frame import edge_margin_px
    margin=edge_margin_px((w,h)) if edge_margin is None else int(edge_margin)
    if margin>0:
        region=source_region(spec,(w,h),margin)
        si=np.floor(np.nan_to_num(source,nan=-1.)).astype(np.int64);inside=(si[...,0]>=0)&(si[...,0]<w)&(si[...,1]>=0)&(si[...,1]<h)
        observed=valid&(depth>0)&inside&region[np.clip(si[...,1],0,h-1),np.clip(si[...,0],0,w-1)]
    else:
        observed=valid&(depth>0)&observed_source(source,spec,(w,h))
    unguarded=observed
    if allowed is not None:
        from aha3d.appearance.texture_guards import sample
        observed=observed&sample(allowed,source,(w,h))
    patch=rectified_patch(homography,spec['sample_patch']);period=patch[2:]-patch[:2]
    region=None
    if auto_region:
        from aha3d.appearance.texture_guards import sample
        from aha3d.appearance.tile_frame import even_light
        step=max(1,int(round(max(w,h)/1024)))  # broad lighting needs no more than ~1k px
        gx,gy=np.meshgrid(np.arange(0,w,step)+.5,np.arange(0,h,step)+.5)
        even=even_light(image[::step,::step,:3],observed_source(np.stack([gx,gy],axis=-1),spec,(w,h)))
        found=auto_patch(source,observed&sample(even,source,(w,h)),b,(width,height))
        if found is not None and np.prod(found[2:]-found[:2])>np.prod(period):
            region=dict(model_patch_area=float(np.prod(period)),area=float(np.prod(found[2:]-found[:2])),patch=found.tolist())
            patch=found;period=patch[2:]-patch[:2]
    tiling=None
    if seamless:
        inferred_colors,inferred_indices,raw,tiling=seamless_repeat(image,homography,patch,plane,extent/[width,height])
        if not observed_source(raw,spec,(w,h)).all():raise ValueError('Rectified sample patch contains invalid source pixels')
        indices=np.floor(np.nan_to_num(source,nan=0.)).astype(np.int32);indices[:,:,0]=np.clip(indices[:,:,0],0,w-1);indices[:,:,1]=np.clip(indices[:,:,1],0,h-1)
        indices=np.where(observed[...,None],indices,inferred_indices)
        atlas=np.where(observed[...,None],image[indices[:,:,1],indices[:,:,0]],inferred_colors)
        inferred_rgb = inferred_colors[..., :3].astype(np.float64)
    else:
        repeat=patch[:2]+np.mod(plane-patch[:2],period)
        inferred,valid_repeat=transform_points(repeat,homography)
        if not valid_repeat.all() or not observed_source(inferred,spec,(w,h)).all():raise ValueError('Rectified sample patch contains invalid source pixels')
        coordinates=np.where(observed[...,None],source,inferred)
        indices=np.floor(coordinates).astype(np.int32);indices[:,:,0]=np.clip(indices[:,:,0],0,w-1);indices[:,:,1]=np.clip(indices[:,:,1],0,h-1)
        atlas=image[indices[:,:,1],indices[:,:,0]].copy()
        inferred_idx = np.floor(inferred).astype(np.int32)
        inferred_idx[..., 0] = np.clip(inferred_idx[..., 0], 0, w-1)
        inferred_idx[..., 1] = np.clip(inferred_idx[..., 1], 0, h-1)
        inferred_rgb = image[inferred_idx[..., 1], inferred_idx[..., 0], :3].astype(np.float64)

    feathered_unknown_texels = 0
    if observed.any() and (~observed).any():
        from aha3d.appearance.delight import masked_blur

        # Extend the smooth color offset outward from the observations.
        band = max(8, min(32, min(height, width) // 8))
        dist = np.full(observed.shape, band + 1, dtype=np.int32)
        dist[observed] = 0
        reached = observed.copy()
        for step in range(1, band + 1):
            grown = reached.copy()
            grown[1:] |= reached[:-1]
            grown[:-1] |= reached[1:]
            grown[:, 1:] |= reached[:, :-1]
            grown[:, :-1] |= reached[:, 1:]
            ring = grown & ~reached
            if not ring.any():
                break
            dist[ring] = step
            reached = grown

        delta = atlas[..., :3].astype(np.float64) - inferred_rgb
        blur_r = max(2, band // 3)
        offset = np.stack([masked_blur(delta[..., c], observed, blur_r) for c in range(3)], axis=-1)
        in_band = (~observed) & (dist <= band)
        if in_band.any():
            weight = .5 * (1 + np.cos(np.pi * dist[in_band] / (band + 1.)))
            atlas[in_band, :3] = np.clip(
                atlas[in_band, :3].astype(np.float64) + weight[:, None] * offset[in_band], 0., 1.
            ).astype(atlas.dtype)

        # Soften high-frequency seams in the first unknown texel using its observed neighbors.
        adjacent = np.zeros_like(atlas)
        counts = np.zeros(observed.shape, dtype=float)
        for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            neighbor = np.roll(observed, (dy, dx), axis=(0, 1))
            values = np.roll(atlas, (dy, dx), axis=(0, 1))
            if dy > 0:
                neighbor[:dy] = False
            if dy < 0:
                neighbor[dy:] = False
            if dx > 0:
                neighbor[:, :dx] = False
            if dx < 0:
                neighbor[:, dx:] = False
            adjacent += values * neighbor[..., None]
            counts += neighbor
        edge = (~observed) & (counts > 0)
        atlas[edge] = .5 * atlas[edge] + .5 * adjacent[edge] / counts[edge, None]
        feathered_unknown_texels = int((in_band | edge).sum())
    return dict(atlas=atlas,observed=observed,completed=~observed,source_indices=indices,
        rectified_patch_bounds=patch.tolist(),atlas_bounds=b.tolist(),size=[width,height],
        observed_fraction=float(observed.mean()),feathered_unknown_texels=feathered_unknown_texels,
        guard_masked_texels=int((unguarded&~observed).sum()),edge_margin_px=margin,seamless=tiling,options=['auto_region'] if auto_region else [],auto_region=region)


PLANE_LAYER_TOLERANCE=0.003  # faces within 3 mm of a plane are one surface (decal layers, modeled inlays)


def choose_planar_faces(polygons,camera,layer_tolerance=0.,two_sided=False):
    """Largest unambiguous camera-facing coplanar cluster, keeping slab sides/back. layer_tolerance
    (metres) also merges parallel faces that close to the plane (thin modeled layers). two_sided: once the
    plane is chosen, parallel faces lying in it are selected whatever their winding (modeled pieces whose
    normals point away still render, since Blender draws both sides); faces off the plane (a slab's
    underside) stay rejected."""
    faces=[];total_area=0.;all_points=np.concatenate(polygons);eps=max(1e-5,float(np.linalg.norm(np.ptp(all_points,axis=0)))*1e-5,layer_tolerance)
    for index,points in enumerate(polygons):
        points=np.asarray(points,float);vector=np.cross(points,np.roll(points,-1,axis=0)).sum(axis=0)/2;area=np.linalg.norm(vector)
        total_area+=area
        if area<1e-12:continue
        normal=vector/area;center=points.mean(axis=0)
        if np.dot(normal,np.asarray(camera)-center)<=eps:continue
        if np.max(np.abs((points-center)@normal))>eps:continue
        faces.append(dict(index=index,normal=normal,center=center,area=area))
    groups=[]
    for face in faces:
        group=next((g for g in groups if np.dot(g['normal'],face['normal'])>.9999 and abs(np.dot(face['center']-g['origin'],g['normal']))<=eps),None)
        if group is None:group=dict(normal=face['normal'],origin=face['center'],area=0,selected=[]);groups.append(group)
        group['area']+=face['area'];group['selected'].append(face['index'])
    if not groups:raise ValueError('No camera-facing planar material surface')
    groups.sort(key=lambda x:x['area'],reverse=True);best=groups[0]
    if len(groups)>1 and groups[1]['area']>.8*best['area']:raise ValueError('Multiple ambiguous dominant planes; name one surface in a separate operation')
    if two_sided:
        chosen=set(best['selected'])
        for index,points in enumerate(polygons):
            if index in chosen:continue
            points=np.asarray(points,float);vector=np.cross(points,np.roll(points,-1,axis=0)).sum(axis=0)/2;area=np.linalg.norm(vector)
            if area<1e-12 or abs(np.dot(vector/area,best['normal']))<=.9999:continue
            if np.max(np.abs((points-best['origin'])@best['normal']))>eps:continue
            chosen.add(index);best['area']+=area
        best['selected']=sorted(chosen)
    n=best['normal'];up=np.array([0.,0.,1.])
    if abs(np.dot(up,n))>.9:up=np.array([0.,1.,0.])
    v=up-np.dot(up,n)*n;v/=np.linalg.norm(v);u=np.cross(v,n);origin=best['origin']
    selected_points=np.concatenate([polygons[i] for i in best['selected']]);coordinates=np.stack([(selected_points-origin)@u,(selected_points-origin)@v],axis=-1)
    bounds=np.r_[coordinates.min(axis=0),coordinates.max(axis=0)]
    return dict(origin=origin.tolist(),u=u.tolist(),v=v.tolist(),normal=n.tolist(),bounds=bounds.tolist(),selected=best['selected'],
        rejected=[i for i in range(len(polygons)) if i not in best['selected']],selected_area=float(best['area']),total_material_area=float(total_area),selected_material_area_fraction=float(best['area']/total_area),
        competing_facing_areas=[float(g['area']) for g in groups[1:]],plane_tolerance=eps)


def selected_surface_mask(polygons,frame,size):
    """Rasterized actual selected polygons, excluding atlas gaps from coverage counts."""
    width,height=size;mask=np.zeros((height,width),dtype=bool)
    origin=np.asarray(frame['origin']);u=np.asarray(frame['u']);v=np.asarray(frame['v']);b=frame['bounds']
    for vertices in polygons:
        delta=np.asarray(vertices)-origin
        points=np.stack([((delta@u)-b[0])/(b[2]-b[0])*width,(b[3]-(delta@v))/(b[3]-b[1])*height],axis=-1)
        x0,y0=np.maximum(0,np.floor(points.min(axis=0)).astype(int));x1,y1=np.minimum([width,height],np.ceil(points.max(axis=0)).astype(int))
        if x1<=x0 or y1<=y0:continue
        x,y=np.meshgrid(np.arange(x0,x1)+.5,np.arange(y0,y1)+.5)
        mask[y0:y1,x0:x1]|=inside_polygon(np.stack([x,y],axis=-1),points.tolist())
    return mask

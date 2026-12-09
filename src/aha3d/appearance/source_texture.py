"""Validation and projection math for opt-in source-photo materials."""
from collections import defaultdict
import math
from pathlib import Path


def validate_source_texture(value, source_image):
    if isinstance(value, dict) and 'scale' in value:
        raise ValueError('source_texture takes no scale: box_repeat tile sizes are measured by the program; omit scale')
    if not isinstance(value, dict) or set(value)-{'image','strength','bounds','authorization','baked_lighting','mapping','source_surface_polygon','occluder_polygons','sample_patch','atlas_resolution','delight','auto_region','whole_object','fill_bounds','fill_delight'}:
        raise ValueError('Unknown source_texture field')
    if 'delight' in value and (type(value['delight']) is not bool or value.get('mapping','camera') not in ('planar_complete','box_repeat')):
        raise ValueError('source_texture delight must be boolean and requires planar_complete or box_repeat')
    if 'whole_object' in value and (type(value['whole_object']) is not bool or value.get('mapping','camera')!='planar_complete'):
        raise ValueError('source_texture whole_object must be boolean and requires planar_complete')
    if 'auto_region' in value and (type(value['auto_region']) is not bool or value.get('mapping','camera') not in ('planar_complete','box_repeat')):
        raise ValueError('source_texture auto_region must be boolean and requires planar_complete or box_repeat')
    if 'fill_delight' in value and (type(value['fill_delight']) is not bool or value.get('mapping','camera')!='camera'):
        raise ValueError('source_texture fill_delight must be boolean and requires mapping=camera')
    if 'fill_bounds' in value:
        fill=value['fill_bounds']
        if value.get('mapping','camera')!='camera':raise ValueError('source_texture fill_bounds requires mapping=camera')
        if (not isinstance(fill,(list,tuple)) or len(fill)!=4
                or any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in fill)
                or fill[0]>=fill[2] or fill[1]>=fill[3]):
            raise ValueError('source_texture fill_bounds must be ordered normalized [umin,vmin,umax,vmax]')
    if not isinstance(value.get('image'), str) or not Path(value['image']).is_file() or Path(value['image']).resolve()!=Path(source_image).resolve():
        raise ValueError('source_texture image must be the recorded source_image')
    strength=value.get('strength')
    if type(strength) not in (int,float) or not math.isfinite(strength) or not 0<=strength<=1:
        raise ValueError('source_texture strength must be finite in [0,1]')
    for key in ('authorization','baked_lighting'):
        if not isinstance(value.get(key),str) or not value[key].strip():
            raise ValueError('source_texture requires '+key)
    mode=value.get('mapping','camera')
    if mode not in {'camera','box_repeat','planar_complete'}:raise ValueError('Unknown source_texture mapping')
    if mode=='planar_complete':
        from aha3d.appearance.texture_completion import validate_completion_spec
        validate_completion_spec(value)
        if 'bounds' in value:raise ValueError('planar_complete uses source pixel polygons and sample_patch, not bounds')
    elif any(k in value for k in ('source_surface_polygon','occluder_polygons','sample_patch','atlas_resolution')):
        raise ValueError('Planar completion fields require mapping=planar_complete')
    # box_repeat tile sizes are measured from the crop on the 3D surface (box_repeat_swatch).
    if mode=='box_repeat' and 'bounds' not in value:raise ValueError('box_repeat requires explicit source crop bounds')
    bounds=value.get('bounds',[0,0,1,1])
    if (not isinstance(bounds,(list,tuple)) or len(bounds)!=4
            or any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in bounds)
            or bounds[0]>=bounds[2] or bounds[1]>=bounds[3]):
        raise ValueError('source_texture bounds must be ordered normalized [umin,vmin,umax,vmax]')


def project_point(point, world_to_clip, bounds=(0,0,1,1)):
    """Project a world point to bottom-left normalized source raster and clip w."""
    p=(*point,1)
    clip=[sum(a*b for a,b in zip(row,p)) for row in world_to_clip]
    if clip[3]<=0:return None
    u,v=(.5*(clip[i]/clip[3]+1) for i in (0,1))
    if not bounds[0]<=u<=bounds[2] or not bounds[1]<=v<=bounds[3]:return None
    return u,v,clip[3]


def silhouette_keep_mask(distance, radius=1, feather=1):
    """Suppress projected color near depth jumps and fade it in outside the core band."""
    import numpy as np

    h, w = distance.shape
    padded = np.pad(distance, radius, mode='edge')
    shifts = [padded[y:y+h, x:x+w] for y in range(2 * radius + 1) for x in range(2 * radius + 1)]
    spread = np.max(shifts, axis=0) - np.min(shifts, axis=0)
    core = spread > np.maximum(.03, .02 * distance)
    keep = np.ones((h, w), dtype=np.float32)
    keep[core] = 0.
    if feather > 0 and core.any():
        reached = core
        for step in range(1, feather + 1):
            grown = reached.copy()
            grown[1:] |= reached[:-1]
            grown[:-1] |= reached[1:]
            grown[:, 1:] |= reached[:, :-1]
            grown[:, :-1] |= reached[:, 1:]
            keep[grown & ~reached] = step / (feather + 1.)
            reached = grown
    return keep


def assert_unchanged(before, after):
    changes=[key for key in sorted(set(before)|set(after)) if before.get(key)!=after.get(key)]
    if changes:raise ValueError('Material-only invariant changed: '+', '.join(changes))
    return True


def validate_raster_aspect(image_size, render_size):
    """Pixel aspect calibrates projection, never the raw source-image raster ratio."""
    if min(*image_size,*render_size)<=0 or abs(image_size[0]/image_size[1]-render_size[0]/render_size[1])>.01:
        raise ValueError('Source raster aspect does not match calibrated render raster')
    return True


def blend_srgb_with_linear_base(source, base, strength, source_is_srgb=True):
    """Blend source pixels and Principled's linear constant, return sRGB texture pixels."""
    import numpy as np
    source=np.asarray(source)
    linear=np.where(source<=.04045,source/12.92,((source+.055)/1.055)**2.4) if source_is_srgb else source
    mixed=np.maximum(0,strength*linear+(1-strength)*np.asarray(base))
    return np.where(mixed<=.0031308,12.92*mixed,1.055*mixed**(1/2.4)-.055)


def crop_pixel_bounds(image_size,bounds):
    """Use only whole source pixels inside normalized bottom-left crop bounds."""
    w,h=image_size
    x0,y0,x1,y1=math.ceil(w*bounds[0]),math.ceil(h*bounds[1]),math.floor(w*bounds[2]),math.floor(h*bounds[3])
    if x1-x0<2 or y1-y0<2:raise ValueError('Source crop must contain at least 2x2 whole pixels')
    return x0,y0,x1,y1


def box_repeat_uv(point,normal,tile_uv,axes,rotation=0.,source_axis=None):
    """Dominant-world-normal planar UV of a box_repeat swatch; the render shader evaluates the same
    mapping, so renders and the glTF export agree. tile_uv = [su, sv]: world size of the swatch's
    columns and rows; axes = family_axes: per face family (dominant normal X, Y, Z) the world axes
    of the columns and rows, which keep the photographed direction on every face. On the family the
    swatch was taken from (source_axis) the swatch was cut along a frame rotated by `rotation`
    (radians, about the face normal, from axes[source_axis][0] toward [1]); the same rotation maps
    it back, so the pattern keeps its photographed direction."""
    axis,_=box_axes(normal)
    u,v=axes[axis]
    cu,cv=point[u],point[v]
    if rotation and axis==source_axis:
        c,s_=math.cos(rotation),math.sin(rotation)
        cu,cv=c*cu+s_*cv,-s_*cu+c*cv
    return cu/tile_uv[0],cv/tile_uv[1]


def family_axes(axis,i,j):
    """World axes (U, V) of a swatch's columns and rows on each face family (dominant normal X, Y, Z).

    The swatch was taken on a face with normal `axis`, its columns along world axis i and rows along
    j. A direction is kept wherever a face contains it: the source family uses (i, j); the family
    with normal i keeps the rows along j and puts the columns along `axis`; the family with normal j
    keeps the columns along i and puts the rows along `axis`. Stripes along j on a bed top therefore
    stay along j on the bed's sides instead of turning 90 degrees."""
    if len({axis,i,j})!=3:raise ValueError('family_axes needs three distinct world axes')
    pairs={axis:(i,j),i:(axis,j),j:(i,axis)}
    return [list(pairs[k]) for k in range(3)]


def box_axes(normal):
    """Dominant world axis of a normal (first maximum wins ties) and its two texture axes (u, v)."""
    axis=max(range(3),key=lambda i:abs(normal[i]))
    return axis,((1,2),(0,2),(0,1))[axis]


def phase_tile(tile,shift_rows,shift_cols):
    """Periodic tile shifted by fractional texels (linear interpolation with wrap-around):
    out[r, c] = tile[r - shift_rows, c - shift_cols]."""
    import numpy as np
    out=np.asarray(tile,dtype=np.float64)
    for axis,shift in ((0,shift_rows),(1,shift_cols)):
        whole=int(np.floor(shift));frac=float(shift-whole)
        rolled=np.roll(out,whole,axis=axis)
        out=(1-frac)*rolled+frac*np.roll(rolled,1,axis=axis)
    return out


RECTIFY_MAX_SIDE=1024
RECTIFY_MIN_FACING=.15
RECTIFY_MAX_PLANE_RMS=.02        # metres, and at most RECTIFY_MAX_PLANE_RELATIVE of the footprint's size
RECTIFY_MAX_PLANE_RELATIVE=.03   # of sqrt(footprint area): a small crop on a round bowl is not a plane
RECTIFY_MIN_SIDE=16              # texels; a thinner rectified tile carries no pattern direction
RECTIFY_ORIENTED_COHERENCE=.3    # a pattern this directional is cut along its own direction
RECTIFY_ROTATION_GAIN=1.1        # otherwise rotate the cut frame only when it holds this much more area
RECTIFY_ROTATION_STEP_DEG=1.


def _plane(points):
    import numpy as np
    points=np.asarray(points,dtype=float)
    center=points.mean(0)
    _,singular,vt=np.linalg.svd(points-center)
    return center,vt[2],float(singular[2]/math.sqrt(len(points)))


def inscribed_rectangle(quad,steps=40):
    """Largest centred axis-aligned rectangle with the bounding-box aspect inside a convex quad."""
    import numpy as np
    quad=np.asarray(quad,dtype=float);center=quad.mean(0);half=(quad.max(0)-quad.min(0))/2
    def inside(scale):
        corners=center+half*scale*np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
        sign=None
        for k in range(4):
            a,b=quad[k],quad[(k+1)%4];edge=b-a
            cross=edge[0]*(corners[:,1]-a[1])-edge[1]*(corners[:,0]-a[0])
            if sign is None:sign=1 if (edge[0]*(center[1]-a[1])-edge[1]*(center[0]-a[0]))>=0 else -1
            if np.any(sign*cross<-1e-12):return False
        return True
    lo,hi=0.,1.
    for _ in range(steps):
        mid=(lo+hi)/2
        lo,hi=(mid,hi) if inside(mid) else (lo,mid)
    if lo<=0:raise ValueError('crop footprint on the surface is degenerate')
    return [*(center-half*lo),*(center+half*lo)]


def bilinear(pixels,x,y):
    """Sample HxWxC pixels at float pixel-centre coordinates (x right, y = row index), clamped."""
    import numpy as np
    h,w=pixels.shape[:2]
    x=np.clip(x,0,w-1);y=np.clip(y,0,h-1)
    x0=np.floor(x).astype(int);y0=np.floor(y).astype(int);x1=np.minimum(x0+1,w-1);y1=np.minimum(y0+1,h-1)
    fx=(x-x0)[...,None];fy=(y-y0)[...,None]
    top=pixels[y0,x0]*(1-fx)+pixels[y0,x1]*fx;bottom=pixels[y1,x0]*(1-fx)+pixels[y1,x1]*fx
    return top*(1-fy)+bottom*fy


def rectify_box_crop(pixels,world_to_clip,origin,bounds,points,max_side=RECTIFY_MAX_SIDE,seamless=True,surface=None):
    """Resample a box_repeat crop onto the world plane it shows, in box_repeat texture axes.

    pixels: HxWxC source raster with row 0 at the BOTTOM (Blender order); bounds: normalized
    bottom-left crop [u0,v0,u1,v1]; points: world hits of camera rays inside the crop on one
    surface. The patch covers the largest axis-aligned (box-axis) rectangle inside the crop's
    footprint on the fitted plane, at the source pixel density there. The rectangle's frame may be
    rotated about the normal (|rotation| <= 45 degrees from the box axes): a clearly oriented
    pattern (stripes, grain; coherence >= RECTIFY_ORIENTED_COHERENCE) is cut with its direction
    along a tile axis, so repeated tiles continue it across their seams; a pattern without a clear
    direction is cut along the frame that holds RECTIFY_ROTATION_GAIN more area, if any.
    box_repeat_uv rotates the mapping back by the same angle. Columns run along the frame's first
    axis and rows (bottom to top) along its second, phased so that texture coordinate frac(X/size)
    shows frame position X: the photographed area lands where it was photographed and repeats
    elsewhere. seamless: the rectified raster is first cropped and cross-faded into a seamless tile
    (tile_frame.seamless_tile: whole-period length, in-phase cross-fade); the tile's world
    rectangle and size follow the crop. Raises ValueError when the crop is not one plane (e.g. a curved
    cushion or bowl), is seen at a grazing angle, or rectifies to a tile thinner than RECTIFY_MIN_SIDE;
    the caller then uses the crop as photographed.

    With auto_region, the caller supplies a surface mask of evenly lit target pixels and their
    camera distances. The cut can then grow to the largest clean, well-resolved rectangle."""
    import numpy as np
    from aha3d.appearance.tile_frame import align_rotation,dominant_orientation,erode,max_rectangle
    pixels=np.asarray(pixels,dtype=np.float32);matrix=np.asarray(world_to_clip,dtype=float);origin=np.asarray(origin,dtype=float)
    if len(points)<4:raise ValueError('fewer than 4 crop rays hit one surface')
    center,normal,rms=_plane(points)
    if np.dot(normal,origin-center)<0:normal=-normal
    if rms>RECTIFY_MAX_PLANE_RMS:raise ValueError('crop rays do not land on one plane (rms %.3f m)'%rms)
    view=(origin-center)/np.linalg.norm(origin-center);facing=float(abs(np.dot(normal,view)))
    if facing<RECTIFY_MIN_FACING:raise ValueError('crop surface is seen at a grazing angle (facing %.2f)'%facing)
    inverse=np.linalg.inv(matrix);corners=[]
    for u,v in ((bounds[0],bounds[1]),(bounds[2],bounds[1]),(bounds[2],bounds[3]),(bounds[0],bounds[3])):
        p=inverse@np.array([2*u-1,2*v-1,0,1.]);ray=p[:3]/p[3]-origin
        denominator=float(np.dot(normal,ray))
        if abs(denominator)<1e-9:raise ValueError('crop corner ray is parallel to the surface')
        t=float(np.dot(normal,center-origin))/denominator
        if t<=0:raise ValueError('crop corner ray misses the surface')
        corners.append(origin+t*ray)
    corners=np.array(corners);axis,(i,j)=box_axes(normal)
    quad=corners[:,[i,j]]
    area=.5*abs(sum(quad[k,0]*quad[(k+1)%4,1]-quad[(k+1)%4,0]*quad[k,1] for k in range(4)))
    if rms>RECTIFY_MAX_PLANE_RELATIVE*math.sqrt(area):
        raise ValueError('crop rays do not land on one plane (rms %.4f m over a %.3f m footprint)'%(rms,math.sqrt(area)))
    # Cut frame: rotation r about the normal, s = cos r * p_i + sin r * p_j, t = -sin r * p_i + cos r * p_j.
    def frame(r):
        c,s_=math.cos(r),math.sin(r)
        q=quad@np.array([[c,-s_],[s_,c]])
        rect=inscribed_rectangle(q)
        return (rect[2]-rect[0])*(rect[3]-rect[1]),rect
    h,w=pixels.shape[:2];crop=(bounds[2]-bounds[0])*w*(bounds[3]-bounds[1])*h
    density=math.sqrt(crop/area)
    def sample(frame_s,frame_t,r):
        cr,sr=math.cos(r),math.sin(r)
        grid_s,grid_t=np.meshgrid(frame_s,frame_t)
        grid_u,grid_v=cr*grid_s-sr*grid_t,sr*grid_s+cr*grid_t  # back to the box axes i, j
        world=np.empty(grid_u.shape+(3,));world[...,i]=grid_u;world[...,j]=grid_v
        world[...,axis]=center[axis]-(normal[i]*(grid_u-center[i])+normal[j]*(grid_v-center[j]))/normal[axis]
        clip=np.concatenate([world,np.ones(world.shape[:2]+(1,))],-1)@matrix.T
        if np.any(clip[...,3]<=0):raise ValueError('rectified patch reaches behind the camera')
        u=.5*(clip[...,0]/clip[...,3]+1);v=.5*(clip[...,1]/clip[...,3]+1)
        return bilinear(pixels,u*w-.5,v*h-.5)
    def to_world(fs,ft,r):
        c,s_=math.cos(r),math.sin(r);pu,pv=c*fs-s_*ft,s_*fs+c*ft
        world=np.empty(np.shape(fs)+(3,));world[...,i]=pu;world[...,j]=pv
        world[...,axis]=center[axis]-(normal[i]*(pu-center[i])+normal[j]*(pv-center[j]))/normal[axis]
        return world
    def surface_rectangle(r,cells=192,tolerance=.02,min_density=.25):
        # every visible pixel of the target that lies on this plane, in the cut frame
        mask=np.asarray(surface['mask'],bool);distance=np.asarray(surface['distance'],float);mh,mw=mask.shape
        rows_,cols_=np.nonzero(mask)
        if len(rows_)<16:return None
        uu=(cols_+.5)/mw;vv=1-(rows_+.5)/mh
        ndc=np.stack([2*uu-1,2*vv-1,np.zeros_like(uu),np.ones_like(uu)],-1)@inverse.T
        rays=ndc[:,:3]/ndc[:,3:]-origin;den=rays@normal;ok=np.abs(den)>1e-9
        tt=np.where(ok,np.dot(center-origin,normal)/np.where(ok,den,1),-1.)
        hits=origin+tt[:,None]*rays;along=np.linalg.norm(hits-origin,axis=1)
        ok&=(tt>0)&(np.abs(distance[rows_,cols_]-along)<tolerance+.01*along)
        if ok.sum()<16:return None
        c,s_=math.cos(r),math.sin(r);pu,pv=hits[ok][:,i],hits[ok][:,j]
        fs,ft=c*pu+s_*pv,-s_*pu+c*pv
        lo=np.array([fs.min(),ft.min()]);hi=np.array([fs.max(),ft.max()]);step=float(max(hi-lo))/cells
        if step<=0:return None
        gs=lo[0]+(np.arange(int(np.ceil((hi[0]-lo[0])/step))+1)+.5)*step;gt=lo[1]+(np.arange(int(np.ceil((hi[1]-lo[1])/step))+1)+.5)*step
        GS,GT=np.meshgrid(gs,gt);world=to_world(GS,GT,r)
        clip=np.concatenate([world,np.ones(world.shape[:2]+(1,))],-1)@matrix.T;front=clip[...,3]>1e-6
        u=.5*(clip[...,0]/np.where(front,clip[...,3],1)+1);v=.5*(clip[...,1]/np.where(front,clip[...,3],1)+1)
        inside=front&(u>=0)&(u<1)&(v>=0)&(v<1)
        mc=np.clip((u*mw).astype(int),0,mw-1);mr=np.clip(((1-v)*mh).astype(int),0,mh-1)
        reach=np.linalg.norm(world-origin,axis=-1)
        valid=inside&mask[mr,mc]&(np.abs(distance[mr,mc]-reach)<tolerance+.01*reach)
        if valid.sum()<16:return None
        # areal photo density ~ cos(view angle)/distance^2; keep cells at least min_density of the sharpest
        rel=np.abs((origin-world)@normal)/reach**3
        valid&=rel>=min_density*np.percentile(rel[valid],90)
        cut=max_rectangle(erode(valid,1))
        if cut is None:return None
        r0,c0,r1,c1=cut
        return [lo[0]+c0*step,lo[1]+r0*step,lo[0]+c1*step,lo[1]+r1*step]
    def grid(rect,limit):
        size=np.array([rect[2]-rect[0],rect[3]-rect[1]]);shape=np.maximum(np.round(size*density),2)
        if shape.max()>limit:shape=np.maximum(np.round(shape*limit/shape.max()),2)
        return size,int(shape[0]),int(shape[1])
    # The cut frame follows the pattern: a clearly oriented pattern (stripes, grain) is cut with its
    # direction along a tile axis so repeated tiles continue it at the seams; only a pattern with no
    # clear direction (weave, speckle) is cut along the frame that holds the largest tile.
    plain=frame(0.)
    psize,pcols,prows=grid(plain[1],256)
    angle,coherence=dominant_orientation(sample(plain[1][0]+(np.arange(pcols)+.5)/pcols*psize[0],
                                                plain[1][1]+(np.arange(prows)+.5)/prows*psize[1],0.))
    if coherence>=RECTIFY_ORIENTED_COHERENCE:
        rotation=align_rotation(angle)
        if abs(math.degrees(rotation))<RECTIFY_ROTATION_STEP_DEG:rotation=0.
        rule='pattern direction'
    else:
        best_area,rotation=plain[0],0.
        for degree in np.arange(-45.,45.,RECTIFY_ROTATION_STEP_DEG):
            candidate=frame(math.radians(degree))
            if candidate[0]>best_area:best_area,rotation=candidate[0],math.radians(degree)
        if best_area<RECTIFY_ROTATION_GAIN*plain[0]:rotation=0.
        rule='largest tile'
    x0,y0,x1,y1=frame(rotation)[1]
    region=None
    if surface is not None:
        found=surface_rectangle(rotation)
        if found and (found[2]-found[0])*(found[3]-found[1])>(x1-x0)*(y1-y0):
            region=dict(model_crop_area_m2=float((x1-x0)*(y1-y0)),area_m2=float((found[2]-found[0])*(found[3]-found[1])))
            x0,y0,x1,y1=found
    size,cols,rows=grid((x0,y0,x1,y1),max_side)
    if min(cols,rows)<RECTIFY_MIN_SIDE:
        raise ValueError('rectified tile is only %dx%d texels; too thin to keep the pattern direction'%(cols,rows))
    # Unphased raster: column k shows u = x0+(k+.5)/cols*size_u, row j (bottom first) v likewise.
    raster=sample(x0+(np.arange(cols)+.5)/cols*size[0],y0+(np.arange(rows)+.5)/rows*size[1],rotation)
    tiling=None
    if seamless:
        from aha3d.appearance.tile_frame import seamless_tile
        tile,tiling=seamless_tile(raster[...,:3])
        if tiling['applied']:
            x0,y0=x0+tiling['x0']/cols*size[0],y0+tiling['y0']/rows*size[1]
            size=np.array([tiling['lx']/cols*size[0],tiling['ly']/rows*size[1]]);cols,rows=tiling['lx'],tiling['ly']
            raster=np.concatenate([tile,np.ones(tile.shape[:2]+(raster.shape[2]-3,))],-1) if raster.shape[2]>3 else tile
    # Phase: texel column c shows world u with frac(u/size_u) = (c+.5)/cols (rows likewise). A
    # seamless tile wraps continuously, so it is shifted by interpolation; a plain crop is resampled.
    if tiling and tiling['applied']:
        patch=phase_tile(raster,np.mod(y0/size[1],1)*rows,np.mod(x0/size[0],1)*cols).astype(np.float32)
    else:
        tu=(np.arange(cols)+.5)/cols;tv=(np.arange(rows)+.5)/rows
        patch=sample(x0+np.mod(tu*size[0]-x0,size[0]),y0+np.mod(tv*size[1]-y0,size[1]),rotation).astype(np.float32)
    return patch,dict(rectified=True,tile_uv=[float(size[0]),float(size[1])],family_axes=family_axes(int(axis),int(i),int(j)),
        axis=int(axis),rotation=float(rotation),rotation_deg=float(math.degrees(rotation)),rotation_rule=rule,
        pattern_angle_deg=float(math.degrees(angle)),pattern_coherence=float(coherence),options=['auto_region'] if surface is not None else [],auto_region=region,
        texture_axes=[int(i),int(j)],facing=facing,plane_rms_m=rms,
        normal=[float(n) for n in normal],patch_size=[cols,rows],world_rectangle=[float(x0),float(y0),float(x0+size[0]),float(y0+size[1])],
        source_pixels_per_unit=float(density),footprint_area=float(area),seamless=tiling)


MATERIAL_SURFACE_TYPES=frozenset({'MESH','CURVE','SURFACE','FONT','META'})
# Exterior-view planes added behind see-through glass (appearance transparency): appearance
# content, excluded from geometry/camera invariance and reported with their own checks.
EXTERIOR_LAYER='appearance_exterior_layer'


def material_children(objects):
    """Outgoing parent-child and collection-instance links for material ownership."""
    children = defaultdict(set)
    for name, entry in objects.items():
        if entry.get('parent'):
            children[entry['parent']].add(name)
        children[name].update(entry.get('instance_objects', ()))
    return children


def material_subtree(children, names):
    seen, pending = set(), list(names)
    while pending:
        name = pending.pop()
        if name not in seen:
            seen.add(name)
            pending.extend(children.get(name, ()))
    return seen


class SharedMaterialOwnersError(ValueError):
    pass


def check_material_owners(children, scene_entries, selected, targets, *, owners=None):
    """Reject any path to a target that does not pass through a selected object."""
    selected = set(selected)
    targets = set(targets)
    conflicts = set()

    def visit(name, covered, path):
        if name in path:
            raise ValueError('Cyclic instance graph: ' + name)
        covered = covered or name in selected
        path = (*path, name)
        if name in targets:
            if not covered:
                conflicts.add('/'.join(path))
            if owners is not None:
                owners.setdefault(name, set()).add(path[0])
        for child in children.get(name, ()):
            visit(child, covered, path)

    for name in scene_entries:
        visit(name, False, ())
    if conflicts:
        raise SharedMaterialOwnersError('Material slot definition also occurs under unselected roots: '
                                        + ', '.join(sorted(conflicts)))


def resolve_material_names(objects, scene_entries, selected_roots, material, *, owners=None, children=None):
    """Resolve named slots and optionally collect the scene entries that reach them."""
    selected = set(selected_roots)
    if not selected or selected - objects.keys():
        raise ValueError('Unknown or empty material roots: ' + str(sorted(selected - objects.keys())))
    if children is None:
        children = material_children(objects)
    targets = {name for name in material_subtree(children, selected)
               if objects[name].get('type') in MATERIAL_SURFACE_TYPES and material in objects[name].get('materials', ())}
    if not targets:
        raise ValueError('No named material slots matched: ' + str(sorted(selected)) + ' / ' + material)
    check_material_owners(children, scene_entries, selected, targets, owners=owners)
    return sorted(targets)

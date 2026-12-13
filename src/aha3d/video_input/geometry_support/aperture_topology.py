"""Restricted composite soffit surface ownership; no plane or dimension edits."""
import numpy as np


def area(poly):
    p=np.asarray(poly,float)
    return abs(float(np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))))/2


def subtract_convex(subject, clip, tolerance=1e-9):
    """Partition subject minus convex clip into convex polygons, preserving winding."""
    remaining=np.asarray(subject,float)
    clip=np.asarray(clip,float)
    signed=np.sum(clip[:,0]*np.roll(clip[:,1],-1)-clip[:,1]*np.roll(clip[:,0],-1))
    if signed<0:clip=clip[::-1]
    pieces=[]
    for a,b in zip(clip,np.roll(clip,-1,axis=0)):
        if len(remaining)<3:break
        delta=b-a
        def distance(p):return delta[0]*(p[1]-a[1])-delta[1]*(p[0]-a[0])
        inside=[];outside=[]
        for p,q in zip(remaining,np.roll(remaining,-1,axis=0)):
            dp,dq=distance(p),distance(q)
            if dp>=0:inside.append(p)
            if dp<=0:outside.append(p)
            if (dp<0<dq) or (dq<0<dp):
                intersection=p+(q-p)*(dp/(dp-dq))
                inside.append(intersection);outside.append(intersection)
        if len(outside)>=3 and area(outside)>tolerance:
            pieces.append(np.asarray(outside))
        remaining=np.asarray(inside)
    return pieces


def composite(container_vertices, container_faces, inset_vertices, inset_faces, *, tolerance=1e-5):
    """Keep container union exterior, assigning its shared underside to inset.

    Supported only when inset is completely inside a closed convex container,
    each has exactly one coplanar bottom face, and the inset bottom is convex.
    Returns explicit arrays; no content hashes or geometrical displacement.
    """
    c=np.asarray(container_vertices,float);s=np.asarray(inset_vertices,float)
    if (c.ndim!=2 or s.ndim!=2 or c.shape[1]!=3 or s.shape[1]!=3
            or not np.isfinite(c).all() or not np.isfinite(s).all()):
        raise ValueError('Invalid composite prism vertices')
    center=np.mean(c,axis=0)
    maximum=0.
    for face in container_faces:
        p=c[face];normal=np.cross(p[1]-p[0],p[2]-p[0])
        if np.linalg.norm(normal)<1e-10:raise ValueError('Degenerate composite container face')
        normal/=np.linalg.norm(normal)
        if (center-p[0])@normal>0:normal=-normal
        if np.max(np.abs((p-p[0])@normal))>tolerance:
            raise ValueError('Nonplanar composite container face')
        if np.max((c-p[0])@normal)>tolerance:
            raise ValueError('Composite container is not convex')
        maximum=max(maximum,float(np.max((s-p[0])@normal)))
    if maximum>tolerance:
        raise ValueError('Inset leaves the container prism; cannot preserve exterior union')
    bottom=float(np.min(c[:,2]))
    if abs(float(np.min(s[:,2]))-bottom)>tolerance:
        raise ValueError('Composite undersides are not coincident')
    cb=[i for i,f in enumerate(container_faces) if np.max(np.abs(c[f,2]-bottom))<=tolerance]
    sb=[i for i,f in enumerate(inset_faces) if np.max(np.abs(s[f,2]-bottom))<=tolerance]
    if len(cb)!=1 or len(sb)!=1:
        raise ValueError('Composite ownership needs one uncut underside on each prism')
    old=c[container_faces[cb[0]],:2];owned=s[inset_faces[sb[0]],:2]
    # Convex clipping requires a convex owned face (not merely a coplanar face).
    turns=[(b[0]-a[0])*(d[1]-b[1])-(b[1]-a[1])*(d[0]-b[0])
           for a,b,d in zip(owned,np.roll(owned,-1,axis=0),np.roll(owned,-2,axis=0))]
    if min(turns)<-tolerance and max(turns)>tolerance:
        raise ValueError('Inset underside must be convex')
    pieces=subtract_convex(old,owned)
    remainder=sum(area(p) for p in pieces)
    if abs(area(old)-area(owned)-remainder)>tolerance*max(1.,area(old)):
        raise ValueError('Composite underside area does not preserve the exterior union')
    vertices=c.tolist();faces=[list(f) for i,f in enumerate(container_faces) if i!=cb[0]]
    original_faces=[i for i in range(len(container_faces)) if i!=cb[0]]
    for polygon in pieces:
        face=[]
        for x,y in polygon:
            face.append(len(vertices));vertices.append([float(x),float(y),bottom])
        faces.append(face);original_faces.append(cb[0])
    # The inset underside retains its own native coordinates (no z snapping).
    inset_poly=s[inset_faces[sb[0]]].tolist()
    return dict(container_vertices=vertices,container_faces=faces,
        container_original_faces=original_faces,inset_vertices=inset_poly,
        inset_faces=[list(range(len(inset_poly)))],inset_original_faces=[sb[0]],
        audit=dict(container_underside_area=area(old),owned_underside_area=area(owned),
                   remainder_area=remainder,maximum_containment_error=maximum,
                   tolerance_scene_units=tolerance,policy='Same convex-prism exterior union; distinct underside ownership'))


def apply(shell, directives):
    """Blender-only, after Shell.finish. Record final mesh state after this call."""
    records=[];seen=set()
    for directive in directives:
        if set(directive)!={'container','inset','surface'} or directive['surface']!='underside':
            raise ValueError('Only explicitly declared composite underside ownership is supported')
        container,inset=directive['container'],directive['inset']
        if container==inset or {container,inset}&seen:
            raise ValueError('Composite ownership roots must be distinct and non-overlapping')
        seen.update((container,inset))
        if shell.parts[container]['kind']!='wall' or shell.parts[inset]['kind']!='ceiling':
            raise ValueError('Composite underside expects a wall container and ceiling inset')
        if len(shell.parts[container]['xy']) > 2:
            raise ValueError('Composite underside ownership is unsupported for polyline wall containers')
        if shell.openings.get(container):
            raise ValueError('Composite container cuts require a new ownership decomposition')
        # Restore canonical full prisms before applying this idempotent policy.
        from aha3d.video_input.shell_blender import set_mesh
        set_mesh(shell.meshes[container],shell.parts[container])
        set_mesh(shell.meshes[inset],shell.parts[inset])
        objects=[shell.meshes[container],shell.meshes[inset]]
        args=[]
        for obj in objects:
            args.extend(([list(v.co) for v in obj.data.vertices],[list(p.vertices) for p in obj.data.polygons]))
        result=composite(*args)
        for name,obj in zip(('container','inset'),objects):
            mesh=obj.data;materials=[p.material_index for p in mesh.polygons]
            mesh.clear_geometry();mesh.from_pydata(result[name+'_vertices'],[],result[name+'_faces']);mesh.update()
            uv=mesh.uv_layers.get('UVMap') or mesh.uv_layers.new(name='UVMap')
            for face,source in zip(mesh.polygons,result[name+'_original_faces']):
                face.material_index=materials[source]
                axis=max(range(3),key=lambda i:abs(face.normal[i]));axes=[i for i in range(3) if i!=axis]
                for loop in face.loop_indices:
                    co=mesh.vertices[mesh.loops[loop].vertex_index].co
                    uv.data[loop].uv=[co[i] for i in axes]
        records.append(dict(directive=directive,**result['audit']))
    return records

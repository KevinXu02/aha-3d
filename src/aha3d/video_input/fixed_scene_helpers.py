"""Fixed-video-only construction helpers and reversible diagnostic cutaways."""
from contextlib import contextmanager
import re
import bpy
import numpy as np
from mathutils import Matrix,Vector
from aha3d.blender import roomkit


class BoxFactory:
    """Retain the RoomKit cube/UV/modifiers without operators per primitive."""
    def __init__(self): self.template=None

    def __call__(self,name,location,dimensions,material=None,target=None,edge=.008,**semantics):
        unknown=set(semantics)-{'surface_role','semantic_class','instance_id','asset_id','support_id'}
        if unknown:raise TypeError('Unknown box keyword: '+', '.join(sorted(unknown)))
        dims=np.asarray(dimensions,float)
        if dims.shape!=(3,) or not np.isfinite(dims).all() or np.any(dims<=0):
            return roomkit.box(name,location,dimensions,material,target,edge,**semantics)
        if self.template is None:
            bpy.ops.mesh.primitive_cube_add(size=1)
            template=bpy.context.object;self.template=template.data
            bpy.data.objects.remove(template,do_unlink=True)
            self.vertices=np.array([v.co[:] for v in self.template.vertices])
        mesh=self.template.copy();mesh.vertices.foreach_set('co',(self.vertices*dims).ravel());mesh.update()
        obj=bpy.data.objects.new(name,mesh);(target or bpy.context.collection).objects.link(obj)
        obj.matrix_world=Matrix.Translation(Vector(location))
        for selected in bpy.context.selected_objects:selected.select_set(False)
        obj.select_set(True);bpy.context.view_layer.objects.active=obj
        if material:mesh.materials.append(material)
        if edge:
            modifier=obj.modifiers.new('Edge radius','BEVEL');modifier.width=edge;modifier.segments=3
            obj.modifiers.new('Face normals','WEIGHTED_NORMAL')
        if semantics.get('surface_role') is not None:
            from aha3d.blender.semantics import tag_surface
            tag_surface(obj,semantics['surface_role'])
        if semantics.get('semantic_class') is not None:
            from aha3d.blender.semantics import tag_root
            obj=tag_root(obj,semantics['semantic_class'],semantics.get('instance_id'),semantics.get('asset_id'),semantics.get('support_id'))
        return obj


def static_world(obj):
    """Fresh authoring roots need no dependency-graph flush for every child."""
    if obj.constraints or obj.animation_data:
        bpy.context.view_layer.update();return obj.matrix_world.copy()
    matrix=obj.matrix_basis.copy()
    return static_world(obj.parent)@obj.matrix_parent_inverse@matrix if obj.parent else matrix


def attach(obj,parent):
    # Preserve the original behavior for existing hierarchies/animated objects.
    if obj.parent or obj.constraints or obj.animation_data:
        bpy.context.view_layer.update();matrix=parent.matrix_world.copy()
    else:matrix=static_world(parent)
    obj.parent=parent;obj.matrix_parent_inverse=matrix.inverted()
    return obj


def semantic_class(obj):
    while obj:
        if obj.get('semantic_class'):return str(obj['semantic_class']).lower()
        obj=obj.parent
    return ''


@contextmanager
def cutaway(scene,label,location,target):
    """Hide architectural occluders only for probes; source scenes/stills stay intact."""
    records=[]
    for obj in scene.objects:
        if obj.type not in ('MESH','CURVE','SURFACE','META','FONT'):continue
        kind=semantic_class(obj)
        parts=set(re.findall('[a-z]+',kind))
        if not parts.intersection({'architecture','architectural','wall','walls','floor','ceiling','ceil','roof','window','windows','door','doors','curtain','blind','blinds','envelope','room'}):continue
        points=np.array([obj.matrix_world@Vector(p) for p in obj.bound_box])
        records.append((obj,points.min(0),points.max(0),kind))
    if not records:
        yield [];return
    low=np.min([r[1] for r in records],axis=0);high=np.max([r[2] for r in records],axis=0)
    centre=(low+high)/2;direction=np.array(location,float)-np.array(target,float)
    direction/=max(np.linalg.norm(direction),1e-9)
    changed=[]
    for obj,lo,hi,kind in records:
        extent=hi-lo;point=(lo+hi)/2
        ceiling=(any(word in (obj.name+' '+kind).lower() for word in ('ceiling','roof')) or
            extent[2]<=.25 and point[2]>=high[2]-max(.2,.08*(high[2]-low[2])) and
            extent[0]*extent[1]>=.1*max(.1,(high[0]-low[0])*(high[1]-low[1])))
        # Facing architectural panels/parts are removed for an interior side
        # probe; semantic furniture remains present, even when touching a wall.
        local=np.ptp(np.array(obj.bound_box,float),axis=0);axis=int(np.argmin(local))
        normal=np.array(obj.matrix_world.to_3x3()@Vector(np.eye(3)[axis]))
        normal/=max(np.linalg.norm(normal),1e-9)
        front=(label!='plan' and abs(normal[2])<.5 and abs(normal@direction)>.2 and
               float((point-centre)@direction)>0)
        if ceiling or front:
            changed.append((obj,obj.hide_render));obj.hide_render=True
    try:yield [obj.name for obj,_ in changed]
    finally:
        for obj,prior in changed:obj.hide_render=prior

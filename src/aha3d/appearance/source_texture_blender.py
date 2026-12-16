"""Camera projection, render visibility and photo sampling for Blender tools."""
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

from aha3d.appearance.source_texture import blend_srgb_with_linear_base
from aha3d.io import write


def projection_matrix(scene,*,dg=None,cache=None):
    if cache is not None and 'source_projection' in cache:return cache['source_projection']
    if dg is None:dg=bpy.context.evaluated_depsgraph_get()
    camera=scene.camera.evaluated_get(dg)
    if camera.data.type!='PERSP':raise ValueError('Source texture requires the existing perspective camera')
    r=scene.render
    projection=camera.calc_matrix_camera(dg,x=r.resolution_x,y=r.resolution_y,
        scale_x=r.pixel_aspect_x,scale_y=r.pixel_aspect_y) @ camera.matrix_world.inverted()
    if cache is not None:cache['source_projection']=projection
    return projection


def instance_key(obj,transform):
    return obj.original.name,tuple(round(v,6) for row in transform for v in row)


def render_instance_visibility(scene,dg,*,roots=None):
    """Include instance-parent and collection-path visibility, not only source objects."""
    visible=set()
    def layer_walk(layer,enabled=True):
        enabled=enabled and not layer.exclude and not layer.collection.hide_render
        if enabled:visible.update(o.name for o in layer.collection.objects if not o.hide_render and o.visible_camera)
        for child in layer.children:layer_walk(child,enabled)
    layer_walk(bpy.context.view_layer.layer_collection)
    def collection_objects(collection):
        if collection.hide_render:return set()
        names={o.name for o in collection.objects if not o.hide_render and o.visible_camera}
        for child in collection.children:names.update(collection_objects(child))
        return names
    result={}
    for inst in dg.object_instances:
        obj=inst.object.original;parent=inst.parent.original if inst.parent else None
        allowed=not obj.hide_render and obj.visible_camera and inst.show_self
        if inst.is_instance and parent:
            allowed=allowed and parent.name in visible and not parent.hide_render and parent.visible_camera
            if parent.instance_collection:allowed=allowed and obj.name in collection_objects(parent.instance_collection)
        else:allowed=allowed and obj.name in visible
        key=instance_key(obj,inst.matrix_world)
        result[key]=allowed
        if roots is not None:
            roots[key]=top_root(parent if inst.is_instance and parent else obj)
    return result


def transparent_hit(obj,index):
    """Only clearly transparent/glass shaders pass through; ambiguous networks stay opaque."""
    mesh=obj.data
    if not hasattr(mesh,'polygons') or not 0<=index<len(mesh.polygons):return False
    i=mesh.polygons[index].material_index
    if i>=len(obj.material_slots) or not obj.material_slots[i].material:return False
    return clear_glass(obj.material_slots[i].material)


def clear_glass(mat):
    """Material-level test of transparent_hit: a clear glass/transparent surface rays pass through."""
    if not mat or not mat.use_nodes:return False
    nodes=mat.node_tree.nodes
    output=next((n for n in nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output),None)
    if not output or not output.inputs['Surface'].is_linked:return False
    shader=output.inputs['Surface'].links[0].from_node
    if shader.type in {'BSDF_GLASS','BSDF_TRANSPARENT'}:return True
    return (shader.type=='BSDF_PRINCIPLED' and not shader.inputs['Transmission Weight'].is_linked
        and shader.inputs['Transmission Weight'].default_value>=.95
        and not shader.inputs['Roughness'].is_linked and shader.inputs['Roughness'].default_value<=.15)


def first_visible_instance(scene,dg,origin,direction,visibility):
    """(location, world normal, instance key) of the first visible opaque surface, or None."""
    start=origin.copy()
    for _ in range(64):
        hit,loc,normal,index,obj,transform=scene.ray_cast(dg,start,direction)
        if not hit:return None
        key = instance_key(obj,transform)
        if visibility.get(key,False) and not transparent_hit(obj.evaluated_get(dg),index):
            return loc,normal,key
        start=loc+direction*1e-4
    return None


def top_root(obj):
    while obj.parent:obj=obj.parent
    return obj.name


def instance_roots(dg):
    """Top-level scene root of every rendered instance (the instancer for collection instances)."""
    return {instance_key(inst.object.original,inst.matrix_world):
            top_root(inst.parent.original if inst.is_instance and inst.parent else inst.object.original)
            for inst in dg.object_instances}


GEOMETRY_TYPES=('MESH','CURVE','SURFACE','FONT','META')


def instance_triangles(dg):
    """Per evaluated geometry instance: (instance, world-space vertices, triangles, triangle material
    indices). Each object's evaluated mesh is read once and shared by all of its instances."""
    meshes={}
    for inst in dg.object_instances:
        obj=inst.object
        if obj.type not in GEOMETRY_TYPES:continue
        if obj.name not in meshes:
            mesh=obj.to_mesh();mesh.calc_loop_triangles()
            co=np.empty(len(mesh.vertices)*3);mesh.vertices.foreach_get('co',co)
            tri=np.empty(len(mesh.loop_triangles)*3,dtype=np.int64);mesh.loop_triangles.foreach_get('vertices',tri)
            mat=np.empty(len(mesh.loop_triangles),dtype=np.int64);mesh.loop_triangles.foreach_get('material_index',mat)
            meshes[obj.name]=co.reshape(-1,3),tri.reshape(-1,3),mat
            obj.to_mesh_clear()
        co,tri,mat=meshes[obj.name]
        if len(tri):
            m=np.asarray(inst.matrix_world)
            yield inst,co@m[:3,:3].T+m[:3,3],tri,mat


def raycast_visibility(scene,w,h):
    """Reference implementation: one Python scene.ray_cast per pixel (slow, ~150k calls at 512 px).
    Returns bottom-row-first distance (0 = no hit), root index (-1 = no hit) and root names."""
    inv=projection_matrix(scene).inverted();origin=scene.camera.matrix_world.translation.copy()
    dg=bpy.context.evaluated_depsgraph_get();visibility=render_instance_visibility(scene,dg)
    roots=instance_roots(dg);names={};ids=np.full((h,w),-1,dtype=np.int32);distance=np.zeros((h,w),dtype=np.float32)
    for y in range(h):
        for x in range(w):
            p=inv@Vector((2*(x+.5)/w-1,2*(y+.5)/h-1,0,1));point=Vector(p[:3])/p.w
            hit=first_visible_instance(scene,dg,origin,(point-origin).normalized(),visibility)
            if hit is not None:
                distance[y,x]=(hit[0]-origin).length
                ids[y,x]=names.setdefault(roots.get(hit[2]),len(names))
    return distance,ids,[n for n,_ in sorted(names.items(),key=lambda kv:kv[1])]


def render_visibility(scene,w,h,out,key=None):
    """The same map from one Cycles render (GPU when the session's Cycles device is GPU).

    Every surface temporarily emits (distance to the camera, root index + 1) through a view-layer
    material override; 1 sample, pixel filter ~0, no bounces, transparent film (alpha 0 = no hit).
    Objects whose every material is clear glass (clear_glass, as transparent_hit) are hidden from
    camera rays, so rays continue behind them; render visibility matches render_instance_visibility.
    Returns None and a reason when a render cannot reproduce the ray-cast rules exactly: instanced
    geometry (its root is the instancer's) or a mesh mixing clear-glass and opaque materials.
    Every changed setting is restored; the scene is never saved here. key(obj) names the label per
    pixel (default: top-level root; obj.name gives individual objects)."""
    key=key or top_root
    dg=bpy.context.evaluated_depsgraph_get();instanced={}
    for inst in dg.object_instances:
        if not inst.is_instance:continue
        # Object Info's index is the instanced object's; it names the right root only when that
        # object's own root is the instancer's root (e.g. curves instancing their own geometry).
        original=inst.object.original;owner=key(inst.parent.original if inst.parent else original)
        if key(original)!=owner or instanced.setdefault(original.name,owner)!=owner:
            return None,'instance of %s under another root (%s)'%(original.name,owner)
    hidden=[obj for obj in scene.objects if obj.type=='LIGHT']  # ray casts never hit light emitters
    for obj in scene.objects:
        if obj.type!='MESH' or not len(obj.material_slots):continue
        flags=[clear_glass(slot.material) for slot in obj.material_slots]
        if all(flags):hidden.append(obj)
        elif any(flags):return None,'mesh mixes clear glass and opaque materials: '+obj.name
    names=sorted({key(obj) for obj in scene.objects});index={n:i for i,n in enumerate(names)}
    encode=bpy.data.materials.new('aha3d visibility encode');encode.use_nodes=True
    nodes,links=encode.node_tree.nodes,encode.node_tree.links
    for node in list(nodes):nodes.remove(node)
    output=nodes.new('ShaderNodeOutputMaterial');emission=nodes.new('ShaderNodeEmission');combine=nodes.new('ShaderNodeCombineXYZ')
    geometry=nodes.new('ShaderNodeNewGeometry');info=nodes.new('ShaderNodeObjectInfo');distance=nodes.new('ShaderNodeVectorMath')
    distance.operation='DISTANCE';distance.inputs[1].default_value=tuple(scene.camera.matrix_world.translation)
    links.new(geometry.outputs['Position'],distance.inputs[0]);links.new(distance.outputs['Value'],combine.inputs['X'])
    links.new(info.outputs['Object Index'],combine.inputs['Y']);links.new(combine.outputs[0],emission.inputs['Color'])
    emission.inputs['Strength'].default_value=1.;links.new(emission.outputs[0],output.inputs['Surface'])
    path=Path(out)/'source_visibility_render.exr';saved=[]
    def put(owner,attr,value):
        saved.append((owner,attr,getattr(owner,attr)));setattr(owner,attr,value)
    r,c,v=scene.render,scene.cycles,scene.view_settings
    try:
        for owner,attr,value in ((r,'engine','CYCLES'),(r,'resolution_x',w),(r,'resolution_y',h),(r,'resolution_percentage',100),
                (r,'use_border',False),(r,'film_transparent',True),(r,'use_compositing',False),(r,'use_sequencer',False),
                (r,'use_motion_blur',False),(r,'dither_intensity',0.),(r,'filepath',str(path)),
                # Record depth/mode before the format switch, which may coerce them; restoring in
                # reverse then sets the original format first and these originals last.
                (r.image_settings,'color_depth',r.image_settings.color_depth),(r.image_settings,'color_mode',r.image_settings.color_mode),
                (r.image_settings,'file_format','OPEN_EXR'),(r.image_settings,'color_mode','RGBA'),(r.image_settings,'color_depth','32'),
                (c,'samples',1),(c,'use_adaptive_sampling',False),(c,'use_denoising',False),(c,'filter_width',.01),(c,'max_bounces',0),
                (v,'view_transform','Standard'),(v,'look','None'),(v,'exposure',0.),(v,'gamma',1.),(v,'use_curve_mapping',False),
                (scene.camera.data.dof,'use_dof',False),(bpy.context.view_layer,'material_override',encode)):
            put(owner,attr,value)
        for obj in hidden:put(obj,'visible_camera',False)
        for obj in scene.objects:put(obj,'pass_index',index[key(obj)]+1)
        bpy.ops.render.render(write_still=True,scene=scene.name)
    finally:
        for owner,attr,value in reversed(saved):setattr(owner,attr,value)
        bpy.data.materials.remove(encode)
    image=bpy.data.images.load(str(path),check_existing=False);image.colorspace_settings.name='Non-Color'
    pixels=np.empty(len(image.pixels),dtype=np.float32);image.pixels.foreach_get(pixels);bpy.data.images.remove(image);path.unlink()
    pixels=pixels.reshape((h,w,4));hit=pixels[:,:,3]>.5
    return (np.where(hit,pixels[:,:,0],0).astype(np.float32),np.where(hit,np.rint(pixels[:,:,1]).astype(np.int32)-1,-1),names),None


def depth_texture(scene,out,source_size,cache=None):
    """Conservative camera occlusion map; no geometry or render-setting edits. With a cache the
    same map also records the visible top-level root per pixel (texture guards). The map is
    rendered (render_visibility); an unsupported scene uses the per-pixel ray cast. The method is recorded
    beside the EXR."""
    import time
    w=min(512,source_size[0]);h=max(1,round(w*source_size[1]/source_size[0]))
    start=time.time();result,reason=render_visibility(scene,w,h,out)
    method='render'
    if result is None:result,method=raycast_visibility(scene,w,h),'raycast'
    distance,ids,names=result
    pixels=np.zeros((h,w,4),dtype=np.float32);pixels[:,:,:3]=distance[:,:,None];pixels[:,:,3]=1
    im=bpy.data.images.new('Source visibility depth',width=w,height=h,float_buffer=True)
    im.colorspace_settings.name='Non-Color';im.pixels.foreach_set(pixels.ravel())
    im.filepath_raw=str(Path(out)/'source_visibility.exr');im.file_format='OPEN_EXR';im.save();im.pack()
    write(Path(out)/'source_visibility.json',dict(method=method,fallback_reason=reason,seconds=round(time.time()-start,3),size=[w,h]))
    if cache is not None:
        # Rows from the top of the photo, like the guard masks.
        cache['root_ids']=(ids[::-1].copy(),names);cache['distance']=distance[::-1].copy()
    return im


def guard_own(cache,objects):
    """Top-left mask of photo pixels where a target root is the first visible surface."""
    ids,names=cache['root_ids'];targets={top_root(o) for o in objects.values()}
    return np.isin(ids,[i for i,n in enumerate(names) if n in targets])


def source_photo(path, cache):
    photos = cache.setdefault('source_photos', {})
    path = str(Path(bpy.path.abspath(str(path))).resolve())
    if path not in photos:
        count = len(bpy.data.images)
        image = bpy.data.images.load(path, check_existing=True)
        photos[path] = image, len(bpy.data.images) > count
    return photos[path][0]


def srgb_pixels(image, cache=None):
    """Bottom-row-first HxWx4 sRGB pixels of a source photo."""
    if cache is not None:
        stored = cache.setdefault('srgb_pixels', {})
        if image.name in stored:
            return stored[image.name]
    pixels=np.empty(len(image.pixels),dtype=np.float32);image.pixels.foreach_get(pixels)
    pixels=pixels.reshape((image.size[1],image.size[0],4))
    if image.colorspace_settings.name=='Linear Rec.709':
        pixels[:,:,:3]=blend_srgb_with_linear_base(pixels[:,:,:3],0,1,source_is_srgb=False)
    elif image.colorspace_settings.name!='sRGB':
        raise ValueError('Source crop requires sRGB or Linear Rec.709 pixels')
    if cache is not None:
        pixels.setflags(write=False)
        stored[image.name] = pixels
    return pixels

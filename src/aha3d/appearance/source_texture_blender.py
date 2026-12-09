"""Camera-projected base color on existing surfaces; Blender-only inventory CLI."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from aha3d.appearance.source_texture import project_point, validate_raster_aspect, blend_srgb_with_linear_base, crop_pixel_bounds, box_axes, box_repeat_uv, family_axes, rectify_box_crop, silhouette_keep_mask, RECTIFY_MIN_SIDE, MATERIAL_SURFACE_TYPES, EXTERIOR_LAYER
from aha3d.appearance.source_texture import material_children, material_subtree
from aha3d.appearance.image_files import MARK
from aha3d.io import digest, write


def matrix(value):
    return [list(row) for row in value]


_SCALAR_PROPERTIES={}


def scalar_properties(owner, exclude=()):
    rna=owner.bl_rna
    rna_type=rna.identifier
    properties=_SCALAR_PROPERTIES.get(rna_type)
    if properties is None:
        properties=[]
        for prop in rna.properties:
            key=prop.identifier
            if key in {'rna_type','name','name_full','is_updated','is_updated_data','session_uid'}:continue
            if prop.type not in {'BOOLEAN','INT','FLOAT','STRING','ENUM'}:continue
            try:is_array=prop.is_array
            except (AttributeError,TypeError):is_array=None
            properties.append((key,is_array))
        _SCALAR_PROPERTIES[rna_type]=properties
    result={}
    for key,is_array in properties:
        if key in exclude:continue
        try:
            value=getattr(owner,key)
            if is_array is None:continue
            if is_array:value=list(value)
            elif isinstance(value,set):value=sorted(value)
            result[key]=value
        except (AttributeError,TypeError):pass
    return result


def graph_state(tree, groups=None):
    """Snapshot a graph, fingerprinting each shared child tree once per snapshot."""
    if tree is None:return None
    if groups is None:groups={}

    def group_hash(node):
        group=node.node_tree
        key=group.as_pointer()
        if key not in groups:
            groups[key]=state_hash(graph_state(group,groups))
        return groups[key]

    return dict(nodes={n.name:dict(properties=scalar_properties(n),inputs={s.identifier:
        (s.default_value if isinstance(s.default_value,(str,int,float,bool)) else list(s.default_value))
        for s in n.inputs if hasattr(s,'default_value')},
        image=n.image.name if n.type=='TEX_IMAGE' and n.image else None,
        group=group_hash(n) if n.type=='GROUP' and n.node_tree else None)
        for n in tree.nodes},links=sorted([l.from_node.name,l.from_socket.identifier,l.to_node.name,l.to_socket.identifier] for l in tree.links))


def mesh_hash(mesh):
    """SHA-256 of vertex positions (float64 of the float32 coordinates), loop vertex indices and
    (loop_start, loop_total, use_smooth) per polygon; bulk foreach_get, same bytes as per-element reads."""
    h=hashlib.sha256()
    co=np.empty(len(mesh.vertices)*3,dtype=np.float32);mesh.vertices.foreach_get('co',co)
    h.update(co.astype('<f8').tobytes())
    loops=np.empty(len(mesh.loops),dtype=np.int32);mesh.loops.foreach_get('vertex_index',loops)
    h.update(loops.astype('<i4').tobytes())
    n=len(mesh.polygons);start=np.empty(n,dtype=np.int32);total=np.empty(n,dtype=np.int32);smooth=np.empty(n,dtype=bool)
    mesh.polygons.foreach_get('loop_start',start);mesh.polygons.foreach_get('loop_total',total);mesh.polygons.foreach_get('use_smooth',smooth)
    h.update(np.stack([start,total,smooth.astype(np.int32)],axis=-1).astype('<i4').tobytes())
    return h.hexdigest()


def geometry_snapshot(scene):
    """Hash every evaluated mesh instance, including geometry-node/collection instances."""
    graph=bpy.context.evaluated_depsgraph_get();result=[]
    for inst in graph.object_instances:
        obj=inst.object
        if obj.type not in {'MESH','CURVE','SURFACE','FONT','META'} or obj.original.get(EXTERIOR_LAYER):continue
        mesh=obj.to_mesh()
        result.append(dict(object=obj.original.name,parent=inst.parent.original.name if inst.parent else None,
            persistent_id=list(inst.persistent_id),matrix=matrix(inst.matrix_world),sha256=mesh_hash(mesh),
            vertices=len(mesh.vertices),polygons=len(mesh.polygons)))
        obj.to_mesh_clear()
    seen={item['object'] for item in result}
    for original in scene.objects:
        if original.name in seen or original.type not in {'MESH','CURVE','SURFACE','FONT','META'} or original.get(EXTERIOR_LAYER):continue
        obj=original.evaluated_get(graph);mesh=obj.to_mesh()
        result.append(dict(object=original.name,not_instantiated=True,matrix=matrix(obj.matrix_world),sha256=mesh_hash(mesh),vertices=len(mesh.vertices),polygons=len(mesh.polygons)))
        obj.to_mesh_clear()
    return sorted(result,key=lambda x:json.dumps(x,sort_keys=True))


def immutable_state(scene, preserve_lighting=True, geometry=None):
    """GEOMETRY: geometry_snapshot(scene) already taken of the scene in this same state (inventory takes it once
    for both of its immutable states)."""
    from aha3d.appearance.appearance_blender import controls
    def layer_collection(c):
        return dict(name=c.name,exclude=c.exclude,hide_viewport=c.hide_viewport,
            holdout=c.holdout,indirect_only=c.indirect_only,children=[layer_collection(x) for x in c.children])
    object_collections={}
    for collection in (*bpy.data.collections, *(s.collection for s in bpy.data.scenes)):
        name=collection.name
        for obj in collection.objects:
            object_collections.setdefault(obj,[]).append(name)
    result=dict(geometry=geometry_snapshot(scene) if geometry is None else geometry,objects={o.name:dict(type=o.type,parent=o.parent.name if o.parent else None,
        matrix=matrix(o.matrix_world),matrix_local=matrix(o.matrix_local),matrix_parent_inverse=matrix(o.matrix_parent_inverse),
        instance_type=o.instance_type,instance_collection=o.instance_collection.name if o.instance_collection else None,hide_render=o.hide_render,
        hide_viewport=o.hide_viewport,hide_get=o.hide_get(),hide_select=o.hide_select,
        visibility={k:getattr(o,k) for k in ('visible_camera','visible_diffuse','visible_glossy','visible_shadow','visible_transmission','visible_volume_scatter') if hasattr(o,k)},
        collections=sorted(object_collections.get(o,()))) for o in bpy.data.objects if not o.get(EXTERIOR_LAYER)},
        collections={c.name:dict(hide_render=c.hide_render,hide_viewport=c.hide_viewport,
            hide_select=c.hide_select,children=sorted(x.name for x in c.children),objects=sorted(x.name for x in c.objects if not x.get(EXTERIOR_LAYER))) for c in bpy.data.collections},
        layers={l.name:dict(use=l.use,collection=layer_collection(l.layer_collection)) for l in scene.view_layers},
        camera=dict(active=scene.camera.name,objects={o.name:dict(properties=scalar_properties(o.data),dof=scalar_properties(o.data.dof),focus_object=o.data.dof.focus_object.name if o.data.dof.focus_object else None,stereo=scalar_properties(o.data.stereo),matrix=matrix(o.matrix_world)) for o in bpy.data.objects if o.type=='CAMERA'}),
        lighting=dict(lights={o.name:dict(properties=scalar_properties(o.data),graph=graph_state(o.data.node_tree),matrix=matrix(o.matrix_world)) for o in bpy.data.objects if o.type=='LIGHT'},
            world=dict(name=scene.world.name,properties=scalar_properties(scene.world),graph=graph_state(scene.world.node_tree)) if scene.world else None),
        renderer=controls(scene),render_properties=scalar_properties(scene.render,{'filepath'}),
        view_properties=scalar_properties(scene.view_settings),display_properties=scalar_properties(scene.display_settings),
        image_output_properties=scalar_properties(scene.render.image_settings),
        color_curves=dict(properties=scalar_properties(scene.view_settings.curve_mapping),
            curves=[[dict(location=list(p.location),handle_type=p.handle_type) for p in curve.points]
                for curve in scene.view_settings.curve_mapping.curves]) if scene.view_settings.curve_mapping else None,
        cycles_properties=scalar_properties(scene.cycles),
        eevee_properties=scalar_properties(scene.eevee) if hasattr(scene,'eevee') else None,compositor=graph_state(getattr(scene,'compositing_node_group',None)),
        frame=dict(current=scene.frame_current,start=scene.frame_start,end=scene.frame_end))
    if not preserve_lighting:
        # Only real light objects may move or be added; hierarchy/visibility of every
        # surface, camera and non-light instance remains part of the lock.
        result.pop('lighting')
        light_names={o.name for o in bpy.data.objects if o.type=='LIGHT'}
        result['objects']={name:value for name,value in result['objects'].items() if name not in light_names}
        for collection in result['collections'].values():
            collection['objects']=[name for name in collection['objects'] if name not in light_names]
    return result


def state_hash(state):
    return hashlib.sha256(json.dumps(state,sort_keys=True,separators=(',',':')).encode()).hexdigest()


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


def projected_bounds(co, matrix_world, projection):
    """Bottom-left normalized source bounds of world points matrix_world @ co in front of the camera
    (project_point with unbounded limits, vectorized), clamped to [0, 1]; None when empty."""
    if not len(co):return None
    world=np.asarray(matrix_world,dtype=np.float64);clip_matrix=np.asarray(projection,dtype=np.float64)
    points=co.reshape(-1,3).astype(np.float64)@world[:3,:3].T+world[:3,3]
    clip=points@clip_matrix[:,:3].T+clip_matrix[:,3]
    front=clip[:,3]>0
    if not front.any():return None
    u=.5*(clip[front,0]/clip[front,3]+1);v=.5*(clip[front,1]/clip[front,3]+1)
    bounds=[max(0,float(u.min())),max(0,float(v.min())),min(1,float(u.max())),min(1,float(v.max()))]
    return None if bounds[0]>=bounds[2] or bounds[1]>=bounds[3] else bounds


def material_object_links():
    links = {}
    for obj in bpy.data.objects:
        entry = dict(parent=obj.parent.name if obj.parent else None)
        if obj.instance_type == 'COLLECTION' and obj.instance_collection:
            entry['instance_objects'] = [member.name for member in obj.instance_collection.all_objects]
        links[obj.name] = entry
    return links


def material_scene_entries(scene):
    return {obj.name for obj in scene.objects if obj.parent is None or obj.parent.name not in scene.objects}


def material_entries_by_scene():
    return {scene.name: material_scene_entries(scene) for scene in bpy.data.scenes}


def projected_objects(scene, roots=None):
    projection = projection_matrix(scene)
    dg = bpy.context.evaluated_depsgraph_get()
    links = material_object_links()
    children = material_children(links)
    scene_entries = material_scene_entries(scene)
    owners = {obj.name: set() for obj in scene.objects}
    for root in sorted(scene_entries):
        for name in sorted(material_subtree(children, [root])):
            owners.setdefault(name, set()).add(root)

    def project(obj, transform):
        mesh = obj.to_mesh()
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get('co', co)
        bounds = projected_bounds(co, transform, projection)
        obj.to_mesh_clear()
        return bounds

    objects = {}
    definitions = set()
    for name, obj_roots in owners.items():
        if roots is not None and obj_roots.isdisjoint(roots):
            continue
        obj = bpy.data.objects[name]
        in_scene = name in scene.objects
        root = next(iter(obj_roots)) if len(obj_roots) == 1 else None
        if in_scene and root is None:
            root = name
            while root not in scene_entries:
                root = links[root]['parent']
        entry = dict(links[name], type=obj.type, root=root,
                     materials=[dict(slot=i, material=s.material.name if s.material else None)
                                for i, s in enumerate(obj.material_slots)], projected_bounds=None)
        if len(obj_roots) > 1:
            entry['owning_roots'] = sorted(obj_roots)
        if obj.type in MATERIAL_SURFACE_TYPES:
            if in_scene:
                evaluated = obj.evaluated_get(dg)
                entry['projected_bounds'] = project(evaluated, evaluated.matrix_world)
            elif root is not None:
                definitions.add(name)
        objects[name] = entry

    # A definition with one owner can contribute its evaluated bounds to that root's view.
    if definitions:
        for inst in dg.object_instances:
            obj = inst.object
            name = obj.original.name
            if not inst.is_instance or name not in definitions:
                continue
            bounds = project(obj, inst.matrix_world)
            if bounds is not None:
                entry = objects[name]
                old = entry['projected_bounds']
                entry['projected_bounds'] = bounds if old is None else [
                    min(old[0], bounds[0]), min(old[1], bounds[1]),
                    max(old[2], bounds[2]), max(old[3], bounds[3])]
    return objects


def static_scene(scene):
    """None when the scene-wide inventory parts (saved appearance, material node types, surface assignments)
    cannot differ between keyframe views of one master scene, else the reason. Views differ only in the baked
    camera (location, rotation, lens, shift), the render pixel aspect and the one-frame range, and those parts read
    neither the camera nor the frame unless something is animated or driven, an image is a sequence or movie, or a
    light moves with a camera or a constraint."""
    from aha3d.procedural.materials_blender import inline_footprint_node

    for name in dir(bpy.data):
        try:collection=getattr(bpy.data,name)
        except Exception:continue
        if not isinstance(collection,bpy.types.bpy_prop_collection):continue
        for owner in collection:
            for data in (owner,getattr(owner,'node_tree',None)):
                anim=getattr(data,'animation_data',None) if data is not None else None
                if anim and (anim.action or len(anim.drivers) or len(anim.nla_tracks)):
                    if isinstance(data, bpy.types.ShaderNodeTree) and inline_footprint_node(data) is not None:
                        continue
                    return 'animation data on %s %r' % (name,owner.name)
    from aha3d.appearance.appearance_blender import scene_images
    for im in scene_images():
        if im.source in {'SEQUENCE','MOVIE'}:return 'frame-dependent image %r' % im.name
    for o in scene.objects:
        if o.type!='LIGHT':continue
        node=o
        while node is not None:
            if node.type=='CAMERA' or len(node.constraints):return 'light %r follows a camera or constraint' % o.name
            node=node.parent
    return None


class SceneParts:
    """The scene-wide inventory parts of the keyframe views of ONE master scene in one process
    (batch_views_blender): computed at its first static view (static_scene) and reused at the others, with the
    digests of their stored form (inventory_store.put)."""
    def __init__(self):
        self.parts,self.known,self.reused=None,{},0

    def get(self,scene,compute):
        reason=static_scene(scene)
        if reason is not None or self.parts is None:
            parts=compute()
            if reason is None:self.parts=parts
            return parts,reason or 'computed'
        self.reused+=1
        return self.parts,'reused'


def inventory(scene,out,render_baseline=False,store=None,parts=None):
    """Write OUT/inventory.json (and with RENDER_BASELINE the render). STORE: write it in the stored form of
    inventory_store (the scene-wide sections once per content in that directory). PARTS: a SceneParts of the
    master scene this view was baked from. The inventory is the same with and without either (with PARTS the
    top-level material order is that of the scene's first view: it follows Blender pointers in any case)."""
    from aha3d.appearance.appearance_blender import appearance_state, controls, lighting_inventory, render
    from aha3d.appearance.inventory_store import write_inventory
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    objects=projected_objects(scene)
    geometry=geometry_snapshot(scene)
    state=immutable_state(scene,geometry=geometry)
    def scene_wide():
        appearance=appearance_state(scene);surfaces=surface_assignment_state()
        return dict(appearance=appearance,appearance_sha256=state_hash(appearance),
            material_node_types={name:{node.name:node.type for node in bpy.data.materials[name].node_tree.nodes}
                                 if bpy.data.materials[name].use_nodes else {} for name in appearance['materials']},
            surfaces=surfaces,surfaces_sha256=state_hash(surfaces))
    shared,how=parts.get(scene,scene_wide) if parts is not None else (scene_wide(),'computed')
    appearance,surfaces=shared['appearance'],shared['surfaces']
    geometry_camera=immutable_state(scene,preserve_lighting=False,geometry=geometry)
    entries=material_entries_by_scene()
    all_entries=set().union(*entries.values())
    ownership=dict(objects=material_object_links(), entries=sorted(all_entries)) if all_entries != entries[scene.name] else None
    write_inventory(out/'inventory.json',dict(schema_version=1,source_scene=str(Path(bpy.data.filepath).resolve()),
        objects=objects,materials=appearance['materials'],material_node_types=shared['material_node_types'],
        material_ownership=ownership,
        camera=controls(scene)['camera'],renderer=controls(scene),
        lights=appearance['lights'],lighting_inventory=lighting_inventory(scene),geometry=state['geometry'],
        geometry_camera_state=geometry_camera,geometry_camera_sha256=state_hash(geometry_camera),
        saved_appearance=appearance,saved_appearance_sha256=shared['appearance_sha256'],
        immutable_state=state,immutable_sha256=state_hash(state),surface_assignments=surfaces,
        surface_assignments_sha256=shared['surfaces_sha256']),store,parts.known if parts is not None else None)
    if render_baseline:render(scene,out/'render.png')
    return how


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


def first_visible_instance(scene,dg,origin,direction,visibility,*,return_slot=False):
    """First opaque hit (world point, normal, instance key), optionally with its material slot."""
    start=origin.copy()
    for _ in range(64):
        hit,loc,normal,index,obj,transform=scene.ray_cast(dg,start,direction)
        if not hit:return None
        key = instance_key(obj,transform)
        if visibility.get(key,False) and not transparent_hit(obj.evaluated_get(dg),index):
            hit = loc,normal,key
            if return_slot:
                polygons = getattr(obj.evaluated_get(dg).data, 'polygons', ())
                slot = polygons[index].material_index if 0 <= index < len(polygons) else None
                return (*hit, slot)
            return hit
        start=loc+direction*1e-4
    return None


def first_visible_hit(scene,dg,origin,direction,visibility):
    hit=first_visible_instance(scene,dg,origin,direction,visibility)
    return hit[0] if hit else None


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


def guard_maps(scene,out,source_size,cache):
    """Depth image and root map of the stage scene, computed once per apply."""
    if 'root_ids' not in cache:cache['depth']=depth_texture(scene,out,source_size,cache)
    if 'class_masks' not in cache:
        from aha3d.appearance.texture_guards import load_class_masks
        cache['class_masks']=load_class_masks(cache['guards'].get('class_masks'))
    return cache['root_ids']


def guard_own(cache,objects):
    """Top-left mask of photo pixels where a target root is the first visible surface."""
    ids,names=cache['root_ids'];targets={top_root(o) for o in objects.values()}
    return np.isin(ids,[i for i,n in enumerate(names) if n in targets])


def guard_allowed(cache,objects,surface):
    """Photo pixels a texture may take: the targets' own visible pixels away from other roots by
    the margin, inside the source floor/wall segmentation for floor/wall surfaces."""
    from aha3d.appearance.texture_guards import class_allowed,erode
    own=guard_own(cache,objects)
    # Small or thin targets keep at least a quarter of their pixels: the margin shrinks to 1 or 0.
    for margin in dict.fromkeys((cache['guards']['margin_px'],1,0)):
        allowed=erode(own,margin) if margin else own.copy()
        if allowed.sum()>=.25*own.sum():break
    stats=dict(surface=surface,own_fraction=float(own.mean()),margin_px=margin)
    segmented=class_allowed(cache['class_masks'],surface,(own.shape[1],own.shape[0]),1)
    if segmented is not None:allowed&=segmented
    stats.update(segmentation=surface if segmented is not None else None,allowed_fraction_of_own=float(allowed.sum()/max(1,own.sum())))
    return allowed,stats


def face_surface_class(scene,matched):
    """'floor'/'wall' from the area-weighted world normals of the matched material faces."""
    from aha3d.appearance.texture_guards import surface_class
    normals,areas,centers=[],[],[]
    for obj,index in matched:
        if obj.type!='MESH':continue
        linear=obj.matrix_world.to_3x3();rotation=linear.inverted().transposed();scale=abs(linear.determinant())**(2/3)
        for face in obj.data.polygons:
            if face.material_index!=index:continue
            normals.append(list((rotation@face.normal).normalized()));centers.append(list(obj.matrix_world@face.center))
            areas.append(face.area*scale)
    if not areas:return None
    return surface_class(normals,areas,centers,scene.camera.matrix_world.translation)


def guarded_photo(image,allowed,own,margin,name):
    """Packed copy of the photo whose other-object pixels inside the target region are filled
    from the target's allowed pixels (push-pull); pixels elsewhere are unchanged."""
    from aha3d.appearance.texture_guards import dilate,push_pull_fill,resample
    w,h=image.size;size=(w,h)
    keep=resample(allowed,size);region=resample(dilate(own,margin+2),size)
    if not keep.any():raise ValueError('camera projection has no photo pixels of the target surface after masking')
    pixels=np.empty(len(image.pixels),dtype=np.float32);image.pixels.foreach_get(pixels)
    top=pixels.reshape((h,w,4))[::-1].copy()
    replace=region&~keep
    top[...,:3]=np.where(replace[...,None],push_pull_fill(top[...,:3],keep),top[...,:3])
    guarded=bpy.data.images.new(name,width=w,height=h);guarded.colorspace_settings.name=image.colorspace_settings.name
    guarded.pixels.foreach_set(np.ascontiguousarray(top[::-1]).ravel());guarded.pack()
    return guarded,dict(filled_pixels=int(replace.sum()),filled_fraction_of_region=float(replace.sum()/max(1,region.sum())))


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


def crop_surface_hits(scene,objects,bounds,*,dg=None,projection=None,cache=None):
    """World hits of camera rays through a 5x5 grid inside the crop, on the one root most of them
    land on (the target root counts 1.5 votes): the surface the crop was sampled from."""
    if dg is None:dg=bpy.context.evaluated_depsgraph_get()
    if cache is None:cache={}
    if 'crop_instances' not in cache:
        roots={}
        visibility=render_instance_visibility(scene,dg,roots=roots)
        cache['crop_instances']=visibility,roots
    visibility,roots=cache['crop_instances']
    targets={top_root(o) for o in objects.values()}
    inv=(projection_matrix(scene,dg=dg,cache=cache) if projection is None else projection).inverted()
    origin=scene.camera.matrix_world.translation.copy();u0,v0,u1,v1=bounds;hits=[]
    for a in np.linspace(.05,.95,5):
        for b in np.linspace(.05,.95,5):
            p=inv@Vector((2*(u0+a*(u1-u0))-1,2*(v0+b*(v1-v0))-1,0,1));point=Vector(p[:3])/p.w
            hit=first_visible_instance(scene,dg,origin,(point-origin).normalized(),visibility)
            if hit:hits.append((roots.get(hit[2]),list(hit[0]),list(hit[1])))
    counts={}
    for r,_,_ in hits:counts[r]=counts.get(r,0)+(1.5 if r in targets else 1)
    source=max(counts,key=counts.get) if counts else None
    points=[p for r,p,_ in hits if r==source];normals=[n for r,_,n in hits if r==source]
    return points,normals,dict(source_root=source,source_root_is_target=source in targets,ray_hits=len(hits),source_hits=len(points))


def _pixel_camera(scene, size):
    """Homogeneous world to top-left pixel projection at the specified full raster."""
    clip = np.asarray(projection_matrix(scene))
    return np.stack(((clip[3] + clip[0]) * (.5 * size[0]),
                     (clip[3] - clip[1]) * (.5 * size[1]), clip[3]))


def _tile_basis(normal, report):
    """d(world)/d(tile metre), including slope and the box mapping's cut rotation."""
    axis = np.argmax(np.abs(normal))
    i, j = report['family_axes'][axis]
    basis = np.eye(3)[:, [i, j]]
    basis[axis] = -normal[[i, j]] / normal[axis]
    angle = report['rotation'] if axis == report['axis'] else 0.
    c, s = math.cos(angle), math.sin(angle)
    return basis @ np.array([[c, -s], [s, c]])


def _pixel_jacobian(camera, points, basis):
    """Two directional pixel densities, preserving foreshortening and shear."""
    clip = points @ camera[:, :3].T + camera[:, 3]
    uv = clip[..., :2] / clip[..., 2:]
    dp = (camera[:2, :3] - uv[..., None] * camera[2, :3]) / clip[..., 2:, None]
    return dp @ basis


def _repeat_views(scene, size, cache):
    key = ('repeat_views', size)
    if key in cache:
        return cache[key]
    views = [(scene.frame_current, _pixel_camera(scene, size), np.array(scene.camera.matrix_world.translation))]
    cameras = cache.get('repeat_cameras')
    if cameras:
        native_size = (scene.render.resolution_x, scene.render.resolution_y)
        scale = np.diag([size[0]/native_size[0], size[1]/native_size[1], 1.])
        from aha3d.video_input.frames import source_intrinsics
        baked_frame = scene.camera.get('source_video_view_frame')
        timeline = cache.get('repeat_timeline', {})
        per_frame = cameras.get('calibration_mode') == 'per_frame'
        intrinsics = None
        for slot, record in enumerate(cameras['frames']):
            source_frame = record['source_frame']
            if baked_frame is not None and timeline.get(source_frame) == baked_frame:
                continue
            frame = timeline.get(source_frame, source_frame + 1)
            if per_frame or intrinsics is None:
                intrinsics = scale @ np.asarray(source_intrinsics(cameras, native_size, slot))
            pose = np.asarray(record['c2w'])
            views.append((frame, intrinsics @ np.linalg.inv(pose)[:3], pose[:3, 3]))
    cache[key] = views
    return views


def _visible_tile_samples(scene, dg, visibility, target, camera, origin, size):
    """Probe this instance's on-screen extent. Record only first hits on the assigned slots."""
    key, corners, all_slots, slots = target
    clip = corners @ camera[:, :3].T + camera[:, 3]
    front = clip[:, 2] > 1.e-5
    if not front.any():
        return
    lo, hi = np.zeros(2), np.array(size)
    if front.all():
        uv = clip[:, :2] / clip[:, 2:]
        lo, hi = np.maximum(lo, uv.min(0)), np.minimum(hi, uv.max(0))
    if (lo >= hi).any():
        return
    n = 20
    # Limit the cost on small targets and keep several samples on a narrow visible lip.
    nx, ny = np.clip(np.ceil(hi-lo), 1, n).astype(int)
    def pixel_centres(start, stop, count):
        if count == 1:
            return [(start + stop) * .5]
        return np.linspace(start + .5, stop - .5, count)

    x = pixel_centres(lo[0], hi[0], nx)
    y = pixel_centres(lo[1], hi[1], ny)
    xx, yy = np.meshgrid(x, y)
    rays = np.stack((xx, yy, np.ones_like(xx)), -1) @ np.linalg.inv(camera[:, :3]).T
    start = Vector(origin)
    for r, c in np.ndindex(ny, nx):
        hit = first_visible_instance(scene, dg, start, Vector(rays[r,c]).normalized(), visibility, return_slot=True)
        if hit and hit[2] == key and (all_slots or hit[3] in slots):
            yield (r,c), (np.array(hit[0]), np.array(hit[1]))


def _visible_stone_repeats(samples, report):
    """Measure UV extents per connected visible face family; an occluder can split a span."""
    remaining = dict(samples)
    largest = 0.
    while remaining:
        pixel, (p, normal) = remaining.popitem()
        region, pending = [p], [pixel]
        axis = np.argmax(abs(normal))
        while pending:
            r, c = pending.pop()
            for adjacent in ((r-1,c), (r+1,c), (r,c-1), (r,c+1)):
                hit = remaining.get(adjacent)
                if hit is not None and np.argmax(abs(hit[1])) == axis and abs((hit[0]-p) @ normal) < .025:
                    point, _ = remaining.pop(adjacent)
                    region.append(point)
                    pending.append(adjacent)
        uv = np.asarray(region)[:, report['family_axes'][axis]]
        if axis == report['axis']:
            c, s = math.cos(report['rotation']), math.sin(report['rotation'])
            uv = uv @ np.array([[c,-s],[s,c]])
        largest = max(largest, float(max(np.ptp(uv,axis=0) / report['tile_uv'])))
    return largest


def _check_primary_repeat(scene, matched, image, points, report, cache):
    w, h = report['patch_size']
    seam = report['seamless']['seam_ratio_after']
    failures = []
    if min(w,h) < 64 or max(w,h)/min(w,h) > 4:
        failures.append(f'{w}x{h} px, aspect {max(w,h)/min(w,h):.2f} (short side >=64 px, aspect <=4)')
    if seam > 2:
        failures.append(f'seam_ratio_after {seam:.2f} exceeds 2.0')
    if failures:
        raise ValueError('box_repeat quality: ' + ', '.join(failures))

    from aha3d.procedural.classify import tokens
    stone_names = {'stone','limestone','marble','granite','travertine','quartz','quartzite','breccia','ashlar',
                   'slate','sandstone','onyx','calacatta','carrara'}
    material = matched[0][0].material_slots[matched[0][1]].material
    stone = material.get('procedural_kind') == 'stone' or bool(stone_names.intersection(tokens(material.name)))
    slots = {}
    for obj, index in matched:
        slots.setdefault(obj.name, set()).add(index)
    dg = bpy.context.evaluated_depsgraph_get()
    visibility = render_instance_visibility(scene, dg)
    targets = []
    for inst in dg.object_instances:
        obj = inst.object
        if obj.name in slots:
            key = instance_key(obj, inst.matrix_world)
            if visibility.get(key):
                corners = np.array([inst.matrix_world @ Vector(v) for v in obj.bound_box])
                targets.append((key, corners, len(slots[obj.name]) == len(obj.material_slots), slots[obj.name]))
    # Compare the true source Jacobian at the four *final cut* corners to each mapped
    # render Jacobian. Equal area densities can hide arbitrarily poor detail along one axis.
    normal = np.asarray(report['normal'])
    basis = _tile_basis(normal, report)
    centre = np.mean(points, axis=0)
    s0,t0,s1,t1 = report['world_rectangle']
    source_points = np.array([[s,t] for s in (s0,s1) for t in (t0,t1)]) @ basis.T
    axis = report['axis']
    source_points[:,axis] += (centre @ normal) / normal[axis]
    source = _pixel_jacobian(_pixel_camera(scene, image.size), source_points, basis)
    inverses = np.concatenate((np.linalg.inv(source), [np.diag(np.asarray(report['tile_uv']) / (w,h))]))
    render = scene.render
    size = tuple(max(1, int(v * render.resolution_percentage / 100)) for v in (render.resolution_x, render.resolution_y))
    peak, repeats = 0., 0.
    for frame, camera, origin in _repeat_views(scene, size, cache):
        for target in targets:
            samples = dict(_visible_tile_samples(scene, dg, visibility, target, camera, origin, size))
            if not samples:
                continue
            locations, normals = zip(*samples.values())
            bases = np.stack([_tile_basis(n, report) for n in normals])
            render = _pixel_jacobian(camera, np.array(locations), bases)
            stretch = np.linalg.svd(render[:,None] @ inverses, compute_uv=False)[...,0].max()
            peak = max(peak, float(stretch))
            if stone or stone_names.intersection(tokens(target[0][0])):
                repeats = max(repeats, _visible_stone_repeats(samples, report))
            failures = []
            if peak > 2.0:
                failures.append(f'weak-direction magnification {peak:.2f}x exceeds 2x')
            if repeats > 4.0:
                failures.append(f'{repeats:.1f} stone repeats across a visible continuous span exceeds 4')
            if failures:
                raise ValueError(f'box_repeat quality: frame {frame}, ' + ', '.join(failures))
    report.update(weak_direction_magnification=peak, visible_stone_repeats=repeats)


def box_repeat_swatch(scene,objects,image,bounds,out,cache,delight=False,auto_region=False,*,primary_slots=None):
    """The repeated swatch of a box_repeat crop and its measured world tile size.

    A crop on one plane is rectified onto that plane in box_repeat texture axes (perspective
    removed, the tile size is the photographed rectangle). A crop on a curved surface (e.g. a
    cushion) cannot be rectified. Only unseen camera fill may then use the raw crop and the
    extents of its rays on the surface. Raises ValueError when the crop does not land on one
    modeled surface: the tile size is then unknown.

    The crop is first shrunk by the edge margin (tile_frame.edge_margin_px), so the rim of a
    neighbouring object is not repeated, and the swatch is made seamless (whole-period length,
    in-phase cross-fade; tile_frame.seamless_tile). auto_region (the operation's choice, or None to
    enable automatically on large horizontal floors) grows a flat cut to the largest clean,
    well-resolved and evenly lit rectangle of the targets' visible surface on that plane
    (tile_frame.even_light excludes sun patches, glare, cast shadows and clipped pixels)."""
    from aha3d.appearance.texture_guards import tile_size
    from aha3d.appearance.tile_frame import edge_margin_px,inset_bounds,seamless_tile
    margin=edge_margin_px(image.size);bounds=inset_bounds(bounds,image.size,margin)
    # Crop rays test the current evaluated face materials for transparency.
    dg=bpy.context.evaluated_depsgraph_get()
    projection=projection_matrix(scene,dg=dg,cache=cache)
    points,normals,report=crop_surface_hits(scene,objects,bounds,dg=dg,projection=projection,cache=cache)
    report.update(edge_margin_px=margin,inset_bounds=[float(v) for v in bounds])
    if len(points)<4:
        raise ValueError(f'box_repeat crop does not land on one modeled surface ({len(points)} hits, need 4)')
    origin=list(scene.camera.matrix_world.translation)
    if auto_region is None:
        mean_n=np.mean(normals,axis=0);nlen=float(np.linalg.norm(mean_n))
        horizontal=nlen>1e-6 and abs(float(mean_n[2])/nlen)>.9
        mesh_pts=[list(o.matrix_world@v.co) for o in objects.values() if o.type=='MESH' for v in o.data.vertices]
        large_floor=False
        if horizontal and len(mesh_pts)>=3:
            xy=np.asarray(mesh_pts,dtype=float)[:,:2]
            span=xy.max(0)-xy.min(0)
            large_floor=float(span[0]*span[1])>=1.5
        auto_region=large_floor
    surface=None
    if auto_region:
        from aha3d.appearance.tile_frame import even_light
        if 'root_ids' not in cache:
            cache['depth']=depth_texture(scene,out,image.size,cache)
        own=guard_own(cache,objects);mh,mw=own.shape
        photo_top=srgb_pixels(image,cache)[::-1,:,:3];ph,pw=photo_top.shape[:2]
        ys=((np.arange(mh)+.5)*ph/mh).astype(int);xs=((np.arange(mw)+.5)*pw/mw).astype(int)
        mask=even_light(photo_top[ys][:,xs],own)
        report.update(auto_region_pixels=dict(visible=int(own.sum()),evenly_lit=int(mask.sum())))
        surface=dict(mask=mask,distance=cache['distance'])
    try:
        patch,rectified=rectify_box_crop(srgb_pixels(image,cache),
                                         np.array(projection),
                                         origin,bounds,points,surface=surface)
        report.update(rectified)
        key=(image.filepath,tuple(round(v,6) for v in bounds),'rectified','seamless')+(('auto_region',) if auto_region else ())
    except ValueError as exc:
        if primary_slots is not None:
            raise ValueError(f'box_repeat quality: rectification failed ({exc})') from exc
        x0,y0,x1,y1=crop_pixel_bounds(image.size,bounds);crop=srgb_pixels(image,cache)[y0:y1,x0:x1,:]
        if min(crop.shape[:2])<RECTIFY_MIN_SIDE:
            raise ValueError('box_repeat crop is only %dx%d photo pixels after the edge margin (%s); draw a larger swatch'
                             %(crop.shape[1],crop.shape[0],exc))
        normal=np.mean(normals,axis=0);normal=normal/np.linalg.norm(normal);scale=tile_size(points,normal);axis,(a,b)=box_axes(normal)
        # The crop's columns follow the photo's right (rows, bottom first, its up): the face axis
        # that the camera's right vector, projected onto the surface, runs along.
        right=np.array(scene.camera.matrix_world.col[0][:3]);right=right-np.dot(right,normal)*normal
        i,j=(a,b) if abs(right[a])>=abs(right[b]) else (b,a)
        tile,tiling=seamless_tile(crop[...,:3])
        su,sv=scale[i],scale[j]
        if tiling['applied']:
            su*=tiling['lx']/crop.shape[1];sv*=tiling['ly']/crop.shape[0]
        patch=np.concatenate([tile,np.ones(tile.shape[:2]+(1,))],-1).astype(np.float32)
        report.update(rectified=False,reason=str(exc),tile_uv=[float(su),float(sv)],texture_axes=[int(i),int(j)],axis=int(axis),rotation=0.,
                      family_axes=family_axes(int(axis),int(i),int(j)),seamless=tiling)
        key=(image.filepath,(x0,y0,x1,y1),'seamless')
    if primary_slots is not None:
        _check_primary_repeat(scene,primary_slots,image,points,report,cache)
    key=key+(('delight',) if delight else ())
    if key not in cache:cache[key]=swatch_image(patch,key,out,delight,tile_uv=report.get('tile_uv'))
    return cache[key],report


SILHOUETTE_BAND_PX=2  # visibility-map pixels (512 wide) on each side of a depth jump
SILHOUETTE_CORE_PX=1
SILHOUETTE_FEATHER_PX=1


def silhouette_guard(cache,radius=SILHOUETTE_CORE_PX,feather=SILHOUETTE_FEATHER_PX):
    """Image that suppresses projection at depth jumps and fades it back in over `feather` map pixels."""
    depth=cache['depth']
    key=(depth.name,radius,feather)
    if cache.get('silhouette_guard_for')==key:return cache['silhouette_guard']
    w,h=depth.size;pixels=np.empty(w*h*4,dtype=np.float32);depth.pixels.foreach_get(pixels)
    distance=pixels.reshape((h,w,4))[...,0]
    keep=silhouette_keep_mask(distance,radius=radius,feather=feather)
    out=np.ones((h,w,4),dtype=np.float32);out[...,0]=out[...,1]=out[...,2]=keep
    image=bpy.data.images.new('Source silhouette band',width=w,height=h,float_buffer=True)
    image.colorspace_settings.name='Non-Color';image.pixels.foreach_set(out.ravel());image.pack()
    cache['silhouette_guard_for']=key;cache['silhouette_guard']=image
    return image


def camera_fill(scene,objects,photo,spec,out,cache):
    """Swatch that tiles the faces a camera projection cannot see: the operation's fill_bounds (a clean
    patch of the target in the same photo) or, without one, the largest clean evenly lit rectangle of the
    targets' visible pixels inside the projected region. Returns dict(image,tiling,bounds,auto), or
    dict(error,auto) when no swatch lands on the target (those faces then keep the modeled colour)."""
    auto='fill_bounds' not in spec
    try:
        bounds=spec['fill_bounds'] if not auto else auto_fill_bounds(scene,objects,photo,spec.get('bounds',[0,0,1,1]),out,cache)
        # the box_repeat tiler itself: edge margin, rectification, whole-period crop with cross-faded seams,
        # and the program's de-lighting decision for this swatch (fill_delight, set like box_repeat's delight)
        image,tiling=box_repeat_swatch(scene,objects,photo,bounds,out,cache,delight=spec.get('fill_delight',False))
    except ValueError as exc:
        return dict(error=str(exc),auto=auto)
    return dict(image=image,tiling=tiling,bounds=[float(v) for v in bounds],auto=auto)


def auto_fill_bounds(scene,objects,image,region,out,cache):
    """Largest clean, evenly lit rectangle (tile_frame.even_light) of the targets' first-visible pixels
    inside region (normalized bottom-left bounds), as normalized bottom-left bounds."""
    from aha3d.appearance.tile_frame import even_light,max_rectangle
    if 'root_ids' not in cache:cache['depth']=depth_texture(scene,out,image.size,cache)
    own=guard_own(cache,objects);mh,mw=own.shape
    x0,y0,x1,y1=region;columns=(np.arange(mw)+.5)/mw;rows=1-(np.arange(mh)+.5)/mh
    inside=((rows>y0)&(rows<y1))[:,None]&((columns>x0)&(columns<x1))[None,:]
    photo_top=srgb_pixels(image,cache)[::-1,:,:3];ph,pw=photo_top.shape[:2]
    ys=((np.arange(mh)+.5)*ph/mh).astype(int);xs=((np.arange(mw)+.5)*pw/mw).astype(int)
    rect=max_rectangle(even_light(photo_top[ys][:,xs],own&inside))
    if rect is None:raise ValueError('no clean evenly lit visible patch of the target for the unseen-face fill')
    r0,c0,r1,c1=rect
    return [c0/mw,1-r1/mh,c1/mw,1-r0/mh]


def swatch_image(patch_pixels,key,out,delight=False,tile_uv=None):
    """Packed sRGB swatch image from bottom-row-first pixels, optionally de-lit."""
    report=None
    if delight:
        from aha3d.appearance.delight import delight as remove_shading
        # A repeated swatch must not repeat its photographed gradient, but never erase board-scale
        # contrast with a tiny-world-radius blur on small tiles.
        rows,cols=patch_pixels.shape[:2]
        if tile_uv is not None and min(tile_uv)<.65:
            report=dict(skipped=True,reason='tile shorter than 0.65 m; skip delight to preserve board/pattern contrast',
                        tile_uv=[float(v) for v in tile_uv])
        else:
            mask=np.ones((rows,cols),dtype=bool)
            radius=max(2.,.15*min(mask.shape))
            if tile_uv is not None and min(tile_uv)>0:
                px_per_m=min(cols/float(tile_uv[0]),rows/float(tile_uv[1]))
                radius=max(radius,.45*px_per_m)
            top_left,report=remove_shading(patch_pixels[::-1],mask,radius)
            patch_pixels=np.ascontiguousarray(top_left[::-1])
    identity=hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
    rows,cols=patch_pixels.shape[:2]
    patch=bpy.data.images.new('Source swatch '+identity,width=cols,height=rows)
    if report:patch['delight_report']=json.dumps(report,sort_keys=True)
    patch.colorspace_settings.name='sRGB';patch.pixels.foreach_set(np.ascontiguousarray(patch_pixels,dtype=np.float32).ravel())
    patch.filepath_raw=str(Path(out)/('source_swatch_'+identity+'.png'));patch.file_format='PNG';patch.save();patch.pack()
    return patch


def surface_assignment_state():
    """UV and material-index state, intentionally separate from immutable geometry."""
    result={}
    for obj in bpy.data.objects:
        if obj.type!='MESH':continue
        layers={}
        for uv in obj.data.uv_layers:
            coordinates=np.empty(len(uv.data)*2,dtype='<f4');uv.data.foreach_get('uv',coordinates)
            layers[uv.name]=dict(sha256=hashlib.sha256(coordinates.tobytes()).hexdigest(),loops=len(uv.data),active_render=uv.active_render)
        indices=np.asarray([p.material_index for p in obj.data.polygons],dtype='<i4')
        atlases={}
        for slot in obj.material_slots:
            material=slot.material
            if material and material.get('source_texture_spec') and json.loads(material['source_texture_spec']).get('mapping')=='planar_complete':
                atlas=bpy.data.images[material['source_texture_image']]
                # An intermediate texture-group scene keeps its atlases as files holding the packed bytes (image_files).
                from aha3d.appearance.image_files import content_sha256
                packed=content_sha256(atlas)
                if packed is None:raise ValueError('Completed planar atlas is not packed: '+atlas.name)
                atlases[material.name]=dict(image=atlas.name,packed_sha256=packed)
        result[obj.name]=dict(uv_layers=layers,active_uv=obj.data.uv_layers.active.name if obj.data.uv_layers.active else None,
            material_indices_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),packed_planar_atlases=atlases)
    return result


def save_array_image(path,array,name,color_space='sRGB',pack=False):
    h,w=array.shape[:2];im=bpy.data.images.new(name,width=w,height=h)
    im.colorspace_settings.name=color_space;im.pixels.foreach_set(np.asarray(array[::-1],dtype=np.float32).ravel())
    im.filepath_raw=str(path);im.file_format='PNG';im.save()
    if pack:im.pack()
    return im


MAX_UV_LAYERS=8


def planar_faces(scene,objects,op,camera=None):
    """The surface planar_complete textures and its geometry checks, without changing anything: the target
    objects (whole_object adds every mesh under the named roots), their source polygons with (object, face)
    bindings, and the chosen camera-facing plane. CAMERA defaults to the scene camera's position."""
    from aha3d.appearance.texture_completion import PLANE_LAYER_TOLERANCE,choose_planar_faces
    original=bpy.data.materials[op['source_material']];spec=op['source_texture']
    polygons=[];bindings=[]
    if spec.get('whole_object'):
        # the whole named object: every mesh under the named roots, also pieces without the source
        # material (e.g. a rug's plain base board under its patterned layer)
        def meshes(obj):
            return ([obj] if obj.type=='MESH' else [])+[m for child in obj.children for m in meshes(child)]
        objects=dict(objects)
        for name in op['objects']:
            for obj in meshes(bpy.data.objects[name]):objects.setdefault(obj.name,obj)
    for obj in objects.values():
        if obj.type!='MESH':raise ValueError('planar_complete requires mesh surfaces, not '+obj.type)
        if obj.instance_type!='NONE':raise ValueError('planar_complete requires explicit mesh surfaces without instancing')
        if any(m.type not in {'BEVEL','WEIGHTED_NORMAL','NORMAL_EDIT','TRIANGULATE','EDGE_SPLIT'} and m.show_render for m in obj.modifiers):
            raise ValueError('planar_complete cannot infer a plane through deforming modifiers: '+obj.name)
        # whole_object: every material slot of the target is one photographed surface (e.g. a rug modeled as many colored pieces)
        slots=set(range(len(obj.material_slots))) if spec.get('whole_object') else {i for i,slot in enumerate(obj.material_slots) if slot.material==original}
        for face in obj.data.polygons:
            if face.material_index in slots:
                polygons.append(np.asarray([list(obj.matrix_world@obj.data.vertices[i].co) for i in face.vertices]))
                bindings.append((obj,face.index))
    if not polygons:raise ValueError('No planar source material polygons matched')
    frame=choose_planar_faces(polygons,scene.camera.matrix_world.translation if camera is None else camera,
                              PLANE_LAYER_TOLERANCE if spec.get('whole_object') else 0.,two_sided=bool(spec.get('whole_object')))
    # Blender keeps at most MAX_UV_LAYERS per mesh (uv_layers.new then returns None). Fail before any image, material or
    # face changes, so a skipped operation (skip_failed) leaves the scene untouched.
    full=sorted({bindings[i][0].name for i in frame['selected'] if len(bindings[i][0].data.uv_layers)>=MAX_UV_LAYERS})
    if full:raise ValueError('planar_complete needs one more UV layer, but %s already have %d (Blender keeps at most %d); use '
                             'fewer planar_complete operations on these objects'%(full,MAX_UV_LAYERS,MAX_UV_LAYERS))
    return objects,polygons,bindings,frame


def apply_planar_complete(scene,objects,op,out,cache=None):
    from aha3d.appearance.texture_completion import complete_atlas,selected_surface_mask
    cache=cache if cache is not None else {}
    original=bpy.data.materials[op['source_material']];spec=op['source_texture']
    objects,polygons,bindings,frame=planar_faces(scene,objects,op)
    image=source_photo(spec['image'],cache)
    validate_raster_aspect(image.size,(scene.render.resolution_x,scene.render.resolution_y))
    if scene.render.use_border and scene.render.use_crop_to_border:raise ValueError('planar_complete requires full source raster')
    if image.colorspace_settings.name!='sRGB':raise ValueError('planar_complete currently requires sRGB source photographs')
    source=srgb_pixels(image,cache)[::-1]
    delight_report=None
    if spec.get('delight'):
        from aha3d.appearance.delight import default_radius,delight as remove_shading
        from aha3d.appearance.texture_completion import observed_source
        h,w=source.shape[:2];x,y=np.meshgrid(np.arange(w)+.5,np.arange(h)+.5)
        surface=observed_source(np.stack([x,y],axis=-1),spec,(w,h))
        source,delight_report=remove_shading(source,surface,default_radius(surface))
    plane=np.zeros((4,3));plane[:3,0]=frame['u'];plane[:3,1]=frame['v'];plane[:3,2]=frame['origin'];plane[3,2]=1
    clip=np.asarray(projection_matrix(scene,cache=cache))@plane;w,h=image.size
    homography=np.stack([w*.5*(clip[0]+clip[3]),h*.5*(clip[3]-clip[1]),clip[3]])
    allowed=guard=None
    if cache.get('guards'):
        from aha3d.appearance.texture_guards import surface_class
        guard_maps(scene,out,image.size,cache)
        surface=surface_class([frame['normal']],[1.],[frame['origin']],scene.camera.matrix_world.translation)
        allowed,guard=guard_allowed(cache,objects,surface)
    completed=complete_atlas(source,homography,frame['bounds'],spec,allowed=allowed,
                             min_patch_allowed=cache['guards']['min_patch_on_target'] if guard else .9)
    if guard:guard.update(masked_texels=completed['guard_masked_texels'])
    identity=hashlib.sha256(json.dumps(op,sort_keys=True).encode()).hexdigest()[:12]
    directory=Path(out)/('planar_'+identity);directory.mkdir(exist_ok=False)
    atlas=save_array_image(directory/'atlas.png',completed['atlas'],'Completed planar atlas '+identity,pack=True)
    completed['selected_surface']=selected_surface_mask([polygons[i] for i in frame['selected']],frame,completed['size'])
    surface_count=int(completed['selected_surface'].sum())
    if not surface_count:raise ValueError('Selected planar polygons have no atlas coverage')
    observed_surface=int((completed['observed']&completed['selected_surface']).sum())
    for key in ('observed','completed','selected_surface'):
        mask=np.repeat(completed[key][...,None],4,axis=2).astype(np.float32);mask[:,:,3]=1
        save_array_image(directory/(key+'_mask.png'),mask,key+' mask '+identity,'Non-Color')
    np.savez_compressed(directory/'source_indices.npz',source_indices=completed['source_indices'],observed=completed['observed'])
    original.use_fake_user=True;mat=original.copy();mat.name=original.name+' | completed source plane'
    if not mat.use_nodes:raise ValueError('planar_complete requires an existing node material')
    principals=[n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED']
    if len(principals)!=1:raise ValueError('planar_complete requires one Principled surface')
    uv_name='SourcePlanar_'+identity;nodes=mat.node_tree.nodes;links=mat.node_tree.links;base=principals[0].inputs['Base Color']
    previous=base.links[0].from_socket if base.is_linked else tuple(base.default_value)
    tex=nodes.new('ShaderNodeTexImage');tex.image=atlas;tex.extension='EXTEND';tex.interpolation='Linear'
    uvnode=nodes.new('ShaderNodeUVMap');uvnode.uv_map=uv_name;links.new(uvnode.outputs[0],tex.inputs['Vector'])
    if spec['strength']==1:links.new(tex.outputs['Color'],base)
    else:
        mix=nodes.new('ShaderNodeMixRGB');mix.blend_type='MIX';mix.inputs[0].default_value=spec['strength']
        if hasattr(previous,'node'):links.new(previous,mix.inputs[1])
        else:mix.inputs[1].default_value=previous
        links.new(tex.outputs['Color'],mix.inputs[2]);links.new(mix.outputs[0],base)
    mat['source_texture_spec']=json.dumps(spec,sort_keys=True);mat['source_texture_original']=original.name
    mat['source_texture_image']=atlas.name;mat['source_texture_uv']=uv_name
    chosen={}
    for i in frame['selected']:
        obj,index=bindings[i];chosen.setdefault(obj.name,[]).append(index)
    b=np.asarray(frame['bounds']);origin=np.asarray(frame['origin']);u=np.asarray(frame['u']);v=np.asarray(frame['v'])
    for name,indices in chosen.items():
        obj=objects[name]
        if obj.data.users>1:obj.data=obj.data.copy()
        old_active=obj.data.uv_layers.active_index;old_render={uv.name:uv.active_render for uv in obj.data.uv_layers}
        uv=obj.data.uv_layers.new(name=uv_name)
        if old_render:
            obj.data.uv_layers.active_index=old_active
            for layer in obj.data.uv_layers:layer.active_render=old_render.get(layer.name,False)
        obj.data.materials.append(mat);slot=len(obj.data.materials)-1
        for index in indices:
            face=obj.data.polygons[index];face.material_index=slot
            for loop in face.loop_indices:
                world=np.asarray(obj.matrix_world@obj.data.vertices[obj.data.loops[loop].vertex_index].co)-origin
                uv.data[loop].uv=((np.dot(world,u)-b[0])/(b[2]-b[0]),(np.dot(world,v)-b[1])/(b[3]-b[1]))
    report=dict(schema_version=1,mapping='planar_complete',source_image=spec['image'],source_image_sha256=digest(spec['image']),
        source_coordinates='top-left image pixel coordinates; nearest observed source sample; atlas arrays top-left',
        frame=frame,homography=homography.tolist(),source_size=list(image.size),atlas_size=completed['size'],
        selected_polygons=chosen,rejected_polygons=[dict(object=bindings[i][0].name,polygon=bindings[i][1]) for i in frame['rejected']],
        observed_fraction=completed['observed_fraction'],observed_texels=int(completed['observed'].sum()),completed_texels=int(completed['completed'].sum()),
        selected_surface_texels=surface_count,observed_surface_texels=observed_surface,completed_surface_texels=surface_count-observed_surface,
        observed_surface_fraction=observed_surface/surface_count,completed_surface_fraction=1-observed_surface/surface_count,
        observed_pixels_unchanged=True,unknown_edge_feather_texels=completed['feathered_unknown_texels'],edge_margin_px=completed['edge_margin_px'],seamless=completed['seamless'],
        options=completed['options'],auto_region=completed['auto_region'],
        rectified_patch_bounds=completed['rectified_patch_bounds'],sample_patch=spec['sample_patch'],source_surface_polygon=spec['source_surface_polygon'],occluder_polygons=spec['occluder_polygons'],
        uv_layer=uv_name,atlas=dict(path=str(directory/'atlas.png'),sha256=digest(directory/'atlas.png'),packed=True),
        delight=delight_report,texture_guard=guard,
        limitations='Completed/occluded texture is inferred by deterministic repetition of a rectified clean patch; hidden truth is unknown. Photo lighting and perspective/calibration errors remain. '+
            ('Broad photographed luminance was divided out of the annotated surface before completion; local pattern and mean color remain. ' if delight_report else
             'Observed atlas samples are unchanged. ')+'Rendered texture uses interpolation and existing physical shading. Side/back nonselected polygons retain original materials.')
    write(directory/'completion.json',report)
    return dict(operation=op,changed=sorted(chosen),material=mat.name,
        binding=dict(mapping='planar_complete',completion_report=dict(path=str(directory/'completion.json'),sha256=digest(directory/'completion.json')),
        atlas=report['atlas'],uv_layer=uv_name,observed_fraction=report['observed_fraction'],delight=delight_report,texture_guard=guard,authorization=spec['authorization'],baked_lighting=spec['baked_lighting']))


def apply_source_texture(scene,objects,op,out,cache,*,image_record=None):
    """Copy the selected material and blend its Base Color with projected photo."""
    if op['source_texture'].get('mapping')=='planar_complete':return apply_planar_complete(scene,objects,op,out,cache)
    original=bpy.data.materials[op['source_material']]
    matched=[(o,i) for o in objects.values() for i,s in enumerate(o.material_slots) if s.material==original]
    if not matched:raise ValueError('No named material slots matched: '+str(op))
    if not original.use_nodes:raise ValueError('Source texture requires an existing node material')
    spec=op['source_texture'];mode=spec.get('mapping','camera');scale=None;guard=None;tiling=None;fill=None
    im=photo=source_photo(spec['image'],cache)
    # Source pixels follow the full camera raster. Pixel aspect belongs only in projection.
    validate_raster_aspect(im.size,(scene.render.resolution_x,scene.render.resolution_y))
    if scene.render.use_border and scene.render.use_crop_to_border:
        raise ValueError('Cropped source render requires explicit full-raster source mapping')
    guards=cache.get('guards')
    if guards:
        guard_maps(scene,out,im.size,cache);own=guard_own(cache,objects)
        if mode=='box_repeat':
            from aha3d.appearance.texture_guards import crop_check
            guard=dict(crop_check(spec['bounds'],own,cache['root_ids'][0],cache['class_masks'],face_surface_class(scene,matched),
                                  guards['min_crop_on_target']),proposed_scale=spec.get('scale'))
        else:
            allowed,guard=guard_allowed(cache,objects,face_surface_class(scene,matched))
            identity=hashlib.sha256(json.dumps(op,sort_keys=True).encode()).hexdigest()[:12]
            im,filled=guarded_photo(im,allowed,own,guards['margin_px'],'Source photo guarded '+identity);guard.update(filled)
    elif mode!='box_repeat' and 'depth' not in cache:cache['depth']=depth_texture(scene,out,im.size,cache)
    if mode=='box_repeat':
        im,tiling=box_repeat_swatch(scene,objects,im,spec['bounds'],out,cache,delight=spec.get('delight',False),
                                    auto_region=spec.get('auto_region'),primary_slots=matched)
    else:
        # Faces the photo does not show are tiled with a swatch of the same photo, not left with the modeled colour.
        fill=camera_fill(scene,objects,photo,spec,out,cache)
    original.use_fake_user=True
    mat=original.copy();mat.name=original.name+' | source photo'
    filled=fill and 'error' not in fill
    mat['source_texture_spec']=json.dumps(dict(spec,tile_uv=tiling['tile_uv'],family_axes=tiling['family_axes'],rotation=tiling['rotation'],
        source_axis=tiling['axis']) if mode=='box_repeat' else dict(spec,fill=dict(bounds=fill['bounds'],auto=fill['auto'],
        tile_uv=fill['tiling']['tile_uv'],family_axes=fill['tiling']['family_axes'],rotation=fill['tiling']['rotation'],
        source_axis=fill['tiling']['axis'])) if filled else spec,sort_keys=True)
    mat['source_texture_original']=original.name
    mat['source_texture_image']=im.name
    if guard and mode!='box_repeat':mat['source_texture_guarded']=True
    tree=mat.node_tree;nodes=tree.nodes;links=tree.links
    bsdfs=[n for n in nodes if n.type=='BSDF_PRINCIPLED']
    if len(bsdfs)!=1:raise ValueError('Source texture requires exactly one existing Principled surface')
    base=bsdfs[0].inputs['Base Color'];previous=base.links[0].from_socket if base.is_linked else tuple(base.default_value)
    def node(kind,label):
        n=nodes.new(kind);n.label=label;return n
    def bind(socket,value):
        if hasattr(value,'node'):links.new(value,socket)
        else:socket.default_value=value
    def mathop(operation,a,b):
        n=node('ShaderNodeMath',operation);n.operation=operation;bind(n.inputs[0],a);bind(n.inputs[1],b);return n.outputs[0]
    def vectorop(operation,a,b):
        n=node('ShaderNodeVectorMath',operation);n.operation=operation;bind(n.inputs[0],a);bind(n.inputs[1],b)
        return n.outputs['Value' if operation in {'DOT_PRODUCT','DISTANCE'} else 'Vector']
    geo=node('ShaderNodeNewGeometry','Existing world surface')
    tex=node('ShaderNodeTexImage','Source photograph (baked illumination)');tex.image=im
    # A marked image keeps its verified external file until save_images repacks the scene.
    if im is photo and not photo.packed_file and MARK not in photo:photo.pack()
    factor=spec['strength'];projection_binding=None;seen=None
    def box_uv(tiling):
        # Every face of the material: the dominant true-normal planar mapping of box_repeat_uv with
        # the material's family_axes (also used by the glTF export), so each face family keeps the
        # swatch's photographed direction; columns repeat every tile_uv[0], rows every tile_uv[1].
        world=node('ShaderNodeSeparateXYZ','World position');links.new(geo.outputs['Position'],world.inputs[0])
        normal=node('ShaderNodeSeparateXYZ','Absolute true normal');links.new(vectorop('ABSOLUTE',geo.outputs['True Normal'],(0,0,0)),normal.inputs[0])
        ax,ay,az=normal.outputs[0],normal.outputs[1],normal.outputs[2]
        wx=mathop('MULTIPLY',mathop('SUBTRACT',1,mathop('LESS_THAN',ax,ay)),mathop('SUBTRACT',1,mathop('LESS_THAN',ax,az)))
        wy=mathop('MULTIPLY',mathop('SUBTRACT',1,wx),mathop('SUBTRACT',1,mathop('LESS_THAN',ay,az)))
        wz=mathop('SUBTRACT',mathop('SUBTRACT',1,wx),wy)
        weights=(wx,wy,wz);comps=[world.outputs[k] for k in range(3)];axes=tiling['family_axes'];su,sv=tiling['tile_uv']
        rotation,source=tiling['rotation'],tiling['axis']
        def coordinate(k,column):
            # the source family was cut along a frame rotated by `rotation`: map back by the same angle
            if k!=source or not rotation:return comps[axes[k][column]]
            c,s_=math.cos(rotation),math.sin(rotation);pu,pv=comps[axes[k][0]],comps[axes[k][1]]
            if column==0:return mathop('ADD',mathop('MULTIPLY',pu,c),mathop('MULTIPLY',pv,s_))
            return mathop('ADD',mathop('MULTIPLY',pu,-s_),mathop('MULTIPLY',pv,c))
        def along(column):
            total=mathop('MULTIPLY',weights[0],coordinate(0,column))
            for k in (1,2):total=mathop('ADD',total,mathop('MULTIPLY',weights[k],coordinate(k,column)))
            return total
        uv=node('ShaderNodeCombineXYZ','Box repeat UV')
        bind(uv.inputs['X'],mathop('DIVIDE',along(0),su));bind(uv.inputs['Y'],mathop('DIVIDE',along(1),sv))
        return uv.outputs[0]
    if mode=='box_repeat':
        tex.extension='REPEAT';links.new(box_uv(tiling),tex.inputs['Vector'])
        from aha3d.appearance.appearance_blender import set_parameters

        bsdf = bsdfs[0]
        params = dict(op.get('parameters', {}))
        bump_strength = params.pop('bump_strength', .28)
        set_parameters(mat, bsdf, params)
        if bump_strength and factor:
            from aha3d.appearance.delight import LUMINANCE, srgb_to_linear

            luminance = node('ShaderNodeRGBToBW', 'Box repeat tile luminance')
            links.new(tex.outputs['Color'], luminance.inputs[0])
            height = luminance.outputs[0]
            bump = node('ShaderNodeBump', 'Box repeat micro-bump')
            bump.inputs['Strength'].default_value = bump_strength * factor
            bump.inputs['Distance'].default_value = .00025  # metres
            links.new(height, bump.inputs['Height'])
            normal = bsdf.inputs['Normal']
            if normal.is_linked:
                links.new(normal.links[0].from_socket, bump.inputs['Normal'])
            links.new(bump.outputs[0], normal)

            # Dark pores and grain are rougher. Use the tile mean to keep the chosen roughness centered.
            tile_mean = float(srgb_to_linear(srgb_pixels(im, cache)[..., :3]).mean(axis=(0, 1)) @ LUMINANCE)
            variation = mathop('MULTIPLY', mathop('SUBTRACT', tile_mean, height), .12 * factor)
            roughness = bsdf.inputs['Roughness']
            substrate = roughness.links[0].from_socket if roughness.is_linked else roughness.default_value
            varied = mathop('ADD', substrate, variation)
            varied.node.label = 'Box repeat tile roughness'
            varied.node.use_clamp = True
            links.new(varied, roughness)

            # A light satin coat on floor swatches with mid-low substrate roughness.
            coat = bsdf.inputs['Coat Weight']
            if (tiling['axis'] == 2 and 'floor' in (tiling['source_root'] or '').casefold()
                    and isinstance(substrate, float) and .25 <= substrate <= .45
                    and not coat.is_linked and coat.default_value == 0):
                coat.default_value = .055 * factor
                bsdf.inputs['Coat Roughness'].default_value = .3
                links.new(bump.outputs[0], bsdf.inputs['Coat Normal'])
    else:
        projection=projection_matrix(scene,cache=cache)
        clip=[mathop('ADD',vectorop('DOT_PRODUCT',geo.outputs['Position'],tuple(row[:3])),row[3]) for row in projection]
        u,v=[mathop('ADD',mathop('MULTIPLY',mathop('DIVIDE',clip[i],clip[3]),.5),.5) for i in (0,1)]
        coords=node('ShaderNodeCombineXYZ','Calibrated source coordinates');bind(coords.inputs['X'],u);bind(coords.inputs['Y'],v)
        tex.extension='CLIP';links.new(coords.outputs[0],tex.inputs['Vector'])
        depth=node('ShaderNodeTexImage','Visible first surface distance');depth.image=cache['depth'];depth.interpolation='Closest';depth.extension='CLIP';links.new(coords.outputs[0],depth.inputs['Vector'])
        separation=node('ShaderNodeSeparateColor','Distance');links.new(depth.outputs['Color'],separation.inputs[0])
        camera=tuple(scene.camera.matrix_world.translation)
        distance=vectorop('DISTANCE',geo.outputs['Position'],camera)
        tolerance=mathop('MAXIMUM',.015,mathop('MULTIPLY',distance,.005))
        delta=mathop('ABSOLUTE',mathop('SUBTRACT',distance,separation.outputs[0]),0)
        direction=vectorop('SUBTRACT',camera,geo.outputs['Position'])
        facing=mathop('GREATER_THAN',vectorop('DOT_PRODUCT',geo.outputs['True Normal'],direction),0)
        xmin,ymin,xmax,ymax=spec.get('bounds',[0,0,1,1])
        masks=[facing,mathop('GREATER_THAN',clip[3],scene.camera.data.clip_start),mathop('LESS_THAN',clip[3],scene.camera.data.clip_end),
            mathop('GREATER_THAN',u,xmin),mathop('LESS_THAN',u,xmax),mathop('GREATER_THAN',v,ymin),mathop('LESS_THAN',v,ymax),
            mathop('LESS_THAN',delta,tolerance)]
        if filled:
            # Faces right at a silhouette pass the depth test but take the background's photo pixels (a thin
            # bright or wall-coloured line); fade from the tiled fill back to projection beyond the band.
            edge=node('ShaderNodeTexImage','Silhouette band (unseen)');edge.image=silhouette_guard(cache);edge.interpolation='Linear'
            edge.extension='CLIP';links.new(coords.outputs[0],edge.inputs['Vector'])
            band=node('ShaderNodeSeparateColor','Silhouette band');links.new(edge.outputs['Color'],band.inputs[0]);masks.append(band.outputs[0])
        seen=masks[0]
        for mask in masks[1:]:seen=mathop('MULTIPLY',seen,mask)
        if not filled:
            factor=mathop('MULTIPLY',factor,seen)
        projection_binding=dict(matrix=matrix(projection),camera=list(camera),
            rows=[dict(add=c.node.name,dot=c.node.inputs[0].links[0].from_node.name) for c in clip],
            distance=distance.node.name,direction=direction.node.name)
    mix=node('ShaderNodeMixRGB','Source photo / original base color');mix.blend_type='MIX'
    bind(mix.inputs[0],factor);bind(mix.inputs[1],previous);bind(mix.inputs[2],tex.outputs['Color'])
    if filled:
        swatch=node('ShaderNodeTexImage','Unseen-face fill: swatch of the same photo');swatch.image=fill['image'];swatch.extension='REPEAT'
        links.new(box_uv(fill['tiling']),swatch.inputs['Vector'])
        unseen=node('ShaderNodeMixRGB','Unseen-face fill / projected photo');unseen.blend_type='MIX'
        bind(unseen.inputs[0],seen);links.new(swatch.outputs['Color'],unseen.inputs[1]);links.new(mix.outputs[0],unseen.inputs[2])
        links.new(unseen.outputs[0],base)
    else:links.new(mix.outputs[0],base)
    for obj,i in matched:obj.material_slots[i].link='OBJECT';obj.material_slots[i].material=mat
    box=mode=='box_repeat'
    return dict(operation=op,changed=sorted({o.name for o,i in matched}),material=mat.name,
        slots=[dict(object=o.name,slot=i,original=original.name) for o,i in matched],
        projection_binding=projection_binding,
        binding=dict(image=spec['image'],**({'file':image_record(spec['image'])} if image_record else {'sha256':digest(spec['image'])}),packed=True,depth_packed=not box,mapping=mode,texture_guard=guard,
            texture_image=im.name,texture_size=list(im.size),delight=json.loads(im['delight_report']) if box and im.get('delight_report') else None,
            source_crop_pixels=list(crop_pixel_bounds(photo.size,spec['bounds'])) if box else None,
            tiling=tiling,tile_uv=tiling['tile_uv'] if box else None,
            family_axes=tiling['family_axes'] if box else None,
            coordinate_policy=('Geometry Position divided by the measured swatch tile size; per face family the world axes that keep the photographed direction (family_axes, as box_repeat_uv); '
                + ('swatch rectified onto its source plane' if tiling['rectified'] else 'crop not one plane, unrectified swatch')) if box else 'saved camera normalized raster',
            projection='world-coordinate repeated source swatch on every face of the material, with optional luminance-driven surface detail' if box else 'saved-camera homogeneous world-position projection; original Principled shading retained',
            fallback='none: every face of the material receives the swatch' if box else
                ('faces outside bounds, behind camera, backfacing, occluded in the 512px depth map or within %d map pixels of a depth jump are tiled with a swatch of the same photo'%SILHOUETTE_BAND_PX if filled else
                 'original base color outside bounds, behind camera, backfacing or occluded in 512px depth map (unseen-face fill failed: %s)'%fill['error']),
            unseen_fill=None if box else (dict(bounds=fill['bounds'],auto=fill['auto'],texture_image=fill['image'].name,
                swatch_crop_pixels=list(crop_pixel_bounds(photo.size,fill['bounds'])),tiling=fill['tiling']) if filled else dict(error=fill['error'],auto=fill['auto'])),
            limitations=('Source lighting is baked into the photo; retained shading may double-light. Repeating a crop repeats its texture and can show tile seams.' if box else
                'Source lighting is baked into photo; retained shading may double-light. Depth-map edges and camera/geometry mismatch can cause fallback seams or projected occlusion leakage. Clear direct glass/transmission shaders are skipped for visibility; mixed/linked transparency stays opaque and can cause conservative fallback.'),
            authorization=spec['authorization'],baked_lighting=spec['baked_lighting']))


def prepare_gltf_materials(scene):
    """Temporary camera-UV approximation for glTF; never save over authored scene."""
    projection=projection_matrix(scene);camera=scene.camera.matrix_world.translation
    dg=bpy.context.evaluated_depsgraph_get();visibility=render_instance_visibility(scene,dg);report=[];cache={}
    for obj in list(scene.objects):
        if obj.type!='MESH':continue
        planar=[(i,s.material) for i,s in enumerate(obj.material_slots) if s.material and s.material.get('source_texture_spec')
                and json.loads(s.material['source_texture_spec']).get('mapping')=='planar_complete']
        for index,material in planar:
            spec=json.loads(material['source_texture_spec']);target=material
            if spec['strength']<1:
                if material.name not in cache:
                    original=bpy.data.materials[material['source_texture_original']]
                    original_bsdf=next(n for n in original.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
                    image=bpy.data.images[material['source_texture_image']]
                    pixels=np.empty(len(image.pixels),dtype=np.float32);image.pixels.foreach_get(pixels);pixels=pixels.reshape((-1,4))
                    pixels[:,:3]=blend_srgb_with_linear_base(pixels[:,:3],original_bsdf.inputs['Base Color'].default_value[:3],spec['strength'])
                    mixed=bpy.data.images.new(material.name+' | glTF blended atlas',width=image.size[0],height=image.size[1]);mixed.colorspace_settings.name='sRGB';mixed.pixels.foreach_set(pixels.ravel());mixed.pack()
                    target=material.copy();target.name=material.name+' | glTF atlas';tree=target.node_tree
                    tex=tree.nodes.new('ShaderNodeTexImage');tex.image=mixed;tex.extension='EXTEND'
                    uv=tree.nodes.new('ShaderNodeUVMap');uv.uv_map=material['source_texture_uv'];tree.links.new(uv.outputs[0],tex.inputs['Vector'])
                    bsdf=next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED');tree.links.new(tex.outputs['Color'],bsdf.inputs['Base Color']);cache[material.name]=target
                target=cache[material.name];obj.material_slots[index].link='OBJECT';obj.material_slots[index].material=target
            report.append(dict(object=obj.name,original_material=material['source_texture_original'],export_material=target.name,
                mapping='planar_complete',uv_policy='persisted planar atlas UV; no reprojection',
                shader_approximation='original procedural base color replaced by its constant fallback when blending strength<1' if spec['strength']<1 else None,
                projected_polygons=sum(p.material_index==index for p in obj.data.polygons),source_image=Path(spec['image']).name))
        selected=[(i,s.material) for i,s in enumerate(obj.material_slots)
                  if s.material and s.material.get('source_texture_spec') and json.loads(s.material['source_texture_spec']).get('mapping')!='planar_complete']
        if not selected:continue
        obj.data=obj.data.copy()
        uv=obj.data.uv_layers.new(name='SourceCameraUV')
        obj.data.uv_layers.active=uv;uv.active_render=True
        normal_matrix=obj.matrix_world.to_3x3().inverted().transposed()
        for index,material in selected:
            spec=json.loads(material['source_texture_spec']);mode=spec.get('mapping','camera');original=bpy.data.materials[material['source_texture_original']]
            if mode=='box_repeat' and 'rotation' not in spec:
                raise ValueError('Material %s was tiled by the retired per-axis box_repeat mapping; re-apply it with the current code' % material.name)
            if material.name not in cache:
                target=bpy.data.materials.new(material.name+' | glTF UV approximation');target.use_nodes=True
                bsdf=target.node_tree.nodes.get('Principled BSDF')
                original_bsdf=next(n for n in original.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
                for name in ('Roughness','Metallic','IOR','Transmission Weight','Emission Color','Emission Strength'):
                    bsdf.inputs[name].default_value=original_bsdf.inputs[name].default_value
                image=bpy.data.images[material['source_texture_image']]
                if spec['strength']<1:
                    pixels=np.empty(len(image.pixels),dtype=np.float32);image.pixels.foreach_get(pixels)
                    pixels=pixels.reshape((-1,4));color=np.asarray(original_bsdf.inputs['Base Color'].default_value[:3])
                    if image.colorspace_settings.name not in {'sRGB','Linear Rec.709'}:
                        raise ValueError('Unsupported source pixel color space for glTF blending: '+image.colorspace_settings.name)
                    pixels[:,:3]=blend_srgb_with_linear_base(pixels[:,:3],color,spec['strength'],image.colorspace_settings.name=='sRGB')
                    mixed=bpy.data.images.new(material.name+' | glTF blended photo',width=image.size[0],height=image.size[1])
                    mixed.colorspace_settings.name='sRGB';mixed.pixels.foreach_set(pixels.ravel());mixed.pack();image=mixed
                tex=target.node_tree.nodes.new('ShaderNodeTexImage');tex.image=image;tex.extension='REPEAT' if mode=='box_repeat' else 'EXTEND'
                coords=target.node_tree.nodes.new('ShaderNodeUVMap');coords.uv_map=uv.name
                target.node_tree.links.new(coords.outputs[0],tex.inputs['Vector'])
                target.node_tree.links.new(tex.outputs['Color'],bsdf.inputs['Base Color'])
                cache[material.name]=target
            # Camera projection: the original slot remains the fallback for hidden and unprojectable
            # polygons. box_repeat covers every polygon of the material, as in the render.
            obj.material_slots[index].material=original
            target=cache[material.name];obj.data.materials.append(target);target_index=len(obj.data.materials)-1
            changed=0
            for face in obj.data.polygons:
                if face.material_index!=index:continue
                if mode!='box_repeat':
                    center=obj.matrix_world@face.center;direction=camera-center
                    if (normal_matrix@face.normal).dot(direction)<=0:continue
                    if project_point(center,projection,spec.get('bounds',[0,0,1,1])) is None:continue
                    loc=first_visible_hit(scene,dg,camera,-direction.normalized(),visibility)
                    if loc is None or (loc-center).length>max(.015,direction.length*.005):continue
                coords=[box_repeat_uv(obj.matrix_world@obj.data.vertices[obj.data.loops[i].vertex_index].co,normal_matrix@face.normal,
                                      spec['tile_uv'],spec['family_axes'],spec['rotation'],spec['source_axis']) if mode=='box_repeat' else
                    project_point(obj.matrix_world@obj.data.vertices[obj.data.loops[i].vertex_index].co,projection,bounds=(-1e9,-1e9,1e9,1e9)) for i in face.loop_indices]
                if any(c is None for c in coords):continue
                for loop,c in zip(face.loop_indices,coords):uv.data[loop].uv=c[:2]
                face.material_index=target_index;changed+=1
            report.append(dict(object=obj.name,original_material=original.name,export_material=target.name,
                projected_polygons=changed,source_image=Path(spec['image']).name,mapping=mode,
                uv_policy='dominant world-normal planar repeating UV on every polygon, identical to the render mapping' if mode=='box_repeat' else 'camera-projected affine UV'))
    return report


def export_approximation(out,furniture_ids):
    from aha3d.core.blender_export import export
    from aha3d.appearance.appearance_blender import render
    from aha3d.appearance.source_texture import assert_unchanged
    source=Path(bpy.data.filepath).resolve();before=immutable_state(bpy.context.scene)
    report=prepare_gltf_materials(bpy.context.scene)
    export(out,furniture_ids,render=False,save_scene=False)
    # Restore authoritative materials and all comparison controls for saved scene/render.
    bpy.ops.wm.open_mainfile(filepath=str(source));assert_unchanged(before,immutable_state(bpy.context.scene))
    from aha3d.blender.portable_paths import portable_packed_images
    bpy.ops.file.pack_all()
    portable_packed_images(Path(out)/'scene.blend')
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(out)/'scene.blend'), relative_remap=True)
    render(bpy.context.scene,Path(out)/'render.png')
    path=Path(out)/'export.json';metadata=json.loads(path.read_text())
    from aha3d.io import file_record
    metadata['files']={p.name:file_record(p) for p in Path(out).iterdir() if p.is_file() and p.name!='export.json'}
    metadata['source_texture_export']=dict(authoritative=['scene.blend','render.png'],
        approximate=['scene_full.glb','furniture.glb'],materials=report,
        limitations='glTF uses affine camera UV interpolation on existing polygons, centroid visibility selection and edge clamping; box_repeat uses dominant-world-normal planar repeating UVs with approximate BOX axis choice and seams. Oblique/large faces, partial bounds and occlusion boundaries differ from exact Blender projection; original base-color procedural detail is approximated when strength is below one.')
    write(path,metadata)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--inventory',action='store_true');mode.add_argument('--export',action='store_true')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--furniture-ids',type=Path)
    p.add_argument('--render-baseline',action='store_true')
    p.add_argument('--store',type=Path,help='inventory store directory (inventory_store): scene-wide sections written once')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    if a.inventory:inventory(bpy.context.scene,a.out,a.render_baseline,store=a.store)
    else:
        if not a.furniture_ids:p.error('--export requires --furniture-ids')
        export_approximation(a.out,json.loads(a.furniture_ids.read_text()))

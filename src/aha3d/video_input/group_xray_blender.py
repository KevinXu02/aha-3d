"""Read-only evaluated geometry; GPU shared depth/ID and isolated target masks."""
from pathlib import Path
import sys,time
import bpy,bmesh,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from aha3d.io import read,write,file_record,file_snapshot
from aha3d.video_input.adaptive_blender import frame_camera,roots,root_metadata,static_room
from aha3d.video_input.review_runner import owner,GEOMETRY
from aha3d.appearance.source_texture_blender import instance_key,render_instance_visibility
from aha3d.video_input.gpu_visibility_blender import Raster,renderer

def world_vertices(mesh, matrix):
    """World-space float32 vertex positions without per-vertex Python objects."""
    local = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get('co', local)
    m = np.asarray(matrix, np.float64)
    return (local.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]).astype(np.float32)


def geometry(scene, targets, angle, *, features=True):
    """Tag actual object geometry; aliases never become scene semantic roots."""
    objects = roots(scene); metadata = root_metadata(scene, objects)
    dg = bpy.context.evaluated_depsgraph_get(); shown = render_instance_visibility(scene, dg)
    available = {identity: set() for identity in objects}
    for obj in scene.objects:
        root = owner(obj)
        if root is not None: available.setdefault(root['instance_id'], set()).add(obj.name)
    # Evaluated instance wrappers are valid only during their iterator step.
    for instance in dg.object_instances:
        obj, matrix = instance.object, instance.matrix_world.copy()
        source = instance.parent.original if instance.is_instance and instance.parent else obj.original
        root = owner(source); root_id = root.get('instance_id') if root else None
        name = obj.original.name
        if root_id is not None: available.setdefault(root_id, set()).add(name)
    members = {}
    targets_by_root = {}
    for target in targets:
        roots_selected=target.get('root_ids') or [target['root_id']]
        for identity in roots_selected:
            targets_by_root.setdefault(identity, []).append(target)
        root = target.get('root_id'); requested = target.get('object_names')
        descendants = set().union(*(available.get(identity,set()) for identity in roots_selected))
        if requested is not None and set(requested) - descendants:
            raise ValueError('Selected names absent from root %s: %s' % (root, sorted(set(requested) - descendants)))
        members[target['id']] = descendants if requested is None else set(requested)
    vertices, face_ids = [], []
    selected_ids = {target['id']: set() for target in targets}
    pieces = {target['id']: [] for target in targets}; names = {target['id']: set() for target in targets}
    object_ids = {}; object_names = []
    for instance in dg.object_instances:
        obj, matrix = instance.object, instance.matrix_world.copy()
        source = instance.parent.original if instance.is_instance and instance.parent else obj.original
        root = owner(source); root_id = root.get('instance_id') if root else None
        name = str(obj.original.name)
        if obj.type not in GEOMETRY or not shown.get(instance_key(obj, matrix), False): continue
        key = (root_id, name)
        if key not in object_ids:
            object_ids[key] = len(object_ids); object_names.append(key)
        index = object_ids[key]
        wanted = [target for target in targets_by_root.get(root_id, ()) if name in members[target['id']]]
        mesh = obj.to_mesh()
        if mesh is None: continue
        try:
            mesh.calc_loop_triangles()
            world = world_vertices(mesh, matrix)
            triangles = np.empty(len(mesh.loop_triangles) * 3, np.int32)
            mesh.loop_triangles.foreach_get('vertices', triangles)
            vertices.append(world[triangles])
            face_ids.append(np.full(len(triangles) // 3, index, np.int32))
            for target in wanted:
                selected_ids[target['id']].add(index); names[target['id']].add(name)
            if wanted and features:
                bm = bmesh.new()
                try:
                    bm.from_mesh(mesh); bm.transform(matrix); bm.normal_update()
                    edges = [[tuple(v.co) for v in edge.verts] for edge in bm.edges
                             if len(edge.link_faces) != 2 or edge.calc_face_angle(0) >= np.deg2rad(angle)]
                    array = np.asarray(edges, np.float32).reshape(-1, 2, 3)
                    array = array[np.isfinite(array).all(axis=(1, 2)) & (np.linalg.norm(array[:, 1] - array[:, 0], axis=1) > 1e-10)]
                    for target in wanted:
                        identity = target['id']; selected_ids[identity].add(index)
                        pieces[identity].append(array); names[identity].add(name)
                finally: bm.free()
        finally: obj.to_mesh_clear()
    edges, target_metadata = {}, {}
    for target in targets:
        identity = target['id']; ids = selected_ids[identity]
        edges[identity] = np.concatenate(pieces[identity]) if pieces[identity] else np.empty((0, 2, 3), np.float32)
        union='root_ids' in target
        root_meta=({i:metadata[i] for i in target['root_ids']} if union else None)
        kind=('geometry' if any(r['root_kind']=='geometry' for r in root_meta.values()) else
              'missing_geometry') if union else metadata[target['root_id']]['root_kind']
        target_metadata[identity] = dict(target, full_root=not union and target.get('object_names') is None,
            resolved_object_names=sorted(members[identity]), evaluated_geometry_names=sorted(names[identity]),
            root_kind=kind, root_metadata=dict(members=root_meta) if union else metadata[target['root_id']],
            selection_semantics=('One geometry union/raster/mask across exact member roots; no per-member visual review'
                if union else 'All evaluated instances of exact named objects within the verified root'))
    return (np.concatenate(vertices) if vertices else np.empty((0, 3), np.float32),
            np.concatenate(face_ids) if face_ids else np.empty(0, np.int32), edges, selected_ids, target_metadata)


def main():
    spec_path,output=sys.argv[sys.argv.index('--')+1:]
    spec=read(spec_path);out=Path(output);out.mkdir(parents=True,exist_ok=True)
    scene=bpy.context.scene;original=file_snapshot(bpy.data.filepath)
    started=time.monotonic();static=static_room(scene);cached=None;frames=[];rows=[];metadata={}
    for view in spec['views']:
        k,pose=frame_camera(scene,spec['size'],view)
        if cached is None or not static:
            vertices,triangle_ids,edges,ids,metadata=geometry(scene,spec['targets'],spec['edge_angle_degrees'],features=spec['operation']!='rank')
            if sum(len(e) for e in edges.values())>spec['max_edges']:raise ValueError('Feature-edge limit exceeded')
            raster=Raster(vertices,triangle_ids);cached=True
        near,far=scene.camera.data.clip_start,scene.camera.data.clip_end
        if spec['operation']=='rank':
            size=spec['ranking_size']
            scaled=k.copy();scaled[:2]*=(np.asarray(size)/spec['size'])[:,None]
            z,index=raster.draw(raster.full,scaled,pose,size,near,far)
            for target in spec['targets']:
                identity=target['id'];mask=np.isin(index,list(ids[identity]));ys,xs=np.nonzero(mask)
                bbox=None if not len(xs) else [int(np.floor(xs.min()*spec['size'][0]/size[0])),int(np.floor(ys.min()*spec['size'][1]/size[1])),int(np.ceil((xs.max()+1)*spec['size'][0]/size[0])),int(np.ceil((ys.max()+1)*spec['size'][1]/size[1]))]
                rows.append(dict(id=identity,slot=view['slot'],visible_samples=int(mask.sum()),sample_grid_wh=size,visible_fraction=float(mask.mean()),bbox_xyxy=bbox,clipped=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())))
            continue
        z,index=raster.draw(raster.full,k,pose,spec['size'],near,far)
        path=out/('slot_%06d.npz'%view['slot']);np.savez_compressed(path,depth=z,object_ids=index,K=k,c2w=pose)
        targets={}
        for number,target in enumerate(spec['targets']):
            identity=target['id']
            if view['slot'] not in spec['per_target_slots'][identity]:continue
            _,isolated=raster.draw(raster.batch(ids[identity]),k,pose,spec['size'],near,far)
            ys,xs=np.nonzero(isolated>=0)
            box=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)] if len(xs) else [0,0,0,0]
            mask=(isolated[box[1]:box[3],box[0]:box[2]]>=0)
            target_path=out/('slot_%06d_target_%04d.npz'%(view['slot'],number))
            np.savez_compressed(target_path,mask=mask,world_edges=edges[identity])
            targets[identity]=dict(path=str(target_path),bbox_xyxy=box,object_ids=sorted(ids[identity]))
        frames.append(dict(slot=view['slot'],view=view,data=str(path),K=k.tolist(),c2w=pose.tolist(),near=near,far=far,targets=targets))
        print('GPU_VISIBILITY_DONE',view['slot'],flush=True)
    assert file_snapshot(bpy.data.filepath)==original
    result=dict(geometry_worker=file_record(__file__),evaluated_instance_lifetime='consume_within_iterator_step',policy=spec['policy'],rows=rows,frames=frames,target_metadata=metadata,source_unchanged=True,scene_saved=False,GPU_used=True,renderer=renderer(),elapsed_seconds=time.monotonic()-started,full_scene_sample_count=len(spec['views']))
    write(out/'worker.json',result)

if __name__=='__main__':
    import gpu
    gpu.init()
    main()
